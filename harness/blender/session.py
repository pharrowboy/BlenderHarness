"""Host side of the Blender worker: process lifecycle and the JSON command channel."""
from __future__ import annotations

import asyncio
import collections
import json
import os
import secrets
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Callable

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker", "hh_worker.py")


class BlenderError(Exception):
    """A command failed inside Blender (the process is still healthy)."""

    def __init__(self, message: str, traceback: str = ""):
        super().__init__(message)
        self.traceback = traceback


class BlenderTimeout(BlenderError):
    """A command exceeded its time limit; the process was killed."""


class BlenderCrashed(BlenderError):
    """The Blender process died or the connection was lost."""


class BlenderSession:
    """One headless Blender process running the worker loop."""

    def __init__(self, blender_path: str, log_path: str | None = None, startup_timeout: float = 120.0,
                 on_log: Callable[[str], None] | None = None):
        self.blender_path = blender_path
        self.log_path = log_path
        self.startup_timeout = startup_timeout
        self.on_log = on_log
        self.info: dict[str, Any] = {}
        self.tail: collections.deque[str] = collections.deque(maxlen=300)
        self._proc: subprocess.Popen | None = None
        self._server: asyncio.AbstractServer | None = None
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._hello: asyncio.Future | None = None
        self._token = ""
        self._lock = asyncio.Lock()
        self._next_id = 0
        self._log_file = None

    # ------------------------------------------------------------------ lifecycle

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None and self._writer is not None

    async def start(self) -> dict[str, Any]:
        if self.alive:
            return self.info
        await self._cleanup()
        loop = asyncio.get_running_loop()
        self._hello = loop.create_future()
        self._token = secrets.token_hex(16)
        self._server = await asyncio.start_server(self._on_connect, "127.0.0.1", 0)
        port = self._server.sockets[0].getsockname()[1]
        args = [self.blender_path, "--background", "--factory-startup", "-noaudio", "--python-exit-code", "1",
                "--python", WORKER, "--", "--port", str(port), "--token", self._token]
        if self.log_path:
            os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
            self._log_file = open(self.log_path, "a", encoding="utf-8", errors="replace")
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        try:
            self._proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                          stdin=subprocess.DEVNULL, creationflags=flags, env=env)
        except OSError as exc:
            await self._cleanup()
            raise BlenderCrashed(f"could not start Blender at {self.blender_path}: {exc}") from exc
        threading.Thread(target=self._pump, args=(self._proc, loop), daemon=True).start()
        deadline = time.monotonic() + self.startup_timeout
        try:
            while True:
                try:
                    self.info = await asyncio.wait_for(asyncio.shield(self._hello), timeout=0.5)
                    break
                except asyncio.TimeoutError:
                    if self._proc.poll() is not None:
                        raise BlenderCrashed("Blender exited during startup:\n" + self.log_tail(25)) from None
                    if time.monotonic() > deadline:
                        raise BlenderTimeout("Blender did not start in time:\n" + self.log_tail(25)) from None
        except BaseException:
            await self._cleanup()
            raise
        return self.info

    async def _on_connect(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            hello = await asyncio.wait_for(self._read(reader), timeout=20)
        except Exception:
            writer.close()
            return
        if not isinstance(hello, dict) or hello.get("token") != self._token or self._writer is not None:
            writer.close()
            return
        self._reader, self._writer = reader, writer
        hello.pop("token", None)
        if self._hello is not None and not self._hello.done():
            self._hello.set_result(hello)

    def _pump(self, proc: subprocess.Popen, loop: asyncio.AbstractEventLoop) -> None:
        stream = proc.stdout
        if stream is None:
            return
        for raw in iter(stream.readline, b""):
            line = raw.decode("utf-8", errors="replace").rstrip()
            if not line:
                continue
            self.tail.append(line)
            f = self._log_file
            if f is not None:
                try:
                    f.write(line + "\n")
                    f.flush()
                except (OSError, ValueError):
                    pass
            if self.on_log is not None:
                try:
                    loop.call_soon_threadsafe(self.on_log, line)
                except RuntimeError:
                    pass
        try:
            stream.close()
        except OSError:
            pass

    def log_tail(self, n: int = 20) -> str:
        return "\n".join(list(self.tail)[-n:])

    async def _cleanup(self) -> None:
        writer, self._writer, self._reader = self._writer, None, None
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass
        if self._server is not None:
            self._server.close()
            try:
                await self._server.wait_closed()
            except Exception:
                pass
            self._server = None
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
            await asyncio.get_running_loop().run_in_executor(None, _wait_quiet, proc)
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None

    async def stop(self) -> None:
        if self.alive:
            try:
                await self.call("quit", timeout=5)
            except BlenderError:
                pass
            proc = self._proc
            if proc is not None:
                await asyncio.get_running_loop().run_in_executor(None, _wait_quiet, proc, 4.0)
        await self._cleanup()

    # ------------------------------------------------------------------ protocol

    @staticmethod
    async def _read(reader: asyncio.StreamReader) -> Any:
        head = await reader.readexactly(4)
        body = await reader.readexactly(struct.unpack(">I", head)[0])
        return json.loads(body.decode("utf-8"))

    async def call(self, cmd: str, timeout: float = 120.0, **args: Any) -> dict[str, Any]:
        """Run one worker command. Raises BlenderError / BlenderTimeout / BlenderCrashed."""
        async with self._lock:
            if not self.alive:
                raise BlenderCrashed("Blender is not running")
            assert self._writer is not None and self._reader is not None
            self._next_id += 1
            payload = json.dumps({"id": self._next_id, "cmd": cmd, "args": args}).encode("utf-8")
            try:
                self._writer.write(struct.pack(">I", len(payload)) + payload)
                await self._writer.drain()
                reply = await asyncio.wait_for(self._read(self._reader), timeout=timeout)
            except asyncio.TimeoutError:
                tail = self.log_tail(8)
                await self._cleanup()
                raise BlenderTimeout(f"Blender command '{cmd}' exceeded {timeout:.0f}s and was terminated.\n{tail}") from None
            except (asyncio.IncompleteReadError, ConnectionError, OSError) as exc:
                tail = self.log_tail(12)
                await self._cleanup()
                raise BlenderCrashed(f"Blender crashed during '{cmd}' ({type(exc).__name__}).\n{tail}") from None
            except asyncio.CancelledError:
                # the reply would desynchronise the stream; drop the process instead
                await self._cleanup()
                raise
        if not reply.get("ok"):
            raise BlenderError(str(reply.get("error", "unknown error")), str(reply.get("traceback", "")))
        return reply.get("result") or {}


def _wait_quiet(proc: subprocess.Popen, timeout: float = 5.0) -> None:
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            pass
