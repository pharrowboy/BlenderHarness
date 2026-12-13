"""The model behind the harness, reached through Codex.

Codex is OpenAI's coding agent. Its `app-server` is a child process that speaks JSON-RPC over stdin and stdout - the
interface its desktop app and editor extensions use. It signs in with the ChatGPT account of the Codex installation
on this machine (~/.codex), so a job runs on that subscription and with the models it offers. Nothing here reads the
stored credentials, and nothing of the user's in ~/.codex is changed.

The harness wants answers, not an agent: the code runs in the harness's own Blender, which measures and renders what
it made. So every thread is started bare - the user's MCP servers, plugins, shell, web search and the instruction
blocks of a coding session are switched off for it - and the harness's system prompt is its base instruction.

One thread serves a conversation for as long as the harness only appends to it: a turn then sends just the new
message, and everything before it comes out of the prompt cache. When the harness rewrites its history (a compaction,
a new phase, a job that is continued days later) a fresh thread is started and the history is put into it.

Pictures - the textures a model asks for - come from Codex's image skill ("imagegen") and its built-in image
generation, on the same subscription: CodexClient.image() starts a thread of its own for one picture, with nothing
switched on but that. Codex saves every picture it makes under ~/.codex/generated_images; the harness takes the
picture and removes that one file again, so that jobs do not fill the user's Codex folder.
"""
from __future__ import annotations

import asyncio
import base64
import collections
import hashlib
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import __version__
from .llm import DeltaCallback, LLMError, LLMResult, WaitCallback

DEFAULT_MODEL = "gpt-6.3-astra"
DEFAULT_EFFORT = "persistent"
EXE = "codex.exe" if sys.platform == "win32" else "codex"
CLIENT_INFO = {"name": "headless-harness", "title": "Headless Harness", "version": __version__}
VERSION = re.compile(r"(\d+)\.(\d+)\.(\d+)")

# What Codex is told before the harness's own system prompt. Codex's efforts for long tasks ("persistent") tell the
# model to keep a turn open and to go on working in it; here the work goes on from turn to turn instead.
PREAMBLE = """\
HOW THIS SESSION WORKS
You are connected to a modeling harness, not to a person at a terminal. Every message comes from the harness, and it
reads only the final answer of your turn: that final answer is the reply the message asks for (a JSON blueprint, one
step of Python, or the word DONE). The harness runs your code in its own Blender and comes back with measurements and
renders in its next message. Nothing you can call reaches that scene, so do not call tools, do not wait or sleep, do
not ask questions and do not send progress messages: think for as long as you need, then answer.
Being persistent means taking as many turns as the model needs. One reply is one step; the work goes on in the next
message. Keep going step after step until the model truly matches the reference, and say DONE only then.

"""

# A thread that only answers. Features and instruction blocks of a coding session that are switched off for it;
# every MCP server of the user's configuration is added to this (see _overrides).
BARE = {
    "features.apps": False, "features.plugins": False, "features.shell_tool": False, "features.unified_exec": False,
    "features.image_generation": False, "features.browser_use": False, "features.computer_use": False,
    "features.view_image": False, "features.goals": False, "features.multi_agent": False, "features.sleep_tool": False,
    "features.tool_suggest": False, "features.hooks": False, "features.memories": False,
    "web_search": "disabled", "include_apps_instructions": False, "include_collaboration_mode_instructions": False,
    "include_permissions_instructions": False, "include_environment_context": False, "project_doc_max_bytes": 0,
}
# A thread that makes one picture: Codex's image generation is the only thing it can do.
IMAGE_SKILL = "imagegen"            # Codex's own skill for it; it is handed to the turn when this Codex has it
PAINTER = """\
You make pictures for a 3D modeling harness, not for a person. Every message asks for exactly one image.
Make it with the built-in image generation tool, in ONE call, then reply with the single word READY.
The harness picks the picture up itself: do not copy, move, edit or describe the file, and do not ask questions.
If the image cannot be made, reply with one sentence that says why.
"""
IMAGE_EFFORTS = ("low", "minimal", "medium")       # the thinking a picture needs, in order of preference
# notifications the harness has no use for
QUIET = ["thread/started", "thread/status/changed", "mcpServer/startupStatus/updated", "skills/changed",
         "remoteControl/status/changed", "account/updated", "turn/started", "app/list/updated"]
# failures of OpenAI's side that are worth another try
RETRY = {"serverOverloaded", "internalServerError", "httpConnectionFailed", "responseStreamConnectionFailed",
         "responseStreamDisconnected", "responseTooManyFailedAttempts", "rateLimitExceeded"}
# what the model does besides answering, when it does (it is told not to): shown with its thinking
ACTIVITY = {"commandExecution": "ran a command", "fileChange": "tried to change a file", "mcpToolCall": "called a tool",
            "dynamicToolCall": "called a tool", "collabAgentToolCall": "used a sub-agent", "webSearch": "searched the web",
            "imageView": "looked at an image file", "imageGeneration": "generated an image", "sleep": "waited",
            "contextCompaction": "Codex compacted the conversation"}


# --------------------------------------------------------------------------- finding Codex

@dataclass(frozen=True)
class CodexInstall:
    command: tuple[str, ...]            # how it is started: the executable (tests: an interpreter and a script)
    version: tuple[int, int, int]       # (0, 0, 0) when it could not be read
    source: str                         # where it was found

    @property
    def path(self) -> str:
        return self.command[-1]

    @property
    def label(self) -> str:
        return "Codex " + ".".join(str(v) for v in self.version) if any(self.version) else "Codex (unknown version)"

    def to_dict(self) -> dict:
        return {"path": self.path, "version": list(self.version), "label": self.label, "source": self.source}


def codex_home() -> Path:
    return Path(os.environ.get("CODEX_HOME") or (Path.home() / ".codex"))


def _version_of(text: str) -> tuple[int, int, int]:
    m = VERSION.search(text or "")
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else (0, 0, 0)


_asked: dict[tuple[str, int], tuple[int, int, int]] = {}


def _ask_version(command: list[str]) -> tuple[int, int, int]:
    """What `codex --version` prints. Asked once for every file."""
    try:
        key = (command[-1], os.stat(command[-1]).st_mtime_ns)
    except OSError:
        return (0, 0, 0)
    if key not in _asked:
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        try:
            out = subprocess.run([*command, "--version"], capture_output=True, timeout=20, creationflags=flags,
                                 stdin=subprocess.DEVNULL)
            _asked[key] = _version_of(out.stdout.decode("utf-8", "replace"))
        except (OSError, subprocess.SubprocessError):
            _asked[key] = (0, 0, 0)
    return _asked[key]


def _behind_launcher(launcher: Path) -> tuple[Path, tuple[int, int, int]] | None:
    """The native executable behind the `codex` command that npm installs, and its version."""
    try:
        real = launcher.resolve()
    except OSError:
        return None
    package = real.parent.parent if real.name == "codex.js" else launcher.parent / "node_modules" / "@openai" / "codex"
    try:
        version = _version_of(str(json.loads((package / "package.json").read_text(encoding="utf-8")).get("version", "")))
        native = sorted(p for p in package.rglob(EXE) if "vendor" in p.parts and p.is_file())
    except (OSError, ValueError):
        return None
    return (native[0], version) if native else None


def _started_by(path: str) -> list[str]:
    """The command that runs a `codex` given by hand: an executable, a launcher script, or (in the tests) a .py file."""
    p = Path(path)
    if p.suffix.lower() == ".py":
        return [sys.executable, str(p)]
    if p.suffix.lower() in (".cmd", ".bat", ".js", "") and p.name != EXE:
        behind = _behind_launcher(p)
        if behind:
            return [str(behind[0])]
        if p.suffix.lower() in (".cmd", ".bat"):
            return [os.environ.get("COMSPEC", "cmd.exe"), "/c", str(p)]
    return [str(p)]


def find_installs() -> list[CodexInstall]:
    """Every Codex on this machine, the newest first. A model that came out last week needs a Codex of last week, and
    one machine often has several: the `codex` command, and the copies that Codex's desktop app and editor
    extensions keep and update on their own."""
    found: dict[str, CodexInstall] = {}

    def add(command: list[str], version: tuple[int, int, int], source: str) -> None:
        key = os.path.normcase(os.path.abspath(command[-1]))
        if key not in found:
            found[key] = CodexInstall(tuple(command), version, source)

    for meta in codex_home().glob("packages/*/releases/*/codex-package.json"):
        try:
            data = json.loads(meta.read_text(encoding="utf-8"))
            exe = meta.parent / str(data.get("entrypoint") or f"bin/{EXE}")
        except (OSError, ValueError, AttributeError):
            continue
        if exe.is_file():
            add([str(exe)], _version_of(str(data.get("version", ""))), "Codex's own package")
    launcher = shutil.which("codex")
    if launcher:
        behind = _behind_launcher(Path(launcher))
        if behind:
            add([str(behind[0])], behind[1], "the codex command")
        else:
            command = _started_by(launcher)
            add(command, _ask_version(command), "the codex command")
    for exe in Path.home().glob(f".vscode*/extensions/openai.chatgpt-*/bin/*/{EXE}"):
        add([str(exe)], _ask_version([str(exe)]), "editor extension")
    return sorted(found.values(), key=lambda i: i.version, reverse=True)


def resolve(explicit: str | None = None) -> CodexInstall:
    """The Codex to use: the one named (or $HH_CODEX), else the newest installed."""
    chosen = explicit or os.environ.get("HH_CODEX")
    if chosen:
        if not os.path.isfile(chosen):
            raise FileNotFoundError(f"Codex was not found at {chosen}.")
        command = _started_by(chosen)
        return CodexInstall(tuple(command), _ask_version(command), "HH_CODEX")
    installs = find_installs()
    if not installs:
        raise FileNotFoundError("Codex was not found on this machine. Install it (npm install -g @openai/codex), sign in "
                                "with `codex login`, or set HH_CODEX to its executable.")
    return installs[0]


# --------------------------------------------------------------------------- the child process

class CodexProcess:
    """One `codex app-server` and the JSON-RPC traffic with it: one JSON object per line, in both directions."""

    def __init__(self, command: list[str]):
        self.command = list(command)
        self.tail: collections.deque[str] = collections.deque(maxlen=40)       # the last lines of its stderr
        self.inbox: asyncio.Queue[dict | None] = asyncio.Queue()               # what it sends; None = it ended
        self._proc: subprocess.Popen | None = None
        self._waiting: dict[int, asyncio.Future] = {}
        self._next = 0
        self._writing = threading.Lock()

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    async def start(self) -> dict:
        loop = asyncio.get_running_loop()
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        try:
            self._proc = subprocess.Popen([*self.command, "app-server"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          stderr=subprocess.PIPE, creationflags=flags)
        except OSError as exc:
            raise LLMError(f"Codex could not be started ({self.command[-1]}): {exc}", "connection") from exc
        threading.Thread(target=self._read, args=(self._proc, loop), daemon=True).start()
        threading.Thread(target=self._errors, args=(self._proc,), daemon=True).start()
        try:
            hello = await self.call("initialize", {"clientInfo": CLIENT_INFO,
                                                   "capabilities": {"optOutNotificationMethods": QUIET}}, timeout=60)
            await self.send({"method": "initialized"})
        except BaseException:
            await self.stop()
            raise
        return hello

    def _read(self, proc: subprocess.Popen, loop: asyncio.AbstractEventLoop) -> None:
        assert proc.stdout is not None
        try:
            for raw in iter(proc.stdout.readline, b""):
                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                if isinstance(msg, dict):
                    loop.call_soon_threadsafe(self._arrived, msg)
        except (OSError, ValueError, RuntimeError):
            pass
        try:
            loop.call_soon_threadsafe(self._ended)
        except RuntimeError:            # the event loop is gone: nobody is waiting
            pass

    def _errors(self, proc: subprocess.Popen) -> None:
        assert proc.stderr is not None
        try:
            for raw in iter(proc.stderr.readline, b""):
                line = re.sub(r"\x1b\[[0-9;]*m", "", raw.decode("utf-8", "replace")).strip()
                if line:
                    self.tail.append(line[:400])
        except (OSError, ValueError):
            pass

    def _arrived(self, msg: dict) -> None:
        if "id" in msg and "method" not in msg:         # the answer to one of our calls
            waiting = self._waiting.pop(msg["id"], None)
            if waiting is not None and not waiting.done():
                waiting.set_result(msg)
        else:
            self.inbox.put_nowait(msg)

    def _ended(self) -> None:
        for waiting in self._waiting.values():
            if not waiting.done():
                waiting.set_exception(self.gone())
        self._waiting.clear()
        self.inbox.put_nowait(None)

    def gone(self, during: str = "") -> LLMError:
        last = f" Its last words: {self.tail[-1]}" if self.tail else ""
        return LLMError(f"Codex ended unexpectedly{during}.{last}", "connection")

    async def send(self, msg: dict) -> None:
        proc = self._proc
        if proc is None or proc.poll() is not None or proc.stdin is None:
            raise self.gone()
        data = (json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8")

        def write() -> None:
            with self._writing:
                proc.stdin.write(data)
                proc.stdin.flush()

        try:        # a history with pictures is megabytes: never written on the event loop
            await asyncio.get_running_loop().run_in_executor(None, write)
        except (OSError, ValueError) as exc:
            raise self.gone(f" ({type(exc).__name__})") from exc

    async def call(self, method: str, params: dict | None = None, timeout: float = 120.0) -> dict:
        self._next += 1
        number = self._next
        waiting = asyncio.get_running_loop().create_future()
        self._waiting[number] = waiting
        try:
            await self.send({"id": number, "method": method, **({"params": params} if params is not None else {})})
            reply = await asyncio.wait_for(waiting, timeout)
        except asyncio.TimeoutError:
            raise LLMError(f"Codex did not answer '{method}' within {timeout:.0f} s.", "timeout") from None
        finally:
            self._waiting.pop(number, None)
        if "error" in reply:
            err = reply["error"] if isinstance(reply["error"], dict) else {"message": str(reply["error"])}
            failure = LLMError(f"Codex refused '{method}': {str(err.get('message') or err)[:1200]}", "protocol")
            failure.code = err.get("code")
            raise failure
        result = reply.get("result")
        return result if isinstance(result, dict) else {}

    async def stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return

        def end() -> None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()              # it leaves when its input ends, and takes its helpers with it
            except OSError:
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait(timeout=5)
                except (OSError, subprocess.TimeoutExpired):
                    pass

        await asyncio.get_running_loop().run_in_executor(None, end)


# --------------------------------------------------------------------------- messages

@dataclass
class _Msg:
    role: str
    text: str
    images: list[tuple[str, str]] = field(default_factory=list)      # ("file", path) | ("url", data URL)

    def key(self) -> str:
        """Changes whenever what the model would see changes."""
        h = hashlib.sha1(f"{self.role}\0{self.text.strip()}".encode("utf-8"))
        for kind, ref in self.images:
            if kind == "file":
                try:
                    st = os.stat(ref)
                    ref = f"{ref}|{st.st_size}|{st.st_mtime_ns}"
                except OSError:
                    ref += "|missing"
            else:
                ref = hashlib.sha1(ref.encode("utf-8")).hexdigest()
            h.update(b"\0" + ref.encode("utf-8"))
        return h.hexdigest()


def _split(messages: list[dict]) -> tuple[str, list[_Msg]]:
    """The system prompt and the turns of a conversation in OpenAI chat format. Pictures are data URLs, or files:
    {"type": "image_file", "path": ...}."""
    system: list[str] = []
    turns: list[_Msg] = []
    for m in messages:
        role, content = str(m.get("role") or "user"), m.get("content")
        msg = _Msg(role, "")
        if isinstance(content, str):
            msg.text = content
        else:
            texts = []
            for part in content or []:
                kind = part.get("type") if isinstance(part, dict) else None
                if kind == "text":
                    texts.append(str(part.get("text") or ""))
                elif kind == "image_file" and part.get("path"):
                    msg.images.append(("file", str(part["path"])))
                elif kind == "image_url":
                    url = part.get("image_url")
                    url = url.get("url") if isinstance(url, dict) else url
                    if url:
                        msg.images.append(("url", str(url)))
            msg.text = "\n".join(texts)
        if role in ("system", "developer"):
            system.append(msg.text)
        else:
            turns.append(msg)
    return "\n\n".join(system), turns


def _data_url(path: str) -> str | None:
    try:
        raw = Path(path).read_bytes()
    except OSError:
        return None
    mime = mimetypes.guess_type(path)[0] or "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")


def _error_of_turn(err: dict | None) -> LLMError:
    """A turn that failed, as the harness's kind of error. `retry` says that asking again can help."""
    err = err if isinstance(err, dict) else {}
    info = err.get("codexErrorInfo")
    code = info if isinstance(info, str) else next(iter(info), "") if isinstance(info, dict) and info else ""
    inner = info.get(code) if isinstance(info, dict) else None
    status = inner.get("httpStatusCode") if isinstance(inner, dict) else None
    text = str(err.get("message") or "no reason was given").strip()[:1500]
    more = str(err.get("additionalDetails") or "").strip()
    if more and more not in text:
        text += f" ({more[:500]})"
    if code == "usageLimitExceeded":
        failure = LLMError(f"The usage limit of the Codex plan is reached: {text}", "limit")
    elif code == "contextWindowExceeded":
        failure = LLMError(f"The conversation no longer fits the model's context window: {text}", "context")
    elif code == "unauthorized":
        failure = LLMError(f"Codex is not signed in, or its sign-in has expired: {text} Run `codex login` in a "
                           "terminal and try again.", "auth")
    elif code == "modelNotFound":
        failure = LLMError(f"Codex does not offer this model: {text}", "model")
    elif code in RETRY:
        failure = LLMError(f"Codex could not get an answer from its model: {text}", "connection",
                           status if isinstance(status, int) else None)
        failure.retry = True
    else:
        failure = LLMError(f"Codex reported an error: {text}", "http", status if isinstance(status, int) else None)
    failure.code = code
    return failure


def describe_limits(limits: dict | None) -> str:
    """How much of the plan is used, as Codex last reported it: '7% of the weekly limit, 20% of the 5-hour limit'."""
    parts = []
    for name in ("primary", "secondary"):
        window = (limits or {}).get(name)
        if not isinstance(window, dict):
            continue
        minutes = window.get("window_minutes")
        if not isinstance(minutes, (int, float)) or minutes <= 0:
            span = "plan"
        elif minutes % 10080 == 0:
            span = "weekly" if minutes == 10080 else f"{minutes // 10080:.0f}-week"
        elif minutes % 1440 == 0:
            span = "daily" if minutes == 1440 else f"{minutes // 1440:.0f}-day"
        elif minutes % 60 == 0:
            span = f"{minutes // 60:.0f}-hour"
        else:
            span = f"{minutes:.0f}-minute"
        parts.append(f"{window.get('used_percent', 0):g}% of the {span} limit")
    return ", ".join(parts)


class _Thinking:
    """What the page shows while the model thinks: the headlines of its reasoning, its remarks, what it did.

    Codex writes the headlines as **bold** markdown and sends the parts of a summary with nothing between them. Here
    every part starts on a line of its own, and the page - which shows plain text - gets it without the asterisks."""

    def __init__(self, emit: Callable[[str], None]):
        self._emit = emit
        self._tail = ""             # how the text handed out so far ends
        self._part = ""             # the part that is being written
        self._held = ""             # asterisks at the end of a piece: perhaps half of a "**"

    def write(self, text: str, markdown: bool = False) -> None:
        if markdown:
            text, self._held = self._held + text, ""
            stars = len(text) - len(text.rstrip("*"))
            if stars:
                text, self._held = text[:-stars], text[-stars:]
            text = text.replace("**", "")
        self._put(text)

    def flush(self) -> None:
        """The part is complete: asterisks that were held back are not the half of anything."""
        if self._held:
            text, self._held = self._held.replace("**", ""), ""
            self._put(text)

    def paragraph(self) -> None:
        """What follows starts on a line of its own - after an empty line when the last part was more than one line."""
        self.flush()
        if self._tail:
            wanted = 2 if "\n" in self._part.strip("\n") else 1
            self._put("\n" * (wanted - (len(self._tail) - len(self._tail.rstrip("\n")))))
        self._part = ""

    def note(self, text: str) -> None:
        self.paragraph()
        self._put(text)

    def _put(self, text: str) -> None:
        if text:
            self._part += text
            self._tail = (self._tail + text)[-2:]
            self._emit(text)


@dataclass
class GeneratedImage:
    """A picture Codex made."""
    data: bytes                     # the image file (PNG)
    revised: str = ""               # the request as the generator worded it
    answer: str = ""                # what the model said when it was done
    seconds: float = 0.0
    usage: dict = field(default_factory=dict)
    model: str = ""


@dataclass
class _Thread:
    id: str
    system: str                     # the base instructions it was started with
    keys: list[str]                 # the messages it holds, as _Msg.key() - the model's replies included
    model: str = ""
    effort: str = ""


# --------------------------------------------------------------------------- the client

@dataclass
class CodexConfig:
    model: str = DEFAULT_MODEL          # "" = the model Codex itself is set to (~/.codex/config.toml)
    effort: str = DEFAULT_EFFORT        # reasoning effort; "" = the one Codex itself is set to
    command: list[str] = field(default_factory=list)       # how Codex is started; empty = the newest one installed
    summary: str = "detailed"           # the headlines of the model's reasoning, for the live view
    image_detail: str = "original"      # pictures at their own size: rulers and small numbers stay readable
    silence: float = 1800.0             # seconds without any sign of life from Codex that end a turn; a turn
                                        # itself may take as long as it takes
    retries: int = 3                    # more tries after a failure of OpenAI's side
    patience: float = 900.0             # ... for this many seconds at most


class CodexClient:
    """Talks to the model through Codex. The interface is the one of llm.LLMClient, as far as the agent uses it."""

    takes_files = True          # pictures are handed over as files, not as data URLs

    def __init__(self, config: CodexConfig):
        self.config = config
        self.base_url = "Codex"                 # what messages call "the model server"
        self.install: CodexInstall | None = None
        self.account: dict = {}                 # {"type": "chatgpt", "plan": ...}
        self.limits: dict = {}                  # the plan's usage windows, as Codex last reported them
        self._proc: CodexProcess | None = None
        self._thread: _Thread | None = None
        self._lock = asyncio.Lock()
        self._overridden: dict | None = None
        self._sleep = asyncio.sleep             # replaced in the tests
        self._cwd = ""
        self._turn = ""                         # the turn that is being answered
        self._skill: str | None = None          # where this Codex keeps its image skill ("" = it has none)
        self._efforts: dict[str, list[str]] = {}    # model -> the reasoning efforts it has
        self._painting: tuple[str, str] | None = None      # (thread, turn) of the picture that is being made

    # ------------------------------------------------------------------ connection

    async def _connected(self) -> CodexProcess:
        if self._proc is not None and self._proc.alive:
            return self._proc
        await self._hang_up()
        try:
            self.install = (CodexInstall(tuple(self.config.command), (0, 0, 0), "given")
                            if self.config.command else await asyncio.to_thread(resolve))
        except FileNotFoundError as exc:
            raise LLMError(str(exc), "connection") from exc
        proc = CodexProcess(list(self.install.command))
        hello = await proc.start()
        if not any(self.install.version):       # a Codex that was given by hand says what it is
            said = _version_of(str(hello.get("userAgent") or ""))
            self.install = CodexInstall(self.install.command, said, self.install.source)
        self._proc = proc
        try:
            who = await proc.call("account/read", {"refreshToken": False}, timeout=60)
        except LLMError:
            await self._hang_up()
            raise
        account = who.get("account") if isinstance(who.get("account"), dict) else None
        if account is None and who.get("requiresOpenaiAuth", True):
            await self._hang_up()
            raise LLMError("Codex is not signed in. Run `codex login` in a terminal, then try again.", "auth")
        self.account = {"type": (account or {}).get("type") or "", "plan": (account or {}).get("planType") or ""}
        return proc

    async def _hang_up(self) -> None:
        proc, self._proc, self._thread = self._proc, None, None
        if proc is not None:
            await proc.stop()

    async def close(self) -> None:
        async with self._lock:
            await self._hang_up()

    def where(self) -> str:
        """One line about what answers: for logs."""
        parts = [self.install.label if self.install else "Codex"]
        if self.account.get("type") == "chatgpt":
            parts.append(f"ChatGPT plan {self.account.get('plan') or 'unknown'}")
        elif self.account.get("type"):
            parts.append(f"signed in with {self.account['type']}")
        return ", ".join(parts)

    # ------------------------------------------------------------------ what the account offers

    async def list_models(self, timeout: float = 60.0, patient: bool = False,
                          on_wait: WaitCallback | None = None) -> list[dict[str, Any]]:
        """The models Codex offers this account, in the shape of LLMClient.list_models(), with their efforts."""
        async with self._lock:
            return await self._models(timeout)

    async def _models(self, timeout: float = 60.0) -> list[dict[str, Any]]:
        proc = await self._connected()
        out: list[dict[str, Any]] = []
        cursor = None
        for _ in range(20):
            page = await proc.call("model/list", {"cursor": cursor} if cursor else {}, timeout=timeout)
            for m in page.get("data") or []:
                if not isinstance(m, dict) or not (m.get("model") or m.get("id")) or m.get("hidden"):
                    continue
                kinds = m.get("inputModalities")
                self._efforts[str(m.get("model") or m["id"])] = [
                    str(e.get("reasoningEffort")) for e in m.get("supportedReasoningEfforts") or []
                    if isinstance(e, dict) and e.get("reasoningEffort")]
                out.append({
                    "id": str(m.get("model") or m["id"]), "label": str(m.get("displayName") or m.get("model") or m["id"]),
                    "description": str(m.get("description") or ""), "default": bool(m.get("isDefault")),
                    "vision": ("image" in kinds) if isinstance(kinds, list) else None, "context": None, "embedding": False,
                    "efforts": [str(e.get("reasoningEffort")) for e in m.get("supportedReasoningEfforts") or []
                                if isinstance(e, dict) and e.get("reasoningEffort")],
                    "effort_notes": {str(e.get("reasoningEffort")): str(e.get("description") or "")
                                     for e in m.get("supportedReasoningEfforts") or [] if isinstance(e, dict)},
                    "default_effort": str(m.get("defaultReasoningEffort") or ""),
                })
            cursor = page.get("nextCursor")
            if not cursor:
                break
        return out

    async def _read_limits(self, proc: CodexProcess) -> None:
        try:
            res = await proc.call("account/rateLimits/read", timeout=30)
        except LLMError:
            return
        self._note_limits(res.get("rateLimits"))

    def _note_limits(self, snapshot: Any) -> None:
        """Codex's usage windows in a plain shape. Its updates are sparse: what is missing stays as it was."""
        if not isinstance(snapshot, dict):
            return
        for name in ("primary", "secondary"):
            window = snapshot.get(name)
            if isinstance(window, dict) and isinstance(window.get("usedPercent"), (int, float)):
                kept = self.limits.get(name) or {}
                self.limits[name] = {
                    "used_percent": window["usedPercent"],
                    "window_minutes": window.get("windowDurationMins") or kept.get("window_minutes"),
                    "resets_at": window.get("resetsAt") or kept.get("resets_at"),
                }
        if snapshot.get("rateLimitReachedType"):
            self.limits["reached"] = str(snapshot["rateLimitReachedType"])
        elif "rateLimitReachedType" in snapshot:
            self.limits.pop("reached", None)

    async def connect(self) -> dict:
        """Start Codex and make sure it can serve the job: signed in, and offering the model and the effort.

        Returns what a log should say: version, account, the model and effort in effect, and warnings."""
        async with self._lock:
            proc = await self._connected()
            models = await self._models()
            await self._read_limits(proc)
        cfg = self.config
        version = self.install.label if self.install else "Codex"
        names = ", ".join(m["id"] for m in models) or "none"
        chosen = next((m for m in models if m["id"] == cfg.model), None) if cfg.model else \
            next((m for m in models if m["default"]), None)
        warnings: list[str] = []
        if cfg.model and chosen is None:
            newer = " A model that is missing here may need a newer Codex: update it (for example " \
                    "`npm install -g @openai/codex@latest`)." if self.install and any(self.install.version) else ""
            raise LLMError(f"{version} does not offer the model '{cfg.model}' to this account - it offers: {names}.{newer}",
                           "model")
        if chosen is not None and cfg.effort and chosen["efforts"] and cfg.effort not in chosen["efforts"]:
            raise LLMError(f"The model '{chosen['id']}' has no reasoning effort '{cfg.effort}' - it has: "
                           f"{', '.join(chosen['efforts'])}.", "model")
        if chosen is not None and chosen["vision"] is False:
            warnings.append(f"model '{chosen['id']}' does not take images - it will not see the reference")
        # an empty model or effort means "as Codex itself is set" (~/.codex/config.toml): it is not guessed here
        return {"version": version, "where": self.where(), "model": cfg.model, "effort": cfg.effort, "models": models,
                "limits": dict(self.limits), "warnings": warnings}

    async def status(self) -> dict:
        """What the settings dialog shows: the installation, the account, its limits and its models."""
        async with self._lock:
            proc = await self._connected()
            models = await self._models()
            await self._read_limits(proc)
        return {"install": self.install.to_dict() if self.install else None, "account": dict(self.account),
                "limits": dict(self.limits), "models": models}

    # ------------------------------------------------------------------ threads

    def _overrides(self) -> dict:
        """Settings for a thread that only answers. The MCP servers of the user's Codex are switched off one by one:
        they would be started for every thread, and their tools would be offered to the model."""
        if self._overridden is None:
            servers: list[str] = []
            try:
                with open(codex_home() / "config.toml", "rb") as fh:
                    servers = [str(name) for name in (tomllib.load(fh).get("mcp_servers") or {})]
            except (OSError, ValueError, AttributeError):
                pass
            off = dict(BARE)
            for name in servers:
                key = name if re.fullmatch(r"[A-Za-z0-9_-]+", name) else json.dumps(name)
                off[f"mcp_servers.{key}.enabled"] = False
            self._overridden = off
        return self._overridden

    def _workdir(self) -> str:
        """An empty folder for Codex to call its workspace: nothing of the user's lies in it."""
        if not self._cwd:
            path = Path(tempfile.gettempdir()) / "headless-harness-codex"
            path.mkdir(parents=True, exist_ok=True)
            self._cwd = str(path)
        return self._cwd

    def _history_item(self, msg: _Msg) -> dict:
        """One earlier message as an item of the Responses API, as thread/inject_items takes them."""
        if msg.role == "assistant":
            return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": msg.text}]}
        content: list[dict] = [{"type": "input_text", "text": msg.text}]
        for kind, ref in msg.images:
            url = _data_url(ref) if kind == "file" else ref
            if url:
                content.append({"type": "input_image", "image_url": url, "detail": self.config.image_detail or "auto"})
        return {"type": "message", "role": "user", "content": content}

    def _input(self, msg: _Msg) -> list[dict]:
        """The new message, as the input of a turn."""
        items: list[dict] = [{"type": "text", "text": msg.text, "text_elements": []}]
        detail = self.config.image_detail or None
        for kind, ref in msg.images:
            if kind == "file":
                if os.path.isfile(ref):
                    items.append({"type": "localImage", "path": ref, "detail": detail})
            else:
                items.append({"type": "image", "url": ref, "detail": detail})
        return items

    async def _open(self, proc: CodexProcess, system: str, history: list[_Msg]) -> _Thread:
        cfg = self.config
        params: dict[str, Any] = {"cwd": self._workdir(), "sandbox": "read-only", "approvalPolicy": "never",
                                  "ephemeral": True, "baseInstructions": PREAMBLE + system}
        if cfg.model:
            params["model"] = cfg.model
        res = None
        # a Codex of another version may not know one of the switches: then with fewer of them, then with none
        full = self._overrides()
        ladder = [full, {k: v for k, v in full.items() if k.startswith("mcp_servers.")}, None]
        for i, config in enumerate(ladder):
            try:
                res = await proc.call("thread/start", dict(params, **({"config": config} if config else {})), timeout=180)
                break
            except LLMError as exc:
                if exc.kind != "protocol" or i == len(ladder) - 1:
                    raise
        assert res is not None
        thread = _Thread(str((res.get("thread") or {}).get("id") or ""), system, [],
                         str(res.get("model") or cfg.model), str(res.get("reasoningEffort") or ""))
        if not thread.id:
            raise LLMError("Codex started a thread without naming it.", "protocol")
        if history:
            await proc.call("thread/inject_items", {"threadId": thread.id, "items": [self._history_item(m) for m in history]},
                            timeout=600)
            thread.keys = [m.key() for m in history]
        return thread

    async def _drop_thread(self) -> None:
        thread, self._thread = self._thread, None
        proc = self._proc
        if thread is not None and proc is not None and proc.alive:
            try:
                await proc.call("thread/unsubscribe", {"threadId": thread.id}, timeout=20)
            except LLMError:
                pass

    # ------------------------------------------------------------------ a reply

    async def chat(self, messages: list[dict], on_delta: DeltaCallback | None = None,
                   overrides: dict | None = None, on_wait: WaitCallback | None = None) -> LLMResult:
        """One reply of the model to a conversation in OpenAI chat format (see _split for pictures).

        A failure of OpenAI's side is tried again `retries` times: `on_wait` is told before every wait, and what
        `on_delta` got until then is void when its `exc.partial` is set."""
        system, turns = _split(messages)
        if not turns or turns[-1].role != "user":
            raise LLMError("The conversation does not end with a message for the model.", "protocol")
        async with self._lock:
            tries, began = 0, time.monotonic()
            while True:
                try:
                    return await self._reply(system, turns, on_delta, on_wait)
                except asyncio.CancelledError:
                    await self._interrupt()
                    raise
                except LLMError as exc:
                    # whatever went wrong, the thread no longer holds what the harness thinks it holds
                    await self._drop_thread()
                    tries += 1
                    pause = min(60.0, 10.0 * tries)
                    waited = time.monotonic() - began
                    if not exc.retry or tries > self.config.retries or waited + pause > self.config.patience:
                        raise
                    if on_wait is not None:
                        on_wait(exc, pause, waited)
                    await self._sleep(pause)

    async def _interrupt(self) -> None:
        """The harness no longer wants this reply: Codex is told, and the thread is given up."""
        thread, self._thread = self._thread, None
        proc = self._proc
        turn = self._turn
        if thread is None or proc is None or not proc.alive or not turn:
            return
        try:
            await asyncio.shield(proc.call("turn/interrupt", {"threadId": thread.id, "turnId": turn}, timeout=10))
        except (LLMError, asyncio.CancelledError):
            pass

    async def _reply(self, system: str, turns: list[_Msg], on_delta: DeltaCallback | None,
                     on_wait: WaitCallback | None) -> LLMResult:
        cfg = self.config
        proc = await self._connected()
        keys = [m.key() for m in turns]
        thread = self._thread
        if thread is None or thread.system != system or thread.keys != keys[:-1]:
            await self._drop_thread()               # the harness rewrote its history, or this is a new conversation
            thread = self._thread = await self._open(proc, system, turns[:-1])
        started = time.monotonic()
        params: dict[str, Any] = {"threadId": thread.id, "input": self._input(turns[-1])}
        if cfg.effort:
            params["effort"] = cfg.effort
        if cfg.summary:
            params["summary"] = cfg.summary
        self._turn = ""
        res = await proc.call("turn/start", params, timeout=180)
        turn = self._turn = str((res.get("turn") or {}).get("id") or "")
        phases: dict[str, str] = {}                 # agent message -> commentary | partial_answer | final_answer | ""
        answers: list[tuple[str, str]] = []         # (phase, text) of the agent's messages, in order
        streamed: set[str] = set()                  # items of which a part was handed out already
        usage: dict = {}                            # of the last request of the turn
        made = reasoned = 0                         # tokens written in the turn: it can be more than one request
        failure: dict | None = None
        model = thread.model or cfg.model
        first: float | None = None
        got_any = False
        thinking: dict[str, float] = {}             # reasoning item -> when it began

        def out(kind: str, text: str) -> None:
            nonlocal first, got_any
            if not text:
                return
            if first is None:
                first = time.monotonic() - started
            got_any = True
            if on_delta is not None:
                on_delta(kind, text)

        thought: list[str] = []                     # what was shown of the model's thinking: it stays with the reply

        def think(text: str) -> None:
            thought.append(text)
            out("reasoning", text)

        shown = _Thinking(think)
        while True:
            try:
                msg = await asyncio.wait_for(proc.inbox.get(), timeout=cfg.silence)
            except asyncio.TimeoutError:
                await self._interrupt()
                stuck = LLMError(f"Codex gave no sign of life for {cfg.silence:.0f} s - the reply was given up.", "timeout")
                stuck.partial = got_any
                raise stuck from None
            if msg is None:
                died = proc.gone(" in the middle of a reply")
                died.partial, died.retry = got_any, True
                await self._hang_up()
                raise died
            method, p = str(msg.get("method") or ""), msg.get("params")
            p = p if isinstance(p, dict) else {}
            if "id" in msg:
                await self._refuse(proc, msg)
                continue
            if method == "account/rateLimits/updated":
                self._note_limits(p.get("rateLimits"))
                continue
            if p.get("threadId") not in (None, thread.id) or p.get("turnId") not in (None, turn):
                continue                            # an echo of an earlier turn, or a thread of the model's own making
            item = p.get("item") if isinstance(p.get("item"), dict) else {}
            kind, item_id = str(item.get("type") or ""), str(item.get("id") or p.get("itemId") or "")
            if method == "item/started":
                if kind == "agentMessage":
                    phases[item_id] = str(item.get("phase") or "")
                elif kind == "reasoning":
                    thinking[item_id] = time.monotonic()
                elif kind in ACTIVITY:
                    shown.note(f"[{ACTIVITY[kind]}]")
            elif method == "item/agentMessage/delta":
                if phases.get(item_id, "") in ("", "final_answer"):
                    out("content", str(p.get("delta") or ""))
                else:                               # a remark on the way: it is shown with the thinking
                    if item_id not in streamed:
                        shown.paragraph()
                    shown.write(str(p.get("delta") or ""))
                streamed.add(item_id)
            elif method in ("item/reasoning/summaryTextDelta", "item/reasoning/textDelta"):
                if item_id not in streamed:
                    shown.paragraph()
                streamed.add(item_id)
                shown.write(str(p.get("delta") or ""), markdown=method.endswith("summaryTextDelta"))
            elif method == "item/reasoning/summaryPartAdded":
                shown.paragraph()
            elif method == "item/completed":
                if kind == "agentMessage":
                    phase, text = str(item.get("phase") or phases.get(item_id, "")), str(item.get("text") or "")
                    answers.append((phase, text))
                    if item_id not in streamed:
                        if phase in ("", "final_answer"):
                            out("content", text)
                        else:
                            shown.note(text)
                elif kind == "reasoning":
                    shown.flush()
                    if item_id not in streamed:
                        parts = [str(s) for s in item.get("summary") or [] if s]
                        for part in parts:
                            shown.paragraph()
                            shown.write(part, markdown=True)
                        shown.flush()
                        took = time.monotonic() - thinking.get(item_id, time.monotonic())
                        if not parts and took >= 5:     # a model that keeps its reasoning to itself: the page shows
                            shown.note(f"(thought for {took:.0f} s)")       # at least that it is thinking
            elif method == "thread/tokenUsage/updated":
                report = p.get("tokenUsage") if isinstance(p.get("tokenUsage"), dict) else {}
                if isinstance(report.get("last"), dict):
                    usage = report["last"]
                    made += int(usage.get("outputTokens") or 0)
                    reasoned += int(usage.get("reasoningOutputTokens") or 0)
            elif method == "model/rerouted":
                model = str(p.get("toModel") or model)
                shown.note(f"[Codex answered with {model} instead of {p.get('fromModel')}: {p.get('reason')}]")
            elif method == "error":
                err = p.get("error") if isinstance(p.get("error"), dict) else {}
                if p.get("willRetry"):              # Codex asks again by itself: what came so far comes again
                    if on_wait is not None:
                        again = _error_of_turn(err)
                        again.partial = got_any
                        on_wait(again, 0.0, time.monotonic() - started)
                    got_any = False
                    thought.clear()
                    shown = _Thinking(think)
                else:
                    failure = err
            elif method == "turn/completed":
                done = p.get("turn") if isinstance(p.get("turn"), dict) else {}
                if done.get("id") not in (None, turn):
                    continue
                status = str(done.get("status") or "")
                if status == "completed":
                    break
                if status == "interrupted":
                    broken = LLMError("Codex broke the reply off.", "aborted")
                else:
                    broken = _error_of_turn(done.get("error") or failure)
                broken.partial = got_any
                raise broken
        final = [text for phase, text in answers if phase in ("", "final_answer") and text.strip()]
        text = final[-1] if final else next((t for _, t in reversed(answers) if t.strip()), "")
        if not text.strip():
            empty = LLMError("Codex ended the turn without an answer.", "protocol")
            empty.retry = True
            raise empty
        thread.keys = keys + [_Msg("assistant", text).key()]
        seconds = time.monotonic() - started
        return LLMResult(
            content=text.strip(), reasoning="".join(thought).strip(), finish_reason="stop",
            usage={"prompt_tokens": usage.get("inputTokens"), "completion_tokens": made or None,
                   "cached_tokens": usage.get("cachedInputTokens"), "reasoning_tokens": reasoned or None},
            seconds=round(seconds, 2), first_token_seconds=round(first, 2) if first is not None else None,
            tokens_per_second=round(made / seconds, 1) if made and seconds > 0.5 else None, model=model)

    # ------------------------------------------------------------------ a picture

    async def can_paint(self) -> str:
        """"" when this Codex can make pictures, else why it cannot."""
        async with self._lock:
            proc = await self._connected()
            try:
                caps = await proc.call("modelProvider/capabilities/read", {}, timeout=30)
            except LLMError as exc:
                if exc.kind != "protocol":
                    raise
                return ""                           # a Codex that cannot say: the first request will tell
            if caps.get("imageGeneration") is False:
                return "this Codex account has no image generation"
            await self._image_skill(proc)
            return ""

    async def _image_skill(self, proc: CodexProcess) -> str:
        """Where Codex keeps its image skill; "" when this Codex has none (its image tool is then used bare)."""
        if self._skill is None:
            self._skill = ""
            try:
                res = await proc.call("skills/list", {"cwds": [self._workdir()]}, timeout=60)
            except LLMError as exc:
                if exc.kind != "protocol":
                    raise
                return self._skill
            for entry in res.get("data") or []:
                for skill in (entry.get("skills") or []) if isinstance(entry, dict) else []:
                    if (isinstance(skill, dict) and skill.get("name") == IMAGE_SKILL and skill.get("path")
                            and skill.get("enabled", True)):
                        self._skill = str(skill["path"])
        return self._skill

    async def image(self, prompt: str, images: list[str] | None = None,
                    on_wait: WaitCallback | None = None) -> GeneratedImage:
        """One picture, made by Codex's image skill from a description (and, when given, pictures to go by).

        It runs on the same account as the answers, in a thread of its own that is thrown away afterwards. A
        failure of OpenAI's side is tried once more; that no picture came out is an LLMError of kind "image"
        (or "limit" when the plan's allowance is used up)."""
        async with self._lock:
            tries, began = 0, time.monotonic()
            while True:
                try:
                    return await self._paint(prompt, list(images or []))
                except asyncio.CancelledError:
                    await self._stop_painting()
                    raise
                except LLMError as exc:
                    tries += 1
                    pause = 10.0 * tries
                    waited = time.monotonic() - began
                    if not exc.retry or tries > 1 or waited + pause > self.config.patience:
                        raise
                    if on_wait is not None:
                        on_wait(exc, pause, waited)
                    await self._sleep(pause)
                finally:
                    await self._forget_painting()

    async def _stop_painting(self) -> None:
        proc, painting = self._proc, self._painting
        if painting is None or proc is None or not proc.alive or not painting[1]:
            return
        try:
            await asyncio.shield(proc.call("turn/interrupt", {"threadId": painting[0], "turnId": painting[1]}, timeout=10))
        except (LLMError, asyncio.CancelledError):
            pass

    async def _forget_painting(self) -> None:
        proc, painting, self._painting = self._proc, self._painting, None
        if painting is None or proc is None or not proc.alive:
            return
        try:
            await asyncio.shield(proc.call("thread/unsubscribe", {"threadId": painting[0]}, timeout=20))
        except (LLMError, asyncio.CancelledError):
            pass

    async def _paint(self, prompt: str, images: list[str]) -> GeneratedImage:
        cfg = self.config
        proc = await self._connected()
        skill = await self._image_skill(proc)
        params: dict[str, Any] = {"cwd": self._workdir(), "sandbox": "read-only", "approvalPolicy": "never",
                                  "ephemeral": True, "baseInstructions": PAINTER}
        if cfg.model:
            params["model"] = cfg.model
        res = None
        on = {"features.image_generation": True}
        full = self._overrides()                    # as for an answering thread (see _open), with the pictures on
        ladder = [dict(full, **on), dict({k: v for k, v in full.items() if k.startswith("mcp_servers.")}, **on), on]
        for i, config in enumerate(ladder):
            try:
                res = await proc.call("thread/start", dict(params, config=config), timeout=180)
                break
            except LLMError as exc:
                if exc.kind != "protocol" or i == len(ladder) - 1:
                    raise
        assert res is not None
        thread = str((res.get("thread") or {}).get("id") or "")
        if not thread:
            raise LLMError("Codex started a thread without naming it.", "protocol")
        self._painting = (thread, "")
        model = str(res.get("model") or cfg.model)
        if model not in self._efforts:
            await self._models()
        have = self._efforts.get(model) or []
        effort = next((e for e in IMAGE_EFFORTS if e in have), "")
        items: list[dict] = [{"type": "skill", "name": IMAGE_SKILL, "path": skill}] if skill else []
        items.append({"type": "text", "text": prompt, "text_elements": []})
        items += [{"type": "localImage", "path": path, "detail": None} for path in images if os.path.isfile(path)]
        started = time.monotonic()
        res = await proc.call("turn/start", dict({"threadId": thread, "input": items},
                                                 **({"effort": effort} if effort else {})), timeout=180)
        turn = str((res.get("turn") or {}).get("id") or "")
        self._painting = (thread, turn)
        made: dict | None = None                    # the picture, as Codex reported it when it was finished
        answers: list[str] = []
        usage: dict = {}
        failure: dict | None = None
        while True:
            try:
                msg = await asyncio.wait_for(proc.inbox.get(), timeout=cfg.silence)
            except asyncio.TimeoutError:
                await self._stop_painting()
                raise LLMError(f"Codex gave no sign of life for {cfg.silence:.0f} s - the picture was given up.",
                               "timeout") from None
            if msg is None:
                died = proc.gone(" while it made a picture")
                died.retry = True
                await self._hang_up()
                raise died
            method, p = str(msg.get("method") or ""), msg.get("params")
            p = p if isinstance(p, dict) else {}
            if "id" in msg:
                await self._refuse(proc, msg)
                continue
            if method == "account/rateLimits/updated":
                self._note_limits(p.get("rateLimits"))
                continue
            if p.get("threadId") not in (None, thread) or p.get("turnId") not in (None, turn):
                continue
            item = p.get("item") if isinstance(p.get("item"), dict) else {}
            kind = str(item.get("type") or "")
            if method == "item/completed" and kind == "imageGeneration":
                made = item
            elif method == "item/completed" and kind == "agentMessage":
                answers.append(str(item.get("text") or ""))
            elif method == "thread/tokenUsage/updated":
                report = p.get("tokenUsage") if isinstance(p.get("tokenUsage"), dict) else {}
                if isinstance(report.get("total"), dict):
                    usage = report["total"]
            elif method == "model/rerouted":
                model = str(p.get("toModel") or model)
            elif method == "error" and not p.get("willRetry"):
                failure = p.get("error") if isinstance(p.get("error"), dict) else {}
            elif method == "turn/completed":
                done = p.get("turn") if isinstance(p.get("turn"), dict) else {}
                if done.get("id") not in (None, turn):
                    continue
                status = str(done.get("status") or "")
                if status == "completed":
                    break
                if status == "interrupted":
                    raise LLMError("Codex broke the picture off.", "aborted")
                raise _error_of_turn(done.get("error") or failure)
        said = " ".join(next((t for t in reversed(answers) if t.strip()), "").split())[:300]
        data = self._take_picture(made or {})
        if not data:
            why = (made or {}).get("failure")
            if isinstance(why, dict) and why.get("type") == "usageLimitExceeded":
                raise LLMError("The plan's allowance for generated images is used up"
                               + (f" until {why['resetsAt']}" if why.get("resetsAt") else "") + ".", "limit")
            raise LLMError("Codex made no picture" + (f": {said}" if said and said.upper() != "READY" else
                                                      f" ({why})" if why else "."), "image")
        return GeneratedImage(data=data, revised=str((made or {}).get("revisedPrompt") or ""), answer=said,
                              seconds=round(time.monotonic() - started, 2), model=model,
                              usage={"prompt_tokens": usage.get("inputTokens"), "completion_tokens": usage.get("outputTokens"),
                                     "cached_tokens": usage.get("cachedInputTokens")})

    @staticmethod
    def _take_picture(item: dict) -> bytes:
        """The picture of a finished image generation - and the copy Codex saved of it is removed: the harness
        asked for it, the harness keeps it in the job's folder, and nobody would ever clear it out of ~/.codex."""
        data = b""
        if isinstance(item.get("result"), str) and item["result"]:
            try:
                data = base64.b64decode(item["result"], validate=False)
            except ValueError:
                data = b""
        saved = item.get("savedPath")
        if isinstance(saved, str) and saved:
            path, store = Path(saved), codex_home() / "generated_images"
            try:
                inside = store.resolve() in path.resolve().parents
            except OSError:
                inside = False
            if not data:
                try:
                    data = path.read_bytes()
                except OSError:
                    data = b""
            if inside and data:                     # never anything but this one file, and the folder made for it
                try:
                    path.unlink()
                    if path.parent.resolve() != store.resolve():
                        path.parent.rmdir()         # only when it is empty
                except OSError:
                    pass
        return data

    @staticmethod
    async def _refuse(proc: CodexProcess, msg: dict) -> None:
        """Codex asks its client for something on the model's behalf - to approve a command, to answer a question.
        Here nothing is approved and nobody is there to answer."""
        method = str(msg.get("method") or "")
        if method in ("item/commandExecution/requestApproval", "item/fileChange/requestApproval"):
            reply: dict = {"id": msg["id"], "result": {"decision": "decline"}}
        elif method in ("execCommandApproval", "applyPatchApproval"):
            reply = {"id": msg["id"], "result": {"decision": "denied"}}
        elif method == "mcpServer/elicitation/request":
            reply = {"id": msg["id"], "result": {"action": "decline"}}
        elif method == "item/tool/requestUserInput":
            reply = {"id": msg["id"], "result": {"answers": {}}}
        else:
            reply = {"id": msg["id"], "error": {"code": -32601, "message": "not available in this client"}}
        try:
            await proc.send(reply)
        except LLMError:
            pass
