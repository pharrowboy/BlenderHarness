"""Job management: storage layout, the run queue, and the bridge between agents and listeners.

One job runs at a time - a local model server usually has a single slot, a
Codex plan has one allowance, and two agents would only take turns anyway.

    data/jobs/<id>/
        job.json            what the job list shows
        settings.json       the settings this job runs with (never the API key)
        reference.png       the uploaded image, re-encoded
        events.jsonl        the full event stream (replayed by the web UI)
        state.json, messages.json    what is needed to continue the job later
        blockout/NN/        blueprint blockout renders
        steps/NNN/          code.py, scene.glb, sheet.jpg, report.txt, checkpoint.blend
        textures/           the generated textures the model asked for: <name>.jpg, <name>.view.jpg, <name>.json
        final/              model.glb, model.blend, render.png, build_script.py
"""
from __future__ import annotations

import asyncio
import collections
import io
import json
import os
import re
import secrets
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

from . import textures as texlib
from .agent import Agent
from .blender.locate import resolve
from .blender.session import BlenderError, BlenderSession
from .config import Settings, SettingsStore, same_server
from .events import EventLog, Hub
from .styles import get_style

JOB_ID = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{4}$")
ACTIVE = ("queued", "running")
MAX_UPLOAD = 30 * 1024 * 1024
EXPORT_FORMATS = {"fbx": "fbx", "obj": "obj", "stl": "stl", "ply": "ply", "usd": "usdc"}
# what a client may override per job (never: the provider, server address, keys, executable paths, safety switches)
JOB_OVERRIDES = ("model", "codex_model", "codex_effort", "codex_context_tokens",
                 "temperature", "reasoning_effort", "max_tokens", "max_steps", "auto_steps", "step_limit",
                 "mesh_detail", "texture_size", "image_textures", "max_textures", "followup_steps", "blueprint",
                 "blueprint_rounds", "final_check", "detail_pass", "detail_steps", "annotate", "silhouette", "outline", "colour_check",
                 "tile", "render_engine", "context_tokens", "final_render_size")


class JobError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def _store_reference(data: bytes, dest: Path, thumb: Path) -> list[int]:
    """Decode an upload and re-encode it as PNG (drops metadata, rejects non-images)."""
    if not data:
        raise JobError("The upload is empty.")
    if len(data) > MAX_UPLOAD:
        raise JobError(f"The image is larger than {MAX_UPLOAD // (1024 * 1024)} MB.", 413)
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            im = ImageOps.exif_transpose(im)
            if im.mode not in ("RGB", "RGBA"):
                im = im.convert("RGBA" if (im.mode in ("LA", "PA", "P") or "transparency" in im.info) else "RGB")
            if max(im.size) > 4096:
                im.thumbnail((4096, 4096), Image.LANCZOS)
            if min(im.size) < 16:
                raise JobError("The image is too small.")
            im.save(dest, "PNG")
            small = im.convert("RGBA")
            flat = Image.new("RGBA", small.size, (255, 255, 255, 255))
            flat.alpha_composite(small)
            flat = flat.convert("RGB")
            flat.thumbnail((360, 360))
            flat.save(thumb, "JPEG", quality=85)
            return list(im.size)
    except JobError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise JobError(f"That file is not an image this harness can read ({type(exc).__name__}).") from None


class JobManager:
    def __init__(self, root: Path, store: SettingsStore, hub: Hub, blender_override: str = "",
                 allow_unsafe: bool = False):
        self.root = root
        self.jobs_dir = root / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.store = store
        self.hub = hub
        self.blender_override = blender_override
        self.allow_unsafe = allow_unsafe
        self.meta: dict[str, dict] = {}
        self.logs: dict[str, EventLog] = {}
        self.queue: collections.deque[tuple[str, str, Any]] = collections.deque()
        self.current: str | None = None
        self.agent: Agent | None = None
        self._wake = asyncio.Event()
        self._worker: asyncio.Task | None = None
        self._run_task: asyncio.Task | None = None
        self._export_lock = asyncio.Lock()
        self._scan()

    # ------------------------------------------------------------------ storage

    def _scan(self) -> None:
        for entry in sorted(self.jobs_dir.iterdir()):
            if not entry.is_dir() or not JOB_ID.match(entry.name):
                continue
            try:
                meta = json.loads((entry / "job.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(meta, dict):
                continue
            meta["id"] = entry.name
            if meta.get("status") in ACTIVE:
                meta["status"] = "interrupted"
                meta["error"] = "The harness was closed while this job was running."
                self._write_meta(entry.name, meta)
            self.meta[entry.name] = meta

    def dir(self, job_id: str) -> Path:
        if not JOB_ID.match(job_id or ""):
            raise JobError("Unknown job.", 404)
        return self.jobs_dir / job_id

    def _write_meta(self, job_id: str, meta: dict) -> None:
        path = self.jobs_dir / job_id / "job.json"
        tmp = path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(meta, indent=1), encoding="utf-8")
            os.replace(tmp, path)
        except OSError:
            pass

    def _touch(self, job_id: str, **changes: Any) -> dict:
        meta = self.meta[job_id]
        meta.update(changes)
        meta["updated"] = round(time.time(), 2)
        self._write_meta(job_id, meta)
        self.hub.publish({"type": "jobs.changed", "meta": dict(meta)})
        return meta

    def get(self, job_id: str) -> dict:
        if not JOB_ID.match(job_id or "") or job_id not in self.meta:
            raise JobError("Unknown job.", 404)
        return self.meta[job_id]

    def list(self) -> list[dict]:
        return sorted((dict(m) for m in self.meta.values()), key=lambda m: m.get("created", 0), reverse=True)

    def log(self, job_id: str) -> EventLog:
        self.get(job_id)
        log = self.logs.get(job_id)
        if log is None:
            log = EventLog(job_id, self.jobs_dir / job_id / "events.jsonl", self.hub).load()
            self.logs[job_id] = log
            idle = [k for k in self.logs if k != job_id and self.meta.get(k, {}).get("status") not in ACTIVE]
            for old in idle[:max(0, len(self.logs) - 12)]:
                self.logs.pop(old).close()
        return log

    def file_path(self, job_id: str, rel: str) -> Path:
        base = self.dir(job_id).resolve()
        if job_id not in self.meta:
            raise JobError("Unknown job.", 404)
        target = (base / rel).resolve()
        if base != target and base not in target.parents:
            raise JobError("Not found.", 404)
        if not target.is_file():
            raise JobError("Not found.", 404)
        return target

    def job_settings(self, job_id: str) -> Settings:
        """The settings a job runs with: its own snapshot, on the model provider and server that are configured now.

        The API key is never stored with a job, and a key is only ever sent to the server it was entered for.
        So a job whose snapshot names another server (the address was changed since) moves to the current one,
        and a job from before Codex goes on with Codex."""
        current = self.store.settings
        try:
            snap = json.loads((self.dir(job_id) / "settings.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            snap = {}
        if not isinstance(snap, dict):
            snap = {}
        keep = {k: v for k, v in snap.items() if k not in ("api_key", "has_api_key", "base_url", "provider")}
        if snap.get("base_url") and not same_server(str(snap["base_url"]), current.base_url):
            keep.pop("model", None)               # a model name of the old server means nothing to the new one
        if "provider" not in snap:
            keep.pop("step_limit", None)          # written by a version in which every job had a step limit
        try:
            settings = current.updated(keep)
        except ValueError:
            settings = current                    # a snapshot from an incompatible version
        changes: dict[str, Any] = {"allow_unsafe": self.allow_unsafe}
        if self.blender_override:
            changes["blender_path"] = self.blender_override
        return settings.updated(changes)

    # ------------------------------------------------------------------ public operations

    async def create(self, image: bytes, filename: str, style_key: str, notes: str = "",
                     overrides: dict | None = None) -> dict:
        try:
            style = get_style(style_key)
        except KeyError as exc:
            raise JobError(str(exc.args[0])) from None
        clean = {k: v for k, v in (overrides or {}).items() if k in JOB_OVERRIDES and v not in (None, "")}
        try:
            settings = self.store.settings.updated(clean)
        except ValueError as exc:
            raise JobError(str(exc)) from None
        job_id = time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)
        job_dir = self.jobs_dir / job_id
        job_dir.mkdir(parents=True)
        try:
            size = await asyncio.to_thread(_store_reference, image, job_dir / "reference.png", job_dir / "thumb.jpg")
        except JobError:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise
        (job_dir / "settings.json").write_text(json.dumps(settings.public(), indent=1), encoding="utf-8")
        name = re.sub(r"[^\w .()-]+", "_", os.path.basename(filename or "image"))[:80]
        meta = {
            "id": job_id, "created": round(time.time(), 2), "updated": round(time.time(), 2), "status": "queued",
            "phase": "", "style": style.key, "style_label": style.label, "notes": notes.strip()[:2000],
            "source": name, "image_size": size, "title": "", "step": 0, "max_steps": settings.max_steps,
            "model": settings.model_name(), "error": "", "files": {}, "runs": 0,
        }
        self.meta[job_id] = meta
        self._write_meta(job_id, meta)
        self.log(job_id).emit("job.created", style=style.key, style_label=style.label, notes=meta["notes"],
                              source=name, reference="reference.png", max_steps=settings.max_steps)
        self._enqueue("run", job_id, None)
        return dict(meta)

    def _enqueue(self, kind: str, job_id: str, payload: Any) -> None:
        self.queue.append((kind, job_id, payload))
        position = len(self.queue) + (1 if self.current else 0)
        self._touch(job_id, status="queued", error="")
        self.log(job_id).emit("job.status", status="queued", position=position)
        self._wake.set()

    def stop(self, job_id: str) -> str:
        meta = self.get(job_id)
        if job_id == self.current and self.agent is not None:
            self.agent.request_stop()
            self.log(job_id).emit("log", level="info", text="stop requested - finishing the current operation")
            return "stopping"
        if meta["status"] == "queued":
            kept = [item for item in self.queue if item[1] != job_id]
            self.queue.clear()
            self.queue.extend(kept)
            status = meta.pop("resume_status", None) or "stopped"
            self._touch(job_id, status=status)
            self.log(job_id).emit("job.status", status=status, message="removed from the queue")
            return "dequeued"
        return "idle"

    def message(self, job_id: str, text: str) -> str:
        """A message from the user: steering for a running job, a change request for a finished one."""
        text = (text or "").strip()
        if not text:
            raise JobError("The message is empty.")
        meta = self.get(job_id)
        if job_id == self.current and self.agent is not None:
            self.agent.add_note(text)
            self.log(job_id).emit("user.note", text=text[:2000])
            return "note"
        if meta["status"] == "queued":
            raise JobError("This job is waiting in the queue - send the message once it runs.", 409)
        if not (self.dir(job_id) / "state.json").exists() or not meta.get("step"):
            raise JobError("This job has no model to continue from.", 409)
        meta["resume_status"] = meta["status"]
        self._enqueue("followup", job_id, text[:2000])
        return "followup"

    async def delete(self, job_id: str) -> None:
        self.get(job_id)
        kept = [item for item in self.queue if item[1] != job_id]
        self.queue.clear()
        self.queue.extend(kept)
        if job_id == self.current and self._run_task is not None:
            self._run_task.cancel()
            await asyncio.wait({self._run_task}, timeout=30)
        log = self.logs.pop(job_id, None)
        if log:
            log.close()
        self.meta.pop(job_id, None)
        target = self.dir(job_id)
        for _ in range(6):
            await asyncio.to_thread(shutil.rmtree, target, True)
            if not target.exists():
                break
            await asyncio.sleep(0.5)
        self.hub.publish({"type": "jobs.removed", "id": job_id})

    async def export(self, job_id: str, fmt: str) -> str:
        """Convert the finished model to another format with a short-lived Blender. Returns a job-relative path."""
        fmt = (fmt or "").lower().lstrip(".")
        if fmt not in EXPORT_FORMATS:
            raise JobError(f"Unsupported format. Choose one of: {', '.join(EXPORT_FORMATS)}.")
        meta = self.get(job_id)
        if meta["status"] in ACTIVE:
            raise JobError("Wait until the job has finished.", 409)
        job_dir = self.dir(job_id)
        # the last checkpoint holds the bare model; final/model.blend also contains the render studio
        try:
            state = json.loads((job_dir / "state.json").read_text(encoding="utf-8"))
            source = (job_dir / str(state.get("last_checkpoint") or "")).resolve()
        except (OSError, ValueError):
            raise JobError("This job has no finished model.", 409) from None
        if job_dir.resolve() not in source.parents or not source.is_file():
            raise JobError("This job has no finished model.", 409)
        ext = EXPORT_FORMATS[fmt]
        out_dir = job_dir / "final" / "exports"
        plain, packed = f"final/exports/model.{ext}", f"final/exports/model_{fmt}.zip"
        # OBJ is several files and always comes as a zip; USD is one file, or - when the model wears generated
        # textures - a zip of that file and the folder of images it refers to
        answers = (packed,) if fmt == "obj" else (packed, plain) if fmt == "usd" else (plain,)

        def made() -> str | None:
            for rel in answers:
                path = job_dir / rel
                if path.exists() and path.stat().st_mtime >= source.stat().st_mtime:
                    return rel
            return None

        def write_zip(rel: str, folder: Path, names: list[str]) -> None:
            tmp = job_dir / (rel + ".tmp")
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
                for name in names:
                    if (folder / name).is_file():
                        zf.write(folder / name, name)
            os.replace(tmp, job_dir / rel)

        def pack_obj() -> str:
            names, images = ["model.obj", "model.mtl"], []
            try:        # the images of generated textures lie next to the file; the .mtl names them
                mtl = (out_dir / "model.mtl").read_text(encoding="utf-8", errors="replace")
                images = sorted({line.split()[-1] for line in mtl.splitlines()
                                 if line.strip().lower().startswith("map_") and len(line.split()) > 1})
                images = [name for name in images if os.path.basename(name) == name]
            except OSError:
                pass
            write_zip(packed, out_dir, names + images)
            for name in images:                      # copies of what lies in the job's textures folder
                (out_dir / name).unlink(missing_ok=True)
            return packed

        def pack_usd(work: Path) -> str:
            images = sorted(p.name for p in (work / "textures").iterdir()) if (work / "textures").is_dir() else []
            if images:
                write_zip(packed, work, [f"model.{ext}"] + [f"textures/{name}" for name in images])
                (job_dir / plain).unlink(missing_ok=True)
                return packed
            os.replace(work / f"model.{ext}", job_dir / plain)
            (job_dir / packed).unlink(missing_ok=True)
            return plain

        if (rel := made()) is not None:
            return rel
        async with self._export_lock:
            if (rel := made()) is not None:          # another request made it meanwhile
                return rel
            settings = self.job_settings(job_id)
            try:
                install = resolve(settings.blender_path or None)
            except FileNotFoundError as exc:
                raise JobError(str(exc), 500) from None
            work = out_dir / "_usd"                  # USD writes a folder of images beside its file
            target = (work if fmt == "usd" else out_dir) / f"model.{ext}"
            session = BlenderSession(install.path, log_path=str(job_dir / "blender.log"))
            try:
                if fmt == "usd":
                    await asyncio.to_thread(shutil.rmtree, work, True)
                await session.start()
                await session.call("restore", path=str(source), timeout=120, textures=str(job_dir / texlib.FOLDER))
                await session.call("exec", code="hh.ground()", step=0, timeout=60)
                await session.call("export", path=str(target), fmt=ext, timeout=300)
                if fmt == "obj":
                    return await asyncio.to_thread(pack_obj)
                if fmt == "usd":
                    return await asyncio.to_thread(pack_usd, work)
                return plain
            except BlenderError as exc:
                raise JobError(f"Export failed: {exc}", 500) from None
            except OSError as exc:
                raise JobError(f"Export failed: {exc}", 500) from None
            finally:
                await session.stop()
                if fmt == "usd":
                    await asyncio.to_thread(shutil.rmtree, work, True)

    # ------------------------------------------------------------------ running

    async def start(self) -> None:
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._work(), name="hh-job-worker")

    async def shutdown(self) -> None:
        tasks = [t for t in (self._run_task, self._worker) if t is not None and not t.done()]
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.wait(tasks, timeout=20)
        for log in self.logs.values():
            log.close()

    async def _work(self) -> None:
        while True:
            while not self.queue:
                self._wake.clear()
                await self._wake.wait()
            kind, job_id, payload = self.queue.popleft()
            meta = self.meta.get(job_id)
            if meta is None or meta.get("status") != "queued":
                continue
            self.current = job_id
            self._run_task = asyncio.create_task(self._run(kind, job_id, payload), name=f"hh-job-{job_id}")
            try:
                await asyncio.wait({self._run_task})
            finally:
                self.current, self.agent = None, None
            self._run_task = None

    def _on_event(self, job_id: str, type: str, data: dict) -> None:
        if job_id not in self.meta:
            return
        if type == "phase":
            self._touch(job_id, phase=data.get("label", ""))
        elif type == "blueprint":
            self._touch(job_id, title=str((data.get("blueprint") or {}).get("subject", ""))[:80])
        elif type == "scene" and data.get("kind") == "step":
            self._touch(job_id, step=int(data.get("step") or 0))
        elif type in ("steps.planned", "steps.extended", "detail.start") and (data.get("total") or data.get("steps")):
            # the model plans its own steps and can extend them: keep "step 9/16" in the job list true
            total = data.get("total") if type != "steps.planned" else data.get("steps")
            if total:
                self._touch(job_id, max_steps=int(total))
        elif type == "final":
            self._touch(job_id, files=data.get("files") or {}, has_model=True)

    async def _run(self, kind: str, job_id: str, payload: Any) -> None:
        meta = self.meta[job_id]
        log = self.log(job_id)
        job_dir = self.dir(job_id)
        meta.pop("resume_status", None)
        status, message, agent = "failed", "", None
        try:
            settings = self.job_settings(job_id)
            style = get_style(meta.get("style"))
            try:
                install = resolve(settings.blender_path or None)
            except FileNotFoundError as exc:
                message = str(exc)
                log.emit("error", message=message)
                return

            def emit(type: str, ephemeral: bool = False, **data: Any) -> None:
                log.emit(type, ephemeral, **data)
                if not ephemeral:
                    self._on_event(job_id, type, data)

            agent = Agent(job_dir, settings, style, install.path, emit, notes=meta.get("notes", ""))
            self.agent = agent
            self._touch(job_id, status="running", error="", phase="Starting", runs=int(meta.get("runs", 0)) + 1,
                        started=round(time.time(), 2), blender=install.label)
            log.emit("job.status", status="running", run=kind, blender=install.label)
            if kind == "followup":
                status = await agent.run_followup(str(payload))
            else:
                status = await agent.run()
            message = agent.outcome
        except asyncio.CancelledError:
            status, message = "stopped", "cancelled"
            raise
        except Exception as exc:  # never let one job take the worker down
            message = f"Internal error: {type(exc).__name__}: {exc}"
            log.emit("error", message=message)
        finally:
            if job_id in self.meta:
                changes: dict[str, Any] = {"status": status, "error": message, "phase": "",
                                           "finished": round(time.time(), 2)}
                if agent is not None:
                    changes.update(step=agent.step, max_steps=agent.max_steps, stats=agent.stats,
                                   model=agent.client.config.model or meta.get("model", ""))
                self._touch(job_id, **changes)
                log.emit("job.status", status=status, message=message)
