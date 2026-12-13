"""The image -> 3D agent.

Pipeline: reference preparation -> spatial blueprint (JSON) -> blockout check ->
build loop (model writes one Blender step per turn; the harness executes it
transactionally, measures the scene, renders an annotated multi-view sheet and
feeds both back) -> final check -> finalisation (GLB, .blend, studio render).

A step can ask for generated textures (lines `TEXTURE name: description` above its
code): the harness has Codex's image skill paint them before the code runs.
"""
from __future__ import annotations

import asyncio
import errno
import json
import math
import os
import shutil
import time
import traceback
import zipfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from . import progress, prompts, spatial, vision
from . import textures as texlib
from .blender.session import BlenderCrashed, BlenderError, BlenderSession, BlenderTimeout
from .codeguard import check_code
from .codex import CodexClient, describe_limits
from .config import Settings
from .context import Conversation
from .llm import LLMClient, LLMError, LLMResult
from .parsing import parse_action, parse_blueprint_reply
from .styles import Style

Emit = Callable[..., None]          # emit(type, ephemeral=False, **data)
WORKER_DIR = Path(__file__).resolve().parent / "blender" / "worker"
MIN_TEXTURE = 1024                 # a failed bake is repeated at half the size, down to this
EXTRA_BLOCKOUT_ROUNDS = 2      # corrections of the blueprint beyond the setting, while they bring its outline closer
VIEWER_TEXTURE = 2048               # the model the browser shows carries maps of at most this size
LOW_DISK_GB = 3.0                   # a job is warned below this: its checkpoints and 8K textures take up to about 1 GB
NO_DISK_GB = 0.3                    # ... and does not start below this: it would break off in the middle
ROOM_TO_FINISH_GB = 1.0             # ... and takes no further step below this: the final export still has to fit
KEEP_CHECKPOINTS = 2                # when space is low, only this many of the newest checkpoints stay
TEXTURE_FAILURES = 3                # after so many pictures in a row that could not be made, a run asks for no more


def make_client(settings: Settings) -> CodexClient | LLMClient:
    """What answers for the model: Codex, or an OpenAI-compatible server."""
    return CodexClient(settings.codex()) if settings.provider == "codex" else LLMClient(settings.llm())


def disk_full(exc: BaseException) -> bool:
    """Whether an error says that the drive is full - raised here or passed on from Blender."""
    text = str(exc)
    return ((isinstance(exc, OSError) and exc.errno == errno.ENOSPC)
            or "No space left on device" in text or "[Errno 28]" in text)


def free_gb(path: Any) -> float | None:
    """Free space on the drive that holds `path`, in GB; None when it cannot be asked."""
    try:
        return shutil.disk_usage(path).free / 1e9
    except OSError:
        return None


class JobStopped(Exception):
    """The user asked to stop; whatever exists is still finalised."""


class JobFailed(Exception):
    """The job cannot continue; the message is shown to the user."""


# --------------------------------------------------------------------------- transactional scene

class SceneRunner:
    """A Blender scene in which every step either fully happens or does not happen at all."""

    def __init__(self, blender_path: str, job_dir: Path, style: Style, on_log: Callable[[str], None] | None = None):
        self.job_dir = job_dir
        self.style = style
        self.session = BlenderSession(blender_path, log_path=str(job_dir / "blender.log"), on_log=on_log)
        self.blueprint: dict | None = None
        self.textures: str | None = None     # the folder of the job's generated textures, when it has or can have any
        self.last_checkpoint: str | None = None
        self.recoveries = 0

    def _fresh(self) -> dict:
        """What a Blender is told when it starts on this job with an empty scene."""
        return {"style": self.style.params, "blueprint": self.blueprint, "textures": self.textures}

    async def start(self) -> dict:
        info = await self.session.start()
        await self.session.call("reset", **self._fresh())
        if self.last_checkpoint and os.path.exists(self.last_checkpoint):
            await self.session.call("restore", path=self.last_checkpoint)
        return info

    async def close(self) -> None:
        await self.session.stop()

    async def recover(self) -> None:
        """Bring up a fresh Blender holding the last good state."""
        self.recoveries += 1
        await self.session.start()
        await self.session.call("reset", **self._fresh())
        if self.last_checkpoint and os.path.exists(self.last_checkpoint):
            await self.session.call("restore", path=self.last_checkpoint, timeout=120)

    async def clear(self, blueprint: dict | None) -> None:
        self.blueprint = blueprint
        self.last_checkpoint = None
        await self.call("reset", **self._fresh())

    async def call(self, cmd: str, timeout: float = 120.0, **args: Any) -> dict:
        """A worker command; if Blender hangs or dies it is replaced before the error is raised."""
        try:
            return await self.session.call(cmd, timeout=timeout, **args)
        except (BlenderTimeout, BlenderCrashed):
            await self.recover()
            raise

    async def run_step(self, code: str, number: int, step_dir: Path, timeout: float, unsafe: bool,
                       unmade: dict | None = None) -> dict:
        """Execute model code. On any failure the scene is exactly what it was before.
        unmade: textures the reply asked for that could not be made, {name: why} - see hh_texture.stand_in()."""
        try:
            result = await self.session.call("exec", timeout=timeout, code=code, step=number, unsafe=unsafe,
                                             **({"unmade": unmade} if unmade else {}))
        except BlenderTimeout:
            await self.recover()
            return _failure("Timeout", f"The step ran longer than {timeout:.0f} s and was stopped. Avoid endless loops "
                                       "and very heavy operations (high subdivision levels, booleans on dense meshes).",
                            timeout)
        except BlenderCrashed:
            await self.recover()
            return _failure("BlenderCrash", "Blender crashed while running this step. Avoid the operation that caused "
                                            "it (often a boolean on broken geometry or extreme subdivision).", 0.0)
        if result.get("ok"):
            checkpoint = str(step_dir / "checkpoint.blend")
            await self.call("checkpoint", timeout=120, path=checkpoint)
            self.last_checkpoint = checkpoint
            return result
        try:
            if self.last_checkpoint:
                await self.session.call("restore", path=self.last_checkpoint, timeout=120)
            else:
                await self.session.call("reset", **self._fresh())
        except (BlenderTimeout, BlenderCrashed):
            await self.recover()
        return result


def _failure(kind: str, message: str, seconds: float) -> dict:
    return {"ok": False, "stdout": "", "notes": [], "seconds": seconds, "created": [], "removed": [],
            "error": {"type": kind, "message": message, "line": None, "source": None, "traceback": ""}}


# --------------------------------------------------------------------------- agent

@dataclass
class Observation:
    step: int
    raw: dict
    report: dict
    sheet: str | None = None          # paths relative to the job directory
    closeups: str | None = None       # detail pass: magnified reference / model pairs
    glb: str | None = None
    silhouette: str = ""
    colours: list = field(default_factory=list)
    metrics: dict | None = None
    findings: list = field(default_factory=list)     # where the outline still differs from the reference
    problems: list[str] = field(default_factory=list)


class _DeltaBuffer:
    """Coalesces token deltas so the UI gets ~20 updates a second instead of one per token."""

    def __init__(self, emit: Emit, turn: int):
        self.emit, self.turn = emit, turn
        self.kind: str | None = None
        self.parts: list[str] = []
        self.last = time.monotonic()

    def push(self, kind: str, text: str) -> None:
        if self.parts and kind != self.kind:
            self.flush()
        self.kind = kind
        self.parts.append(text)
        if time.monotonic() - self.last >= 0.05:
            self.flush()

    def flush(self) -> None:
        if self.parts:
            self.emit("llm.delta", ephemeral=True, turn=self.turn, kind=self.kind, text="".join(self.parts))
            self.parts = []
        self.last = time.monotonic()


class Agent:
    def __init__(self, job_dir: Path, settings: Settings, style: Style, blender_path: str, emit: Emit,
                 notes: str = ""):
        self.dir = job_dir
        self.settings = settings
        self.style = style = style.with_detail(settings.mesh_detail)     # finer meshes when the job asks for them
        self.emit = emit
        self.user_notes = notes
        self.client = make_client(settings)
        self.painter: CodexClient | None = None      # what makes the pictures the model asks for (generated textures)
        self.texture_limit = 0                       # how many of them this run may have; 0 = it has none
        self._textures_made = 0                      # ... and how many it had
        self._texture_failures = 0                   # pictures in a row that could not be made
        self._texture_off = ""                       # why no more are made in this run, once that is so
        self.scene = SceneRunner(blender_path, job_dir, style)
        self.conv = Conversation(str(job_dir), *settings.conversation())
        self.ref: vision.Reference | None = None
        self.blueprint: dict | None = None
        self.step = 0                    # successful steps so far
        self.attempt = 0                 # executed or rejected code blocks
        self.turn = 0
        self.max_steps = settings.max_steps     # the steps planned for the current phase
        # the last step this phase may reach: max_steps unless auto_steps; math.inf when the job has no step limit
        self.hard_limit: float = settings.max_steps
        self.own_plan = False                   # the model named the number of steps itself
        self._step_notes: list[str] = []        # answers to requests for more steps, for the next feedback
        self.detail_from: int | None = None     # the step after which the detail pass began
        self.tracker = progress.Tracker()       # hints that never change, parts moved back and forth, steps that made it worse
        self.blockout_overlap: float | None = None   # how well the accepted blockout fitted the reference's outline
        self.palette: list[dict] = []           # the colours measured in the reference
        self.last_obs: Observation | None = None
        self.prev_raw: dict | None = None
        self.codes: list[tuple[int, str]] = []
        self.pending_notes: list[str] = []
        self.stats = {"llm_seconds": 0.0, "prompt_tokens": 0, "completion_tokens": 0, "turns": 0, "errors": 0,
                      "blender_seconds": 0.0}
        self._stop = asyncio.Event()
        self._wait_logged = float("-inf")       # when the last "waiting for the model server" line was written
        self._low_disk_logged = False           # the note about removed checkpoints is written once
        self._usage_before = ""                 # Codex: how much of the plan was used when the job began
        self.blender_info: dict = {}
        self.outcome = ""

    # ------------------------------------------------------------------ control

    def request_stop(self) -> None:
        self._stop.set()

    def add_note(self, text: str) -> None:
        text = text.strip()
        if text:
            self.pending_notes.append(text[:2000])

    def _check_stop(self) -> None:
        if self._stop.is_set():
            raise JobStopped()

    async def _stoppable(self, coro) -> Any:
        task = asyncio.ensure_future(coro)
        stopper = asyncio.ensure_future(self._stop.wait())
        try:
            done, _ = await asyncio.wait({task, stopper}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            task.cancel()
            stopper.cancel()
            raise
        if task in done:
            stopper.cancel()
            return task.result()
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass
        raise JobStopped()

    # ------------------------------------------------------------------ small helpers

    def _phase(self, phase: str, label: str) -> None:
        self.emit("phase", phase=phase, label=label)

    def _log(self, text: str, level: str = "info") -> None:
        self.emit("log", level=level, text=text)

    def _model_wait(self, exc: LLMError, pause: float, waited: float) -> None:
        """The model server is away (down, restarting, loading its model) and the client is about to try again."""
        self.emit("llm.wait", ephemeral=True, turn=self.turn, message=str(exc), pause=round(pause, 1),
                  waited=round(waited, 1), discard=exc.partial)
        now = time.monotonic()
        if exc.partial:
            self._wait_logged = now
            self._log(f"{exc} - what had arrived of this reply is thrown away and it is asked for again", "warn")
        elif now - self._wait_logged >= 30.0:        # one line at once, then one every half minute
            self._wait_logged = now
            so_far = f" ({waited:.0f} s so far)" if waited >= 1 else ""
            who = "Codex" if self.settings.provider == "codex" else "the model server"
            self._log(f"{who} is not ready - waiting for it{so_far}: {exc}", "warn")

    def _say(self, text: str, images: list[str] | None = None, **meta: Any) -> None:
        """Add a harness message to the conversation, attaching any notes the user sent meanwhile."""
        notes, self.pending_notes = self.pending_notes, []
        for n in notes:
            text += f"\nMESSAGE FROM THE USER (follow it): {n}"
            self.emit("user.note.delivered", text=n)
        self.conv.add("user", text, images, **meta)
        self.emit("harness.message", kind=meta.get("kind", ""), text=text, images=list(images or []),
                  step=meta.get("step", 0))

    def _state_path(self) -> Path:
        return self.dir / "state.json"

    def save_state(self) -> None:
        state = {
            "step": self.step, "attempt": self.attempt, "turn": self.turn, "max_steps": self.max_steps,
            "hard_limit": self._ceiling(), "blueprint": self.blueprint, "codes": self.codes, "stats": self.stats, "detail_from": self.detail_from,
            "progress": self.tracker.state(), "blockout_overlap": self.blockout_overlap,
            "last_checkpoint": os.path.relpath(self.scene.last_checkpoint, self.dir) if self.scene.last_checkpoint else None,
            "last_step_dir": self.last_obs and f"steps/{self.last_obs.step:03d}",
        }
        tmp = self._state_path().with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
        os.replace(tmp, self._state_path())
        self.conv.save(str(self.dir / "messages.json"))

    def load_state(self) -> bool:
        try:
            state = json.loads(self._state_path().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        self.step = int(state.get("step", 0))
        self.attempt = int(state.get("attempt", self.step))
        self.turn = int(state.get("turn", 0))
        self.max_steps = int(state.get("max_steps", self.max_steps))
        ceiling = state.get("hard_limit", self.max_steps)
        self.hard_limit = math.inf if ceiling is None else max(self.max_steps, int(ceiling))
        self.blueprint = state.get("blueprint")
        self.detail_from = state.get("detail_from") if isinstance(state.get("detail_from"), int) else None
        self.tracker = progress.Tracker(state.get("progress"))
        fitted = state.get("blockout_overlap")
        self.blockout_overlap = float(fitted) if isinstance(fitted, (int, float)) and not isinstance(fitted, bool) else None
        self.codes = [(int(a), str(b)) for a, b in state.get("codes", [])]
        self.stats.update(state.get("stats") or {})
        ckpt = state.get("last_checkpoint")
        if ckpt and (self.dir / ckpt).exists():
            self.scene.last_checkpoint = str(self.dir / ckpt)
        self.scene.blueprint = self.blueprint
        return self.conv.load(str(self.dir / "messages.json")) and self.step > 0

    def _view(self) -> tuple[float, float]:
        if self.blueprint:
            return float(self.blueprint["view"]["azimuth"]), float(self.blueprint["view"]["elevation"])
        return 25.0, 12.0

    def _ceiling(self) -> int | None:
        """The last step this phase may reach, for events, logs and the saved state; None = there is no limit."""
        return None if math.isinf(self.hard_limit) else int(self.hard_limit)

    # ------------------------------------------------------------------ model turns

    async def _turn(self, purpose: str) -> tuple[LLMResult, str]:
        """One model reply. Returns (result, text to parse)."""
        self._check_stop()
        if self.conv.compact():
            self._log(f"context compacted to about {self.conv.tokens():,} tokens")
        self.turn += 1
        retried = False
        while True:
            estimate = self.conv.tokens()
            self.emit("llm.start", turn=self.turn, purpose=purpose, context_tokens=estimate,
                      images=self.conv.image_count(True), model=self.client.config.model)
            buffer = _DeltaBuffer(self.emit, self.turn)

            def waiting(exc: LLMError, pause: float, waited: float, buffer: _DeltaBuffer = buffer) -> None:
                buffer.flush()               # what was streamed so far goes out before the note that voids it
                self._model_wait(exc, pause, waited)

            try:
                result: LLMResult = await self._stoppable(self.client.chat(
                    self.conv.payload(files=self.client.takes_files), on_delta=buffer.push, on_wait=waiting))
            except LLMError as exc:
                buffer.flush()
                if exc.kind == "context" and not retried:
                    retried = True
                    self.conv.budget = max(4000, int(min(self.conv.budget, estimate) * 0.6))
                    self.conv.compact(force=True)
                    self._log("the model reported a full context - history compacted, retrying", "warn")
                    continue
                self.emit("llm.error", turn=self.turn, kind=exc.kind, message=str(exc))
                raise JobFailed(str(exc)) from exc
            buffer.flush()
            break
        self.conv.calibrate(result.usage.get("prompt_tokens"), estimate)
        self.stats["turns"] += 1
        self.stats["llm_seconds"] = round(self.stats["llm_seconds"] + result.seconds, 2)
        self.stats["prompt_tokens"] += int(result.usage.get("prompt_tokens") or 0)
        self.stats["completion_tokens"] += int(result.usage.get("completion_tokens") or 0)
        if result.usage.get("cached_tokens"):       # what of the prompt came out of the server's cache
            self.stats["cached_tokens"] = int(self.stats.get("cached_tokens") or 0) + int(result.usage["cached_tokens"])
        if not self.client.config.model and result.model:
            self.client.config.model = result.model     # Codex chose it: the job list names it
        text = result.content
        if not text.strip() and "```" in result.reasoning:
            text = result.reasoning           # some servers route the whole reply into the reasoning channel
        self.emit("llm.message", turn=self.turn, purpose=purpose, content=result.content, reasoning=result.reasoning,
                  finish_reason=result.finish_reason, truncated=result.truncated, usage=result.usage,
                  seconds=result.seconds, first_token_seconds=result.first_token_seconds,
                  tokens_per_second=result.tokens_per_second)
        return result, text

    # ------------------------------------------------------------------ observing the scene

    async def _closeups(self, step_dir: Path, title: str, problems: list[str] | None = None) -> str | None:
        """Render the matched view large and pair magnified regions of it with the reference. Returns the file."""
        s = self.settings
        if self.ref is None:
            return None
        az, el = self._view()
        try:
            zoom = await self.scene.call("render_views", timeout=240, views=vision.view_plan(az, el)[:1],
                                         out_dir=str(step_dir / "views"), size=min(1024, s.tile * 2),
                                         engine=s.render_engine, prefix="zoom")
            if zoom.get("empty") or not zoom.get("views"):
                return None
            image = await asyncio.to_thread(
                vision.compose_closeups, self.ref, zoom["views"][0]["file"],
                bbox_grid=(self.blueprint or {}).get("subject_bbox"), tile=s.tile, title=title)
            if image is None:
                return None
            image.save(step_dir / "closeups.jpg", "JPEG", quality=88, subsampling=0)
        except BlenderError as exc:
            if problems is not None:
                problems.append(f"Rendering the close-ups failed: {exc}")
            return None
        except Exception as exc:       # drawing must never cost a step
            if problems is not None:
                problems.append(f"Composing the close-ups failed: {exc}")
            return None
        return os.path.relpath(step_dir / "closeups.jpg", self.dir).replace("\\", "/")

    async def _observe(self, number: int, step_dir: Path, title: str, blueprint: dict | None, style: Style | None,
                       prev: dict | None, reference_caption: str = "REFERENCE - the target",
                       closeups: bool = False, track: bool = False) -> Observation:
        """Measure, render and export the current scene and compose the feedback sheet.

        track: this observation follows a build step - count how often its findings have been repeated.
        """
        s = self.settings
        problems: list[str] = []
        rel = os.path.relpath(step_dir, self.dir).replace("\\", "/")
        started = time.monotonic()

        async def safely(what: str, cmd: str, timeout: float, **args: Any) -> dict | None:
            try:
                return await self.scene.call(cmd, timeout=timeout, **args)
            except BlenderTimeout:
                problems.append(f"{what} timed out - the scene is probably too heavy. Reduce polygon counts.")
            except BlenderCrashed:
                problems.append(f"{what} crashed Blender; the scene was restored from the last checkpoint.")
            except BlenderError as exc:
                problems.append(f"{what} failed: {exc}")
            return None

        raw = await safely("Measuring the scene", "analyze", 120) or {"empty": True, "objects": []}
        report = spatial.analyze(raw, blueprint, style, prev)
        obs = Observation(step=number, raw=raw, report=report, problems=problems)
        if not raw.get("empty"):
            az, el = self._view()
            render = await safely("Rendering the views", "render_views", 240, views=vision.view_plan(az, el),
                                  out_dir=str(step_dir / "views"), size=s.tile, engine=s.render_engine)
            glb = await safely("Exporting the preview", "export_glb", 180, path=str(step_dir / "scene.glb"))
            if glb and not glb.get("empty"):
                obs.glb = f"{rel}/scene.glb"
            if render and not render.get("empty"):
                try:
                    bbox = (blueprint or {}).get("subject_bbox")
                    sheet = await asyncio.to_thread(
                        vision.compose_sheet, self.ref, render, raw.get("objects") or [], tile=s.tile, title=title,
                        annotate=s.annotate, compare=s.silhouette, outline=s.outline and s.silhouette,
                        bbox_grid=bbox, reference_caption=reference_caption)
                    sheet.image.save(step_dir / "sheet.jpg", "JPEG", quality=88, subsampling=0)
                    obs.sheet = f"{rel}/sheet.jpg"
                    obs.metrics = sheet.metrics
                    matched = next((v for v in render.get("views") or [] if v.get("name") == "matched"), None)
                    if s.colour_check:
                        try:
                            obs.colours = await asyncio.to_thread(
                                vision.colour_hints, self.ref, matched, raw.get("objects") or [], bbox_grid=bbox)
                        except Exception as exc:  # an aid - the step is complete without it
                            self._log(f"comparing the colours with the reference failed: {exc}", "warn")
                    findings = vision.place_findings(vision.silhouette_findings(sheet.metrics),
                                                     raw.get("objects") or [], matched, sheet.metrics)
                    if track:
                        # a difference only counts as "told again without effect" when this step worked on a
                        # part at that height; a step that painted the eyes says nothing about the legs
                        worked_on = set(report.get("diff", {}).get("touched") or [])
                        for f in findings:
                            f["tried"] = bool(worked_on & set(f["objects"])) if f.get("objects") else bool(worked_on)
                    repeats = self.tracker.repeats(findings + vision.colour_findings(obs.colours)) if track else None
                    # what the model is asked to act on: not the differences that it worked on again and again
                    # without changing them - those are marked in the text and soon left out altogether
                    obs.findings = [f for f in findings if (repeats or {}).get(f["key"], 0) < progress.STALE_AFTER]
                    obs.silhouette = vision.silhouette_text(sheet.metrics, repeats, progress.STALE_AFTER,
                                                            progress.DROP_AFTER, findings=findings)
                    text = vision.colour_text(obs.colours, repeats)
                    if text:
                        obs.silhouette = (obs.silhouette + "\n" + text).strip()
                except Exception as exc:  # never lose a step because drawing failed
                    problems.append(f"Composing the feedback image failed: {exc}")
                if closeups and obs.sheet:
                    obs.closeups = await self._closeups(step_dir, f"CLOSE-UPS  |  {title}", problems)
        (step_dir / "report.txt").write_text(report["text"], encoding="utf-8")
        (step_dir / "raw.json").write_text(json.dumps(raw), encoding="utf-8")
        self.stats["blender_seconds"] = round(self.stats["blender_seconds"] + time.monotonic() - started, 2)
        return obs

    def _emit_scene(self, obs: Observation, kind: str, label: str) -> None:
        touches = obs.report.get("touches") or {}
        objects = []
        for o in (obs.raw.get("objects") or [])[:120]:
            colors = [c for m in (o.get("materials") or [])[:3] for c in str(m.get("hex") or "").split(">") if c]
            objects.append({"id": o.get("id"), "name": o["name"], "center": o["center"], "size": o["size"],
                            "tris": o.get("tris", 0), "colors": colors[:4],
                            "touches": (touches.get(o["name"]) or [])[:8]})
        self.emit("scene", kind=kind, step=obs.step, label=label, glb=obs.glb, sheet=obs.sheet, closeups=obs.closeups,
                  detail=kind == "step" and self.detail_from is not None and obs.step > self.detail_from,
                  report=obs.report["text"], issues=obs.report.get("issues", []),
                  summary=obs.report.get("summary", {}), silhouette=obs.silhouette, metrics=obs.metrics,
                  problems=obs.problems, objects=objects)

    # ------------------------------------------------------------------ phases

    def _disk_is_full(self) -> str:
        """What a job says when it broke off because nothing could be written any more."""
        saved = (" The model built so far is saved: free some space, then send this job a message "
                 "(for example 'finish it as it is') to go on." if self.step > 0 else
                 " Free some space and start the job again.")
        return f"The disk is full: no space is left on the drive of the job folder ({self.dir.anchor or self.dir})." + saved

    def _check_disk(self) -> None:
        """A job that runs out of space fails in the middle - in the final export, after all the modeling."""
        free = free_gb(self.dir)
        if free is None:
            return
        if free < NO_DISK_GB:
            raise JobFailed(f"Only {free:.2f} GB are free on the drive of the job folder ({self.dir.anchor or self.dir}) - "
                            "a job writes up to about 1 GB (checkpoints, textures). Free some space and start it again.")
        if free < LOW_DISK_GB:
            self._log(f"only {free:.1f} GB are free on the drive of the job folder - a job writes up to about 1 GB "
                      "(checkpoints, 8K textures) and breaks off when the drive is full", "warn")

    def _out_of_room(self) -> str:
        """Asked before every turn of the build. A job without a step limit goes on until the model is done - or
        until the drive is full, and then not even what was built could be exported. Returns why the build has to
        end here, or "" while there is room for another step."""
        free = free_gb(self.dir)
        if free is None or free >= LOW_DISK_GB:
            return ""
        # Space is low. Every step left a checkpoint of the whole scene, and only the last one is ever read again.
        freed = 0
        for old in sorted((self.dir / "steps").glob("*/checkpoint.blend"))[:-KEEP_CHECKPOINTS]:
            if self.scene.last_checkpoint and os.path.abspath(old) == os.path.abspath(self.scene.last_checkpoint):
                continue
            try:
                size = old.stat().st_size
                old.unlink()
                freed += size
            except OSError:
                pass
        if freed and not self._low_disk_logged:
            self._low_disk_logged = True
            self._log(f"only {free:.1f} GB are free on the drive of the job folder - the checkpoints of earlier steps "
                      f"are removed from now on ({freed / 1e9:.2f} GB so far); the last ones stay", "warn")
        free = free_gb(self.dir) if freed else free
        if free is not None and free < ROOM_TO_FINISH_GB:
            self._log(f"only {free:.2f} GB are free on the drive of the job folder: no further step is taken, so that "
                      "the model built so far can still be exported", "warn")
            return f"the drive of the job folder is nearly full ({free:.2f} GB free)"
        return ""

    async def prepare(self) -> None:
        self._phase("prepare", "Preparing")
        self._check_disk()
        ref_path = self.dir / "reference.png"
        self.ref = await asyncio.to_thread(vision.load_reference, str(ref_path), 1024)
        self.ref.image.save(self.dir / "reference.jpg", "JPEG", quality=92, subsampling=0)
        vision.grid_overlay(self.ref.image).save(self.dir / "reference_grid.jpg", "JPEG", quality=90, subsampling=0)
        try:
            self.palette = await asyncio.to_thread(vision.palette, self.ref) if self.settings.colour_check else []
        except Exception as exc:  # a measurement aid - never a reason to fail the job
            self.palette = []
            self._log(f"measuring the colours of the reference failed: {exc}", "warn")
        self.emit("reference", image="reference.jpg", grid="reference_grid.jpg", size=list(self.ref.image.size),
                  mask=self.ref.mask_source, bbox=self.ref.bbox_grid, palette=self.palette)
        if isinstance(self.client, CodexClient):
            try:
                info = await self._stoppable(self.client.connect())
            except LLMError as exc:
                raise JobFailed(str(exc)) from exc
            for warning in info["warnings"]:
                self._log(warning, "warn")
            self._usage_before = describe_limits(self.client.limits)
            self._log(f"model: {info['model'] or 'the one Codex is set to'}, reasoning effort "
                      f"{info['effort'] or 'as Codex is set'} - {info['where']}"
                      + (f"; used so far: {self._usage_before}" if self._usage_before else ""))
        elif not self.client.config.model:
            try:
                models = await self._stoppable(self.client.list_models(patient=True, on_wait=self._model_wait))
            except LLMError as exc:
                raise JobFailed(str(exc)) from exc
            usable = [m for m in models if not m.get("embedding")]
            if not usable:
                raise JobFailed(f"The server at {self.client.base_url} lists no usable model.")
            pick = next((m for m in usable if m.get("vision")), usable[0])
            self.client.config.model = pick["id"]
            if pick.get("vision") is False:
                self._log(f"model '{pick['id']}' does not advertise image input - it may not be able to see the reference", "warn")
            ctx = pick.get("context")
            if isinstance(ctx, (int, float)) and ctx > 0:
                self.conv.budget = max(4000, min(self.conv.budget, int(ctx * 0.7)))
        if not isinstance(self.client, CodexClient):
            self._log(f"model: {self.client.config.model} @ {self.client.base_url}")
        await self._prepare_textures()
        try:
            self.blender_info = await self.scene.start()
        except BlenderError as exc:
            raise JobFailed(f"Blender could not be started: {exc}") from exc
        self._log(f"Blender {self.blender_info.get('blender', '?')} ready (pid {self.blender_info.get('pid')})")
        self.emit("blender", **{k: self.blender_info.get(k) for k in ("blender", "version", "python")})

    def _system(self) -> str:
        return prompts.system_prompt(self.style, f"{self.blender_info.get('blender', '')}".strip(), self.settings.blueprint,
                                     auto_steps=self.settings.auto_steps, textures=self.texture_limit)

    # ------------------------------------------------------------------ generated textures

    def _texture_dir(self) -> Path:
        return self.dir / texlib.FOLDER

    def _texture_names(self) -> list[str]:
        return [t["name"] for t in texlib.listing(self._texture_dir())]

    def _textures_left(self) -> int:
        return 0 if self._texture_off else max(0, self.texture_limit - self._textures_made)

    async def _prepare_textures(self) -> None:
        """Find out whether this run can have generated textures. They are pictures from Codex's image skill: with
        Codex as the model the same sign-in makes them, with a model server Codex is started for them alone."""
        s = self.settings
        self.texture_limit, self.painter = 0, None
        if s.textures() > 0:
            own = isinstance(self.client, CodexClient)
            painter = self.client if own else CodexClient(replace(s.codex(), effort=""))
            try:
                if not own:
                    await self._stoppable(painter.connect())
                why = await self._stoppable(painter.can_paint())
            except LLMError as exc:
                why = str(exc)
            if why:
                self._log(f"no generated textures in this job - the model works with plain colours: {why}", "warn")
                if not own:
                    await painter.close()
            else:
                self.painter, self.texture_limit = painter, s.textures()
                if not own:
                    self._usage_before = describe_limits(painter.limits)
                    self._log(f"generated textures: Codex's image skill makes them ({painter.where()}"
                              + (f"; used so far: {self._usage_before}" if self._usage_before else "") + ")")
        # a Blender that is told the folder shows the textures a job already has - also when it can get no more
        self.scene.textures = str(self._texture_dir()) if self.texture_limit or self._texture_names() else None

    async def _textures(self, wanted: list[tuple[str, str]], step: int) -> tuple[list[str], str | None, dict]:
        """Have the textures made that a reply asks for, before its code runs.

        Returns (what the model is told about them, the picture that shows the new ones or None, {name: why} of
        those that the code may name although they do not exist - it is run all the same, see run_step)."""
        folder = self._texture_dir()
        news: dict[str, Any] = {"ready": [], "failed": [], "same": [], "invalid": [], "over": [],
                                "limit": self.texture_limit}
        unmade: dict[str, str] = {}
        shown: list[dict] = []
        for written, description in wanted:
            key = texlib.name_of(written)
            if not key:
                news["invalid"].append(written)
                continue
            have = next((t for t in texlib.listing(folder) if t["name"] == key), None)
            if self.painter is None or self.texture_limit <= 0 or self._texture_off:
                news["off"] = self._texture_off or "this job has no generated textures."
                if have is None:
                    unmade[key] = "generated textures are not available"
                continue
            description = description[:texlib.MAX_DESCRIPTION]
            if have is not None and " ".join(str(have.get("description") or "").lower().split()) == description.lower():
                news["same"].append(key)        # the line was repeated, not meant anew
                continue
            if self._textures_made >= self.texture_limit:
                news["over"].append(key)
                if have is None:
                    unmade[key] = "this job has had all the generated textures it can have"
                continue
            self._check_stop()
            self.emit("texture.start", name=key, description=description, step=step, again=have is not None)
            started = time.monotonic()
            prompt = texlib.image_prompt(description, self.style.key)

            def waiting(exc: LLMError, pause: float, waited: float, key: str = key) -> None:
                self._log(f"the picture for texture '{key}' did not come ({exc}) - trying once more in {pause:.0f} s", "warn")

            try:
                made = await self._stoppable(self.painter.image(prompt, on_wait=waiting))
                info = await asyncio.to_thread(
                    texlib.process, made.data, folder, key, description, prompt=prompt, revised=made.revised,
                    seconds=made.seconds, step=step, model=made.model)
            except (LLMError, OSError, ValueError) as exc:
                if disk_full(exc):
                    raise
                why = " ".join(str(exc).split())[:300]
                why = why if why.endswith((".", "!", "?")) else why + "."
                self._texture_failures += 1
                self.stats["errors"] += 1
                news["failed"].append((key, why))
                if have is None:
                    unmade[key] = "the image generator failed"
                self.emit("texture.failed", name=key, description=description, step=step, message=why,
                          seconds=round(time.monotonic() - started, 1))
                self._log(f"texture '{key}' could not be made: {why}", "warn")
                given_up = isinstance(exc, LLMError) and exc.kind in ("limit", "auth", "model")
                if given_up or self._texture_failures >= TEXTURE_FAILURES:
                    self._texture_off = (why if given_up else
                                         f"the image generator failed {self._texture_failures} times in a row.")
                    self._log("no more textures are asked for in this run", "warn")
                continue
            self._texture_failures = 0
            self._textures_made += 1
            took = round(time.monotonic() - started, 1)
            self.stats["textures"] = int(self.stats.get("textures") or 0) + 1
            self.stats["texture_seconds"] = round(float(self.stats.get("texture_seconds") or 0.0) + took, 1)
            self.stats["prompt_tokens"] += int(made.usage.get("prompt_tokens") or 0)
            self.stats["completion_tokens"] += int(made.usage.get("completion_tokens") or 0)
            if made.usage.get("cached_tokens"):
                self.stats["cached_tokens"] = int(self.stats.get("cached_tokens") or 0) + int(made.usage["cached_tokens"])
            news["ready"].append({"name": key, "mean": info["mean"], "again": have is not None})
            shown.append(info)
            self.emit("texture.ready", name=key, description=description, step=step, again=have is not None,
                      file=f"{texlib.FOLDER}/{info['file']}", view=f"{texlib.FOLDER}/{info['view']}", mean=info["mean"],
                      size=info["size"], shape=info.get("shape"), seconds=took, mended=bool(info["seam"]["mended"]),
                      made=self._textures_made, limit=self.texture_limit)
            wide, high = info.get("shape") or (info["size"], info["size"])
            self._log(f"texture '{key}' made in {took:.0f} s ({wide} x {high} px, average {info['mean']}"
                      + (", edges mended to repeat" if info["seam"]["mended"] else "") + ")")
        sheet = None
        if shown:
            try:
                out = folder / "_sheets" / f"turn_{self.turn:03d}.jpg"
                if await asyncio.to_thread(texlib.swatches, shown, folder, out):
                    sheet = os.path.relpath(out, self.dir).replace("\\", "/")
            except Exception as exc:        # the textures are there; only the picture of them is not
                self._log(f"the picture of the new textures could not be drawn: {exc}", "warn")
        news["image"] = sheet is not None
        news["have"] = self._texture_names()
        return prompts.texture_news(news), sheet, unmade

    async def blueprint_phase(self) -> None:
        self._phase("blueprint", "Spatial blueprint")
        assert self.ref is not None
        self.conv.reset(keep_system=False)
        self.conv.add("system", self._system())
        self._say(prompts.blueprint_request(self.style, self.user_notes, self.ref.bbox_grid,
                                            vision.palette_text(self.palette), auto_steps=self.settings.auto_steps),
                  images=["reference.jpg", "reference_grid.jpg"], kind="pinned")
        rounds_left = self.settings.blueprint_rounds
        # further corrections on top of those: only while the blockout's outline still differs from the reference
        # and the last correction brought it closer (a round costs one model reply, about as much as two steps)
        extra = EXTRA_BLOCKOUT_ROUNDS if rounds_left > 0 else 0
        in_extra = False
        previous: tuple[float | None, dict, list[str], int] | None = None    # the blockout before the current one
        failures = 0
        round_no = 0
        while True:
            result, text = await self._turn("blueprint")
            action = parse_blueprint_reply(text)
            self.conv.add("assistant", result.content or text or "(empty reply)", kind="reply")
            if action.kind == "ok" and self.blueprint is not None:
                self._log("blueprint accepted by the model")
                break
            if action.kind == "json":
                try:
                    bp, notes = spatial.normalize_blueprint(action.data)
                except spatial.BlueprintError as exc:
                    failures += 1
                    if failures > 3:
                        break
                    self._say(prompts.blueprint_invalid(exc.problems), kind="nudge")
                    continue
                round_no += 1
                self.blueprint = bp
                agreement = self.ref.reconcile(bp.get("subject_bbox"))
                if agreement is not None and not self.ref.trusted:
                    self._log("automatic subject mask disagrees with the model's subject box - silhouette comparison disabled")
                (self.dir / "blueprint.json").write_text(json.dumps(bp, indent=1), encoding="utf-8")
                obs, built = await self._blockout(bp, round_no)
                overlap = (obs.metrics or {}).get("iou")
                before = previous[0] if previous else None
                if in_extra and previous and overlap is not None and before is not None and overlap < before - 0.01:
                    # the additional correction took the plan away from the reference: the one before it stands
                    # (it was granted for the outline alone, so it must not cost more than it needs to earn)
                    self.emit("blueprint", round=round_no, blueprint=bp, notes=notes, brief=spatial.blueprint_brief(bp))
                    self._emit_scene(obs, "blockout", f"Blockout {round_no} (not used)")
                    self._log(f"blockout {round_no} fits the reference's outline worse ({overlap * 100:.0f}% after "
                              f"{before * 100:.0f}%) - the blueprint of blockout {previous[3]} is used", "warn")
                    self.blueprint = previous[1]
                    self.ref.reconcile(self.blueprint.get("subject_bbox"))
                    (self.dir / "blueprint.json").write_text(json.dumps(self.blueprint, indent=1), encoding="utf-8")
                    self.emit("blueprint", round=previous[3], blueprint=self.blueprint, notes=previous[2],
                              brief=spatial.blueprint_brief(self.blueprint))
                    break
                self.blockout_overlap = overlap
                self.emit("blueprint", round=round_no, blueprint=bp, notes=notes, brief=spatial.blueprint_brief(bp))
                self._emit_scene(obs, "blockout", f"Blockout {round_no}")
                if (rounds_left <= 0 and extra > 0 and obs.sheet is not None and obs.findings and overlap is not None
                        and (before is None or overlap >= before + 0.01)):
                    extra -= 1
                    rounds_left, in_extra = 1, True
                    self._log(f"blockout {round_no}: the outline still differs from the reference in "
                              f"{len(obs.findings)} place{'s' if len(obs.findings) != 1 else ''} - one more correction")
                if rounds_left <= 0 or obs.sheet is None:
                    break
                rounds_left -= 1
                previous = (overlap, bp, notes, round_no)
                issues = [t.split(" Fix e.g.")[0] for t in obs.report.get("blocking", [])] + built.get("problems", [])
                self._say(prompts.blockout_feedback(bp["view"], notes, issues, obs.silhouette,
                                                    rounds_left == 0 and extra == 0),
                          images=[obs.sheet], kind="feedback",
                          summary=f"[blockout {round_no} was shown; image removed to save space]")
                continue
            failures += 1
            if failures > 3:
                break
            if result.truncated or result.finish_reason == "length" or action.incomplete:
                self._say("Your reply was cut off before the JSON was complete. Send the blueprint again, more "
                          "briefly: fewer parts, short notes, ONE ```json block.", kind="nudge")
            else:
                self._say(prompts.no_blueprint_feedback(action.error), kind="nudge")
        if self.blueprint is None:
            self._log("no usable blueprint - building without one", "warn")
        await self.scene.clear(self.blueprint)
        self.prev_raw = None
        self.last_obs = None

    async def _blockout(self, bp: dict, round_no: int) -> tuple[Observation, dict]:
        await self.scene.clear(bp)
        built = await self.scene.call("blockout", timeout=120, parts=bp["parts"])
        step_dir = self.dir / "blockout" / f"{round_no:02d}"
        step_dir.mkdir(parents=True, exist_ok=True)
        obs = await self._observe(0, step_dir, f"BLOCKOUT of your blueprint  |  {bp['subject']}", None, None, None)
        return obs, built

    def plan_steps(self) -> None:
        """Set the step budget of the main build: the model's own number when it may choose it, else the setting."""
        s = self.settings
        if not s.auto_steps:
            self.max_steps = self.hard_limit = s.max_steps
            self.own_plan = False
            return
        if s.step_limit <= 0:
            self.hard_limit = math.inf      # no limit: the job ends when the model says it is done
        else:                               # the detail pass keeps a few steps of the job's ceiling for itself
            reserve = min(s.detail_steps, max(1, s.step_limit // 5)) if s.detail_pass else 0
            self.hard_limit = max(1, s.step_limit - reserve)
        asked = (self.blueprint or {}).get("steps")
        self.own_plan = isinstance(asked, int) and asked > 0
        self.max_steps = int(max(1, min(asked if self.own_plan else s.max_steps, self.hard_limit)))
        self.emit("steps.planned", steps=self.max_steps, own=self.own_plan, limit=self._ceiling(),
                  asked=asked if self.own_plan else None)
        room = "it can take as many more as it needs" if self._ceiling() is None else f"it can take up to {self._ceiling()}"
        self._log(f"{'the model planned' if self.own_plan else 'default plan:'} {self.max_steps} steps for the main build "
                  f"({room})")

    def _extend_steps(self, asked: int, upcoming: int = 0) -> None:
        """The model wants more steps than planned: it asked for `asked` more, or (asked = 0) it simply kept working
        and step number `upcoming` is beyond the plan."""
        before = self.max_steps
        want = before + asked if asked > 0 else max(before, upcoming)
        self.max_steps = int(max(before, min(self.hard_limit, want)))
        granted = self.max_steps - before
        if asked > 0:
            self._step_notes.append(prompts.steps_granted(asked, granted, self.max_steps, self.hard_limit))
        if granted > 0:
            self.emit("steps.extended", by=granted, total=self.max_steps, limit=self._ceiling(), asked=asked,
                      step=self.step)
            ceiling = "no limit" if self._ceiling() is None else f"limit {self._ceiling()}"
            self._log(f"the model {'asked for' if asked else 'went on for'} {granted} more step{'s' if granted != 1 else ''}: "
                      f"{before} -> {self.max_steps} ({ceiling})")

    def _plan_followup(self) -> int:
        """The step budget of a change request. Returns the number of steps planned for it."""
        more = self.settings.followup_steps
        self.max_steps = self.hard_limit = self.step + more
        if self.settings.auto_steps:             # a change request may turn out bigger than planned
            limit = self.settings.step_limit
            self.hard_limit = self.step + max(more, min(limit, more * 3)) if limit > 0 else math.inf
        return more

    def _take_step_notes(self) -> list[str]:
        notes, self._step_notes = self._step_notes, []
        return notes

    def start_build_conversation(self) -> None:
        self.conv.reset(keep_system=False)
        self.conv.add("system", self._system())
        brief = spatial.blueprint_brief(self.blueprint) if self.blueprint else None
        self._say(prompts.build_start(self.style, self.user_notes, brief, self.max_steps,
                                      vision.palette_text(self.palette),
                                      limit=self.hard_limit if self.settings.auto_steps else None, own_plan=self.own_plan),
                  images=["reference.jpg", "reference_grid.jpg"], kind="pinned")

    def _proportions(self) -> list[str]:
        """What the measurements still say against the model's sizes and positions - the detail pass begins with
        these. Empty when the outline fits: the model is then told to keep its proportions."""
        obs = self.last_obs
        if obs is None or not obs.metrics:
            return []
        overlap = float(obs.metrics["iou"])
        lines = [f["text"] for f in obs.findings]
        best = self.tracker.best()
        if best and best["overlap"] - overlap >= 0.03:
            lines.append(f"the outline fitted the reference better after step {best['step']} "
                         f"({best['overlap'] * 100:.0f}% overlap) than it does now ({overlap * 100:.0f}%)")
        elif self.blockout_overlap is not None and self.blockout_overlap - overlap >= 0.03:
            lines.append(f"the blockout of your blueprint fitted the reference's outline better ({self.blockout_overlap * 100:.0f}% "
                         f"overlap) than the model does now ({overlap * 100:.0f}%): parts have drifted from the plan")
        return lines

    async def _begin_detail(self, forced: bool) -> None:
        """Open the detail pass: a close-up comparison and the finishing checklist, with a few steps of its own."""
        s = self.settings
        self._phase("detail", "Detail pass")
        self.detail_from = self.step
        if s.auto_steps:           # planned: detail_steps; the model can go on up to the job's ceiling
            ceiling = s.step_limit if s.step_limit > 0 else math.inf
            self.max_steps = int(min(self.step + s.detail_steps, max(ceiling, self.step + 1)))
            self.hard_limit = max(ceiling, self.max_steps)
        else:
            self.max_steps = self.hard_limit = self.step + s.detail_steps
        planned = self.max_steps - self.step
        obs = self.last_obs
        closeups = None
        if obs is not None and not obs.raw.get("empty"):
            step_dir = self.dir / "steps" / f"{obs.step:03d}"
            step_dir.mkdir(parents=True, exist_ok=True)
            started = time.monotonic()
            closeups = obs.closeups = await self._closeups(step_dir, f"CLOSE-UPS  |  after step {obs.step}")
            self.stats["blender_seconds"] = round(self.stats["blender_seconds"] + time.monotonic() - started, 2)
        report = obs.report if obs is not None else {}
        self.emit("detail.start", step=self.step, steps=planned, closeups=closeups, forced=forced,
                  limit=self._ceiling(), total=self.max_steps,
                  candidates=[e["part"] for e in report.get("stuck_on") or []])
        self._say(prompts.detail_pass(self.style, report, self.blueprint, planned, closeups is not None, forced,
                                      extend=self.hard_limit > self.max_steps, proportions=self._proportions(),
                                      textures_left=self._textures_left(), texture_names=self._texture_names()),
                  images=[closeups] if closeups else None, kind="feedback", step=self.step,
                  summary=prompts.detail_summary())
        self.save_state()

    async def build_phase(self, final_check: bool, detail: bool = False) -> str:
        """The modeling loop. Returns why it ended."""
        self._phase("build", "Modeling")
        s = self.settings
        auto = s.auto_steps                 # the model may take more steps than planned, up to self.hard_limit
        self.hard_limit = max(self.hard_limit, self.max_steps)
        max_turns = (self.hard_limit - self.step) * 2 + 8       # no limit on the steps: none on the turns either
        turns = errors_in_row = silent = done_rejections = flush_reminders = join_reminders = 0
        detail_due = detail and s.detail_pass
        in_detail = False
        checked = not final_check or detail_due          # the detail pass is the more thorough final look
        while True:
            self._check_stop()
            if self.step >= self.hard_limit:
                if detail_due and not in_detail and self.step > 0:
                    in_detail, done_rejections = True, 0
                    await self._begin_detail(forced=True)
                    max_turns = turns + (self.hard_limit - self.step) * 2 + 6
                    continue
                return "the step limit of the job was reached" if auto else "step budget used up"
            if turns >= max_turns:
                return "turn limit reached"
            no_room = self._out_of_room()
            if no_room:
                return no_room
            result, text = await self._turn("build")
            turns += 1
            action = parse_action(text)
            reply = self.conv.add("assistant", result.content or text or "(empty reply)", kind="reply")
            cut_off = result.truncated or result.finish_reason == "length"
            if action.incomplete or (cut_off and action.kind == "none"):
                reply.failed = True
                silent += 1
                if silent > 4:
                    return "the model kept sending incomplete replies"
                self._say(prompts.truncated_feedback(), kind="nudge")
                continue

            if action.kind == "code":
                silent = 0
                self.attempt += 1
                # the textures the reply asks for are made first: its code may use them, and they stay whatever
                # becomes of the code
                painted, swatches, unmade = (await self._textures(action.textures, self.step + 1)
                                             if action.textures else ([], None, {}))
                violations = [] if s.allow_unsafe else check_code(action.code)
                if violations:
                    reply.failed = True
                    errors_in_row += 1
                    self.stats["errors"] += 1
                    self.emit("step.rejected", attempt=self.attempt, code=action.code, violations=[str(v) for v in violations])
                    if errors_in_row > 8:
                        return "too many failed steps in a row"
                    self._say(prompts.guard_feedback([str(v) for v in violations], painted),
                              images=[swatches] if swatches else None, kind="error")
                    continue
                number = self.step + 1
                if auto and (action.more_steps or number > self.max_steps):
                    self._extend_steps(action.more_steps, number)
                step_dir = self.dir / "steps" / f"{number:03d}"
                step_dir.mkdir(parents=True, exist_ok=True)
                self.emit("step.start", step=number, attempt=self.attempt, code=action.code, reasoning=action.text)
                started = time.monotonic()
                res = await self.scene.run_step(action.code, number, step_dir, s.step_timeout, s.allow_unsafe,
                                                **({"unmade": unmade} if unmade else {}))
                self.stats["blender_seconds"] = round(self.stats["blender_seconds"] + time.monotonic() - started, 2)
                if not res.get("ok"):
                    reply.failed = True
                    errors_in_row += 1
                    self.stats["errors"] += 1
                    err = res.get("error") or {}
                    (step_dir / f"failed_{self.attempt:03d}.py").write_text(action.code, encoding="utf-8")
                    self.emit("step.result", step=number, attempt=self.attempt, ok=False, error=err,
                              stdout=res.get("stdout", ""), notes=res.get("notes", []), seconds=res.get("seconds", 0))
                    if errors_in_row > 8:
                        return "too many failed steps in a row"
                    self._say("\n".join([prompts.error_feedback(number, err, self.step, res.get("stdout", ""),
                                                                res.get("notes"), errors_in_row, textures=painted)]
                                        + [f"HARNESS: {n}" for n in self._take_step_notes()]),
                              images=[swatches] if swatches else None, kind="error")
                    continue
                errors_in_row = 0
                self.step = number
                self.codes.append((number, action.code))
                (step_dir / "code.py").write_text(action.code, encoding="utf-8")
                self.emit("step.result", step=number, attempt=self.attempt, ok=True, stdout=res.get("stdout", ""),
                          notes=res.get("notes", []), seconds=res.get("seconds", 0),
                          created=res.get("created", []), removed=res.get("removed", []))
                title = (f"STEP {number}  |  {self.style.label}  |  "
                         + (self.blueprint["subject"] if self.blueprint else "model"))
                before = (self.prev_raw or {}).get("objects")
                obs = await self._observe(number, step_dir, title, self.blueprint, self.style, self.prev_raw,
                                          closeups=in_detail, track=True)
                overlap = (obs.metrics or {}).get("iou")
                went_back = self.tracker.worse(number, overlap, before, obs.raw.get("objects"))
                if went_back:
                    obs.problems.append(went_back)
                    self._log(f"step {number} lowered the overlap with the reference to {overlap * 100:.0f}% - the model was told", "warn")
                going_in_circles = self.tracker.churn(before, obs.raw.get("objects"), overlap)
                if going_in_circles:
                    obs.problems.append(going_in_circles)
                obs.problems.extend(self._take_step_notes())
                self.prev_raw, self.last_obs = obs.raw, obs
                self._emit_scene(obs, "step", f"Step {number}")
                made = ", ".join(res.get("created") or []) or "nothing new"
                reply.step = number
                reply.summary = (f"[step {number}: code removed to save space. It created: {made}"
                                 + (f"; removed: {', '.join(res['removed'])}" if res.get("removed") else "") + "]")
                self._say(prompts.step_feedback(number, self.max_steps, res, obs.report, obs.silhouette,
                                                image=obs.sheet is not None, problems=obs.problems,
                                                detail=in_detail, closeups=obs.closeups is not None,
                                                limit=self.hard_limit if auto else None,
                                                outline=bool(obs.findings), textures=painted,
                                                texture_names=self._texture_names(),
                                                textures_left=self._textures_left()),
                          images=[i for i in (obs.sheet, obs.closeups, swatches) if i] or None, kind="feedback",
                          step=number, summary=prompts.summarise_feedback(number, obs.report))
                self.save_state()
                continue

            if action.kind == "done":
                silent = 0
                if self.step == 0:
                    self._say(prompts.nothing_built(), kind="nudge")
                    continue
                report = self.last_obs.report if self.last_obs else {}
                blocking = report.get("blocking") or []
                if blocking and done_rejections < 1:
                    done_rejections += 1
                    self._say(prompts.done_rejected(blocking), kind="nudge")
                    continue
                if detail_due and not in_detail:
                    in_detail, done_rejections = True, 0
                    await self._begin_detail(forced=False)
                    max_turns = turns + (self.hard_limit - self.step) * 2 + 6
                    continue
                room = self.hard_limit - self.step           # steps that could still be taken
                solids = [i for i in report.get("issues") or [] if i.get("code") == "patch_solid"]
                if in_detail and solids and flush_reminders < 1 and room > 0:
                    flush_reminders += 1
                    self._say(prompts.flush_reminder(solids), kind="nudge")
                    continue
                joins = report.get("joins") or []
                if in_detail and joins and join_reminders < 1 and room > 0 and prompts.wants_joins(self.style):
                    join_reminders += 1          # the list asks for it, and half of the runs skip it
                    self._say(prompts.joins_reminder(joins), kind="nudge")
                    continue
                if not checked and room > 0:
                    checked = True
                    self._phase("check", "Final check")
                    self._say(prompts.final_check(self.style, max(self.max_steps - self.step, 0), extend=auto),
                              kind="nudge")
                    continue
                return "the model declared the work done"

            silent += 1
            if silent > 3:
                return "the model stopped producing steps"
            if (auto and action.more_steps) or action.textures:
                # more steps or textures were asked for, without a step to go with the request
                told, swatches = [], None
                if action.textures:
                    told, swatches, _ = await self._textures(action.textures, self.step + 1)
                if auto and action.more_steps:
                    self._extend_steps(action.more_steps)
                    told += self._take_step_notes()
                self._say(prompts.more_steps_ack("\n".join(told)), images=[swatches] if swatches else None,
                          kind="nudge")
                continue
            reply.failed = True
            self._say(prompts.no_action_feedback(), kind="nudge")

    def _planned_finishes(self) -> dict[str, str]:
        """What the blueprint says each colour is made of: {'#RRGGBB': finish}. It gives a part its finish even
        when the build never named one - parts are rebuilt and renamed, their colours stay."""
        votes: dict[str, dict[str, int]] = {}
        for part in (self.blueprint or {}).get("parts") or []:
            colour, kind = part.get("color"), part.get("finish")
            if colour and kind:
                counts = votes.setdefault(str(colour).upper(), {})
                counts[kind] = counts.get(kind, 0) + 1
        return {colour: max(counts, key=counts.get) for colour, counts in votes.items()}

    @staticmethod
    def _clear_bake(final_dir: Path) -> None:
        """Take away what a bake that did not finish left behind."""
        for leftover in [*final_dir.glob("model_*k.glb"), *final_dir.glob("textures_*k.zip"), *final_dir.glob("_*.blend*"),
                         final_dir / "model_textured.glb"]:
            leftover.unlink(missing_ok=True)
        shutil.rmtree(final_dir / "textures", ignore_errors=True)

    async def _bake_textures(self, final_dir: Path, files: dict, finishes: dict) -> dict | None:
        """Bake texture maps into the final model. The plain model stays the result when this fails.

        A bake that fails is done again one size smaller: an 8K pass needs about 14 GB of memory for a moment, a 4K
        pass a quarter of that, and a model with smaller maps is worth more than one with none."""
        s = self.settings
        size, baked = int(s.texture_size), None
        while baked is None:
            label = f"{size // 1024}K"
            self._phase("textures", f"Baking {label} textures")
            started = time.monotonic()
            try:
                baked = await self.scene.call("bake", timeout=3600, out_dir=str(final_dir), size=size,
                                              viewer_size=min(size, VIEWER_TEXTURE), finishes=finishes)
            except BlenderError as exc:
                self._clear_bake(final_dir)
                if size // 2 < MIN_TEXTURE:
                    self._log(f"baking the {label} textures failed - the model keeps its plain colours: {exc}", "warn")
                    return None
                size //= 2
                self._log(f"baking the {label} textures failed ({exc}) - trying again at {size // 1024}K", "warn")
            finally:
                self.stats["blender_seconds"] = round(self.stats["blender_seconds"] + time.monotonic() - started, 2)
        if baked.get("empty") or not (baked.get("files") or {}).get("glb_view"):
            self._clear_bake(final_dir)
            return None
        made = {k: Path(v) for k, v in baked["files"].items()}
        try:
            full, view = made.get("glb_full"), made["glb_view"]
            if full is not None and full != view:
                files["glb_full"] = f"final/{full.name}"            # the big maps, for download
            os.replace(view, final_dir / "model.glb")               # what the viewer loads: textured, quick to open
            maps = [p for k, p in sorted(made.items()) if k.startswith("texture_") and p.exists()]
            if maps:
                archive = final_dir / f"textures_{label.lower()}.zip"
                with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as zf:      # JPEGs do not get smaller
                    for p in maps:
                        zf.write(p, p.name)
                files["textures"] = f"final/{archive.name}"
                shutil.rmtree(final_dir / "textures", ignore_errors=True)
        except OSError as exc:
            self._log(f"the baked files could not be put in place: {exc}", "warn")
            files.pop("glb_full", None)
            files.pop("textures", None)
            return None
        info = {"size": int(baked.get("size") or size), "viewer_size": int(baked.get("viewer_size") or 0),
                "maps": baked.get("maps") or [], "device": baked.get("device"), "seconds": baked.get("total_seconds"),
                "finishes": sorted(set((baked.get("finishes") or {}).values())), "occlusion": bool(baked.get("occlusion"))}
        if info["size"] < s.texture_size:
            info["asked"] = int(s.texture_size)                     # the size wanted could not be baked
        self._log(f"{label} textures baked in {info['seconds']} s ({info['device']}): " + ", ".join(info["maps"])
                  + (f"; finishes: {', '.join(info['finishes'])}" if info["finishes"] else ""))
        if baked.get("occlusion_error"):
            self._log(f"ambient occlusion could not be baked: {baked['occlusion_error']}", "warn")
        if baked.get("flat"):
            # fur, hair, chain mail: more small pieces than a texture has room for at full detail - see hh_bake.unwrap()
            more = float(baked.get("more") or 1.0)
            self._log(f"the model is made of very many small pieces ({int(baked.get('islands') or 0):,} islands in the "
                      f"texture): {int(baked['flat']):,} of them, each of one plain colour, share the maps at half the "
                      f"detail, so that all fit - the maps show about {float(baked.get('texels_per_metre') or 0):.0f} "
                      "texels per metre" + (f", and {more:.2g} times that on small parts with something painted on them"
                                            if more > 1.05 else ""))
        return info

    async def finalize(self, reason: str) -> dict:
        """Export the deliverables from whatever the scene holds now."""
        if self.step == 0:
            raise JobFailed(f"No model was built ({reason}).")
        self._phase("finalize", "Finalising")
        s = self.settings
        az, el = self._view()
        final_dir = self.dir / "final"
        final_dir.mkdir(exist_ok=True)
        self._clear_bake(final_dir)                                 # of an earlier run of this job
        engine = "eevee" if s.render_engine == "auto" else s.render_engine
        finishes = {"by_colour": self._planned_finishes()}
        res = await self.scene.call("finalize", timeout=900, out_dir=str(final_dir), az=az, el=el,
                                    look=self.style.look, size=s.final_render_size, engine=engine,
                                    samples=s.final_render_samples, finishes=finishes)
        if res.get("empty"):
            raise JobFailed("The scene is empty - there is nothing to export.")
        if res.get("finish_error"):
            self._log(f"the surface finishes could not be drawn: {res['finish_error']}", "warn")
        files = {k: f"final/{os.path.basename(v)}" for k, v in (res.get("files") or {}).items()}
        textures = await self._bake_textures(final_dir, files, finishes) if s.texture_size else None
        script = self._build_script()
        (final_dir / "build_script.py").write_text(script, encoding="utf-8")
        files["script"] = "final/build_script.py"
        try:
            source = final_dir / "render.png" if "render" in files else self.dir / "reference.jpg"
            with Image.open(source) as im:
                im = im.convert("RGB")
                im.thumbnail((360, 360))
                im.save(self.dir / "thumb.jpg", "JPEG", quality=85)
        except OSError:
            pass
        if res.get("render_error"):
            self._log(f"final render failed: {res['render_error']}", "warn")
        summary = dict(self.last_obs.report.get("summary", {})) if self.last_obs else {}
        self.emit("final", files=files, reason=reason, steps=self.step, summary=summary, stats=self.stats,
                  render_engine=res.get("render_engine"), textures=textures,
                  mesh_detail=self.style.params.get("mesh_detail", 1.0))
        return files

    def _build_script(self) -> str:
        names = self._texture_names()
        textures = (f"\n# the generated textures the steps use ({', '.join(names)}) are in this folder\n"
                    f"import hh_texture\n\nhh_texture.configure(r\"{self._texture_dir()}\")\n" if names else "")
        head = f'''"""Build script written by the model - {self.style.label} style, {len(self.codes)} steps.

Run it inside Blender (Scripting tab, or: blender --python build_script.py).
It needs the harness helper library `hh`, which lives in:
    {WORKER_DIR}
"""
import math
import sys

import bmesh
import bpy
import mathutils
from mathutils import Color, Euler, Matrix, Quaternion, Vector
from math import pi, radians

sys.path.insert(0, r"{WORKER_DIR}")
import hh

hh._configure({json.dumps(self.style.params)}, None)
{textures}'''
        body = "\n".join(f"\n# ---------------------------------------------------------------- step {n}\n{code.rstrip()}\n"
                         for n, code in self.codes)
        return head + body

    # ------------------------------------------------------------------ entry points

    async def run(self) -> str:
        """A new job from start to finish. Returns the final status."""
        return await self._guarded(self._run_new)

    async def run_followup(self, request: str) -> str:
        """Continue a finished job with a change request from the user."""
        return await self._guarded(lambda: self._run_followup(request))

    async def _run_new(self) -> str:
        await self.prepare()
        if self.settings.blueprint:
            await self.blueprint_phase()
        self.plan_steps()
        self.start_build_conversation()
        self.save_state()
        reason = await self.build_phase(self.settings.final_check, detail=True)
        self._log(f"build finished: {reason}")
        await self.finalize(reason)
        return "done"

    async def _run_followup(self, request: str) -> str:
        if not self.load_state():
            raise JobFailed("This job has no saved model to continue from.")
        await self.prepare()
        assert self.ref is not None
        if self.conv.messages and self.conv.messages[0].role == "system":
            # what the model was told when the job began may be out of date: helpers were added since, and
            # whether this run can have generated textures is decided anew
            self.conv.messages[0].text = self._system()
        if self.blueprint:
            self.ref.reconcile(self.blueprint.get("subject_bbox"))
        last_dir = self.dir / "steps" / f"{self.step:03d}"
        try:                    # measured anew: a job of an earlier version lacks what is measured today
            raw = await self.scene.call("analyze", timeout=120)
        except BlenderError:
            raw = None
        if not raw or raw.get("empty"):
            try:
                raw = json.loads((last_dir / "raw.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raw = {"empty": True, "objects": []}
        report = spatial.analyze(raw, self.blueprint, self.style, None)
        sheet = f"steps/{self.step:03d}/sheet.jpg"
        self.prev_raw = raw
        self.last_obs = Observation(step=self.step, raw=raw, report=report,
                                    sheet=sheet if (self.dir / sheet).exists() else None)
        more = self._plan_followup()
        self.emit("user.request", text=request)
        self._say(prompts.followup_request(request, more, extend=self.settings.auto_steps) + "\n" + report["text"],
                  images=[sheet] if self.last_obs.sheet else None, kind="feedback", step=self.step,
                  summary=f"[the user asked: {request.strip()[:300]}]")
        reason = await self.build_phase(final_check=False)
        self._log(f"follow-up finished: {reason}")
        await self.finalize(reason)
        return "done"

    async def _guarded(self, body: Callable[[], Any]) -> str:
        status = "failed"
        try:
            status = await body()
        except JobStopped:
            status = "stopped"
            self._log("stopped by the user")
            if self.step > 0:
                try:
                    await self.finalize("stopped by the user")
                except (JobFailed, BlenderError) as exc:
                    self._log(f"could not finalise the partial model: {exc}", "warn")
        except JobFailed as exc:
            self.outcome = str(exc)
            if self.step > 0:
                try:
                    await self.finalize(f"ended early: {exc}")
                    status = "partial"
                except (JobFailed, BlenderError) as inner:
                    self._log(f"could not finalise the partial model: {inner}", "warn")
            self.emit("error", message=str(exc))
        except BlenderError as exc:
            self.outcome = self._disk_is_full() if disk_full(exc) else f"Blender error: {exc}"
            self.emit("error", message=self.outcome, detail=getattr(exc, "traceback", "") or str(exc)[-4000:])
        except asyncio.CancelledError:
            status = "stopped"
            raise
        except Exception as exc:  # a bug in the harness itself - or a drive on which nothing can be written
            full = disk_full(exc)
            self.outcome = self._disk_is_full() if full else f"Internal error: {type(exc).__name__}: {exc}"
            detail = traceback.format_exc()[-4000:]
            if self.step > 0 and not full:
                try:
                    await self.finalize(f"ended early: {self.outcome}")
                    status = "partial"
                except Exception as inner:
                    self._log(f"could not finalise the partial model: {inner}", "warn")
            self.emit("error", message=self.outcome, detail=detail)
        finally:
            try:
                self.save_state()
            except Exception:
                pass
            meter = self.client if isinstance(self.client, CodexClient) else self.painter
            if meter is not None:
                after = describe_limits(meter.limits)
                if after and after != self._usage_before:
                    self._log(f"Codex plan after this run: {after}" + (f" (before: {self._usage_before})"
                                                                         if self._usage_before else ""))
            if self.stats.get("textures"):
                self._log(f"generated textures: {self.stats['textures']} in {self.stats.get('texture_seconds', 0):.0f} s")
            closing = [self.client.close, self.scene.close]
            if self.painter is not None and self.painter is not self.client:
                closing.insert(0, self.painter.close)
            for close in closing:
                try:
                    await asyncio.shield(close())
                except BaseException:
                    pass
        return status
