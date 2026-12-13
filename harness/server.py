"""Web server: REST API, the realtime WebSocket and the static web UI.

Security posture (this server runs code written by a language model, so it must
not be reachable by anything but its user):

* binds to 127.0.0.1 unless told otherwise; a non-loopback bind always requires
  an access token;
* rejects requests whose Host header is not a local name or an IP literal
  (DNS rebinding), and state-changing requests without a custom header or with
  a foreign Origin (cross-site request forgery);
* never serves files outside a job's own directory;
* the executable to run and the code-guard switch cannot be changed over HTTP.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import ipaddress
import json
import re
import socket
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles

from . import __version__
from .blender.locate import find_installs
from .codex import CodexClient, CodexConfig, describe_limits
from .config import PROVIDERS, WEB_DIR, SettingsStore, data_dir
from .events import Hub, dumps
from .jobs import ACTIVE, EXPORT_FORMATS, MAX_UPLOAD, JobError, JobManager
from .llm import LLMClient, LLMConfig, LLMError, normalize_base_url
from .styles import DEFAULT_STYLE, STYLES

CODEX_STATUS_SECONDS = 300.0        # how long the answer to "what does Codex offer" is kept
MIME = {
    ".glb": "model/gltf-binary", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".json": "application/json", ".jsonl": "application/x-ndjson", ".txt": "text/plain; charset=utf-8",
    ".py": "text/plain; charset=utf-8", ".log": "text/plain; charset=utf-8", ".zip": "application/zip",
}
SAFE_METHODS = ("GET", "HEAD", "OPTIONS")
CLIENT_HEADER = "x-hh-client"
TOKEN_COOKIE = "hh_token"
# settings that can be changed from the browser (not: executable paths, the code-guard switch)
WEB_SETTINGS = (
    "provider", "codex_model", "codex_effort", "codex_context_tokens",
    "base_url", "api_key", "clear_api_key", "model", "temperature", "top_p", "max_tokens", "reasoning_effort",
    "extra_body", "request_timeout", "max_steps", "auto_steps", "step_limit", "mesh_detail", "texture_size",
    "image_textures", "max_textures",
    "followup_steps", "blueprint", "blueprint_rounds", "final_check",
    "detail_pass", "detail_steps",
    "context_tokens", "keep_recent", "max_images", "annotate", "silhouette", "outline", "colour_check", "tile", "render_engine",
    "step_timeout", "final_render_size", "final_render_samples", "blender_path",
)


class _Json(JSONResponse):
    """What the API answers with: JSON without `NaN` or `Infinity`, which no browser reads (see events.finite()).
    The stock response refuses to send such a number at all - one in a job's history, and the job could not be
    opened any more."""

    def render(self, content: Any) -> bytes:
        return dumps(content).encode("utf-8")


def _host_name(header: str) -> str:
    header = (header or "").strip().lower()
    if header.startswith("["):
        return header[1:header.find("]")] if "]" in header else header
    return header.rsplit(":", 1)[0] if header.count(":") == 1 else header


def _is_ip(name: str) -> bool:
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        return False


def _importmap_hash(html: str) -> str:
    m = re.search(r'<script type="importmap">(.*?)</script>', html, re.S)
    if not m:
        return ""
    return "'sha256-" + base64.b64encode(hashlib.sha256(m.group(1).encode("utf-8")).digest()).decode("ascii") + "'"


def create_app(root: Path | None = None, *, token: str = "", blender: str = "", allow_unsafe: bool = False,
               allowed_hosts: tuple[str, ...] = ()) -> FastAPI:
    root = Path(root) if root else data_dir()
    root.mkdir(parents=True, exist_ok=True)
    store = SettingsStore(root / "settings.json")
    hub = Hub()
    manager = JobManager(root, store, hub, blender_override=blender, allow_unsafe=allow_unsafe)
    names = {"localhost", socket.gethostname().lower(), socket.gethostname().lower() + ".local"}
    names |= {h.lower() for h in allowed_hosts}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await manager.start()
        yield
        await manager.shutdown()

    app = FastAPI(title="Headless Harness", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None,
                  openapi_url=None, default_response_class=_Json)
    app.state.manager, app.state.store, app.state.hub = manager, store, hub

    # ------------------------------------------------------------------ guards

    def host_allowed(header: str) -> bool:
        name = _host_name(header)
        return bool(name) and (name in names or _is_ip(name))

    def origin_allowed(origin: str | None, host: str) -> bool:
        if origin is None:
            return True                       # not a browser cross-origin request
        try:
            return urlsplit(origin).netloc.lower() == (host or "").lower()
        except ValueError:
            return False

    def token_ok(candidate: str | None) -> bool:
        return not token or (bool(candidate) and hmac.compare_digest(str(candidate), token))

    def error(message: str, status: int = 400) -> JSONResponse:
        return JSONResponse({"error": message}, status_code=status)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        host = request.headers.get("host", "")
        if not host_allowed(host):
            return error("This host name is not allowed. Open the harness through localhost or its IP address.", 403)
        if token:
            supplied = (request.cookies.get(TOKEN_COOKIE) or request.headers.get("x-hh-token")
                        or request.query_params.get("token"))
            if not token_ok(supplied):
                return Response("Access token required. Open the link printed in the harness console.", status_code=401,
                                media_type="text/plain")
            if request.query_params.get("token") and request.method == "GET" and request.url.path == "/":
                resp = RedirectResponse("/", status_code=303)
                resp.set_cookie(TOKEN_COOKIE, token, httponly=True, samesite="strict", max_age=30 * 86400)
                return resp
        if request.method not in SAFE_METHODS:
            if CLIENT_HEADER not in request.headers:
                return error("Missing X-HH-Client header.", 403)
            if not origin_allowed(request.headers.get("origin"), host):
                return error("Cross-origin requests are not allowed.", 403)
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Cross-Origin-Resource-Policy", "same-origin")
        if "cache-control" not in response.headers:
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.exception_handler(JobError)
    async def job_error(_request: Request, exc: JobError):
        return error(str(exc), exc.status)

    # ------------------------------------------------------------------ pages

    index_path = WEB_DIR / "index.html"

    @app.get("/", include_in_schema=False)
    async def index():
        try:
            html = index_path.read_text(encoding="utf-8")
        except OSError:
            return HTMLResponse("<h1>web/index.html is missing</h1>", status_code=500)
        csp = ("default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
               f"script-src 'self' {_importmap_hash(html)}; connect-src 'self' ws: wss: blob: data:; "
               "worker-src 'self' blob:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
        return HTMLResponse(html, headers={"Content-Security-Policy": csp, "X-Frame-Options": "DENY"})

    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    # ------------------------------------------------------------------ state & settings

    def blender_installs() -> list[dict]:
        return [i.to_dict() for i in find_installs()]

    @app.get("/api/state")
    async def state():
        installs = await asyncio.to_thread(blender_installs)
        return {
            "version": __version__, "styles": [s.public() for s in STYLES.values()], "default_style": DEFAULT_STYLE,
            "settings": store.settings.public(), "blender": {"installs": installs, "override": bool(blender)},
            "current": manager.current, "queued": [item[1] for item in manager.queue], "unsafe": allow_unsafe,
            "export_formats": list(EXPORT_FORMATS), "max_upload_mb": MAX_UPLOAD // (1024 * 1024),
        }

    @app.put("/api/settings")
    async def put_settings(request: Request):
        try:
            body = await request.json()
        except ValueError:
            return error("Send a JSON object.")
        if not isinstance(body, dict):
            return error("Send a JSON object.")
        changes = {k: v for k, v in body.items() if k in WEB_SETTINGS}
        if changes.get("blender_path"):
            known = {i["path"] for i in await asyncio.to_thread(blender_installs)}
            if changes["blender_path"] not in known:
                return error("Choose one of the detected Blender installations. To use another executable set the "
                             "HH_BLENDER environment variable or start the harness with --blender.")
        try:
            settings = store.update(changes)
        except ValueError as exc:
            return error(str(exc))
        return {"settings": settings.public()}

    async def list_models(target: str, key: str):
        try:
            client = LLMClient(LLMConfig(base_url=target, api_key=key))
            found = await client.list_models()
        except LLMError as exc:
            return JSONResponse({"error": str(exc), "kind": exc.kind, "models": [], "provider": "openai"},
                                status_code=502)
        return {"models": found, "base_url": client.base_url, "provider": "openai"}

    codex_known: dict[str, Any] = {"at": 0.0, "answer": None}
    codex_busy = asyncio.Lock()

    async def codex_status(fresh: bool = False):
        """What Codex offers on this machine: its version, the plan it is signed in with (never the account's
        name or address), how much of the plan is used, and the models with their reasoning efforts. Codex is
        started for the question and ended after it; the answer is kept for a few minutes."""
        async with codex_busy:
            if not fresh and codex_known["answer"] and time.monotonic() - codex_known["at"] < CODEX_STATUS_SECONDS:
                return codex_known["answer"]
            client = CodexClient(CodexConfig())
            try:
                status = await client.status()
            except LLMError as exc:
                return JSONResponse({"error": str(exc), "kind": exc.kind, "models": [], "provider": "codex"},
                                    status_code=502)
            finally:
                await client.close()
            answer = {"provider": "codex", "models": status["models"],
                      "codex": {"version": (status["install"] or {}).get("label", "Codex"),
                                "source": (status["install"] or {}).get("source", ""),
                                "plan": status["account"].get("plan", ""), "sign_in": status["account"].get("type", ""),
                                "limits": status["limits"], "usage": describe_limits(status["limits"])}}
            codex_known.update(at=time.monotonic(), answer=answer)
            return answer

    @app.get("/api/models")
    async def models():
        """Models of the configured provider. Takes no parameters on purpose: a GET can be triggered by any web
        page, so it must not be able to point the harness at an address of the caller's choosing."""
        if store.settings.provider == "codex":
            return await codex_status()
        return await list_models(store.settings.base_url, store.settings.api_key)

    @app.post("/api/models")
    async def probe_models(request: Request):
        """Try a server that is not saved yet (settings dialog). A POST, so the key never appears in a URL or a log."""
        try:
            body = await request.json()
        except ValueError:
            body = {}
        if not isinstance(body, dict):
            return error("Send a JSON object.")
        current = store.settings
        provider = str(body.get("provider") or current.provider).strip().lower()
        if provider not in PROVIDERS:
            return error(f"provider is one of: {', '.join(PROVIDERS)}.")
        if provider == "codex":
            return await codex_status(fresh=True)
        target = str(body.get("base_url") or "").strip() or current.base_url
        # a stored key is only ever sent to the server it was stored for
        same = normalize_base_url(target).rstrip("/") == normalize_base_url(current.base_url).rstrip("/")
        key = str(body.get("api_key") or "") or (current.api_key if same else "")
        return await list_models(target, key)

    # ------------------------------------------------------------------ jobs

    @app.get("/api/jobs")
    async def list_jobs():
        return {"jobs": manager.list(), "current": manager.current}

    @app.post("/api/jobs")
    async def create_job(image: UploadFile = File(...), style: str = Form(DEFAULT_STYLE), notes: str = Form(""),
                         options: str = Form("")):
        data = await image.read(MAX_UPLOAD + 1)
        overrides: dict[str, Any] = {}
        if options.strip():
            try:
                parsed = json.loads(options)
            except ValueError:
                return error("options must be a JSON object.")
            if not isinstance(parsed, dict):
                return error("options must be a JSON object.")
            overrides = parsed
        meta = await manager.create(data, image.filename or "image", style, notes, overrides)
        return JSONResponse({"job": meta}, status_code=201)

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str):
        meta = dict(manager.get(job_id))
        try:
            snap = json.loads((manager.dir(job_id) / "settings.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            snap = {}
        return {"job": meta, "settings": snap}

    @app.delete("/api/jobs/{job_id}")
    async def delete_job(job_id: str):
        await manager.delete(job_id)
        return {"deleted": job_id}

    @app.post("/api/jobs/{job_id}/stop")
    async def stop_job(job_id: str):
        return {"result": manager.stop(job_id)}

    @app.post("/api/jobs/{job_id}/message")
    async def message_job(job_id: str, request: Request):
        try:
            body = await request.json()
        except ValueError:
            return error("Send a JSON object with a text field.")
        text = body.get("text") if isinstance(body, dict) else None
        if not isinstance(text, str):
            return error("Send a JSON object with a text field.")
        return {"result": manager.message(job_id, text)}

    @app.post("/api/jobs/{job_id}/export")
    async def export_job(job_id: str, request: Request):
        try:
            body = await request.json()
        except ValueError:
            body = {}
        fmt = str((body or {}).get("format", "")) if isinstance(body, dict) else ""
        rel = await manager.export(job_id, fmt)
        return {"file": rel}

    @app.get("/api/jobs/{job_id}/events")
    async def job_events(job_id: str, since: int = 0):
        log = manager.log(job_id)
        return {"events": log.since(since), "partial": log.partial}

    @app.get("/api/jobs/{job_id}/files/{rel:path}")
    async def job_file(job_id: str, rel: str, download: int = 0):
        path = manager.file_path(job_id, rel)
        suffix = path.suffix.lower()
        headers = {"Cache-Control": "no-cache"}
        media = MIME.get(suffix, "application/octet-stream")
        if download or suffix not in MIME:
            meta = manager.get(job_id)
            stem = re.sub(r"[^A-Za-z0-9_-]+", "_", f"{meta.get('title') or 'model'}_{meta.get('style', '')}").strip("_")
            name = f"{stem or 'model'}_{path.stem}{suffix}" if path.stem not in ("model",) else f"{stem or 'model'}{suffix}"
            headers["Content-Disposition"] = f'attachment; filename="{name}"'
        return FileResponse(path, media_type=media, headers=headers)

    # ------------------------------------------------------------------ realtime

    @app.websocket("/ws")
    async def ws(socket_: WebSocket):
        host = socket_.headers.get("host", "")
        if not host_allowed(host) or not origin_allowed(socket_.headers.get("origin"), host) \
                or not token_ok(socket_.cookies.get(TOKEN_COOKIE) or socket_.query_params.get("token")):
            await socket_.close(code=4403)
            return
        await socket_.accept()
        queue = hub.subscribe()
        watching: dict[str, str | None] = {"job": None}

        async def reader() -> None:
            while True:
                msg = await socket_.receive_json()
                if not isinstance(msg, dict):
                    continue
                if msg.get("op") == "watch":
                    job_id = msg.get("job")
                    if not job_id:
                        watching["job"] = None
                        continue
                    try:
                        log = manager.log(str(job_id))
                    except JobError:
                        queue.put_nowait({"op": "replay", "job": job_id, "events": [], "partial": None, "missing": True})
                        continue
                    # no await between switching and the snapshot: nothing can slip in between
                    watching["job"] = str(job_id)
                    try:
                        since = int(msg.get("since") or 0)
                    except (TypeError, ValueError):
                        since = 0
                    queue.put_nowait({"op": "replay", "job": str(job_id), "events": log.since(since),
                                      "partial": dict(log.partial) if log.partial else None})
                elif msg.get("op") == "ping":
                    queue.put_nowait({"op": "pong"})

        async def writer() -> None:
            while True:
                item = await queue.get()
                if item.get("type") == "_overflow":
                    await socket_.close(code=4408)
                    return
                if item.get("op") or item.get("type", "").startswith("jobs.") or item.get("job") == watching["job"]:
                    await socket_.send_text(dumps(item))

        tasks = [asyncio.create_task(reader()), asyncio.create_task(writer())]
        try:
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                exc = t.exception()
                if exc and not isinstance(exc, (WebSocketDisconnect, RuntimeError, asyncio.QueueFull)):
                    raise exc
        except WebSocketDisconnect:
            pass
        finally:
            for t in tasks:
                t.cancel()
            hub.unsubscribe(queue)

    return app


def job_is_active(meta: dict) -> bool:
    return meta.get("status") in ACTIVE
