"""Command line entry point.

    python -m harness serve                 start the web UI (http://127.0.0.1:8765)
    python -m harness run photo.png --style lowpoly
    python -m harness doctor                check Blender and the model (Codex, or an OpenAI-compatible server)
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import os
import secrets
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

from . import __version__
from .config import DEFAULT_BASE_URL, PROVIDERS, Settings, SettingsStore, data_dir
from .styles import DEFAULT_STYLE, STYLES

LOOPBACK = ("127.0.0.1", "localhost", "::1")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="harness", description="Image -> 3D model with a vision LLM driving Blender.")
    p.add_argument("--version", action="version", version=f"headless-harness {__version__}")
    sub = p.add_subparsers(dest="command")

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--data", help="data directory (default: ./data or $HH_DATA)")
        sp.add_argument("--blender", default="", help="path to a Blender executable (default: newest installed 4.2+)")
        sp.add_argument("--allow-unsafe", action="store_true",
                        help="run model-written code without the code guard (only with models and images you trust)")

    def model(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--provider", choices=PROVIDERS,
                        help="codex: OpenAI's Codex with its ChatGPT sign-in (the default) | openai: an "
                             "OpenAI-compatible server (--base-url implies it)")
        sp.add_argument("--base-url", help=f"OpenAI-compatible endpoint (default {DEFAULT_BASE_URL})")
        sp.add_argument("--api-key")
        sp.add_argument("--model", help="the model: one of Codex's, or one the server lists")
        sp.add_argument("--reasoning-effort", metavar="EFFORT",
                        help="how hard the model thinks: with Codex one of the model's efforts (low ... persistent)")

    s = sub.add_parser("serve", help="start the web UI")
    common(s)
    s.add_argument("--host", default="127.0.0.1", help="address to bind (default 127.0.0.1)")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--token", default="", help="access token (generated automatically for non-local binds)")
    s.add_argument("--allow-host", action="append", default=[], help="extra host name that may be used to reach the UI")
    s.add_argument("--open", action="store_true", help="open the UI in the default browser")

    r = sub.add_parser("run", help="run one job in the terminal")
    common(r)
    r.add_argument("image", help="reference image")
    r.add_argument("--style", default=DEFAULT_STYLE, choices=sorted(STYLES), help="target 3D style")
    r.add_argument("--notes", default="", help="extra instructions for the model")
    r.add_argument("--out", help="copy the finished files into this directory")
    model(r)
    r.add_argument("--max-steps", type=int, help="steps planned when the model names no number of its own")
    r.add_argument("--step-limit", type=int,
                   help="the most steps the job may take when the model extends its plan (0 = no limit, the default)")
    r.add_argument("--fixed-steps", action="store_true",
                   help="exactly --max-steps steps: the model neither plans nor extends them")
    r.add_argument("--mesh-detail", type=float, metavar="N",
                   help="mesh resolution: 1 = the style's own, 2 = twice as fine in every direction ... 4")
    r.add_argument("--textures", metavar="SIZE",
                   help="bake texture maps of this size into the final model: off, 1k, 2k, 4k or 8k")
    r.add_argument("--no-image-textures", action="store_true",
                   help="plain colours only: the model cannot ask for generated textures (images from Codex's image skill)")
    r.add_argument("--max-textures", type=int, metavar="N",
                   help="how many generated textures the model may ask for in this job (default 8, 0 = none)")
    r.add_argument("--temperature", type=float)
    r.add_argument("--no-blueprint", action="store_true", help="skip the spatial blueprint / blockout phase")
    r.add_argument("--no-final-check", action="store_true",
                   help="without a detail pass: do not ask for a final check against the reference")
    r.add_argument("--no-detail-pass", action="store_true",
                   help="skip the detail pass (close-up comparison, flush colour areas, small details)")
    r.add_argument("--detail-steps", type=int, help="extra steps for the detail pass")
    r.add_argument("--no-colour-check", action="store_true",
                   help="do not measure the reference's colours or compare the parts' colours with them")
    r.add_argument("-v", "--verbose", action="store_true", help="stream the model's text")

    d = sub.add_parser("doctor", help="check Blender and the model")
    common(d)
    model(d)
    return p


def _model_settings(store: SettingsStore, args: argparse.Namespace):
    """The settings in effect for this command: the saved ones with what the command line says about the model."""
    provider = args.provider or ("openai" if args.base_url else store.settings.provider)
    changes = {"provider": provider, "base_url": args.base_url, "api_key": args.api_key}
    changes["codex_model" if provider == "codex" else "model"] = args.model
    changes["codex_effort" if provider == "codex" else "reasoning_effort"] = args.reasoning_effort
    return store.settings.updated({k: v for k, v in changes.items() if v})


def _root(args: argparse.Namespace) -> Path:
    root = Path(args.data).resolve() if getattr(args, "data", None) else data_dir()
    root.mkdir(parents=True, exist_ok=True)
    return root


# --------------------------------------------------------------------------- serve

def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .server import create_app

    local = args.host in LOOPBACK
    token = args.token or ("" if local else secrets.token_urlsafe(18))
    app = create_app(_root(args), token=token, blender=args.blender, allow_unsafe=args.allow_unsafe,
                     allowed_hosts=tuple(args.allow_host))
    shown = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    url = f"http://{shown}:{args.port}/" + (f"?token={token}" if token else "")
    print(f"Headless Harness {__version__}")
    print(f"  web UI : {url}")
    print(f"  data   : {_root(args)}")
    if not local:
        print("  NOTE   : listening on a network address. Anyone who has the link above can make this machine run\n"
              "           model-written Blender code. Share it only with people you trust.")
    if args.allow_unsafe:
        print("  NOTE   : the code guard is OFF (--allow-unsafe).")
    if args.open:
        import threading
        import webbrowser
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", ws_max_size=8 * 1024 * 1024)
    return 0


# --------------------------------------------------------------------------- run

def _print_event(ev: dict, verbose: bool, t0: float, stream: dict) -> None:
    kind = ev.get("type", "")
    stamp = f"[{time.time() - t0:6.1f}s]"
    if kind == "llm.delta":
        if verbose:
            if stream.get("kind") != ev.get("kind"):
                stream["kind"] = ev.get("kind")
                sys.stdout.write("\n  (thinking) " if ev.get("kind") == "reasoning" else "\n  ")
            sys.stdout.write(ev.get("text", "").replace("\n", "\n  "))
            sys.stdout.flush()
        return
    if verbose and stream.get("kind"):
        stream["kind"] = None
        print()
    if kind == "phase":
        print(f"{stamp} == {ev.get('label')} ==")
    elif kind == "log":
        print(f"{stamp} {ev.get('level', 'info')}: {ev.get('text')}")
    elif kind == "llm.message":
        usage = ev.get("usage") or {}
        speed = f", {ev['tokens_per_second']} tok/s" if ev.get("tokens_per_second") else ""
        print(f"{stamp} model replied in {ev.get('seconds')} s ({usage.get('completion_tokens') or '?'} tokens{speed})")
    elif kind == "blueprint":
        bp = ev.get("blueprint") or {}
        print(f"{stamp} blueprint {ev.get('round')}: {bp.get('subject')} - {len(bp.get('parts') or [])} parts, "
              f"{' x '.join(str(round(v, 3)) for v in bp.get('dimensions') or [])} m")
    elif kind == "step.result":
        if ev.get("ok"):
            made = ", ".join(ev.get("created") or []) or "no new objects"
            print(f"{stamp} step {ev.get('step')} ok ({made})")
        else:
            err = ev.get("error") or {}
            print(f"{stamp} step {ev.get('step')} failed: {err.get('type')}: {str(err.get('message'))[:200]}")
    elif kind == "step.rejected":
        print(f"{stamp} step rejected by the code guard: {'; '.join(ev.get('violations') or [])}")
    elif kind == "steps.planned":
        who = "the model plans" if ev.get("own") else "planned (the default)"
        room = f"up to step {ev.get('limit')}" if ev.get("limit") else "for as long as it needs (no step limit)"
        print(f"{stamp} {who} {ev.get('steps')} steps; it can go on {room}")
    elif kind == "steps.extended":
        why = f"the model asked for {ev.get('asked')} more" if ev.get("asked") else "the model kept working past its plan"
        print(f"{stamp} {why}: now {ev.get('total')} steps")
    elif kind == "scene":
        s = ev.get("summary") or {}
        warns = [i["text"].split(":")[0] for i in ev.get("issues") or [] if i.get("level") != "info"]
        print(f"{stamp}   {ev.get('label')}: {s.get('objects', 0)} objects, {s.get('tris', 0):,} triangles"
              + (f"; issues: {', '.join(warns)}" if warns else ""))
    elif kind == "error":
        print(f"{stamp} ERROR: {ev.get('message')}")
    elif kind == "final":
        maps = ev.get("textures") or {}
        extra = f", {maps['size'] // 1024}K textures" if maps.get("size") else ""
        if maps.get("asked", 0) > maps.get("size", 0):
            extra += f" ({maps['asked'] // 1024}K could not be baked)"
        print(f"{stamp} finished after {ev.get('steps')} steps ({ev.get('reason')}){extra}")


async def _run_job(args: argparse.Namespace) -> int:
    from .events import Hub
    from .jobs import JobError, JobManager

    root = _root(args)
    store = SettingsStore(root / "settings.json")
    try:
        store.settings = _model_settings(store, args)      # not persisted
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    job_options = {"max_steps": args.max_steps, "temperature": args.temperature}
    if args.no_blueprint:
        job_options["blueprint"] = False
    if args.no_final_check:
        job_options["final_check"] = False
    if args.no_detail_pass:
        job_options["detail_pass"] = False
    if args.detail_steps:
        job_options["detail_steps"] = args.detail_steps
    if args.fixed_steps:
        job_options["auto_steps"] = False
    for name in ("step_limit", "mesh_detail"):
        if getattr(args, name) is not None:
            job_options[name] = getattr(args, name)
    if args.textures is not None:
        job_options["texture_size"] = args.textures
    if args.no_image_textures:
        job_options["image_textures"] = False
    if args.max_textures is not None:
        job_options["max_textures"] = args.max_textures
    if args.no_colour_check:
        job_options["colour_check"] = False
    try:
        image = Path(args.image).read_bytes()
    except OSError as exc:
        print(f"cannot read {args.image}: {exc}", file=sys.stderr)
        return 2
    hub = Hub()
    manager = JobManager(root, store, hub, blender_override=args.blender, allow_unsafe=args.allow_unsafe)
    await manager.start()
    queue = hub.subscribe()
    try:
        meta = await manager.create(image, os.path.basename(args.image), args.style, args.notes, job_options)
    except JobError as exc:
        print(f"error: {exc}", file=sys.stderr)
        await manager.shutdown()
        return 2
    job_id = meta["id"]
    s = store.settings
    through = (f"model={s.codex_model or 'as Codex is set'} effort={s.codex_effort or 'as Codex is set'} (Codex)"
               if s.provider == "codex" else f"server={s.base_url}")
    print(f"job {job_id}  style={meta['style_label']}  {through}")
    t0, stream, status = time.time(), {}, "failed"
    try:
        while True:
            ev = await queue.get()
            if ev.get("job") != job_id:
                continue
            _print_event(ev, args.verbose, t0, stream)
            if ev.get("type") == "job.status" and ev.get("status") not in ("queued", "running"):
                status = ev.get("status")
                break
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("\nstopping ...")
        manager.stop(job_id)
        status = "stopped"
    finally:
        await manager.shutdown()
    job_dir = manager.dir(job_id)
    final = job_dir / "final"
    files = sorted(p for p in final.glob("*") if p.is_file()) if final.exists() else []
    print(f"\nstatus: {status}")
    if files:
        target = final
        if args.out:
            target = Path(args.out).resolve()
            target.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copy2(f, target / f.name)
        print("files:")
        for f in files:
            print(f"  {target / f.name}")
    print(f"job directory: {job_dir}")
    return 0 if status in ("done", "partial") else 1


def cmd_run(args: argparse.Namespace) -> int:
    try:
        return asyncio.run(_run_job(args))
    except KeyboardInterrupt:
        return 130


# --------------------------------------------------------------------------- doctor

async def _texture_line(settings: Settings, painter) -> str:
    """What `doctor` says about generated textures. painter: a connected CodexClient."""
    from .llm import LLMError

    if settings.textures() <= 0:
        return "generated textures: switched off in the settings"
    try:
        why = await painter.can_paint()
    except LLMError as exc:
        why = str(exc)
    if why:
        return f"generated textures: NOT available, jobs work with plain colours - {why}"
    return f"generated textures: Codex's image skill makes them, up to {settings.textures()} per run"


async def _doctor(args: argparse.Namespace) -> int:
    from PIL import Image, ImageDraw

    from .blender.locate import find_installs, resolve
    from .blender.session import BlenderError, BlenderSession
    from .codex import CodexClient, describe_limits
    from .codex import find_installs as find_codex
    from .llm import LLMClient, LLMError

    ok = True
    print("Blender")
    installs = find_installs()
    for inst in installs:
        print(f"  {'ok ' if inst.supported else 'old'} {inst.label:16s} {inst.path}")
    try:
        chosen = resolve(args.blender or None)
        session = BlenderSession(chosen.path)
        info = await session.start()
        await session.call("reset")
        res = await session.call("exec", code="hh.box('test', size=(1, 1, 1), at=(0, 0, 0), anchor='bottom')\nprint(hh.bounds('test').size)")
        await session.stop()
        print(f"  worker ok on Blender {info.get('blender')} (python {info.get('python')}): " +
              ("helpers work" if res.get("ok") else f"helper test FAILED: {res.get('error')}"))
        ok &= bool(res.get("ok"))
    except (FileNotFoundError, BlenderError) as exc:
        print(f"  FAILED: {exc}")
        ok = False

    store = SettingsStore(_root(args) / "settings.json")
    try:
        settings = _model_settings(store, args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    img = Image.new("RGB", (256, 256), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([24, 40, 120, 216], fill=(220, 30, 30))
    draw.ellipse([150, 60, 236, 146], fill=(30, 60, 220))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    question = ("Which two shapes are in this image, what colour is each, and which one is on the left? "
                "Answer in one short sentence.")
    messages = [{"role": "user", "content": [{"type": "text", "text": question},
                                             {"type": "image_url", "image_url": {"url": url}}]}]
    if settings.provider == "codex":
        print("\nCodex")
        for found in find_codex():
            print(f"  {found.label:16s} {found.source:22s} {found.path}")
        # the test question is asked with little effort: it shows that pictures arrive, and costs next to nothing
        asked = settings.codex()
        client = CodexClient(asked)
        try:
            info = await client.connect()
            for m in info["models"]:
                mark = "*" if m["id"] == info["model"] else " "
                print(f"  {mark} model {m['id']:18s} efforts: {', '.join(m['efforts'])}")
            used = describe_limits(info["limits"])
            print(f"  using {info['where']}" + (f"; used so far: {used}" if used else ""))
            print(f"  jobs run with model '{info['model'] or 'as Codex is set'}' at effort "
                  f"'{info['effort'] or 'as Codex is set'}'")
            for warning in info["warnings"]:
                print(f"  WARNING: {warning}")
            print("  " + await _texture_line(settings, client))
            chosen_model = next((m for m in info["models"] if m["id"] == info["model"]), None)
            if chosen_model and chosen_model["efforts"]:
                asked.effort = "low" if "low" in chosen_model["efforts"] else chosen_model["efforts"][0]
            result = await client.chat(messages, on_wait=lambda exc, pause, waited: print(
                f"  not ready yet ({exc}) - trying again in {pause:.0f} s"))
        except LLMError as exc:
            print(f"  FAILED ({exc.kind}): {exc}")
            return 1
        finally:
            await client.close()
        model_name = result.model or asked.model
    else:
        print(f"\nModel server  {settings.base_url}")
        client = LLMClient(settings.llm())
        try:
            models = await client.list_models()
        except LLMError as exc:
            print(f"  FAILED: {exc}")
            return 1
        for m in models:
            tags = [t for t, on in (("vision", m.get("vision")), ("embedding", m.get("embedding"))) if on]
            ctx = f" ctx {m['context']:,}" if isinstance(m.get("context"), int) else ""
            print(f"  model {m['id']}{ctx} {'[' + ', '.join(tags) + ']' if tags else ''}")
        usable = [m for m in models if not m.get("embedding")]
        if not usable:
            print("  FAILED: no usable model listed")
            return 1
        client.config.model = settings.model or next((m["id"] for m in usable if m.get("vision")), usable[0]["id"])
        try:
            result = await client.chat(messages, on_wait=lambda exc, pause, waited: print(
                f"  not ready yet ({exc}) - trying again in {pause:.0f} s"))
        except LLMError as exc:
            print(f"  vision test FAILED ({exc.kind}): {exc}")
            return 1
        model_name = client.config.model
        if settings.textures() > 0:             # the pictures come from Codex also when the answers do not
            painter = CodexClient(replace(settings.codex(), effort=""))
            try:
                await painter.connect()
                line = await _texture_line(settings, painter) + f" - {painter.where()}"
            except LLMError as exc:
                line = f"generated textures: NOT available, jobs work with plain colours - {exc}"
            finally:
                await painter.close()
            print("  " + line)
        else:
            print("  " + await _texture_line(settings, None))
    answer = (result.content or result.reasoning).strip().replace("\n", " ")
    low = answer.lower()
    sees = "red" in low and "blue" in low
    speed = f", {result.tokens_per_second} tok/s" if result.tokens_per_second else ""
    print(f"  vision test with '{model_name}' ({result.seconds} s{speed}): {answer[:220]}")
    print("  -> the model sees images" if sees else "  -> WARNING: the answer does not describe the image; is this a vision model?")
    return 0 if ok and sees else 1


def cmd_doctor(args: argparse.Namespace) -> int:
    return asyncio.run(_doctor(args))


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):      # model text is unicode; a legacy console code page must not crash a job
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "serve":
        return cmd_serve(args)
    if args.command == "run":
        return cmd_run(args)
    if args.command == "doctor":
        return cmd_doctor(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
