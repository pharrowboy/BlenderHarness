"""Blender-side worker: a blocking command loop over a local TCP socket.

Launched by the harness as

    blender --background --factory-startup --python hh_worker.py -- --port N --token T

Frames are a 4-byte big-endian length followed by UTF-8 JSON.  Each request is
{"id", "cmd", "args"}; each reply is {"id", "ok", "result" | "error"}.  The loop
runs on Blender's main thread, so every bpy call is safe.  If the host goes
away the socket closes and Blender exits, so no orphan processes are left.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import re
import socket
import struct
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import bmesh  # noqa: E402
import bpy  # noqa: E402
import mathutils  # noqa: E402

import hh  # noqa: E402
import hh_bake  # noqa: E402
import hh_export  # noqa: E402
import hh_finish  # noqa: E402
import hh_render  # noqa: E402
import hh_spatial  # noqa: E402
import hh_texture  # noqa: E402

MAX_OUTPUT = 12_000


# --------------------------------------------------------------------------- framing

def _recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _recv(sock):
    head = _recv_exact(sock, 4)
    if head is None:
        return None
    body = _recv_exact(sock, struct.unpack(">I", head)[0])
    if body is None:
        return None
    return json.loads(body.decode("utf-8"))


def _send(sock, obj):
    data = json.dumps(obj, default=str).encode("utf-8")
    sock.sendall(struct.pack(">I", len(data)) + data)


# --------------------------------------------------------------------------- commands

def _ensure_object_mode():
    try:
        if bpy.context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
    except Exception:
        pass


def cmd_ping():
    return {"pong": True, "time": time.time()}


def cmd_reset(style=None, blueprint=None, textures=None):
    """textures: the folder with the generated textures of the job (None: the job has none)."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    hh._configure(style, blueprint)
    hh_texture.configure(textures)
    return {"scene": scene.name}


def cmd_configure(style=None, blueprint=None, textures=None):
    current = hh.style()
    hh._configure(style if style is not None else current, blueprint)
    if textures is not None:
        hh_texture.configure(textures)
    return {}


def _format_error(exc, code, filename):
    lines = code.splitlines()
    info = {"type": type(exc).__name__, "message": str(exc), "line": None, "source": None}
    if isinstance(exc, SyntaxError):
        info["line"] = exc.lineno
        info["source"] = (exc.text or "").rstrip("\n") or None
        info["message"] = exc.msg or str(exc)
    else:
        tb = exc.__traceback__
        frames = [f for f in traceback.extract_tb(tb) if f.filename == filename]
        if frames:
            last = frames[-1]
            info["line"] = last.lineno
            if last.lineno and 0 < last.lineno <= len(lines):
                info["source"] = lines[last.lineno - 1].strip()
        if isinstance(exc, KeyError) and exc.args:
            info["message"] = f"key {exc.args[0]!r} not found"
    shown = traceback.format_exception(type(exc), exc, exc.__traceback__)
    # keep only the frames of the model's own code plus the final exception lines
    keep, in_user = [], False
    for chunk in shown:
        if chunk.startswith("  File"):
            in_user = filename in chunk
            if in_user:
                keep.append(chunk)
        elif not chunk.startswith("Traceback"):
            keep.append(chunk)
    text = "".join(keep).strip()
    info["traceback"] = text[-3000:]
    return info


SAFE_IMPORTS = {
    "bpy", "bmesh", "mathutils", "bpy_extras", "math", "random", "numpy", "itertools", "functools", "collections",
    "colorsys", "typing", "dataclasses", "re", "json", "string", "copy", "statistics", "array", "enum", "hh",
    "operator", "fractions", "decimal", "cmath", "time", "abc", "numbers", "heapq", "bisect", "__future__",
}
# Imported out of habit by models. They get an empty stand-in so the import itself does not fail the step.
INERT_IMPORTS = {"os", "sys", "pathlib", "shutil", "subprocess", "glob", "tempfile", "io", "datetime"}
_BLOCKED_BUILTINS = ("open", "eval", "exec", "compile", "input", "exit", "quit", "breakpoint", "help")


def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if level == 0 and root in SAFE_IMPORTS:
        return __import__(name, globals, locals, fromlist, level)
    if level == 0 and root in INERT_IMPORTS:
        return type(sys)(root)
    raise ImportError(f"'{name}' is not available here. Only modeling modules can be imported "
                      "(bpy, bmesh, mathutils, math, random, numpy, itertools, colorsys ...).")


def _blocked(name):
    def stub(*_a, **_k):
        raise RuntimeError(f"{name}() is not available here - write modeling code only")
    stub.__name__ = name
    return stub


def _step_builtins(unsafe):
    import builtins
    if unsafe:
        return builtins
    table = dict(vars(builtins))
    for name in _BLOCKED_BUILTINS:
        table[name] = _blocked(name)
    table["__import__"] = _guarded_import
    return table


def _no_numbers(broken, code, filename, output):
    """The error of a step that ran through, but left coordinates in the model that are no numbers.

    numpy does not stop at 0/0 or at the root of a negative number: it warns, and goes on with NaN. The warning names
    the line - it is the best pointer to the cause there is."""
    parts = [f"'{name}' ({bad:,} of its {total:,} vertices)" if bad else f"'{name}' (its position, rotation or scale)"
             for name, bad, total, _placed in broken[:6]]
    more = f" and {len(broken) - 6} more parts" if len(broken) > 6 else ""
    info = {"type": "InvalidCoordinates", "line": None, "source": None, "traceback": ""}
    warned = re.search(re.escape(filename) + r":(\d+): RuntimeWarning: ([^\n]+)", output or "")
    cause = ""
    if warned:
        lines = code.splitlines()
        info["line"] = int(warned.group(1))
        if 0 < info["line"] <= len(lines):
            info["source"] = lines[info["line"] - 1].strip()
        cause = f" numpy warned on that line: {warned.group(2).strip()}."
    info["message"] = (
        "The step ran, but it left coordinates that are not numbers (NaN or infinite) in " + ", ".join(parts) + more
        + ". A part like that has no shape any more and cannot be measured or rendered, so the step was undone."
        + cause + "\nWhere such values come from, and what to write instead:\n"
        "  a negative number to a fractional power    np.clip(x, 0, None) ** p\n"
        "  a division by zero                         a / np.maximum(b, 1e-9)\n"
        "  the root of a negative number              np.sqrt(np.clip(x, 0, None))\n"
        "  arccos or arcsin of a number beyond 1      np.arccos(np.clip(x, -1, 1))\n"
        "  normalising a vector of length 0           v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)\n"
        "Check before writing coordinates back into a mesh: assert np.isfinite(P).all()")
    return info


def cmd_exec(code, step=0, unsafe=False, unmade=None):
    """unmade: the textures the reply asked for that could not be made, {name: why} - what uses one is built
    in a plain grey instead of failing the step."""
    filename = f"<step_{step}>"
    ns = {
        "__name__": "__hh_step__", "__builtins__": _step_builtins(unsafe),
        "bpy": bpy, "bmesh": bmesh, "mathutils": mathutils, "math": math, "hh": hh,
        "Vector": mathutils.Vector, "Matrix": mathutils.Matrix, "Euler": mathutils.Euler,
        "Quaternion": mathutils.Quaternion, "Color": mathutils.Color, "radians": math.radians, "pi": math.pi,
    }
    out = io.StringIO()
    error = None
    try:
        hh_texture.refresh()             # a texture that was made anew since the last step shows its new image
    except Exception:
        pass
    hh_texture.pending(unmade)
    hh._take_notes()
    hh._begin_step()
    before = set(hh.objects())
    started = time.time()
    try:
        compiled = compile(code, filename, "exec")
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            exec(compiled, ns)
    except BaseException as exc:  # includes SystemExit raised by generated code
        error = _format_error(exc, code, filename)
    _ensure_object_mode()
    try:
        bpy.context.view_layer.update()
    except Exception:
        pass
    if error is None:
        try:
            broken = hh._not_numbers()
        except Exception:
            broken = []
        if broken:
            error = _no_numbers(broken, code, filename, out.getvalue())
    hh_texture.end_step()
    text = out.getvalue()
    if len(text) > MAX_OUTPUT:
        text = text[:MAX_OUTPUT] + f"\n... [{len(text) - MAX_OUTPUT} more characters truncated]"
    after = set(hh.objects())
    return {
        "ok": error is None, "stdout": text, "error": error, "seconds": round(time.time() - started, 3),
        "notes": hh._take_notes(), "created": sorted(after - before), "removed": sorted(before - after),
    }


def cmd_checkpoint(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    _ensure_object_mode()
    bpy.ops.wm.save_as_mainfile(filepath=path, copy=True, check_existing=False, compress=True)
    return {"file": path}


def cmd_restore(path, textures=None):
    """textures: the folder with the generated textures of the job, for a Blender that was not told yet."""
    if textures is not None:
        hh_texture.configure(textures)
    bpy.ops.wm.open_mainfile(filepath=path, load_ui=False, use_scripts=False)
    try:
        hh_texture.refresh()
    except Exception:
        pass
    hh._take_notes()
    return {"file": path, "objects": hh.objects()}


def cmd_analyze():
    _ensure_object_mode()
    return hh_spatial.analyze()


def cmd_render_views(views, out_dir, size=448, engine="auto", samples=16, prefix="view"):
    _ensure_object_mode()
    return hh_render.render_views(views, out_dir, size=size, engine=engine, samples=samples, prefix=prefix)


def cmd_export_glb(path):
    _ensure_object_mode()
    return hh_export.export_glb(path)


def cmd_export(path, fmt):
    _ensure_object_mode()
    return hh_export.export_as(path, fmt)


_BLOCKOUT_AXES = {"x": "x", "y": "y", "z": "z"}


def cmd_blockout(parts):
    """Build simple proxy solids from blueprint parts (name, shape, size, center, rot, color, axis).

    Parts of shape 'patch' are not solids: they are painted as flush colour areas onto the part named in `on`.
    """
    hh.clear()
    built, problems = [], []
    solids = [p for p in parts if str(p.get("shape", "box")).lower() != "patch"]
    for p in solids + [p for p in parts if str(p.get("shape", "box")).lower() == "patch"]:
        name = str(p.get("name") or f"part_{len(built) + 1}")
        try:
            size = [max(abs(float(v)), 1e-4) for v in p.get("size", (0.2, 0.2, 0.2))]
            shape = str(p.get("shape", "box")).lower()
            made_of = {"finish": p["finish"]} if p.get("finish") else {}       # what the plan says the part is made of
            if shape == "patch":
                host = str(p.get("on") or "")
                if not hh.exists(host):
                    raise ValueError(f"the part '{host}' it should be painted on was not built")
                flat = p.get("flat")           # [width, height] as seen when looking straight at the area
                painted = hh.patch(host, p.get("color") or "#F2F2F2", at=[float(v) for v in p.get("center", (0, 0, 0))],
                                   size=[max(abs(float(v)), 1e-4) for v in flat] if flat else size, name=name,
                                   shape="rect" if p.get("outline") == "rect" else "oval", **made_of)
                if not painted:
                    raise ValueError(f"its centre is not on the surface of '{host}' - nothing was painted")
                built.append(name)
                continue
            axis = _BLOCKOUT_AXES.get(str(p.get("axis", "z")).lower(), "z")
            color = p.get("color") or "#B0B4BC"
            if shape in ("sphere", "ellipsoid", "ball", "blob"):
                o = hh.sphere(name, size=size, color=color, **made_of)
            elif shape in ("cylinder", "tube", "disc", "disk", "rod", "pipe"):
                o = hh.cylinder(name, radius=0.5, height=1.0, axis=axis, bevel=0, color=color, **made_of)
                hh.resize(o, size=size)
            elif shape in ("cone", "pyramid", "spike"):
                o = hh.cone(name, radius=0.5, height=1.0, axis=axis, color=color, **made_of)
                hh.resize(o, size=size)
            elif shape in ("capsule", "pill", "limb"):
                # round ends as deep as the bar is thick: a fixed pill stretched to a long limb has pointed ends
                k = "xyz".index(axis)
                thick = min(size[i] for i in range(3) if i != k)
                o = hh.capsule(name, radius=thick / 2.0, height=max(size[k], thick), axis=axis, color=color, **made_of)
                hh.resize(o, size=size)
            elif shape in ("torus", "ring", "donut"):
                o = hh.torus(name, radius=0.4, tube=0.1, axis=axis, color=color, **made_of)
                hh.resize(o, size=size)
            else:
                o = hh.box(name, size=size, bevel=0, color=color, **made_of)
            o = hh.obj(name)
            # first to its place, then turned about its own middle: the middle of a tilted cone is not the middle
            # of the box around it, and the plan (and a part given by two end points) means the former
            hh.place(name, [float(v) for v in p.get("center", (0, 0, 0))], "center")
            rot = p.get("rot")
            if rot and any(abs(float(r)) > 1e-6 for r in rot):
                hh.rotate(o, float(rot[0]), float(rot[1]), float(rot[2]))
            hh.obj(name)["hh_blockout"] = True
            built.append(name)
        except Exception as exc:
            problems.append(f"{name}: {exc}")
    hh._take_notes()
    return {"built": built, "problems": problems}


def _finish_options(finishes=None):
    """How finishes are drawn for this job: the plan's material per colour, the style's default and strength."""
    style = hh.style()
    given = dict(finishes or {})
    return {"by_colour": given.get("by_colour") or {}, "default": str(style.get("finish_default") or ""),
            "strength": float(style.get("finish", 1.0)) if given.get("on", True) else 0.0}


def cmd_finalize(out_dir, az=35.0, el=16.0, look=None, size=1024, engine="eevee", samples=64, render=True,
                 ground=True, finishes=None):
    """Export the final GLB, render the studio image and save a .blend that includes the studio.

    finishes: {"by_colour": {'#RRGGBB': finish}} from the blueprint - the render and the .blend show every
    material with the fine surface of what it is made of; the plain GLB written here does not (see cmd_bake)."""
    _ensure_object_mode()
    os.makedirs(out_dir, exist_ok=True)
    result = {"files": {}}
    if ground and hh.objects():
        try:
            hh.ground()
        except Exception as exc:
            result["ground_error"] = str(exc)
        hh._take_notes()
    opts = _finish_options(finishes)
    if opts["strength"] > 0:
        try:                                     # before anything is exported: a part planned as metal is metallic
            hh_finish.settle(hh._model_objects(), opts["by_colour"], opts["default"])
        except Exception as exc:
            result["finish_error"] = f"{type(exc).__name__}: {exc}"
    glb = hh_export.export_glb(os.path.join(out_dir, "model.glb"), small=False)
    if glb.get("empty"):
        return {"empty": True, "files": {}}
    result["files"]["glb"] = glb["file"]
    clean = os.path.join(out_dir, "_clean.blend")
    bpy.ops.wm.save_as_mainfile(filepath=clean, copy=True, check_existing=False)
    try:
        try:
            b = hh._bounds_or_none()
            if opts["strength"] > 0 and b is not None:
                drawn = hh_finish.apply_all(hh._model_objects(), max(max(b.size), 1e-6), opts["by_colour"],
                                            opts["default"], opts["strength"])
                result["finishes"] = drawn["finishes"]
        except Exception as exc:                 # a model without its fine surface is still a model
            result["finish_error"] = f"{type(exc).__name__}: {exc}"
        if render:
            try:
                shot = hh_render.render_final(os.path.join(out_dir, "render.png"), size=size, engine=engine,
                                              samples=samples, az=az, el=el, look=look)
                if not shot.get("empty"):
                    result["files"]["render"] = shot["file"]
                    result["render_engine"] = shot["engine"]
            except Exception as exc:
                result["render_error"] = str(exc)
        else:
            hh_render.build_studio(az=az, el=el, look=look)
        blend = os.path.join(out_dir, "model.blend")
        hh_texture.pack()                        # the file carries its images: it opens anywhere
        bpy.ops.wm.save_as_mainfile(filepath=blend, copy=True, check_existing=False)
        result["files"]["blend"] = blend
    finally:
        bpy.ops.wm.open_mainfile(filepath=clean, load_ui=False, use_scripts=False)
        for leftover in (clean, clean + "1"):
            try:
                os.remove(leftover)
            except OSError:
                pass
    result["empty"] = False
    return result


def cmd_bake(out_dir, size=2048, viewer_size=2048, finishes=None, occlusion=True, quality=92):
    """Bake the model's look into texture maps and export it with them; the scene is put back afterwards."""
    _ensure_object_mode()
    os.makedirs(out_dir, exist_ok=True)
    if not hh.objects():
        return {"empty": True}
    clean = os.path.join(out_dir, "_bake.blend")
    bpy.ops.wm.save_as_mainfile(filepath=clean, copy=True, check_existing=False)
    try:
        opts = _finish_options(finishes)
        return hh_bake.bake(out_dir, size=size, viewer_size=viewer_size, by_colour=opts["by_colour"],
                            default=opts["default"], strength=opts["strength"], occlusion=occlusion, quality=quality)
    finally:
        bpy.ops.wm.open_mainfile(filepath=clean, load_ui=False, use_scripts=False)
        hh._take_notes()
        for leftover in (clean, clean + "1"):
            try:
                os.remove(leftover)
            except OSError:
                pass


COMMANDS = {
    "ping": cmd_ping, "reset": cmd_reset, "configure": cmd_configure, "exec": cmd_exec,
    "checkpoint": cmd_checkpoint, "restore": cmd_restore, "analyze": cmd_analyze,
    "render_views": cmd_render_views, "export_glb": cmd_export_glb, "export": cmd_export,
    "blockout": cmd_blockout, "finalize": cmd_finalize, "bake": cmd_bake,
}


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    opts = dict(zip(argv[::2], argv[1::2]))
    port = int(opts.get("--port", "0"))
    token = opts.get("--token", "")
    sock = socket.create_connection(("127.0.0.1", port), timeout=30)
    sock.settimeout(None)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    _send(sock, {"hello": True, "token": token, "blender": bpy.app.version_string,
                 "version": list(bpy.app.version), "python": sys.version.split()[0], "pid": os.getpid()})
    while True:
        try:
            msg = _recv(sock)
        except (OSError, ValueError):
            break
        if msg is None:
            break
        cmd = msg.get("cmd")
        if cmd == "quit":
            _send(sock, {"id": msg.get("id"), "ok": True, "result": {}})
            break
        handler = COMMANDS.get(cmd)
        try:
            if handler is None:
                raise ValueError(f"unknown command {cmd!r}")
            reply = {"id": msg.get("id"), "ok": True, "result": handler(**(msg.get("args") or {}))}
        except BaseException as exc:
            reply = {"id": msg.get("id"), "ok": False, "error": f"{type(exc).__name__}: {exc}",
                     "traceback": traceback.format_exc()[-4000:]}
        try:
            _send(sock, reply)
        except OSError:
            break
    try:
        sock.close()
    except OSError:
        pass


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
    sys.exit(0)
