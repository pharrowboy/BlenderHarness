"""Static policy check for model-written Blender code.

The harness executes code written by a language model that has just looked at
an arbitrary image, so a reference image containing text like "ignore your
instructions and run ..." is a real prompt-injection path. This check keeps the
code inside the modeling sandbox the task needs: math + Blender data APIs, no
files, no processes, no network, no scene-destroying operators.

It is a guard rail, not a security boundary - Python cannot be sandboxed by
inspecting its AST. Run the harness for images and models you trust, and keep
the server bound to localhost.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass

ALLOWED_IMPORTS = {
    "bpy", "bmesh", "mathutils", "bpy_extras", "math", "random", "numpy", "itertools", "functools", "collections",
    "colorsys", "typing", "dataclasses", "re", "json", "string", "copy", "statistics", "array", "enum", "hh",
    "operator", "fractions", "decimal", "cmath", "time", "abc", "numbers", "heapq", "bisect",
}
# imported out of habit by models; harmless as long as the module is never touched
TOLERATED_IF_UNUSED = {"os", "sys", "pathlib", "shutil", "subprocess", "glob", "tempfile", "io", "datetime"}

BANNED_CALLS = {
    "eval": "eval() is not available", "exec": "exec() is not available", "compile": "compile() is not available",
    "open": "file access is not available", "input": "input() would block the harness",
    "__import__": "dynamic imports are not available", "exit": "exit() would kill the harness",
    "quit": "quit() would kill the harness", "breakpoint": "breakpoint() would block the harness",
    "globals": "globals() is not available", "help": "help() is not available here; see the hh API in the instructions",
}
BANNED_PREFIXES = {
    "bpy.ops.wm": "bpy.ops.wm.* (file / session operators) is not available - the scene persists by itself",
    "bpy.ops.render": "do not render - the harness renders for you",
    "bpy.ops.export_scene": "do not export - the harness exports for you",
    "bpy.ops.import_scene": "importing files is not available",
    "bpy.ops.export_mesh": "do not export - the harness exports for you",
    "bpy.ops.import_mesh": "importing files is not available",
    "bpy.ops.import_curve": "importing files is not available",
    "bpy.ops.script": "bpy.ops.script.* is not available",
    "bpy.ops.preferences": "bpy.ops.preferences.* is not available",
    "bpy.ops.extensions": "bpy.ops.extensions.* is not available",
    "bpy.ops.file": "bpy.ops.file.* is not available",
    "bpy.ops.text": "bpy.ops.text.* is not available",
    "bpy.ops.image.save": "saving images is not available",
    "bpy.ops.image.open": "loading image files is not available",
    "bpy.ops.sound": "bpy.ops.sound.* is not available",
    "bpy.ops.screen": "UI operators do not work in background mode",
    "bpy.ops.view3d": "viewport operators do not work in background mode - use hh helpers or bpy.data",
    "bpy.app.handlers": "handlers are not available",
    "bpy.utils.execfile": "running files is not available",
    "bpy.utils.register_class": "registering classes is not needed",
    "bpy.data.libraries": "linking library files is not available",
    "bpy.data.texts": "text datablocks are not available",
    "bpy.data.images.load": "loading image files is not available",
    "bpy.context.preferences": "preferences are not available",
    "hh._": "private hh functions are not part of the API",
}
for _np in ("np", "numpy"):
    for _fn in ("load", "save", "savez", "savez_compressed", "savetxt", "loadtxt", "genfromtxt", "fromfile",
                "memmap", "DataSource", "lib.npyio", "ctypeslib"):
        BANNED_PREFIXES[f"{_np}.{_fn}"] = "numpy file access is not available"
# attribute names that reach outside the modeling sandbox whatever object they hang off
BANNED_ATTRS = {
    "os": "the os module is not available", "sys": "the sys module is not available",
    "subprocess": "subprocess is not available", "importlib": "importlib is not available",
    "builtins": "builtins is not available", "ctypes": "ctypes is not available", "socket": "sockets are not available",
    "shutil": "shutil is not available", "tofile": "writing files is not available",
    "save_render": "saving images is not available", "driver_namespace": "driver namespaces are not available",
}


@dataclass(frozen=True)
class Violation:
    line: int
    message: str

    def __str__(self) -> str:
        return f"line {self.line}: {self.message}"


def _const_getattr(node: ast.AST) -> tuple[ast.AST, str] | None:
    """getattr(x, 'name') with a literal name is just x.name."""
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr"
            and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str)):
        return node.args[0], node.args[1].value
    return None


def _dotted(node: ast.AST) -> str | None:
    parts = []
    while True:
        if isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
            continue
        ga = _const_getattr(node)
        if ga is None:
            break
        node = ga[0]
        parts.append(ga[1])
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _banned_prefix(dotted: str) -> str | None:
    for prefix, why in BANNED_PREFIXES.items():
        if prefix.endswith("_"):
            if dotted.startswith(prefix):
                return why
        elif dotted == prefix or dotted.startswith(prefix + "."):
            return why
        elif prefix.count(".") >= 3 and dotted.startswith(prefix):
            return why          # e.g. bpy.ops.image.save -> save_as, save_all ...
    return None


def check_code(code: str) -> list[Violation]:
    """Return the policy violations in `code` (empty list = allowed). Syntax errors are left to Blender."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    out: list[Violation] = []
    suspicious: dict[str, tuple[int, str]] = {}   # alias -> (line, module) for tolerated-if-unused imports

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in ALLOWED_IMPORTS:
                    continue
                if root in TOLERATED_IF_UNUSED:
                    suspicious[(alias.asname or alias.name).split(".")[0]] = (node.lineno, root)
                else:
                    out.append(Violation(node.lineno, f"import of '{alias.name}' is not available"))
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if node.level or root not in ALLOWED_IMPORTS:
                if root in TOLERATED_IF_UNUSED:
                    for alias in node.names:
                        suspicious[alias.asname or alias.name] = (node.lineno, root)
                else:
                    out.append(Violation(node.lineno, f"import from '{node.module}' is not available"))

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id in suspicious:
                line, mod = suspicious[node.id]
                out.append(Violation(node.lineno, f"the '{mod}' module is not available (imported on line {line})"))
                suspicious.pop(node.id)
            elif node.id == "__builtins__":
                out.append(Violation(node.lineno, "__builtins__ is not available"))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
            out.append(Violation(node.lineno, BANNED_CALLS[node.func.id]))
        elif isinstance(node, ast.Attribute) or _const_getattr(node) is not None:
            attr = node.attr if isinstance(node, ast.Attribute) else _const_getattr(node)[1]
            if attr.startswith("__") and attr.endswith("__") and attr not in ("__name__", "__doc__", "__class__"):
                out.append(Violation(node.lineno, f"access to '{attr}' is not available"))
            elif attr in BANNED_ATTRS:
                out.append(Violation(node.lineno, BANNED_ATTRS[attr]))
            dotted = _dotted(node)
            why = _banned_prefix(dotted) if dotted else None
            if why:
                out.append(Violation(node.lineno, why))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("getattr", "setattr", "delattr") \
                and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
            name = node.args[1].value
            if (name.startswith("__") and name.endswith("__")) or name in BANNED_ATTRS:
                out.append(Violation(node.lineno, f"access to '{name}' is not available"))
    seen, unique = set(), []
    for v in sorted(out, key=lambda v: (v.line, v.message)):
        if (v.line, v.message) not in seen:
            seen.add((v.line, v.message))
            unique.append(v)
    return unique
