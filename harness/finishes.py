"""Surface finishes as the harness sees them: their names and the words that stand for them.

What a finish looks like is the Blender worker's business (blender/worker/hh_finish.py); the names live in one
file that both sides read, so the plan, the prompts and the worker cannot drift apart.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parent / "blender" / "worker" / "hh_names.py"
_spec = importlib.util.spec_from_file_location("hh_names", _PATH)
_names = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_names)

NAMES: tuple[str, ...] = _names.FINISH_NAMES
resolve = _names.resolve_finish          # word -> name, "" for plain, None when unknown


def listing() -> str:
    return ", ".join(NAMES)
