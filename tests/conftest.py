"""Shared fixtures.  Tests that need Blender are marked `blender` and skipped when none is installed:

    pytest                  # everything (the Blender tests take about a minute)
    pytest -m "not blender" # the fast unit tests only
"""
from __future__ import annotations

import asyncio
import atexit
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# No test may ever start the Codex of this machine: that would run on somebody's plan. Whatever asks for Codex
# during the tests gets the scripted stand-in instead.
os.environ["HH_CODEX"] = str(Path(__file__).resolve().parent / "fake_codex.py")
for _name in ("FAKE_CODEX", "HH_PROVIDER", "HH_BASE_URL", "HH_API_KEY", "HH_MODEL"):
    os.environ.pop(_name, None)
# ... and none may read or write the Codex folder of this machine (~/.codex): the stand-in keeps the pictures it
# makes in $CODEX_HOME, and the harness looks there for the settings of Codex.
_codex_home = tempfile.mkdtemp(prefix="hh-test-codex-home-")
os.environ["CODEX_HOME"] = _codex_home
atexit.register(shutil.rmtree, _codex_home, ignore_errors=True)


def pytest_configure(config):
    config.addinivalue_line("markers", "blender: needs a Blender installation (slow)")


@pytest.fixture(scope="session")
def blender_path() -> str:
    from harness.blender.locate import resolve
    try:
        return resolve().path
    except FileNotFoundError:
        pytest.skip("Blender is not installed")


@pytest.fixture()
def codex_script(tmp_path, monkeypatch):
    """Scripts the stand-in for Codex (see fake_codex.py). Returns a function: script(**scenario) writes the
    scenario and returns a reader for what the client sent to Codex: reader() -> [(method, params), ...]."""
    scenario_path, log_path = tmp_path / "codex_scenario.json", tmp_path / "codex_log.jsonl"
    monkeypatch.setenv("FAKE_CODEX", str(scenario_path))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex_home"))      # never the real ~/.codex

    def sent(method: str | None = None) -> list:
        if not log_path.exists():
            return []
        rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return [(r["method"], r["params"]) for r in rows if method is None or r["method"] == method]

    def script(**scenario):
        scenario_path.write_text(json.dumps(dict(scenario, log=str(log_path))), encoding="utf-8")
        return sent

    script()
    return script


@pytest.fixture()
def run():
    """Run a coroutine to completion on a fresh event loop."""
    def runner(coro):
        return asyncio.run(coro)
    return runner
