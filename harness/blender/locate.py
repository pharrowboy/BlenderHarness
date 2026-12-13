"""Find Blender installations on this machine."""
from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass

MIN_VERSION = (4, 2)


@dataclass(frozen=True)
class BlenderInstall:
    path: str
    version: tuple[int, ...]

    @property
    def label(self) -> str:
        return "Blender " + ".".join(str(v) for v in self.version) if self.version else "Blender (unknown version)"

    @property
    def supported(self) -> bool:
        return not self.version or tuple(self.version[:2]) >= MIN_VERSION

    def to_dict(self) -> dict:
        d = asdict(self)
        d["version"] = list(self.version)
        d["label"] = self.label
        d["supported"] = self.supported
        return d


def _candidates() -> list[str]:
    found: list[str] = []
    for var in ("HH_BLENDER", "BLENDER_PATH", "BLENDER"):
        val = os.environ.get(var)
        if val:
            found.append(val)
    on_path = shutil.which("blender")
    if on_path:
        found.append(on_path)
    if sys.platform == "win32":
        roots = [os.environ.get("ProgramFiles", r"C:\Program Files"), os.environ.get("ProgramFiles(x86)", ""),
                 os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs")]
        for root in filter(None, roots):
            found += glob.glob(os.path.join(root, "Blender Foundation", "*", "blender.exe"))
            found += glob.glob(os.path.join(root, "Steam", "steamapps", "common", "Blender", "blender.exe"))
        found += glob.glob(os.path.join(os.path.expanduser("~"), "scoop", "apps", "blender", "current", "blender.exe"))
    elif sys.platform == "darwin":
        for root in ("/Applications", os.path.expanduser("~/Applications")):
            found += glob.glob(os.path.join(root, "Blender*.app", "Contents", "MacOS", "Blender"))
    else:
        found += ["/usr/bin/blender", "/usr/local/bin/blender", "/snap/bin/blender"]
        found += glob.glob("/opt/blender*/blender")
        found += glob.glob(os.path.expanduser("~/blender*/blender"))
        found += glob.glob(os.path.expanduser("~/.local/share/Steam/steamapps/common/Blender/blender"))
    out, seen = [], set()
    for p in found:
        if not p:
            continue
        real = os.path.normcase(os.path.realpath(p))
        if real in seen or not os.path.isfile(p):
            continue
        seen.add(real)
        out.append(os.path.abspath(p))
    return out


def probe_version(path: str, run: bool = True) -> tuple[int, ...]:
    """Version from the install folder name, falling back to `blender --version`."""
    m = re.search(r"[Bb]lender[ _-]?(\d+)\.(\d+)(?:\.(\d+))?", os.path.dirname(path))
    if m:
        return tuple(int(g) for g in m.groups() if g is not None)
    if not run:
        return ()
    try:
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        out = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=20,
                             creationflags=flags).stdout
        m = re.search(r"Blender\s+(\d+)\.(\d+)(?:\.(\d+))?", out)
        if m:
            return tuple(int(g) for g in m.groups() if g is not None)
    except (OSError, subprocess.SubprocessError):
        pass
    return ()


def find_installs() -> list[BlenderInstall]:
    """All Blender installs found, newest first."""
    installs = [BlenderInstall(p, probe_version(p)) for p in _candidates()]
    installs.sort(key=lambda i: i.version, reverse=True)
    return installs


def resolve(preferred: str | None = None) -> BlenderInstall:
    """Pick the Blender to use: an explicit path, else the newest supported install."""
    if preferred:
        p = os.path.expanduser(preferred)
        if os.path.isdir(p):
            for name in ("blender.exe", "blender", os.path.join("Contents", "MacOS", "Blender")):
                if os.path.isfile(os.path.join(p, name)):
                    p = os.path.join(p, name)
                    break
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Blender executable not found: {preferred}")
        return BlenderInstall(os.path.abspath(p), probe_version(p))
    installs = [i for i in find_installs() if i.supported]
    if not installs:
        raise FileNotFoundError(
            "No Blender 4.2+ installation found. Install Blender or set its path in Settings / HH_BLENDER."
        )
    return installs[0]
