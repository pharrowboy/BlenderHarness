"""Host-side spatial reasoning - the core of the "spatial enhancer".

Two jobs:

* Blueprint handling: validate and normalise the model's JSON spatial plan
  (parts with shape / size / centre in metres) so it can be built as a blockout.
* Spatial report: turn the raw geometry facts measured in Blender into things a
  language model can act on - which parts float, which are hidden inside others,
  what is off the ground, what is asymmetric, what deviates from the plan, what
  breaks the style budget - formatted as compact text.

Everything here is pure Python on plain dicts, so it is testable without Blender.
"""
from __future__ import annotations

import math
import re
from typing import Any

from . import finishes

SHAPES = ("box", "sphere", "cylinder", "cone", "capsule", "torus", "patch")
# names of small parts that really stand out from a surface - never suggested as flush colour areas
_RAISED = re.compile(r"eye|pupil|iris|nose|button|knob|handle|horn|tooth|teeth|claw|bolt|rivet|screw|stud|"
                     r"highlight|glint|whisker|antenna|nipple|wart|spike", re.I)
PATCH = "patch"          # not a solid: a flush colour area on the surface of another part
_SHAPE_ALIASES = {
    "cube": "box", "cuboid": "box", "rectangle": "box", "rect": "box", "block": "box", "slab": "box",
    "plane": "box", "plank": "box", "panel": "box", "prism": "box", "wedge": "box",
    "ellipsoid": "sphere", "ball": "sphere", "blob": "sphere", "egg": "sphere", "orb": "sphere",
    "hemisphere": "sphere", "dome": "sphere",
    "disc": "cylinder", "disk": "cylinder", "tube": "cylinder", "rod": "cylinder", "pipe": "cylinder",
    "wheel": "cylinder", "barrel": "cylinder", "frustum": "cylinder",
    "pyramid": "cone", "spike": "cone", "pill": "capsule", "limb": "capsule", "ring": "torus", "donut": "torus",
    "marking": "patch", "decal": "patch", "sticker": "patch", "paint": "patch", "painted": "patch", "area": "patch",
    "colour_area": "patch", "color_area": "patch", "spot": "patch", "stain": "patch", "blush": "patch",
    "freckle": "patch", "flat_patch": "patch", "surface_patch": "patch",
}
_HEX = re.compile(r"^#?([0-9a-fA-F]{6})$")
# a colour patch is an oval unless the plan says - or its name and note make plain - that it is a rectangle
_RECT_WORDS = re.compile(r"rect|square|panel|screen|display|label|window|door|plate|sign|banner|flag|card|poster",
                         re.I)
_OVAL_WORDS = re.compile(r"oval|round|circle|circular|ellip|spot|dot|blush|disc|disk", re.I)
MAX_PARTS = 60


class BlueprintError(ValueError):
    """The blueprint cannot be used; `problems` explains why in model-facing language."""

    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


# --------------------------------------------------------------------------- formatting helpers

def fnum(v: float, digits: int = 3) -> str:
    s = f"{float(v):.{digits}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def fvec(v, digits: int = 3) -> str:
    return "(" + ", ".join(fnum(c, digits) for c in v) + ")"


def _digits(scale: float) -> int:
    if scale >= 50:
        return 1
    if scale >= 5:
        return 2
    if scale < 0.2:
        return 4
    return 3


# --------------------------------------------------------------------------- blueprint

def _num(v: Any, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        raise ValueError(f"{what} must be a number, got {v!r}")
    try:
        f = float(v)
    except ValueError:
        raise ValueError(f"{what} must be a number, got {v!r}") from None
    if not math.isfinite(f):
        raise ValueError(f"{what} must be finite")
    return f


def _num3(v: Any, what: str, keys: tuple[tuple[str, ...], ...] = (("x", "w", "width"), ("y", "d", "depth"), ("z", "h", "height"))) -> list[float]:
    if isinstance(v, dict):
        out = []
        for group in keys:
            hit = next((v[k] for k in group if k in v), None)
            if hit is None:
                raise ValueError(f"{what} needs x, y and z")
            out.append(_num(hit, what))
        return out
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return [float(v)] * 3
    if isinstance(v, (list, tuple)) and len(v) == 3:
        return [_num(c, what) for c in v]
    raise ValueError(f"{what} must be [x, y, z], got {v!r}")


def _first(d: dict, *names: str, default: Any = None) -> Any:
    for n in names:
        if n in d and d[n] is not None:
            return d[n]
    return default


def _clean_name(raw: Any, index: int) -> str:
    s = re.sub(r"[^A-Za-z0-9_.]+", "_", str(raw or "").strip()).strip("_.")
    return s[:48] or f"part_{index + 1}"


def _rot_matrix(rot_deg: list[float]) -> list[list[float]]:
    rx, ry, rz = (math.radians(a) for a in rot_deg)
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    # R = Rz * Ry * Rx (Blender 'XYZ' euler)
    return [
        [cy * cz, sx * sy * cz - cx * sz, cx * sy * cz + sx * sz],
        [cy * sz, sx * sy * sz + cx * cz, cx * sy * sz - sx * cz],
        [-sy, sx * cy, cx * cy],
    ]


def part_extent(part: dict) -> tuple[list[float], list[float]]:
    """World-space min/max of a blueprint part, honouring its rotation."""
    half = [s / 2 for s in part["size"]]
    rot = part.get("rot") or [0.0, 0.0, 0.0]
    if any(abs(a) > 1e-6 for a in rot):
        m = _rot_matrix(rot)
        half = [sum(abs(m[i][j]) * half[j] for j in range(3)) for i in range(3)]
    c = part["center"]
    return [c[i] - half[i] for i in range(3)], [c[i] + half[i] for i in range(3)]


def _mirror_part_name(name: str) -> tuple[str, str]:
    """Names for the +X instance and its -X mirror (image right = +X = 'R')."""
    swaps = (("_R", "_L"), (".R", ".L"), ("_r", "_l"), ("right", "left"), ("Right", "Left"), ("RIGHT", "LEFT"))
    for a, b in swaps:
        if len(a) == 2:
            if name.endswith(a):
                return name, name[:-2] + b
            if name.endswith(b):
                return name[:-2] + a, name
        else:
            if a in name:
                return name, name.replace(a, b, 1)
            if b in name:
                return name.replace(b, a, 1), name
    return name + "_R", name + "_L"


def _guess_axis(size: list[float]) -> str:
    """Axis of a round part: the dimension that is unlike the other two.

    A disc (0.08, 0.08, 0.006) and a rod (0.04, 0.04, 0.45) both revolve around z;
    a wheel (0.09, 0.24, 0.24) revolves around x. Ties go to z.
    """
    spread = [abs(size[1] - size[2]), abs(size[0] - size[2]), abs(size[0] - size[1])]
    return "xyz"[min(range(3), key=lambda k: (round(spread[k] / max(max(size), 1e-9), 3), k != 2, k))]


_SIZE_KEYS = ("size", "dimensions", "dims", "extent", "diameter")
_CENTER_KEYS = ("center", "centre", "position", "location", "pos", "at")
_ROT_KEYS = ("rot", "rotation", "rotation_deg", "euler")
# A straight part may be given by its two end points, the way hh.limb and hh.beam take them.  The first names can
# mean nothing else; the second ones (a tabletop has a "top" too) only count when the part has no size or centre.
_BAR_ENDS = (("start", "end"), ("from", "to"), ("p0", "p1"), ("p1", "p2"), ("start_point", "end_point"),
             ("point_a", "point_b"))
_BAR_ENDS_LOOSE = (("bottom", "top"), ("base", "tip"), ("tail", "head"), ("a", "b"))
_BARS = ("capsule", "cylinder", "cone")


def _end_points(rp: dict) -> tuple[list[float], list[float]] | None:
    """The two end points of a part that is described as a straight bar, if it is."""
    complete = _first(rp, *_SIZE_KEYS) is not None and _first(rp, *_CENTER_KEYS) is not None
    if complete and _first(rp, *_ROT_KEYS) is not None:
        return None                                   # fully described the usual way
    for a, b in _BAR_ENDS + (() if complete else _BAR_ENDS_LOOSE):
        pa, pb = rp.get(a), rp.get(b)
        if isinstance(pa, (list, tuple, dict)) and isinstance(pb, (list, tuple, dict)):
            try:
                return _num3(pa, a), _num3(pb, b)
            except ValueError:
                continue
    return None


def _bar(rp: dict, label: str, shape: str, ends: tuple[list[float], list[float]],
         notes: list[str]) -> tuple[list[float], list[float], list[float], list[float] | None]:
    """(size, centre, rot, flat) of a straight part between two points; its length is its local z axis.

    Models write arms, legs and struts this way of their own accord: it is how they will build them, and it spares
    them the Euler angles of a tilted part.  A capsule gets its round ends beyond the two points, like the ball
    joints of hh.limb.
    """
    a, b = ends
    d = [b[i] - a[i] for i in range(3)]
    length = math.sqrt(sum(c * c for c in d))
    if length < 1e-6:
        raise ValueError(f"{label}: start and end are the same point.")
    what = f"{label}.radius"
    radii = [abs(_num(v, what)) for v in (_first(rp, "radius", "r", "radius_start", "start_radius"),
                                          _first(rp, "radius_end", "end_radius")) if v is not None]
    across = _first(rp, "diameter", "thickness", "width")
    raw_size = _first(rp, "size", "dimensions", "dims", "extent")
    section = None
    if radii:
        section = [2 * max(radii)] * 2
    elif across is not None:
        w = abs(_num(across, f"{label}.width"))
        section = [w, abs(_num(rp["depth"], f"{label}.depth")) if rp.get("depth") is not None else w]
    elif isinstance(raw_size, (int, float)) and not isinstance(raw_size, bool):
        section = [abs(float(raw_size))] * 2
    elif isinstance(raw_size, (list, tuple)) and len(raw_size) in (2, 3):
        dims = [abs(_num(v, f"{label}.size")) for v in raw_size]
        if len(dims) == 3:
            dims.pop(dims.index(max(dims)))            # the longest side is the length, which the points give
        section = dims
    if not section or max(section) <= 0:
        section = [max(0.24 * length, 1e-3)] * 2
        notes.append(f"{label}: no radius given for the bar from start to end, using {fnum(section[0] / 2)} m.")
    centre = [(a[i] + b[i]) / 2 for i in range(3)]
    if shape == PATCH:                                  # a painted line: its box as seen from the front
        thick = min(section)
        return ([0.0, 0.0, 0.0], centre, [0.0, 0.0, 0.0],
                [max(math.hypot(d[0], d[1]), thick), max(abs(d[2]), thick)])
    u = [c / length for c in d]
    # R = Ry * Rx turns the local z axis into (cos rx * sin ry, -sin rx, cos rx * cos ry).  Without a turn about z
    # an upright bar keeps its cross-section square to the world axes, and legs are upright more often than not.
    rx = -math.degrees(math.asin(max(-1.0, min(1.0, u[1]))))
    ry = math.degrees(math.atan2(u[0], u[2])) if math.hypot(u[0], u[2]) > 1e-9 else 0.0
    return ([section[0], section[1], length + (min(section) if shape == "capsule" else 0.0)], centre,
            [rx, ry, 0.0], None)


def _size_from_radius(rp: dict, label: str, shape: str, axis: str,
                      notes: list[str]) -> tuple[list[float] | None, list[float] | None]:
    """(size, flat) of a part that gives a radius - and a height - where the blueprint asks for "size".

    Models write round parts the way the modeling helpers take them: a sphere by its radius, a cylinder by radius
    and height.  A box may come as width, depth and height.  Returns (None, None) when the part has none of these.
    """
    def length(*names: str) -> float | None:
        v = _first(rp, *names)
        return None if v is None else abs(_num(v, f"{label}.{names[0]}"))

    if shape == "box":
        w, d, h = length("width", "w"), length("depth", "d"), length("height", "h")
        return ([w, d, h], None) if None not in (w, d, h) else (None, None)
    raw = _first(rp, "radius", "r", "radii")
    if isinstance(raw, (list, tuple)) and len(raw) == 3:              # the three radii of an ellipsoid
        return [2 * abs(_num(v, f"{label}.radius")) for v in raw], None
    r = length("radius", "r")
    if r is None:
        return None, None
    if shape == PATCH:
        return None, [2 * r, 2 * r]                                    # a round spot
    k = "xyz".index(axis)
    size = [2 * r] * 3
    along = length("height", "length", "h")
    if shape == "torus":                       # radius = to the middle of the tube, like hh.torus
        tube = length("tube", "minor_radius", "tube_radius", "thickness")
        tube = tube if tube else r / 4.0
        size = [2 * (r + tube)] * 3
        size[k] = 2 * tube
    elif shape == "sphere":
        if along:
            size[k] = along
    elif along:
        size[k] = max(along, 2 * r) if shape == "capsule" else along   # a capsule's height includes its round ends
    else:
        size[k] = (4 if shape == "capsule" else 2) * r
        notes.append(f"{label}: no height given for the {shape}, using {fnum(size[k])} m.")
    return size, None


def bar_ends(part: dict) -> tuple[list[float], list[float], float] | None:
    """(start, end, radius) of a tilted round bar of the blueprint - the form hh.limb takes; None for other parts.

    For a capsule the points are the centres of its round ends.
    """
    rot = part.get("rot") or [0.0, 0.0, 0.0]
    if part.get("shape") not in _BARS or not any(abs(a) > 0.5 for a in rot):
        return None
    k = "xyz".index(part.get("axis") or "z")
    size = part["size"]
    across = [size[i] for i in range(3) if i != k]
    if size[k] < max(across):
        return None                                   # a disc: its axis is not a length
    radius = sum(across) / 4.0
    half = size[k] / 2.0 - (min(across) / 2.0 if part["shape"] == "capsule" else 0.0)
    if half <= 1e-6:
        return None
    m = _rot_matrix(rot)
    c = part["center"]
    return ([c[i] - m[i][k] * half for i in range(3)], [c[i] + m[i][k] * half for i in range(3)], radius)


def normalize_blueprint(raw: Any) -> tuple[dict, list[str]]:
    """Validate a model-written blueprint. Returns (blueprint, notes). Raises BlueprintError."""
    notes: list[str] = []
    if isinstance(raw, list):
        raw = {"parts": raw}
    if not isinstance(raw, dict):
        raise BlueprintError(["The blueprint must be a JSON object with a \"parts\" list."])
    raw_parts = raw.get("parts")
    if not isinstance(raw_parts, list) or not raw_parts:
        raise BlueprintError(["The blueprint needs a non-empty \"parts\" list."])
    if len(raw_parts) > MAX_PARTS:
        notes.append(f"Only the first {MAX_PARTS} parts are used.")
        raw_parts = raw_parts[:MAX_PARTS]

    problems: list[str] = []
    parts: list[dict] = []
    used: set[str] = set()

    def unique(name: str) -> str:
        base, n = name, 2
        while name.lower() in used:
            name = f"{base}_{n}"
            n += 1
        used.add(name.lower())
        return name

    for i, rp in enumerate(raw_parts):
        if not isinstance(rp, dict):
            problems.append(f"parts[{i}] must be an object.")
            continue
        label = _clean_name(_first(rp, "name", "id", "part"), i)
        shape = str(_first(rp, "shape", "type", "primitive", default="box")).strip().lower()
        shape = _SHAPE_ALIASES.get(shape, shape)
        if shape not in SHAPES:
            notes.append(f"{label}: unknown shape '{shape}', using box.")
            shape = "box"
        flat = None                        # a colour patch may give its size as [width, height] or one diameter
        ends = _end_points(rp)
        rot = [0.0, 0.0, 0.0]
        axis = str(_first(rp, "axis", default="")).strip().lower().lstrip("+-")
        guessed: list[str] = []            # what had to be assumed for this part - said only if the part is used
        try:
            if ends is not None:
                size, center, rot, flat = _bar(rp, label, shape, ends, guessed)
                axis = "z"                 # the length of a part between two points is its local z axis
            else:
                raw_size = _first(rp, *_SIZE_KEYS)
                size = None
                if raw_size is None:       # no "size": a radius (and height), or width / depth / height
                    upright = axis if axis in ("x", "y", "z") else "z"
                    size, flat = _size_from_radius(rp, label, shape, upright, guessed)
                    if size is not None:
                        axis = upright
                elif shape == PATCH and isinstance(raw_size, (list, tuple)) and len(raw_size) == 2:
                    flat = [abs(_num(v, f"{label}.size")) for v in raw_size]
                elif shape == PATCH and isinstance(raw_size, (int, float)) and not isinstance(raw_size, bool):
                    flat = [abs(float(raw_size))] * 2
                if flat is None and size is None:
                    size = [abs(v) for v in _num3(raw_size, f"{label}.size")]
                center = _num3(_first(rp, *_CENTER_KEYS), f"{label}.center")
            if flat is not None:
                size = [flat[0], min(flat) * 0.05, flat[1]]
        except ValueError as exc:
            problems.append(str(exc))
            continue
        if max(size) <= 0:
            problems.append(f"{label}.size must be positive.")
            continue
        notes += guessed
        size = [max(s, 1e-4) for s in size]
        raw_rot = _first(rp, *_ROT_KEYS)
        if raw_rot is not None and ends is None:
            try:
                rot = _num3(raw_rot, f"{label}.rot")
            except ValueError:
                notes.append(f"{label}: ignored invalid rotation.")
        color = None
        raw_col = _first(rp, "color", "colour", "hex")
        if isinstance(raw_col, str):
            m = _HEX.match(raw_col.strip())
            if m:
                color = "#" + m.group(1).upper()
        if axis not in ("x", "y", "z"):
            axis = _guess_axis(size) if shape in ("cylinder", "cone", "capsule", "torus") else "z"
        mirror = _first(rp, "mirror_x", "mirror", "mirrored", "symmetric", default=False)
        mirror = bool(mirror) if not isinstance(mirror, str) else mirror.strip().lower() in ("true", "x", "yes", "1")
        note = str(_first(rp, "note", "notes", "description", default="") or "")[:140]
        on = _first(rp, "on", "host", "surface_of", "painted_on", "parent")
        made_of = _first(rp, "material", "finish", "made_of", "surface", "texture")
        finish = finishes.resolve(made_of) if isinstance(made_of, str) else ""
        if finish is None:
            notes.append(f"{label}: unknown material {made_of!r} - one of {finishes.listing()}.")
        outline = None
        if shape == PATCH:
            said = str(_first(rp, "outline", "form", "patch_shape", "area_shape", default="")).strip().lower()
            hint = said or f"{label} {note}"
            outline = "rect" if _RECT_WORDS.search(hint) and not _OVAL_WORDS.search(hint) else "oval"
        part = {"shape": shape, "size": size, "center": center, "rot": rot, "color": color, "axis": axis, "note": note,
                "on": _clean_name(on, i) if shape == PATCH and isinstance(on, str) and on.strip() else None,
                "flat": [max(v, 1e-4) for v in flat] if flat else None, "outline": outline, "finish": finish or None}
        if mirror and abs(center[0]) > 1e-4:
            pos_name, neg_name = _mirror_part_name(label)
            sign = 1.0 if center[0] > 0 else -1.0
            first = dict(part, name=unique(pos_name if sign > 0 else neg_name), pair=True)
            second = dict(part, name=unique(neg_name if sign > 0 else pos_name), pair=True,
                          center=[-center[0], center[1], center[2]], rot=[rot[0], -rot[1], -rot[2]])
            parts += [first, second]
        else:
            if mirror:
                notes.append(f"{label}: mirror_x ignored because the part is centred on x=0.")
            parts.append(dict(part, name=unique(label), pair=False))

    if not parts:
        raise BlueprintError(problems or ["No usable parts in the blueprint."])
    if problems:
        notes += [f"Skipped: {p}" for p in problems[:6]]

    # colour patches live on the surface of a solid part: find that part, and list the solids first
    solids = [p for p in parts if p["shape"] != PATCH]
    if not solids:
        for p in parts:
            p["shape"], p["on"], p["flat"], p["outline"] = "sphere", None, None, None
        notes.append("Every part was a colour patch; they are used as solids because a patch needs a solid part to lie on.")
        solids = parts
    for p in parts:
        if p["shape"] == PATCH:
            host = _patch_host(p, solids)
            if p["on"] and _norm(host["name"]) != _norm(p["on"]) and not _norm(host["name"]).startswith(_norm(p["on"])):
                notes.append(f"{p['name']}: no solid part called '{p['on']}'; it is painted on '{host['name']}' instead.")
            p["on"] = host["name"]
    parts = solids + [p for p in parts if p["shape"] == PATCH]

    lo = [min(part_extent(p)[0][i] for p in solids) for i in range(3)]
    hi = [max(part_extent(p)[1][i] for p in solids) for i in range(3)]
    dims = [hi[i] - lo[i] for i in range(3)]
    biggest = max(dims)
    if biggest < 0.003 or biggest > 400:
        raise BlueprintError([f"The parts span {fvec(dims)} metres, which is not a plausible size. Use metres."])
    if abs(lo[2]) > 0.01 * max(dims[2], 1e-6):
        for p in parts:
            p["center"][2] -= lo[2]
        notes.append(f"Shifted the blueprint by {fnum(-lo[2])} m in Z so its lowest point rests on the ground (z=0).")
        hi[2] -= lo[2]
        lo[2] = 0.0
    claimed = raw.get("dimensions") or raw.get("size")
    if claimed is not None:
        try:
            cl = [abs(v) for v in _num3(claimed, "dimensions")]
            off = [abs(cl[i] - dims[i]) / max(dims[i], 1e-6) for i in range(3)]
            if max(off) > 0.25:
                notes.append(f"Your \"dimensions\" {fvec(cl)} disagree with the combined size of the parts "
                             f"{fvec(dims)}; the parts are used.")
        except ValueError:
            pass

    view = raw.get("view") if isinstance(raw.get("view"), dict) else {}
    try:
        az = _num(_first(view, "azimuth", "az", "yaw", default=25.0), "view.azimuth")
        el = _num(_first(view, "elevation", "el", "pitch", default=12.0), "view.elevation")
    except ValueError:
        az, el = 25.0, 12.0
    az = ((az + 180.0) % 360.0) - 180.0
    el = max(-20.0, min(89.0, el))

    bbox = None
    rb = _first(raw, "subject_bbox", "bbox", "subject_box")
    if isinstance(rb, (list, tuple)) and len(rb) == 4:
        try:
            x0, y0, x1, y1 = (max(0.0, min(100.0, _num(v, "subject_bbox"))) for v in rb)
            if x1 - x0 > 2 and y1 - y0 > 2:
                bbox = [x0, y0, x1, y1]
        except ValueError:
            bbox = None

    sym = str(raw.get("symmetry", "")).strip().lower()
    symmetric = sym in ("x", "true", "yes", "bilateral", "left-right", "mirror", "mirror_x") or raw.get("symmetry") is True
    if not sym and any(p["pair"] for p in parts):
        symmetric = True

    palette = []
    for c in raw.get("palette") or []:
        if isinstance(c, str) and _HEX.match(c.strip()):
            palette.append("#" + _HEX.match(c.strip()).group(1).upper())

    details = []
    raw_details = _first(raw, "details", "detail", "small_details", "finishing", default=[])
    if isinstance(raw_details, str):
        raw_details = [raw_details]
    for item in raw_details if isinstance(raw_details, list) else []:
        text = str(item.get("note") or item.get("name") or "") if isinstance(item, dict) else str(item)
        text = " ".join(text.split())[:140]
        if text:
            details.append(text)

    # the model's own plan of how many build steps the subject takes (None = it named none)
    steps = _first(raw, "steps", "build_steps", "planned_steps", "step_count", "num_steps", "estimated_steps")
    try:
        steps = int(round(float(steps))) if steps is not None and not isinstance(steps, bool) else None
    except (TypeError, ValueError):
        steps = None
    if steps is not None and not 1 <= steps <= 500:
        steps = None

    bp = {
        "subject": str(raw.get("subject") or raw.get("object") or "object")[:120],
        "summary": str(raw.get("summary") or raw.get("description") or "")[:400],
        "view": {"azimuth": round(az, 1), "elevation": round(el, 1)},
        "subject_bbox": bbox,
        "symmetry": "x" if symmetric else "none",
        "dimensions": [round(d, 5) for d in dims],
        "palette": palette[:12],
        "details": details[:12],
        "steps": steps,
        "parts": [
            {"name": p["name"], "shape": p["shape"], "size": [round(v, 5) for v in p["size"]],
             "center": [round(v, 5) for v in p["center"]], "rot": [round(v, 2) + 0.0 for v in p["rot"]],
             "color": p["color"], "axis": p["axis"], "note": p["note"], "pair": p["pair"], "on": p.get("on"),
             "flat": [round(v, 5) for v in p["flat"]] if p.get("flat") else None, "outline": p.get("outline"),
             "finish": p.get("finish")}
            for p in parts
        ],
    }
    return bp, notes


def _patch_host(patch: dict, solids: list[dict]) -> dict:
    """The solid part a colour patch is painted on: the one it names, otherwise the one whose surface is nearest."""
    want = _norm(patch.get("on") or "")
    if want:
        named = [s for s in solids if _norm(s["name"]) == want] or [s for s in solids if _norm(s["name"]).startswith(want)]
        if named:        # a mirrored host has two instances: take the one on the patch's side
            return min(named, key=lambda s: abs(s["center"][0] - patch["center"][0]))
    c = patch["center"]

    def surface_distance(s: dict) -> float:
        lo, hi = part_extent(s)
        outside = math.sqrt(sum(max(lo[i] - c[i], 0.0, c[i] - hi[i]) ** 2 for i in range(3)))
        if outside > 0:
            return outside
        return min(min(c[i] - lo[i], hi[i] - c[i]) for i in range(3))      # inside the box: depth below its faces

    return min(solids, key=surface_distance)


def patch_extent(part: dict) -> tuple[float, float]:
    """(larger, smaller) dimension of a colour patch on its surface."""
    s = sorted((abs(v) for v in (part.get("flat") or part["size"])), reverse=True)
    return s[0], s[1]


def _hex_gap(a: Any, b: Any) -> float:
    """Distance of two '#RRGGBB' colours in RGB (0 .. 441); 0 when one of them is missing or unreadable."""
    try:
        x, y = str(a).lstrip("#"), str(b).lstrip("#")
        return math.dist([int(x[i:i + 2], 16) for i in (0, 2, 4)], [int(y[i:i + 2], 16) for i in (0, 2, 4)])
    except (TypeError, ValueError, IndexError):
        return 0.0


def match_patches(parts: list[dict], named: list[tuple[dict, str]], painted: list[tuple[str, dict]], ref: float) -> dict[str, str]:
    """Planned colour patches that were painted without their name -> the object that carries each one.

    parts:   planned patches that no name leads to
    named:   [(planned patch, object)] - patches that are known by name; their colour areas are taken
    painted: [(object name, colour area)] - what was measured in the scene
    ref:     the largest dimension of the model

    A patch is recognised by where it is. The reach is generous, because the model often moves the part a patch
    sits on (legs spread wider than planned) and the patch moves with it. What keeps this honest: one area
    counts for one patch, the closest pairs first; an area on the other side of the model is never taken; nor
    is one of a clearly different colour (the nose is not the belly patch).
    """
    def reach(part: dict) -> float:
        return max(1.5 * patch_extent(part)[0], 0.2 * ref)

    free = list(range(len(painted)))
    for part, host in named:
        mine = [i for i in free if painted[i][0] == host and math.dist(painted[i][1]["center"], part["center"]) <= reach(part)]
        if mine:
            free.remove(min(mine, key=lambda i: math.dist(painted[i][1]["center"], part["center"])))
    side = 0.05 * ref
    pairs = []
    for k, part in enumerate(parts):
        px = part["center"][0]
        for i in free:
            area = painted[i][1]
            gap = math.dist(area["center"], part["center"])
            ax = area["center"][0]
            if gap > reach(part) or (abs(px) > side and abs(ax) > side and (px > 0) != (ax > 0)):
                continue
            if part.get("color") and _hex_gap(part["color"], area.get("hex")) > 150.0:
                continue
            pairs.append((gap, k, i))
    found: dict[str, str] = {}
    taken: set[int] = set()
    for _gap, k, i in sorted(pairs):
        name = parts[k]["name"]
        if name not in found and i not in taken:
            found[name] = painted[i][0]
            taken.add(i)
    return found


def blueprint_brief(bp: dict) -> str:
    """Compact text form of an accepted blueprint (kept in context for the whole build)."""
    d = _digits(max(bp["dimensions"]))
    lines = [
        f"subject: {bp['subject']} | overall size W {fnum(bp['dimensions'][0], d)} x D {fnum(bp['dimensions'][1], d)} "
        f"x H {fnum(bp['dimensions'][2], d)} m | symmetry: {'left/right (x=0)' if bp['symmetry'] == 'x' else 'none'} | "
        f"reference camera: azimuth {fnum(bp['view']['azimuth'], 0)} deg, elevation {fnum(bp['view']['elevation'], 0)} deg",
        "parts (name: shape, centre (x,y,z), size (x,y,z), colour"
        + (" and what it is made of" if any(p.get("finish") for p in bp["parts"]) else "")
        + "; a tilted bar has its two end points and its radius instead of a size):",
    ]
    for p in bp["parts"]:
        rot = f" rot{fvec(p['rot'], 0)}" if any(abs(a) > 0.5 for a in p["rot"]) else ""
        note = f"  // {p['note']}" if p.get("note") else ""
        colour = (p["color"] or "no colour") + (f" {p['finish']}" if p.get("finish") else "")
        if p["shape"] == PATCH:
            big, small = patch_extent(p)
            kind = "FLUSH rectangular colour patch" if p.get("outline") == "rect" else "FLUSH colour patch"
            lines.append(f"  {p['name']}: {kind} on '{p.get('on')}', c{fvec(p['center'], d)}, "
                         f"{fnum(big, d)} x {fnum(small, d)}, {colour}{note}")
            continue
        bar = bar_ends(p)
        if bar:
            lines.append(f"  {p['name']}: {p['shape']}, c{fvec(p['center'], d)}, from {fvec(bar[0], d)} to "
                         f"{fvec(bar[1], d)} radius {fnum(bar[2], d)}, {colour}{note}")
            continue
        lines.append(f"  {p['name']}: {p['shape']}, c{fvec(p['center'], d)}, s{fvec(p['size'], d)}{rot}, "
                     f"{colour}{note}")
    if bp.get("details"):
        lines.append("small details for the end: " + "; ".join(bp["details"]))
    return "\n".join(lines)


# --------------------------------------------------------------------------- spatial report

_CONNECT = {"intersects", "touching", "a_inside_b", "b_inside_a"}
_SIDE_NAMES = {(0, 1): ("to the right of (+X)", "right"), (0, -1): ("to the left of (-X)", "left"),
               (1, 1): ("behind (+Y)", "back"), (1, -1): ("in front of (-Y)", "front"),
               (2, 1): ("above", "top"), (2, -1): ("below", "bottom")}


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _box_gap(a: dict, b: dict) -> float:
    d = [max(0.0, a["min"][i] - b["max"][i], b["min"][i] - a["max"][i]) for i in range(3)]
    return math.sqrt(sum(c * c for c in d))


def _relative(a_min, a_max, b_min, b_max) -> tuple[str, str] | None:
    """Where box A sits relative to box B along the most separated axis."""
    best, pick = 0.0, None
    for i in range(3):
        for sign, sep in ((1, a_min[i] - b_max[i]), (-1, b_min[i] - a_max[i])):
            if sep > best:
                best, pick = sep, (i, sign)
    return _SIDE_NAMES[pick] if pick else None


def _union(objs: list[dict]) -> tuple[list[float], list[float]]:
    return ([min(o["min"][i] for o in objs) for i in range(3)], [max(o["max"][i] for o in objs) for i in range(3)])


END_DEPTH = 1.4         # a part on the end of a limb may reach back this many of the limb's radii from its very end ...
END_SHOWS = 0.4         # ... unless this share of the limb's rounded end is still to be seen


def overlapped_ends(ends: list[dict], by_name: dict[str, dict], touches: dict[str, list[str]]) -> list[dict]:
    """Parts that should go on from the free end of a limb - a hand on an arm, a foot on a leg - but lie over that
    end or in it: the part reaches back along the limb, and the limb's rounded end sticks out of it.

    `ends` are the facts measured in Blender (hh_spatial._bar_ends), `touches` what each part touches. Fine, and
    not reported: a part that begins at the end; one that is thick enough to hide the end inside it (a ball of a
    hand, a shoe); one that is no wider than the limb itself (a paw, a toe cap, a thinner limb, a dot on the
    end); and one that is held by something else as well - then the limb merely leans on it (an arm on a thigh).
    One entry per part.
    """
    worst: dict[str, dict] = {}
    for e in ends:
        bar, part = by_name.get(str(e.get("bar"))), by_name.get(str(e.get("part")))
        if not bar or not part or not e.get("tip"):
            continue                    # the end that is in the body is not the one a part goes on from
        r, depth, shows = float(e.get("radius") or 0.0), float(e.get("depth") or 0.0), float(e.get("shows") or 0.0)
        if r <= 0 or depth <= END_DEPTH * r or shows < END_SHOWS or float(e.get("wide") or 0.0) <= r:
            continue
        if math.sqrt(sum(v * v for v in part["size"])) > 2.0 * float(e.get("length") or 0.0):
            continue                    # far bigger than the limb: the limb is the one that is attached to it
        held = [n for n in touches.get(part["name"]) or [] if n != bar["name"]]
        if any(set(touches.get(n) or []) - {part["name"]} for n in held):
            continue                    # it hangs on something else too (what it carries itself does not count)
        if part["name"] not in worst or shows > float(worst[part["name"]]["shows"]):
            worst[part["name"]] = e
    return list(worst.values())


JOIN_COLOUR = 24.0      # colours no further apart than this (RGB distance, 0 .. 441) are one colour
JOIN_FACE = 0.25        # a part with this much of its surface in ONE plane is a slab, a disc or a lid, and one whose
JOIN_FACES = 0.04       # THIRD biggest plane still holds this much - while the seventh holds far less - is a box
JOIN_HARD = {"metal", "wood", "stone", "ceramic", "glass"}      # what a part is made of: these do not flow together


def boxy(o: dict) -> bool:
    """Whether a part has big flat faces (see hh_spatial._planes): hard things are made of such parts.
    A box has six of them and then none; the many equal strips of a coarse cylinder are no faces."""
    planes = [float(v) for v in o.get("planes") or []] + [0.0] * 7
    return planes[0] >= JOIN_FACE or (planes[2] >= JOIN_FACES and planes[6] < 0.5 * planes[2])


def open_joins(objs: list[dict], pairs: list[dict]) -> list[dict]:
    """Round parts in ONE colour that enter each other as separate solids: [{"parts": [names], "name": name}],
    the biggest group first. `name` is the part the others grow out of (it comes first in `parts`), and what
    the melted piece is called.

    Where such parts meet a crease shows that one skin does not have - the head, body and limbs of a creature
    built from balls and capsules. hh.fuse melts them, and only the model knows whether they are one skin.
    Left out: boxes, slabs and whatever has sharp edges (hard things are made of separate pieces), parts that
    are said to be of metal, wood, stone, ceramic or glass, parts in different colours (two things, whose
    border is meant to show), specks, and whatever went through hh.fuse already (melting it again blurs what
    was sculpted into it).
    """
    def skin(o: dict) -> str | None:
        mats = o.get("materials") or []
        return mats[0].get("hex") if mats else None

    def hard(o: dict) -> bool:
        return str((o.get("materials") or [{}])[0].get("finish") or "").lower() in JOIN_HARD

    largest = max((max(o["size"]) for o in objs), default=0.0)
    round_ = {o["name"]: o for o in objs
              if o.get("shading") == "smooth" and not boxy(o) and not hard(o) and not o.get("fused")
              and skin(o) and max(o["size"]) >= 0.04 * largest}
    parent = {n: n for n in round_}
    partners = {n: 0 for n in round_}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p in pairs:
        a, b = p.get("a"), p.get("b")
        if p.get("kind") == "intersects" and a in round_ and b in round_ \
                and _hex_gap(skin(round_[a]), skin(round_[b])) <= JOIN_COLOUR:
            parent[find(a)] = find(b)
            partners[a] += 1
            partners[b] += 1
    groups: dict[str, list[str]] = {}
    for n in round_:
        groups.setdefault(find(n), []).append(n)

    def volume(n: str) -> float:
        x, y, z = round_[n]["size"]
        return x * y * z

    found = []
    for g in groups.values():
        if len(g) > 1:
            hub = max(g, key=lambda n: (n in ("body", "torso"), partners[n], volume(n)))
            found.append([hub] + sorted((n for n in g if n != hub), key=lambda n: -volume(n)))
    found.sort(key=lambda g: -sum(volume(n) for n in g))
    return [{"parts": g, "name": g[0]} for g in found]


def analyze(raw: dict, blueprint: dict | None = None, style: Any = None, prev: dict | None = None) -> dict:
    """Derive issues and a text report from the raw facts measured in Blender."""
    objs: list[dict] = raw.get("objects") or []
    if raw.get("empty") or not objs:
        return {"empty": True, "issues": [{"code": "empty", "level": "warn", "text": "The scene is empty.", "objects": []}],
                "text": "SPATIAL REPORT\nThe scene is empty - no model objects exist yet.", "summary": {"objects": 0, "tris": 0},
                "diff": _diff(prev, raw), "blocking": ["The scene is empty."], "touches": {}}

    by_name = {o["name"]: o for o in objs}
    tol = float(raw.get("tolerance") or 1e-4)
    bounds = raw["bounds"]
    size = bounds["size"]
    diag = math.sqrt(sum(s * s for s in size)) or 1.0
    d = _digits(max(size))
    issues: list[dict] = []

    # ---- connectivity
    parent = {o["name"]: o["name"] for o in objs}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    touches: dict[str, list[str]] = {o["name"]: [] for o in objs}
    gaps: dict[tuple[str, str], float] = {}
    hidden: list[tuple[str, str]] = []
    sits_on: dict[str, dict] = {}          # small part -> {host, out, held, ratio}: it lies on / in a bigger part
    for p in raw.get("pairs") or []:
        a, b = p["a"], p["b"]
        if a not in by_name or b not in by_name:
            continue
        gaps[(a, b)] = gaps[(b, a)] = float(p["gap"])
        if p.get("small") in (a, b) and p.get("out") is not None:
            small = by_name[p["small"]]
            host = b if p["small"] == a else a
            dims = sorted(small["size"], reverse=True)
            footprint = math.sqrt(max(dims[0] * dims[1], 1e-12))
            entry = {"part": small["name"], "host": host, "out": float(p["out"]), "held": float(p.get("held") or 0.0),
                     "ratio": float(p["out"]) / footprint}
            if small["name"] not in sits_on or entry["held"] > sits_on[small["name"]]["held"]:
                sits_on[small["name"]] = entry
        if p["kind"] in _CONNECT:
            parent[find(a)] = find(b)
            touches[a].append(b)
            touches[b].append(a)
        if p["kind"] == "a_inside_b":
            hidden.append((a, b))
        elif p["kind"] == "b_inside_a":
            hidden.append((b, a))

    groups: dict[str, list[dict]] = {}
    for o in objs:
        groups.setdefault(find(o["name"]), []).append(o)
    comps = list(groups.values())

    def volume(group: list[dict]) -> float:
        return sum(max(o["size"][0], tol) * max(o["size"][1], tol) * max(o["size"][2], tol) for o in group)

    main = max(comps, key=volume)
    ground_z = bounds["min"][2]
    grounded = {o["name"] for o in objs if o["min"][2] <= ground_z + tol}

    # ---- floating groups
    for comp in comps:
        if comp is main or any(o["name"] in grounded for o in comp):
            continue
        names = [o["name"] for o in comp]
        others = [o for o in objs if o["name"] not in names]
        best = None
        for a in comp:
            for b in others:
                g = gaps.get((a["name"], b["name"]))
                if g is None:
                    g = _box_gap(a, b)
                if best is None or g < best[0]:
                    best = (g, a, b)
        gap, a, b = best if best else (0.0, comp[0], main[0])
        cmin, cmax = _union(comp)
        rel = _relative(cmin, cmax, b["min"], b["max"])
        label = f"'{names[0]}'" if len(names) == 1 else "the group " + ", ".join(f"'{n}'" for n in names[:5]) + ("..." if len(names) > 5 else "")
        where = f"{fnum(gap, d)} m {rel[0]} '{b['name']}'" if rel else f"{fnum(gap, d)} m away from '{b['name']}'"
        target = repr(names[0]) if len(names) == 1 else "[" + ", ".join(repr(n) for n in names[:8]) + "]"
        fix = (f"hh.place_on({target}, '{b['name']}', '{rel[1]}', align='keep')" if rel
               else f"hh.stick({target}, '{b['name']}', direction)")
        issues.append({"code": "floating", "level": "warn", "objects": names,
                       "text": f"FLOATING: {label} touches nothing and is not on the ground: {where}. Fix e.g. {fix}"})

    # ---- hidden parts
    for inner, outer in hidden:
        issues.append({"code": "hidden", "level": "warn", "objects": [inner, outer],
                       "text": f"HIDDEN: '{inner}' is completely inside '{outer}' and cannot be seen. "
                               f"Move it to the surface, e.g. hh.stick('{inner}', '{outer}', direction)."})

    # ---- a part that lies over the end of a limb instead of going on from it
    for k, e in enumerate(overlapped_ends(raw.get("ends") or [], by_name, touches)):
        part, bar = e["part"], e["bar"]
        fact = (f"'{part}' lies over the end of '{bar}' instead of going on from it: it covers the last "
                f"{fnum(float(e['depth']), d)} m of '{bar}', whose round end sticks out of it. If it continues "
                f"'{bar}' (a hand on an arm, a foot on a leg), it has to begin where '{bar}' ends."
                if k == 0 else f"the same holds for '{part}' at the end of '{bar}'.")
        issues.append({"code": "attachment", "level": "warn", "objects": [part, bar],
                       "text": f"ATTACHMENT: {fact} Fix e.g. hh.stick('{part}', '{bar}', 'tip')"})

    # ---- duplicates
    seen_dupes: set[frozenset] = set()
    for i, a in enumerate(objs):
        for b in objs[i + 1:]:
            if all(abs(a["center"][k] - b["center"][k]) <= tol and abs(a["size"][k] - b["size"][k]) <= 2 * tol for k in range(3)):
                key = frozenset((a["name"], b["name"]))
                if key not in seen_dupes:
                    seen_dupes.add(key)
                    issues.append({"code": "duplicate", "level": "warn", "objects": [a["name"], b["name"]],
                                   "text": f"DUPLICATE: '{a['name']}' and '{b['name']}' occupy the same place with the "
                                           f"same size. Delete one: hh.delete('{b['name']}')."})

    # ---- ground
    if ground_z > max(tol, 0.01 * max(size[2], 1e-6)):
        issues.append({"code": "ground", "level": "warn", "objects": [],
                       "text": f"GROUND: the lowest point is z={fnum(ground_z, d)}; the model hovers above the ground. hh.ground() fixes it."})
    elif ground_z < -max(tol, 0.01 * max(size[2], 1e-6)):
        issues.append({"code": "ground", "level": "warn", "objects": [],
                       "text": f"GROUND: the model extends {fnum(-ground_z, d)} m below the ground plane z=0. hh.ground() fixes it."})

    # ---- degenerate / unpainted
    empty_objs = [o["name"] for o in objs if o.get("type") == "MESH" and o.get("tris", 0) == 0]
    if empty_objs:
        issues.append({"code": "degenerate", "level": "warn", "objects": empty_objs,
                       "text": "EMPTY GEOMETRY: " + ", ".join(f"'{n}'" for n in empty_objs[:8]) + " have no faces (a boolean may have removed everything)."})
    unpainted = [o["name"] for o in objs if not o.get("materials")]
    if unpainted:
        issues.append({"code": "unpainted", "level": "info", "objects": unpainted,
                       "text": "NO COLOUR yet: " + ", ".join(unpainted[:12]) + (" ..." if len(unpainted) > 12 else "")
                               + ". Use hh.paint(obj, '#RRGGBB')."})

    # ---- symmetry
    sym_text = None
    want_sym = bool(blueprint and blueprint.get("symmetry") == "x")
    st = max(3 * tol, 0.015 * diag)
    paired, centred, unpaired = 0, 0, []
    for o in objs:
        c = o["center"]
        if abs(c[0]) <= st:
            centred += 1
            continue
        partner = any(
            p is not o and abs(p["center"][0] + c[0]) <= st and abs(p["center"][1] - c[1]) <= st
            and abs(p["center"][2] - c[2]) <= st and all(abs(p["size"][k] - o["size"][k]) <= 2 * st for k in range(3))
            for p in objs)
        if partner:
            paired += 1
        else:
            unpaired.append(o)
    if want_sym or (blueprint is None and paired >= 2):
        sym_text = f"SYMMETRY (left/right about x=0): {paired // 2} mirrored pairs, {centred} centred"
        if unpaired:
            sym_text += "; no mirror partner: " + ", ".join(f"{o['name']} (x={fnum(o['center'][0], d)})" for o in unpaired[:8])
            if want_sym:
                issues.append({"code": "asymmetric", "level": "info", "quiet": True,
                               "objects": [o["name"] for o in unpaired],
                               "text": "No mirror partner: " + ", ".join(f"'{o['name']}'" for o in unpaired[:8])})
                sym_text += ". The subject is left/right symmetric - use hh.mirror(obj) if these should be paired."

    # ---- blueprint progress
    bp_lines: list[str] = []
    missing: list[str] = []
    flush: dict[str, list[str]] = {}
    if blueprint and blueprint.get("parts"):
        norm_objs = {o["name"]: _norm(o["name"]) for o in objs}
        # parts that were melted into another object (hh.join / hh.fuse) still count as built
        absorbed = {_norm(name): o["name"] for o in objs for name in o.get("merged") or []}
        deviations = []
        built = 0
        fused: dict[str, list[str]] = {}
        ref = max(blueprint["dimensions"]) or 1.0
        painted = [(o["name"], a) for o in objs for a in o.get("areas") or []]

        def objects_named(pn: str) -> list[dict]:
            exact = [by_name[n] for n, k in norm_objs.items() if k == pn]
            return exact or [by_name[n] for n, k in norm_objs.items() if pn and k.startswith(pn)]

        # colour patches that were painted without their name are recognised by their position
        patches = [p for p in blueprint["parts"] if p.get("shape") == PATCH]
        known = [(p, absorbed[_norm(p["name"])]) for p in patches if _norm(p["name"]) in absorbed]
        unnamed = [p for p in patches if _norm(p["name"]) not in absorbed and not objects_named(_norm(p["name"]))]
        by_position = match_patches(unnamed, known, painted, ref) if painted else {}
        for part in blueprint["parts"]:
            pn = _norm(part["name"])
            match = objects_named(pn)
            if part.get("shape") == PATCH:
                host = absorbed.get(pn) or (by_position.get(part["name"]) if not match else None)
                if host:
                    built += 1
                    flush.setdefault(host, []).append(part["name"])
                elif match:
                    built += 1
                    for m in match:
                        info = sits_on.get(m["name"])
                        on = info["host"] if info else (part.get("on") or "the part it lies on")
                        out = f" and sticks out {fnum(info['out'], d + 1)} m" if info and info["out"] > 0 else ""
                        issues.append({"code": "patch_solid", "level": "info", "objects": [m["name"]],
                                       "text": f"FLUSH: '{m['name']}' is a colour patch in your blueprint, but it is a "
                                               f"separate solid{out}. hh.inlay('{m['name']}', '{on}') turns it into a "
                                               "flush colour area of that surface."})
                else:
                    missing.append(part["name"])
                continue
            if not match:
                host = absorbed.get(pn) or next((h for k, h in absorbed.items() if pn and k.startswith(pn)), None)
                if host:
                    built += 1
                    fused.setdefault(host, []).append(part["name"])
                else:
                    missing.append(part["name"])
                continue
            built += 1
            mn, mx = _union(match)
            asize = [mx[i] - mn[i] for i in range(3)]
            acen = [(mx[i] + mn[i]) / 2 for i in range(3)]
            pmin, pmax = part_extent(part)
            psize = [pmax[i] - pmin[i] for i in range(3)]
            worst = None
            for i, axis in enumerate(("width (X)", "depth (Y)", "height (Z)")):
                rel = (asize[i] - psize[i]) / max(psize[i], 1e-6)
                if abs(rel) > 0.3 and abs(asize[i] - psize[i]) > 0.04 * ref and (worst is None or abs(rel) > abs(worst[0])):
                    worst = (rel, axis, asize[i], psize[i])
            if worst:
                deviations.append((abs(worst[0]), f"{part['name']} {worst[1]} is {fnum(worst[2], d)} vs planned "
                                                  f"{fnum(worst[3], d)} ({worst[0] * 100:+.0f}%)"))
            off = math.sqrt(sum((acen[i] - part["center"][i]) ** 2 for i in range(3)))
            if off > 0.12 * ref:
                deviations.append((off / ref, f"{part['name']} centre is {fnum(off, d)} m from its planned position "
                                              f"{fvec(part['center'], d)}"))
        total = len(blueprint["parts"])
        line = f"BLUEPRINT: {built}/{total} planned parts built"
        if missing:
            line += "; not built yet: " + ", ".join(missing[:14]) + (" ..." if len(missing) > 14 else "")
        bp_lines.append(line)
        for host, names in list(fused.items())[:4]:
            bp_lines.append(f"  melted into '{host}': " + ", ".join(names[:12]) + (" ..." if len(names) > 12 else ""))
        for host, names in list(flush.items())[:6]:
            bp_lines.append(f"  flush colour patches on '{host}': " + ", ".join(names[:12]) + (" ..." if len(names) > 12 else ""))
        if deviations:
            deviations.sort(reverse=True)
            bp_lines.append("  differs from plan: " + "; ".join(t for _, t in deviations[:5]))
        if missing:
            issues.append({"code": "missing_parts", "level": "info", "quiet": True, "objects": missing,
                           "text": "Planned parts not built yet: " + ", ".join(missing[:14]) + (" ..." if len(missing) > 14 else "")})

    # ---- style lint
    style_line = None
    tris = raw["counts"]["tris"]
    if style is not None:
        budget = int(getattr(style, "tri_budget", 0) or 0)
        label = getattr(style, "label", "style")
        style_line = f"STYLE ({label}): {tris:,} / {budget:,} triangles"
        if budget and tris > budget:
            heavy = sorted(objs, key=lambda o: -o.get("tris", 0))[:3]
            style_line += " - OVER BUDGET"
            issues.append({"code": "budget", "level": "warn", "objects": [o["name"] for o in heavy],
                           "text": f"TRIANGLE BUDGET: {tris:,} triangles exceeds the {label} budget of {budget:,}. Heaviest: "
                                   + ", ".join(f"{o['name']} ({o['tris']:,})" for o in heavy)
                                   + ". Lower segment counts or use hh.decimate."})
        if getattr(style, "lint", {}).get("flat_only"):
            smooth = [o["name"] for o in objs if o.get("shading") in ("smooth", "auto") and o.get("tris", 0) > 0]
            if smooth:
                issues.append({"code": "shading", "level": "info", "objects": smooth,
                               "text": f"SHADING: {', '.join(smooth[:10])} are smooth-shaded but {label} needs flat facets. "
                                       "Use hh.shade(obj, 'flat')."})

    # ---- assemble text
    diff = _diff(prev, raw)
    lines = [
        "SPATIAL REPORT  (metres; +X right, +Y back, +Z up; ground z=0)",
        f"MODEL: {len(objs)} objects, {tris:,} triangles | size W {fnum(size[0], d)} x D {fnum(size[1], d)} x H {fnum(size[2], d)} | "
        f"X[{fnum(bounds['min'][0], d)}, {fnum(bounds['max'][0], d)}] Y[{fnum(bounds['min'][1], d)}, {fnum(bounds['max'][1], d)}] "
        f"Z[{fnum(bounds['min'][2], d)}, {fnum(bounds['max'][2], d)}]",
        "OBJECTS  [id] name: centre, size, triangles, colour" + (", touches" if len(objs) <= 30 else ""),
    ]
    shown = objs if len(objs) <= 60 else sorted(objs, key=lambda o: -max(o["size"]))[:45]
    for o in sorted(shown, key=lambda o: o.get("id", 0)):
        mats = o.get("materials") or []
        col = _colours(mats)
        line = f" [{o.get('id', '?')}] {o['name']}: c{fvec(o['center'], d)} s{fvec(o['size'], d)} {o.get('tris', 0)}t {col}"
        if len(objs) <= 30:
            t = touches.get(o["name"]) or []
            line += (" | touches " + ", ".join(t[:6]) + ("..." if len(t) > 6 else "")) if t else " | touches nothing"
        lines.append(line)
        areas = o.get("areas") or []
        if areas:
            def area_text(a: dict) -> str:
                big, small = sorted(a["size"], reverse=True)[:2]
                return f"{a['hex']} at {fvec(a['center'], d)} {fnum(big, d)} x {fnum(small, d)}"
            lines.append("      flush colour areas: " + "; ".join(area_text(a) for a in areas[:4])
                         + (f"; +{len(areas) - 4} more" if len(areas) > 4 else ""))
    if len(shown) < len(objs):
        lines.append(f" ... and {len(objs) - len(shown)} smaller objects")
    real = [i for i in issues if i["level"] != "info"]
    infos = [i for i in issues if i["level"] == "info" and not i.get("quiet")]
    if real:
        lines.append("ISSUES TO FIX:")
        lines += [f" ! {i['text']}" for i in real]
    else:
        lines.append("ISSUES: none detected (nothing floating, hidden or off the ground).")
    if infos:
        lines.append("NOTES:")
        lines += [f" - {i['text']}" for i in infos]
    if sym_text:
        lines.append(sym_text)
    lines += bp_lines
    if style_line:
        lines.append(style_line)
    if diff["text"]:
        lines.append("CHANGES this step: " + diff["text"])

    blocking = [i["text"] for i in issues if i["code"] in ("floating", "ground", "degenerate", "duplicate", "attachment")]
    # small parts that lie shallowly on a bigger one, in another colour: they may be colour markings that should
    # be flush (the model is asked about them in the detail pass - only it knows what they are)
    def marking(e: dict) -> bool:
        part, host = by_name[e["part"]], by_name[e["host"]]
        own = {m.get("hex") for m in part.get("materials") or []}
        return (0 < e["ratio"] <= 0.5 and bool(own) and not own & {m.get("hex") for m in host.get("materials") or []}
                and not _RAISED.search(part["name"]))
    stuck = sorted((e for e in sits_on.values() if marking(e)), key=lambda e: e["ratio"])
    return {
        "empty": False, "issues": issues, "text": "\n".join(lines), "diff": diff, "blocking": blocking,
        "missing": missing, "touches": touches, "stuck_on": stuck[:12],
        "joins": open_joins(objs, raw.get("pairs") or []),
        "areas": sum(len(o.get("areas") or []) for o in objs),
        "summary": {"objects": len(objs), "tris": tris, "size": size, "bounds": bounds,
                    "materials": raw["counts"].get("materials", 0),
                    "warnings": len(real), "notes": len(infos)},
    }


def _colours(mats: list[dict]) -> str:
    """The colours of an object for its line of the report, each with the finish that belongs to it.

    One colour reads "#9B6B4A fur". With several - a body with colour areas - the finish stands in brackets right
    behind ITS colour: "#FFD9AC (skin) + #FFB78B + #96544F (plastic)". Written "#FFD9AC skin+#FFB78B+#96544F
    plastic" the last word was taken for the finish of the whole object, and a model spent six steps trying to
    turn a body that already was skin from "plastic" into skin.
    A generated texture reads "texture 'frog_skin' (average #6B8A24)".
    """
    if not mats:
        return "unpainted"

    def colour(m: dict) -> str:
        # a generated texture goes by its name, as the model uses it; its average colour only says how it reads
        return f"texture '{m['texture']}' (average {m['hex']})" if m.get("texture") else m["hex"]

    if len(mats) == 1:
        return colour(mats[0]) + (f" {mats[0]['finish']}" if mats[0].get("finish") else "")
    return " + ".join(colour(m) + (f" ({m['finish']})" if m.get("finish") else "") for m in mats[:3])


def _diff(prev: dict | None, cur: dict) -> dict:
    """What changed between two raw reports, by object name."""
    old = {o["name"]: o for o in (prev or {}).get("objects") or []}
    new = {o["name"]: o for o in cur.get("objects") or []}
    tol = float(cur.get("tolerance") or 1e-4)
    added = [n for n in new if n not in old]
    removed = [n for n in old if n not in new]
    changed = []
    touched = list(added)             # the parts this step placed or sized: new, moved or resized (painting a
                                      # colour area re-cuts the faces of a part, but leaves it where it is)
    for n, o in new.items():
        p = old.get(n)
        if p is None:
            continue
        moved = any(abs(o["center"][i] - p["center"][i]) > tol for i in range(3))
        resized = any(abs(o["size"][i] - p["size"][i]) > tol for i in range(3))
        recol = [m["hex"] for m in o.get("materials") or []] != [m["hex"] for m in p.get("materials") or []]
        if moved or resized or recol or o.get("tris") != p.get("tris"):
            what = [w for w, f in (("moved", moved), ("resized", resized), ("recoloured", recol)) if f] or ["reshaped"]
            changed.append(f"{n} ({'/'.join(what)})")
            if moved or resized:
                touched.append(n)
    parts = []
    if added:
        parts.append("+ " + ", ".join(added[:14]) + (" ..." if len(added) > 14 else ""))
    if changed:
        parts.append("~ " + ", ".join(changed[:10]) + (" ..." if len(changed) > 10 else ""))
    if removed:
        parts.append("- removed " + ", ".join(removed[:14]) + (" ..." if len(removed) > 14 else ""))
    return {"added": added, "removed": removed, "changed": changed, "touched": touched, "text": "; ".join(parts)}
