"""hh - spatial modeling helpers for LLM-written Blender code.

Runs inside Blender (4.2+).  Design rules:

* WYSIWYG - helpers bake their result into real mesh data immediately (no
  pending modifier stacks), so what the spatial report measures is what exists.
* World space - positions, sizes and directions are world-space metres;
  rotations are degrees.
* Relations over numbers - anchors, `place_on`, `stick`, `limb(start, end)`
  and `mirror` let the caller describe *where things are relative to each
  other* instead of doing transform arithmetic.
* Creating an object with an existing name REPLACES the old one, so a part can
  be fixed by simply re-creating it.
* Never depends on UI context, so it behaves the same with `--background`.
"""
from __future__ import annotations

import difflib
import math
import os
import re

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

HARNESS_PREFIX = "_HH_"
MODEL_TYPES = {"MESH", "CURVE", "SURFACE", "FONT", "META"}

DEFAULT_STYLE = {
    "name": "stylized",
    "segments": 24,          # radial segments: cylinders, cones, lathes, torus major
    "sphere": "uv",          # "uv" | "ico"
    "sphere_segments": 24,   # uv sphere: around (rings = half)
    "ico_subdiv": 2,
    "shade": "auto",         # "smooth" | "flat" | "auto" (smooth with sharp creases)
    "auto_angle": 35.0,
    "bevel": 0.05,           # default bevel width as a fraction of the smallest dimension
    "bevel_segments": 3,
    "roughness": 0.55,
    "tube_sides": 12,        # pipes and limbs
    "curve_res": 8,          # smoothing resolution for pipes / smooth outlines
    "round_caps": True,      # limbs get round ends
    "fuse_res": 80,          # hh.fuse: voxels across the largest dimension ...
    "fuse_max": 260,         # ... and the finest it may ever get, whatever `detail` asks for
}

_state = {"style": dict(DEFAULT_STYLE), "blueprint": None, "notes": []}


class HHError(Exception):
    """Raised for invalid helper usage; the message is written for the model to act on."""


# --------------------------------------------------------------------------- state

def _configure(style=None, blueprint=None):
    st = dict(DEFAULT_STYLE)
    st.update(style or {})
    _state["style"] = st
    _state["blueprint"] = blueprint
    _state["notes"] = []


def _begin_step():
    """Called by the worker before a step runs."""
    import hh_sculpt
    hh_sculpt.begin_step()


def _take_notes():
    notes = _state["notes"]
    _state["notes"] = []
    return notes


def _note(msg):
    if msg not in _state["notes"] and len(_state["notes"]) < 40:
        _state["notes"].append(msg)


def style():
    """The active style preset (dict)."""
    return dict(_state["style"])


def blueprint():
    """The accepted spatial blueprint (dict) or None."""
    return _state["blueprint"]


def help():
    """Print the API reference."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hh_api.md")
    with open(path, "r", encoding="utf-8") as fh:
        print(fh.read())


def _sync():
    bpy.context.view_layer.update()


# --------------------------------------------------------------------------- argument handling

_ALIASES = {
    "at": ("at", "location", "loc", "pos", "position", "center", "centre"),
    "anchor": ("anchor", "origin"),
    "rot": ("rot", "rotation", "rotation_deg", "rot_deg", "rotate", "euler"),
    "color": ("color", "colour", "col", "hex"),
    "material": ("material", "mat"),
    "shade": ("shade", "shading"),
    "roughness": ("roughness", "rough"),
    "metallic": ("metallic", "metal", "metalness"),
    "emission": ("emission", "emissive", "glow"),
    "emission_strength": ("emission_strength", "glow_strength"),
    "alpha": ("alpha", "opacity"),
    "transmission": ("transmission", "glass"),
    "bevel": ("bevel", "rounding", "bevel_width", "round"),
    "bevel_segments": ("bevel_segments", "bevel_segs"),
    "segments": ("segments", "sides", "resolution", "res", "vertices", "verts"),
    "size": ("size", "dimensions", "dims", "dim"),
    "radius": ("radius", "r"),
    "diameter": ("diameter", "d"),
    "height": ("height", "h", "depth", "length"),
    "radius_top": ("radius_top", "top_radius", "radius2", "r2", "r_top"),
    "radius_bottom": ("radius_bottom", "bottom_radius", "radius1", "r1", "r_bottom"),
    "radius_end": ("radius_end", "end_radius", "radius2", "r2", "r1"),
    "parent": ("parent",),
    "axis": ("axis", "direction", "along"),
}
_PAINT_KEYS = ("color", "material", "roughness", "metallic", "emission", "emission_strength", "alpha", "transmission",
               "finish")
_MISSING = object()


def _pop(kw, key, default=None):
    for alias in _ALIASES.get(key, (key,)):
        if alias in kw:
            return kw.pop(alias)
    return default


def _done(kw, fn):
    if kw:
        raise HHError(f"hh.{fn}() got unknown argument(s): {', '.join(sorted(kw))}. Call hh.help() for the API.")


def _f(x, what="value"):
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise HHError(f"{what} must be a number, got {x!r}") from None
    if not math.isfinite(v):
        raise HHError(f"{what} must be finite, got {x!r}")
    return v


def _vec3(v, what="vector"):
    if isinstance(v, Bounds):
        return v.center
    if isinstance(v, str) or v is None:
        raise HHError(f"{what} must be 3 numbers (x, y, z), got {v!r}")
    try:
        seq = tuple(v)
    except TypeError:
        raise HHError(f"{what} must be 3 numbers (x, y, z), got {v!r}") from None
    if len(seq) == 2:
        seq = (seq[0], seq[1], 0.0)
    if len(seq) != 3:
        raise HHError(f"{what} must be 3 numbers (x, y, z), got {v!r}")
    return Vector((_f(seq[0], what), _f(seq[1], what), _f(seq[2], what)))


def _size3(v, default=(1.0, 1.0, 1.0), what="size"):
    if v is None:
        v = default
    if isinstance(v, (int, float)):
        v = (v, v, v)
    vec = _vec3(v, what)
    out = []
    for c in vec:
        c = abs(c)
        if c < 1e-6:
            c = 1e-6
        out.append(c)
    return Vector(out)


def _rot3(v):
    if isinstance(v, (int, float)):
        v = (0.0, 0.0, v)
    r = _vec3(v, "rot")
    return Euler((math.radians(r.x), math.radians(r.y), math.radians(r.z)), "XYZ")


_DIR = {
    "center": (0, 0, 0), "centre": (0, 0, 0), "middle": (0, 0, 0), "mid": (0, 0, 0),
    "top": (0, 0, 1), "up": (0, 0, 1), "above": (0, 0, 1),
    "bottom": (0, 0, -1), "base": (0, 0, -1), "down": (0, 0, -1), "below": (0, 0, -1),
    "front": (0, -1, 0), "back": (0, 1, 0), "rear": (0, 1, 0), "behind": (0, 1, 0),
    "left": (-1, 0, 0), "right": (1, 0, 0),
    "+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0), "-y": (0, -1, 0), "+z": (0, 0, 1), "-z": (0, 0, -1),
    "x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1),
}
_TOKEN = re.compile(r"[+-]?[xyz](?![a-z])|[a-z]+")


def _direction(spec, what="direction"):
    """Parse 'top', '-y', 'top-front', (x, y, z) ... into a Vector (not normalised)."""
    if isinstance(spec, str):
        s = spec.strip().lower()
        if s in _DIR:
            return Vector(_DIR[s])
        tokens = _TOKEN.findall(s)
        if not tokens or any(t not in _DIR for t in tokens):
            raise HHError(
                f"Unknown {what} {spec!r}. Use 'top', 'bottom', 'front' (-Y), 'back' (+Y), 'left' (-X), 'right' (+X), "
                "'+x', '-z', a combination like 'top-front', or a vector (x, y, z)."
            )
        v = Vector((0.0, 0.0, 0.0))
        for t in tokens:
            v += Vector(_DIR[t])
        return Vector([max(-1.0, min(1.0, c)) for c in v])
    return _vec3(spec, what)


def _anchor(spec):
    if spec is None:
        return Vector((0.0, 0.0, 0.0))
    v = _direction(spec, "anchor")
    return Vector([max(-1.0, min(1.0, c)) for c in v])


def _side(spec):
    v = _direction(spec, "side")
    idx = max(range(3), key=lambda i: abs(v[i]))
    if abs(v[idx]) < 1e-9:
        raise HHError(f"side {spec!r} must be one of 'top', 'bottom', 'front', 'back', 'left', 'right', '+x', '-x', '+y', '-y'.")
    return idx, (1.0 if v[idx] > 0 else -1.0)


def _axis_index(axis):
    if isinstance(axis, str):
        a = axis.strip().lower().lstrip("+-")
        if a in ("x", "y", "z"):
            return "xyz".index(a)
    v = _direction(axis, "axis")
    return max(range(3), key=lambda i: abs(v[i]))


# --------------------------------------------------------------------------- colours

_NAMED = {
    "white": "#FFFFFF", "black": "#000000", "gray": "#808080", "grey": "#808080", "lightgray": "#D3D3D3",
    "lightgrey": "#D3D3D3", "darkgray": "#404040", "darkgrey": "#404040", "silver": "#C0C0C0",
    "red": "#D62828", "darkred": "#8B0000", "orange": "#F77F00", "yellow": "#FFD60A", "gold": "#D4AF37",
    "green": "#2A9D3F", "darkgreen": "#14532D", "lime": "#84CC16", "olive": "#6B7A2A", "teal": "#0D9488",
    "cyan": "#22D3EE", "blue": "#1D4ED8", "navy": "#1E2A5A", "skyblue": "#7CC4F4", "lightblue": "#A5D8FF",
    "purple": "#7E3FBF", "violet": "#8B5CF6", "magenta": "#D946EF", "pink": "#F4A6C0", "hotpink": "#EC4899",
    "brown": "#7B4A22", "tan": "#D2B48C", "beige": "#E8DCC0", "cream": "#FFF4D6", "ivory": "#FFFFF0",
    "maroon": "#7A1F2B", "coral": "#FF7F50", "salmon": "#FA8072", "turquoise": "#40E0D0", "khaki": "#C3B091",
    "skin": "#E8B796", "wood": "#9C6B3F", "steel": "#8A9099", "copper": "#B87333",
}


def _rgb(color):
    """Any colour spec -> sRGB floats (r, g, b) in 0..1."""
    if isinstance(color, str):
        s = color.strip()
        if not s.startswith("#"):
            import hh_texture
            grey = hh_texture.stand_in(s)         # a texture that was asked for with this step and could not be made
            if grey:
                s = grey
        key = s.lower().replace(" ", "").replace("_", "")
        if key in _NAMED:
            s = _NAMED[key]
        s = s.lstrip("#")
        if len(s) == 3 and all(c in "0123456789abcdefABCDEF" for c in s):
            s = "".join(c * 2 for c in s)
        if len(s) in (6, 8) and all(c in "0123456789abcdefABCDEF" for c in s):
            return tuple(int(s[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
        raise HHError(f"Unknown colour {color!r}. Use '#RRGGBB', a basic colour name, or (r, g, b) floats in 0..1."
                      + _texture_hint(color))
    try:
        seq = [float(c) for c in tuple(color)[:3]]
    except (TypeError, ValueError):
        raise HHError(f"Unknown colour {color!r}. Use '#RRGGBB' or (r, g, b) floats in 0..1.") from None
    if len(seq) != 3:
        raise HHError(f"Colour needs 3 components, got {color!r}")
    if max(seq) > 1.0:
        seq = [c / 255.0 for c in seq]
    return tuple(max(0.0, min(1.0, c)) for c in seq)


def _to_linear(c):
    return tuple((v / 12.92) if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in c)


def _to_srgb(c):
    return tuple(max(0.0, min(1.0, (v * 12.92) if v <= 0.0031308 else (1.055 * (v ** (1 / 2.4)) - 0.055))) for v in c)


def _hex(srgb):
    return "#" + "".join(f"{int(round(max(0.0, min(1.0, v)) * 255)):02X}" for v in srgb[:3])


# --------------------------------------------------------------------------- object access

def _alive(o):
    try:
        o.name
        return True
    except ReferenceError:
        return False


STUDIO = "HH_Studio"                # the collection with the camera, lights and backdrop of the final render


def _model_objects():
    studio = bpy.data.collections.get(STUDIO)
    extras = set(studio.objects) if studio is not None else ()          # the backdrop is a mesh, but not the model
    return [
        o for o in bpy.context.scene.objects
        if o.type in MODEL_TYPES and not o.name.startswith(HARNESS_PREFIX) and not o.hide_render and o not in extras
    ]


def _not_numbers():
    """The objects of the model with coordinates that are no numbers - NaN or infinite:
    [(name, how many of its vertices, of how many, whether its own placement is in order)].

    One 0/0 in a step's own arithmetic, written back into a mesh, is enough. The part then has no size and no place,
    every measurement of the scene carries the NaN on, and rendering it can take Blender down."""
    found = []
    for o in _model_objects():
        bad = total = 0
        if o.type == "MESH" and o.data is not None and len(o.data.vertices):
            co = np.empty(len(o.data.vertices) * 3, dtype=np.float32)
            o.data.vertices.foreach_get("co", co)
            total = len(co) // 3
            bad = int((~np.isfinite(co)).reshape(-1, 3).any(axis=1).sum())
        try:
            placed = bool(np.isfinite(np.array(o.matrix_world, dtype=np.float64)).all())
        except Exception:
            placed = True
        if bad or not placed:
            found.append((o.name, bad, total, placed))
    return found


class _Name(str):
    """The name of an object, forgiving when it is taken for the object itself: `for o in hh.objects(): o.name`
    works, and any other attribute says what to write instead of "'str' object has no attribute"."""
    __slots__ = ()

    @property
    def name(self):
        return str(self)

    def __getattr__(self, attr):
        if attr.startswith("__"):
            raise AttributeError(attr)
        raise AttributeError(f"hh.objects() gives NAMES, not objects. For the Blender object write "
                             f"hh.obj({str(self)!r}).{attr}")


def objects():
    """Names of all model objects in the scene."""
    return [_Name(o.name) for o in _model_objects()]


def obj(ref):
    """Get an object by name (variables do not survive between steps - fetch by name)."""
    if isinstance(ref, bpy.types.Object):
        if not _alive(ref):
            raise HHError("That object was deleted or replaced. Fetch it again with hh.obj('name').")
        return ref
    if isinstance(ref, str):
        o = bpy.data.objects.get(ref)
        if o is not None:
            return o
        names = [x.name for x in bpy.data.objects if not x.name.startswith(HARNESS_PREFIX)]
        lowered = {n.lower(): n for n in names}
        if ref.lower() in lowered:
            return bpy.data.objects[lowered[ref.lower()]]
        close = difflib.get_close_matches(ref, names, n=3, cutoff=0.5)
        hint = f" Did you mean {', '.join(repr(c) for c in close)}?" if close else ""
        listing = ", ".join(names[:40]) or "(scene is empty)"
        raise HHError(f"No object named {ref!r}.{hint} Objects in scene: {listing}")
    raise HHError(f"Expected an object or object name, got {type(ref).__name__}: {ref!r}")


def exists(name):
    """True if an object with this name exists."""
    return bpy.data.objects.get(str(name)) is not None


def _objs(target):
    """Normalise None / name / object / nested list into a list of objects."""
    if target is None:
        return _model_objects()
    if isinstance(target, (str, bpy.types.Object)):
        return [obj(target)]
    try:
        items = list(target)
    except TypeError:
        raise HHError(f"Expected an object, a name or a list of them, got {target!r}") from None
    out = []
    for item in items:
        for o in _objs(item) if item is not None else []:
            if o not in out:
                out.append(o)
    return out


def _roots(objs):
    s = set(objs)
    out = []
    for o in objs:
        p = o.parent
        inside = False
        while p is not None:
            if p in s:
                inside = True
                break
            p = p.parent
        if not inside:
            out.append(o)
    return out


def _coords(o):
    """World-space vertex coordinates (n, 3) of the evaluated object."""
    dg = bpy.context.evaluated_depsgraph_get()
    ev = o.evaluated_get(dg)
    mat = np.array(ev.matrix_world, dtype=np.float64)
    me = None
    try:
        me = ev.to_mesh()
    except Exception:
        me = None
    try:
        if me is not None and len(me.vertices):
            co = np.empty(len(me.vertices) * 3, dtype=np.float32)
            me.vertices.foreach_get("co", co)
            pts = co.reshape(-1, 3).astype(np.float64)
        else:
            pts = np.array([tuple(c) for c in ev.bound_box], dtype=np.float64)
    finally:
        if me is not None:
            ev.to_mesh_clear()
    return pts @ mat[:3, :3].T + mat[:3, 3]


class Bounds:
    """World-space axis-aligned bounding box."""

    __slots__ = ("min", "max")

    def __init__(self, mn, mx):
        self.min = Vector(mn)
        self.max = Vector(mx)

    @property
    def center(self):
        return (self.min + self.max) / 2

    @property
    def size(self):
        return self.max - self.min

    @property
    def top(self):
        return self.max.z

    @property
    def bottom(self):
        return self.min.z

    @property
    def width(self):
        return self.max.x - self.min.x

    @property
    def depth(self):
        return self.max.y - self.min.y

    @property
    def height(self):
        return self.max.z - self.min.z

    def point(self, anchor="center"):
        """A point on the box: 'top', 'bottom', 'front', 'top-front', '+x', (ax, ay, az) in -1..1 ..."""
        a = _anchor(anchor)
        c, h = self.center, self.size / 2
        return Vector((c.x + a.x * h.x, c.y + a.y * h.y, c.z + a.z * h.z))

    def __repr__(self):
        f = lambda v: "(" + ", ".join(f"{c:.3f}" for c in v) + ")"
        return f"Bounds(min={f(self.min)}, max={f(self.max)}, center={f(self.center)}, size={f(self.size)})"


def _bounds_or_none(target=None):
    objs = _objs(target)
    if not objs:
        return None
    pts = np.vstack([_coords(o) for o in objs])
    return Bounds(pts.min(axis=0), pts.max(axis=0))


def bounds(target=None):
    """World bounding box of an object / list of objects / the whole model (None)."""
    b = _bounds_or_none(target)
    if b is None:
        raise HHError("The scene has no model objects yet.")
    return b


# --------------------------------------------------------------------------- low-level mesh plumbing

def _unparent_keep(child):
    mw = child.matrix_world.copy()
    child.parent = None
    child.matrix_world = mw


def _parent_keep(child, par):
    mw = child.matrix_world.copy()
    child.parent = par
    child.matrix_parent_inverse = par.matrix_world.inverted()
    child.matrix_world = mw


def _remove_object(o):
    data = o.data
    for child in list(o.children):
        _unparent_keep(child)
    bpy.data.objects.remove(o, do_unlink=True)
    if data is not None and getattr(data, "users", 1) == 0:
        try:
            if isinstance(data, bpy.types.Mesh):
                bpy.data.meshes.remove(data)
            elif isinstance(data, bpy.types.Curve):
                bpy.data.curves.remove(data)
        except Exception:
            pass


def _take_existing(name):
    """Remove a same-named object (replace semantics); return its children for re-parenting."""
    old = bpy.data.objects.get(name)
    if old is None:
        return []
    _sync()
    kids = list(old.children)
    _remove_object(old)
    _note(f"replaced existing object '{name}'")
    return kids


def _link_new(name, me):
    name = str(name)
    kids = _take_existing(name)
    me.name = name
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    if kids:
        _sync()
        for k in kids:
            if _alive(k):
                _parent_keep(k, o)
    return o


def _new_object(name, bm):
    if not isinstance(name, str) or not name.strip():
        raise HHError(f"The first argument must be the object name (a non-empty string), got {name!r}")
    me = bpy.data.meshes.new(str(name))
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    me.update()
    return _link_new(name, me)


def _apply_modifiers(o):
    """Bake the modifier stack into the mesh data."""
    if o.type != "MESH" or not o.modifiers:
        return o
    dg = bpy.context.evaluated_depsgraph_get()
    ev = o.evaluated_get(dg)
    new_me = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=dg)
    old = o.data
    o.modifiers.clear()
    o.data = new_me
    new_me.name = old.name
    if old.users == 0:
        bpy.data.meshes.remove(old)
    return o


def _ensure_mesh(o):
    """Return a mesh object with no pending modifiers (converting curves/text if needed)."""
    if o.type == "MESH":
        if o.modifiers:
            _apply_modifiers(o)
        if o.data.users > 1:
            o.data = o.data.copy()
        return o
    if o.type not in MODEL_TYPES:
        raise HHError(f"'{o.name}' is a {o.type} object and has no geometry to edit.")
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(o.evaluated_get(dg), depsgraph=dg)
    mw = o.matrix_world.copy()
    name, par, props = o.name, o.parent, {k: o[k] for k in o.keys() if k.startswith("hh_")}
    kids = list(o.children)
    for k in kids:
        _unparent_keep(k)
    old_data = o.data
    bpy.data.objects.remove(o, do_unlink=True)
    if old_data is not None and old_data.users == 0 and isinstance(old_data, bpy.types.Curve):
        bpy.data.curves.remove(old_data)
    new = bpy.data.objects.new(name, me)
    me.name = name
    bpy.context.scene.collection.objects.link(new)
    new.matrix_world = mw
    for k, v in props.items():
        new[k] = v
    _sync()
    if par is not None and _alive(par):
        _parent_keep(new, par)
    for k in kids:
        _parent_keep(k, new)
    return new


def _origin_to_center(o):
    """Move the object origin to its bounding-box centre without moving geometry (or children)."""
    if o.type != "MESH" or not len(o.data.vertices):
        return
    me = o.data
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    pts = co.reshape(-1, 3)
    c = (pts.min(axis=0) + pts.max(axis=0)) / 2
    if float(np.abs(c).max()) < 1e-9:
        return
    _sync()
    kids = [(k, k.matrix_world.copy()) for k in o.children]
    me.vertices.foreach_set("co", (pts - c).ravel())
    me.update()
    o.matrix_world = o.matrix_world @ Matrix.Translation(Vector(c.tolist()))
    _sync()
    for k, mw in kids:
        k.matrix_world = mw


def _reshade(o):
    mode = o.get("hh_shade") if o.type == "MESH" else None
    if mode:
        _shade_one(o, mode, o.get("hh_auto_angle"))


def _shade_one(o, mode, angle=None):
    if o.type != "MESH":
        return
    me = o.data
    n = len(me.polygons)
    mode = str(mode).lower()
    if mode not in ("smooth", "flat", "auto"):
        raise HHError(f"shade mode must be 'smooth', 'flat' or 'auto', got {mode!r}")
    ang = float(angle) if angle else float(_state["style"]["auto_angle"])
    if n:
        me.polygons.foreach_set("use_smooth", [mode != "flat"] * n)
        if mode == "auto" and hasattr(me, "set_sharp_from_angle"):
            me.set_sharp_from_angle(angle=math.radians(ang))
        elif mode == "smooth" and hasattr(me, "set_sharp_from_angle"):
            me.set_sharp_from_angle(angle=math.pi)
        me.update()
    o["hh_shade"] = mode
    o["hh_auto_angle"] = ang


def _edit_bm(o, fn):
    """Run fn(bm) on the object's mesh, write it back, keep shading consistent."""
    o = _ensure_mesh(o)
    me = o.data
    bm = bmesh.new()
    bm.from_mesh(me)
    try:
        fn(bm)
        bm.normal_update()
        bm.to_mesh(me)
    finally:
        bm.free()
    me.update()
    _reshade(o)
    return o


def _edit_world(o, fn):
    """Apply fn(points_world (n,3)) -> new points to the mesh vertices, in world space."""
    o = _ensure_mesh(o)
    me = o.data
    n = len(me.vertices)
    if not n:
        return o
    _sync()
    co = np.empty(n * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    mat = np.array(o.matrix_world, dtype=np.float64)
    rot, loc = mat[:3, :3], mat[:3, 3]
    world = co.reshape(-1, 3).astype(np.float64) @ rot.T + loc
    new = np.asarray(fn(world), dtype=np.float64)
    if new.shape != world.shape or not np.isfinite(new).all():
        raise HHError("The deformation produced invalid coordinates.")
    local = (new - loc) @ np.linalg.inv(rot).T
    me.vertices.foreach_set("co", local.astype(np.float32).ravel())
    me.update()
    _origin_to_center(o)
    _reshade(o)
    return o


def _bevel_width(arg, min_dim):
    st = _state["style"]
    if arg is None:
        w = float(st.get("bevel", 0.0)) * min_dim
    elif arg is False:
        w = 0.0
    elif arg is True:
        w = max(float(st.get("bevel", 0.0)), 0.08) * min_dim
    else:
        w = _f(arg, "bevel")
    return max(0.0, min(w, 0.45 * min_dim))


def _bm_bevel(bm, width, segments=None, angle=30.0):
    if width <= 1e-7:
        return
    segs = int(segments) if segments else int(_state["style"].get("bevel_segments", 2))
    segs = max(1, min(segs, 12))
    limit = math.radians(angle)
    bm.edges.ensure_lookup_table()
    edges = [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > limit]
    if not edges:
        return
    try:
        bmesh.ops.bevel(bm, geom=edges, offset=width, offset_type="OFFSET", segments=segs, profile=0.5,
                        affect="EDGES", clamp_overlap=True)
    except Exception as exc:  # pragma: no cover - depends on Blender internals
        _note(f"bevel skipped ({exc})")


def _bm_orient(bm, axis):
    """Rotate geometry built along +Z so that it runs along `axis`."""
    d = _direction(axis, "axis")
    if d.length < 1e-9:
        raise HHError(f"axis {axis!r} has zero length")
    d.normalize()
    if (d - Vector((0, 0, 1))).length < 1e-9:
        return
    q = Vector((0.0, 0.0, 1.0)).rotation_difference(d)
    bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=q.to_matrix(), verts=bm.verts)


def _bm_revolve(profile, segments, cap=True):
    """Revolve (radius, z) points around Z. Points with radius 0 become poles."""
    segments = max(3, min(int(segments), 256))
    pts = []
    for r, z in profile:
        p = (max(0.0, float(r)), float(z))
        if not pts or abs(p[0] - pts[-1][0]) > 1e-9 or abs(p[1] - pts[-1][1]) > 1e-9:
            pts.append(p)
    if len(pts) < 2:
        raise HHError("A profile needs at least 2 distinct (radius, z) points.")
    bm = bmesh.new()
    rings = []
    for r, z in pts:
        if r <= 1e-9:
            rings.append([bm.verts.new((0.0, 0.0, z))])
        else:
            rings.append([
                bm.verts.new((r * math.cos(2 * math.pi * i / segments), r * math.sin(2 * math.pi * i / segments), z))
                for i in range(segments)
            ])
    for a, b in zip(rings, rings[1:]):
        if len(a) == 1 and len(b) == 1:
            continue
        for i in range(segments):
            j = (i + 1) % segments
            try:
                if len(a) == 1:
                    bm.faces.new((a[0], b[j], b[i]))
                elif len(b) == 1:
                    bm.faces.new((a[i], a[j], b[0]))
                else:
                    bm.faces.new((a[i], a[j], b[j], b[i]))
            except ValueError:
                pass
    if cap:
        for ring, flip in ((rings[0], True), (rings[-1], False)):
            if len(ring) > 2:
                try:
                    bm.faces.new(list(reversed(ring)) if flip else ring)
                except ValueError:
                    pass
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def _capsule_profile(r0, r1, length, steps):
    """Profile of the convex hull of two spheres centred at z=0 (r0) and z=length (r1)."""
    steps = max(2, int(steps))
    alpha = math.asin(max(-1.0, min(1.0, (r0 - r1) / length))) if length > 1e-9 else 0.0
    pts = []
    for i in range(steps + 1):
        a = -math.pi / 2 + (alpha + math.pi / 2) * i / steps
        pts.append((r0 * math.cos(a), r0 * math.sin(a)))
    for i in range(steps + 1):
        a = alpha + (math.pi / 2 - alpha) * i / steps
        pts.append((r1 * math.cos(a), length + r1 * math.sin(a)))
    return pts


def _catmull(points, res, closed):
    """Catmull-Rom interpolation through 2D/3D points."""
    pts = [np.asarray(p, dtype=np.float64) for p in points]
    n = len(pts)
    if n < 3 or res < 2:
        return [tuple(p) for p in pts]
    out = []
    count = n if closed else n - 1
    for i in range(count):
        p0 = pts[(i - 1) % n] if closed else pts[max(i - 1, 0)]
        p1 = pts[i % n]
        p2 = pts[(i + 1) % n]
        p3 = pts[(i + 2) % n] if closed else pts[min(i + 2, n - 1)]
        for s in range(res):
            t = s / res
            t2, t3 = t * t, t * t * t
            out.append(tuple(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                                    + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)))
    if not closed:
        out.append(tuple(pts[-1]))
    return out


def _finish(o, kw, fn, at=None, placeable=True, own_frame=False):
    """Common tail of every creator: rotation, shading, paint, placement, parenting.

    own_frame: the shape was given in its own coordinates (lathe profile, outline,
    raw vertices). Then `at` is where the origin of those coordinates goes, unless
    an explicit anchor asks for bounding-box placement.
    """
    at = at if at is not None else _pop(kw, "at")
    anchor = _pop(kw, "anchor")
    rot = _pop(kw, "rot")
    shade_mode = _pop(kw, "shade")
    par = _pop(kw, "parent")
    paint_kw = {}
    for key in _PAINT_KEYS:
        val = _pop(kw, key, _MISSING)
        if val is not _MISSING and val is not None:
            paint_kw[key] = val
    _done(kw, fn)
    if not placeable and (at is not None or anchor is not None or rot is not None):
        raise HHError(f"hh.{fn}() is positioned by its points; 'at', 'anchor' and 'rot' do not apply. "
                      "Use hh.place()/hh.rotate() afterwards if needed.")
    if rot is not None:
        o.rotation_euler = _rot3(rot)
    _shade_one(o, shade_mode or _state["style"]["shade"])
    if paint_kw:
        paint(o, **paint_kw)
    _sync()
    if placeable and own_frame and anchor is None:
        if at is not None:
            _translate([o], _vec3(at, "at"))
    elif placeable and (at is not None or anchor is not None):
        place(o, at if at is not None else (0.0, 0.0, 0.0), anchor or "center")
    if par is not None:
        parent(o, par)
    _sync()
    return o


# --------------------------------------------------------------------------- primitives

def box(name, size=None, at=None, **kw):
    """Box. size=(x, y, z) full extents in metres. bevel=metres rounds the edges."""
    size = _size3(size if size is not None else _pop(kw, "size"))
    bevel_arg, bevel_segs = _pop(kw, "bevel"), _pop(kw, "bevel_segments")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=size, verts=bm.verts)
    _bm_bevel(bm, _bevel_width(bevel_arg, min(size)), bevel_segs)
    return _finish(_new_object(name, bm), kw, "box", at=at)


def sphere(name, radius=None, at=None, **kw):
    """Sphere or ellipsoid: radius=r, or size=(x, y, z) full extents."""
    size = _pop(kw, "size")
    diameter = _pop(kw, "diameter")
    if radius is None:
        radius = _pop(kw, "radius")
    if size is not None:
        radii = _size3(size) / 2
    elif radius is not None and not isinstance(radius, (int, float)):
        radii = _size3(radius, what="radius")
    else:
        r = abs(_f(diameter, "diameter")) / 2 if diameter is not None else (abs(_f(radius, "radius")) if radius is not None else 0.5)
        radii = Vector((r, r, r))
    segs = _pop(kw, "segments")
    st = _state["style"]
    bm = bmesh.new()
    if segs is None and st.get("sphere") == "ico":
        bmesh.ops.create_icosphere(bm, subdivisions=max(1, min(int(st.get("ico_subdiv", 2)), 5)), radius=1.0)
    else:
        u = max(4, min(int(segs or st["sphere_segments"]), 256))
        bmesh.ops.create_uvsphere(bm, u_segments=u, v_segments=max(3, u // 2), radius=1.0)
    bmesh.ops.scale(bm, vec=radii, verts=bm.verts)
    return _finish(_new_object(name, bm), kw, "sphere", at=at)


def _cyl(fn, name, radius, height, at, kw):
    diameter = _pop(kw, "diameter")
    if radius is None:
        radius = _pop(kw, "radius")
    if radius is None:
        radius = abs(_f(diameter, "diameter")) / 2 if diameter is not None else 0.5
    if height is None:
        height = _pop(kw, "height")
    height = abs(_f(height if height is not None else 1.0, "height")) or 1e-6
    radius = abs(_f(radius, "radius"))
    r_top, r_bot = _pop(kw, "radius_top"), _pop(kw, "radius_bottom")
    r1 = abs(_f(r_bot, "radius_bottom")) if r_bot is not None else radius
    r2 = abs(_f(r_top, "radius_top")) if r_top is not None else radius
    if r1 < 1e-9 and r2 < 1e-9:
        raise HHError(f"hh.{fn}(): both radii are zero.")
    axis = _pop(kw, "axis", "z")
    segs = max(3, min(int(_pop(kw, "segments") or _state["style"]["segments"]), 256))
    cap = bool(kw.pop("caps", kw.pop("cap", True)))
    bevel_arg, bevel_segs = _pop(kw, "bevel"), _pop(kw, "bevel_segments")
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=cap, cap_tris=False, segments=segs, radius1=r1, radius2=r2, depth=height)
    if cap and segs >= 8:
        _bm_bevel(bm, _bevel_width(bevel_arg, min(2 * max(r1, r2), height)), bevel_segs, angle=62.0)
    _bm_orient(bm, axis)
    return _finish(_new_object(name, bm), kw, fn, at=at)


def cylinder(name, radius=None, height=None, at=None, **kw):
    """Cylinder along `axis` ('z' default). radius_top / radius_bottom make a tapered frustum."""
    return _cyl("cylinder", name, radius, height, at, kw)


def cone(name, radius=None, height=None, at=None, **kw):
    """Cone along `axis`: base `radius`, tip at the +axis end (radius_top=0 by default)."""
    if not any(a in kw for a in _ALIASES["radius_top"]):
        kw["radius_top"] = 0.0
    if not any(a in kw for a in _ALIASES["bevel"]):
        kw["bevel"] = 0
    return _cyl("cone", name, radius, height, at, kw)


def capsule(name, radius=None, height=None, at=None, **kw):
    """Pill shape along `axis`. `height` is the total length including the round ends."""
    if radius is None:
        radius = _pop(kw, "radius")
    if height is None:
        height = _pop(kw, "height")
    r = abs(_f(radius if radius is not None else 0.25, "radius"))
    h = max(abs(_f(height if height is not None else 1.0, "height")), 2 * r)
    axis = _pop(kw, "axis", "z")
    sides = max(3, min(int(_pop(kw, "segments") or _state["style"]["segments"]), 256))
    body = h - 2 * r
    bm = _bm_revolve(_capsule_profile(r, r, body, max(2, sides // 4)), sides)
    bmesh.ops.translate(bm, vec=(0, 0, -body / 2), verts=bm.verts)
    _bm_orient(bm, axis)
    return _finish(_new_object(name, bm), kw, "capsule", at=at)


def torus(name, radius=None, tube=None, at=None, **kw):
    """Ring around `axis`. radius=ring radius, tube=tube radius. arc<360 gives an open arc (handles)."""
    if radius is None:
        radius = _pop(kw, "radius")
    big = abs(_f(radius if radius is not None else 0.5, "radius"))
    if tube is None:
        tube = kw.pop("tube_radius", kw.pop("minor_radius", None))
    small = abs(_f(tube if tube is not None else big * 0.25, "tube"))
    axis = _pop(kw, "axis", "z")
    arc = max(1.0, min(abs(_f(kw.pop("arc", 360.0), "arc")), 360.0))
    major = max(3, min(int(_pop(kw, "segments") or _state["style"]["segments"]), 256))
    minor = max(3, min(int(kw.pop("tube_segments", 0) or _state["style"]["tube_sides"]), 64))
    full = arc >= 359.999
    steps = major if full else max(2, int(round(major * arc / 360.0)))
    bm = bmesh.new()
    rings = []
    for i in range(steps if full else steps + 1):
        th = math.radians(arc) * i / steps
        rings.append([
            bm.verts.new(((big + small * math.cos(2 * math.pi * j / minor)) * math.cos(th),
                          (big + small * math.cos(2 * math.pi * j / minor)) * math.sin(th),
                          small * math.sin(2 * math.pi * j / minor)))
            for j in range(minor)
        ])
    pairs = list(zip(rings, rings[1:])) + ([(rings[-1], rings[0])] if full else [])
    for a, b in pairs:
        for j in range(minor):
            k = (j + 1) % minor
            try:
                bm.faces.new((a[j], b[j], b[k], a[k]))
            except ValueError:
                pass
    if not full:
        for ring in (rings[0], rings[-1]):
            try:
                bm.faces.new(ring)
            except ValueError:
                pass
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    _bm_orient(bm, axis)
    o = _new_object(name, bm)
    _origin_to_center(o)
    return _finish(o, kw, "torus", at=at)


def limb(name, start, end, radius=None, radius_end=None, **kw):
    """Round bar from point `start` to point `end` (arms, legs, branches, struts).

    radius / radius_end taper it. caps='round' (ball joints centred on the end
    points) or 'flat' (ends exactly at the points).
    """
    p0, p1 = _vec3(start, "start"), _vec3(end, "end")
    for alias in ("r", "radius_start", "start_radius", "r0", "radius1"):
        if alias in kw:
            val = kw.pop(alias)
            radius = val if radius is None else radius
    for alias in ("end_radius", "r1", "radius2", "r2"):
        if alias in kw:
            val = kw.pop(alias)
            radius_end = val if radius_end is None else radius_end
    r0 = abs(_f(radius if radius is not None else 0.05, "radius"))
    r1 = abs(_f(radius_end, "radius_end")) if radius_end is not None else r0
    caps = kw.pop("caps", kw.pop("cap", None))
    round_caps = bool(_state["style"].get("round_caps", True)) if caps is None else (
        caps is True or str(caps).lower() in ("round", "rounded", "sphere", "ball"))
    length = (p1 - p0).length
    if length < 1e-7:
        raise HHError("hh.limb(): start and end are the same point.")
    sides = max(3, min(int(_pop(kw, "segments") or _state["style"]["tube_sides"]), 128))
    if round_caps:
        profile = _capsule_profile(r0, r1, length, max(2, sides // 4))
    else:
        profile = [(0.0, 0.0), (r0, 0.0), (r1, length), (0.0, length)]
    bm = _bm_revolve(profile, sides)
    bmesh.ops.translate(bm, vec=(0, 0, -length / 2), verts=bm.verts)
    o = _new_object(name, bm)
    o.rotation_euler = Vector((0.0, 0.0, 1.0)).rotation_difference((p1 - p0).normalized()).to_euler("XYZ")
    o.location = (p0 + p1) / 2
    return _finish(o, kw, "limb", placeable=False)


def beam(name, start, end, width=None, depth=None, **kw):
    """Rectangular bar from `start` to `end` (furniture legs, frames, planks). width x depth section."""
    p0, p1 = _vec3(start, "start"), _vec3(end, "end")
    w = abs(_f(width if width is not None else kw.pop("thickness", 0.05), "width"))
    d = abs(_f(depth, "depth")) if depth is not None else w
    roll = _f(kw.pop("roll", 0.0), "roll")
    length = (p1 - p0).length
    if length < 1e-7:
        raise HHError("hh.beam(): start and end are the same point.")
    bevel_arg, bevel_segs = _pop(kw, "bevel"), _pop(kw, "bevel_segments")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(w, d, length), verts=bm.verts)
    _bm_bevel(bm, _bevel_width(bevel_arg, min(w, d, length)), bevel_segs)
    o = _new_object(name, bm)
    q = (p1 - p0).normalized().to_track_quat("Z", "Y")
    if abs(roll) > 1e-9:
        q = q @ Quaternion((0.0, 0.0, 1.0), math.radians(roll))
    o.rotation_euler = q.to_euler("XYZ")
    o.location = (p0 + p1) / 2
    return _finish(o, kw, "beam", placeable=False)


def pipe(name, points, radius=None, **kw):
    """Tube through a list of 3D points (handles, tails, cables, rails). smooth=False keeps corners sharp.

    radii=[...] gives one radius per point (tapering); closed=True makes a loop.
    """
    pts = [_vec3(p, "point") for p in points]
    if len(pts) < 2:
        raise HHError("hh.pipe() needs at least 2 points.")
    if radius is None:
        radius = _pop(kw, "radius")
    radii = kw.pop("radii", None)
    r = abs(_f(radius if radius is not None else (max(radii) if radii else 0.05), "radius")) or 1e-4
    if radii is not None and len(radii) != len(pts):
        raise HHError(f"hh.pipe(): radii needs one value per point ({len(pts)}), got {len(radii)}.")
    smooth = bool(kw.pop("smooth", True))
    closed = bool(kw.pop("closed", False))
    sides = max(3, min(int(_pop(kw, "segments") or _state["style"]["tube_sides"]), 64))
    cu = bpy.data.curves.new(HARNESS_PREFIX + "pipe", "CURVE")
    cu.dimensions = "3D"
    if smooth and len(pts) > 2:
        sp = cu.splines.new("BEZIER")
        sp.bezier_points.add(len(pts) - 1)
        for i, (bp, p) in enumerate(zip(sp.bezier_points, pts)):
            bp.co = p
            bp.handle_left_type = bp.handle_right_type = "AUTO"
            bp.radius = (abs(float(radii[i])) / r) if radii is not None else 1.0
        sp.resolution_u = max(1, int(_state["style"]["curve_res"]))
    else:
        sp = cu.splines.new("POLY")
        sp.points.add(len(pts) - 1)
        for i, (pt, p) in enumerate(zip(sp.points, pts)):
            pt.co = (p.x, p.y, p.z, 1.0)
            pt.radius = (abs(float(radii[i])) / r) if radii is not None else 1.0
    sp.use_cyclic_u = closed
    cu.bevel_depth = r
    cu.bevel_resolution = max(0, (sides - 4) // 2)
    cu.use_fill_caps = not closed
    tmp = bpy.data.objects.new(HARNESS_PREFIX + "pipe", cu)
    bpy.context.scene.collection.objects.link(tmp)
    try:
        dg = bpy.context.evaluated_depsgraph_get()
        me = bpy.data.meshes.new_from_object(tmp.evaluated_get(dg), depsgraph=dg)
    finally:
        bpy.data.objects.remove(tmp, do_unlink=True)
        bpy.data.curves.remove(cu)
    o = _link_new(name, me)
    _origin_to_center(o)
    return _finish(o, kw, "pipe", placeable=False)


def lathe(name, profile, at=None, **kw):
    """Revolve a profile of (radius, z) points around `axis` (vases, bottles, lamps, wheels, bowls).

    Start/end at radius 0 to close the ends. For a hollow vessel run the profile
    up the outside and back down the inside. smooth=True rounds the profile.
    The profile's z values are heights above `at` (default: the world origin, so
    z = 0 is the ground). Pass anchor= to place it by its bounding box instead.
    """
    pts = []
    for p in profile:
        p = tuple(p)
        if len(p) != 2:
            raise HHError("hh.lathe(): profile points are (radius, z) pairs.")
        pts.append((abs(_f(p[0], "radius")), _f(p[1], "z")))
    if len(pts) < 2:
        raise HHError("hh.lathe() needs at least 2 profile points.")
    if bool(kw.pop("smooth", False)) and len(pts) > 2:
        pts = [(max(0.0, r), z) for r, z in _catmull(pts, max(2, int(_state["style"]["curve_res"]) // 2), False)]
    axis = _pop(kw, "axis", "z")
    segs = int(_pop(kw, "segments") or _state["style"]["segments"])
    bm = _bm_revolve(pts, segs, cap=bool(kw.pop("cap", True)))
    _bm_orient(bm, axis)
    o = _new_object(name, bm)
    _origin_to_center(o)
    return _finish(o, kw, "lathe", at=at, own_frame=True)


def extrude(name, outline, depth=None, at=None, **kw):
    """Extrude a 2D outline into a solid slab.

    plane='xz' (default): outline is (x, z) as seen from the FRONT, thickness along Y.
    plane='yz': outline is (y, z) as seen from the SIDE, thickness along X (vehicle profiles).
    plane='xy': outline is (x, y) as seen from the TOP, thickness along Z.
    The slab is centred on `offset` along the thickness axis. smooth=True rounds the outline.
    Outline coordinates are world coordinates, shifted by `at` when given. Pass
    anchor= to place the slab by its bounding box instead.
    """
    pts = []
    for p in outline:
        p = tuple(p)
        if len(p) != 2:
            raise HHError("hh.extrude(): outline points are 2D pairs.")
        pts.append((_f(p[0], "outline"), _f(p[1], "outline")))
    if len(pts) >= 2 and abs(pts[0][0] - pts[-1][0]) < 1e-9 and abs(pts[0][1] - pts[-1][1]) < 1e-9:
        pts.pop()
    if len(pts) < 3:
        raise HHError("hh.extrude() needs an outline of at least 3 points.")
    if depth is None:
        depth = _pop(kw, "height", 0.1)
    depth = abs(_f(depth, "depth")) or 1e-6
    plane = str(kw.pop("plane", "xz")).lower()
    offset = _f(kw.pop("offset", 0.0), "offset")
    if bool(kw.pop("smooth", False)):
        pts = _catmull(pts, max(2, int(_state["style"]["curve_res"])), True)
    bevel_arg, bevel_segs = _pop(kw, "bevel"), _pop(kw, "bevel_segments")
    if plane in ("xz", "zx", "front"):
        to3 = lambda u, v, w: (u, w, v)
        normal = Vector((0, 1, 0))
    elif plane in ("yz", "zy", "side"):
        to3 = lambda u, v, w: (w, u, v)
        normal = Vector((1, 0, 0))
    elif plane in ("xy", "yx", "top"):
        to3 = lambda u, v, w: (u, v, w)
        normal = Vector((0, 0, 1))
    else:
        raise HHError(f"hh.extrude(): plane must be 'xz', 'yz' or 'xy', got {plane!r}")
    bm = bmesh.new()
    verts = [bm.verts.new(to3(u, v, offset - depth / 2)) for u, v in pts]
    try:
        face = bm.faces.new(verts)
    except ValueError as exc:
        bm.free()
        raise HHError(f"hh.extrude(): invalid outline ({exc}).") from None
    ret = bmesh.ops.extrude_face_region(bm, geom=[face])
    new_verts = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, vec=normal * depth, verts=new_verts)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    us, vs = [p[0] for p in pts], [p[1] for p in pts]
    min_dim = min(depth, max(us) - min(us), max(vs) - min(vs))
    if bevel_arg not in (None, False, 0):
        _bm_bevel(bm, _bevel_width(bevel_arg, min_dim), bevel_segs)
    o = _new_object(name, bm)
    _origin_to_center(o)
    return _finish(o, kw, "extrude", at=at, own_frame=True)


def mesh(name, verts, faces, at=None, **kw):
    """Raw mesh from vertex positions and faces (lists of vertex indices)."""
    me = bpy.data.meshes.new(str(name))
    try:
        me.from_pydata([tuple(_vec3(v, "vertex")) for v in verts], [], [tuple(int(i) for i in f) for f in faces])
    except Exception as exc:
        bpy.data.meshes.remove(me)
        raise HHError(f"hh.mesh(): invalid geometry ({exc}).") from None
    me.validate()
    me.update()
    o = _link_new(name, me)
    _edit_bm(o, lambda bm: bmesh.ops.recalc_face_normals(bm, faces=bm.faces))
    _origin_to_center(o)
    return _finish(o, kw, "mesh", at=at, own_frame=True)


# --------------------------------------------------------------------------- placement & relations

def _translate(objs, delta):
    _sync()
    t = Matrix.Translation(delta)
    for o in _roots(objs):
        o.matrix_world = t @ o.matrix_world
    _sync()


def _first(target, objs):
    return objs[0] if isinstance(target, (str, bpy.types.Object)) or len(objs) == 1 else objs


def place(target, at, anchor="center"):
    """Move object(s) so the `anchor` point of their bounding box sits at `at`.

    anchor: 'center', 'bottom', 'top', 'front', 'back', 'left', 'right', combos like 'bottom-front'.
    """
    objs = _objs(target)
    if not objs:
        return None
    b = bounds(objs)
    _translate(objs, _vec3(at, "at") - b.point(anchor))
    return _first(target, objs)


def move(target, dx=0.0, dy=0.0, dz=0.0):
    """Translate object(s) by (dx, dy, dz) metres."""
    delta = _vec3(dx, "offset") if not isinstance(dx, (int, float)) else Vector((_f(dx), _f(dy), _f(dz)))
    objs = _objs(target)
    _translate(objs, delta)
    return _first(target, objs)


def place_on(target, base, side="top", gap=0.0, offset=(0.0, 0.0, 0.0), align="center"):
    """Put `target` against the `side` face of `base`, touching.

    side: 'top', 'bottom', 'front', 'back', 'left', 'right'. base may be 'ground'.
    gap > 0 leaves space, gap < 0 sinks it in (use a small negative gap to guarantee contact).
    align='center' centres it on the other two axes, align='keep' leaves them unchanged.
    """
    objs = _objs(target)
    if not objs:
        return None
    a = bounds(objs)
    axis, sign = _side(side)
    if isinstance(base, str) and base.strip().lower() in ("ground", "floor"):
        if axis != 2:
            raise HHError("place_on(..., 'ground') only supports side='top'.")
        b = Bounds((a.min.x, a.min.y, 0.0), (a.max.x, a.max.y, 0.0))
        sign = 1.0
    else:
        b = bounds(base)
    off = _vec3(offset, "offset")
    gap = _f(gap, "gap")
    delta = Vector((0.0, 0.0, 0.0))
    for i in range(3):
        if i == axis:
            delta[i] = ((b.max[i] + gap) - a.min[i]) if sign > 0 else ((b.min[i] - gap) - a.max[i])
        elif str(align).lower() == "center":
            delta[i] = b.center[i] - a.center[i]
        delta[i] += off[i]
    _translate(objs, delta)
    return _first(target, objs)


def align(target, to, axes="xy", mode="center"):
    """Align `target` to `to` on the given axes. mode: 'center', 'min' or 'max'."""
    objs = _objs(target)
    if not objs:
        return None
    a, b = bounds(objs), bounds(to)
    delta = Vector((0.0, 0.0, 0.0))
    for ch in str(axes).lower():
        if ch not in "xyz":
            continue
        i = "xyz".index(ch)
        m = str(mode).lower()
        if m == "min":
            delta[i] = b.min[i] - a.min[i]
        elif m == "max":
            delta[i] = b.max[i] - a.max[i]
        else:
            delta[i] = b.center[i] - a.center[i]
    _translate(objs, delta)
    return _first(target, objs)


def _bvh(o):
    dg = bpy.context.evaluated_depsgraph_get()
    return BVHTree.FromObject(o, dg)


def _surface_hit(base, direction):
    """Outermost surface point of `base` in `direction` from its centre: (point, normal)."""
    _sync()
    b = bounds(base)
    d = _direction(direction)
    if d.length < 1e-9:
        raise HHError("direction has zero length")
    d.normalize()
    best = None
    for o in _objs(base):
        if o.type != "MESH":
            continue
        tree = _bvh(o)
        if tree is None:
            continue
        inv = o.matrix_world.inverted()
        origin = b.center + d * (b.size.length * 2.0 + 1.0)
        hit = tree.ray_cast(inv @ origin, (inv.to_3x3() @ (-d)).normalized())
        if hit[0] is None:
            continue
        loc = o.matrix_world @ hit[0]
        nrm = (o.matrix_world.to_3x3().inverted().transposed() @ hit[1]).normalized()
        dist = (loc - b.center).dot(d)
        if best is None or dist > best[2]:
            best = (loc, nrm, dist)
    if best is None:
        h = b.size / 2
        scale = min((h[i] / abs(d[i])) for i in range(3) if abs(d[i]) > 1e-9)
        return b.center + d * scale, d.copy()
    return best[0], best[1]


def surface_point(base, direction):
    """World point on the surface of `base` in `direction` from its centre ('top-front', (x, y, z), ...)."""
    return _surface_hit(base, direction)[0]


BAR = 1.5       # a part is a bar - an arm, a leg, a stem, a strut - when it is at least this much longer than thick


def _bar(points):
    """The long axis of a part that is a bar: (a point on the axis, the unit axis, where each of `points` is along
    it, how far each is from it, how flat its cross-section is: 1 = round or square, 3 = three times as wide as
    thick) - or None when the part is not clearly longer than it is thick."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 8:
        return None
    some = pts if len(pts) <= 6000 else pts[np.linspace(0, len(pts) - 1, 6000, dtype=int)]
    c = some.mean(axis=0)
    try:
        w, v = np.linalg.eigh(np.cov((some - c).T))
    except Exception:
        return None
    u = v[:, 2]                                                       # the direction in which it is longest
    along = (pts - c) @ u
    across = np.linalg.norm((pts - c) - np.outer(along, u), axis=1)
    thick = 2.0 * float(across.max())
    if thick <= 1e-9 or float(along.max() - along.min()) < BAR * thick:
        return None
    return c, u, along, across, math.sqrt(max(float(w[1]), 0.0) / max(float(w[0]), 1e-18))


def _bar_end(points, bar, sign):
    """One end of a bar (sign +1 / -1 along its axis): (the unit axis pointing out of that end, the point where
    the bar ends, its radius near the end, which of `points` belong to its rounded end) - or None when the bar
    bends away from its axis there (a tail, a hose)."""
    c, u, along, across = bar[:4]
    out = u * sign
    s = along * sign
    apex = float(s.max())
    r = float(across[s >= apex - 0.3 * float(s.max() - s.min())].max())
    if r <= 1e-9:
        return None
    cap = s >= apex - r
    mid = np.asarray(points, dtype=np.float64)[cap].mean(axis=0) - c
    if float(np.linalg.norm(mid - out * float(mid @ out))) > 0.5 * r:
        return None
    return out, c + out * apex, r, cap


def _free_end(bar, centre=None):
    """Which end of a bar is its free one (+1 / -1): the one that is further from `centre`, the middle of the
    rest of the model."""
    c, u, along = bar[:3]
    ends = {sign: c + u * (float((along * sign).max()) * sign) for sign in (1.0, -1.0)}
    if centre is not None:
        centre = np.asarray(centre, dtype=np.float64)
        return max(ends, key=lambda sign: float(np.linalg.norm(ends[sign] - centre)))
    # nothing else exists yet: the end that is further out to the side, then the lower one
    return max(ends, key=lambda sign: (round(abs(float(ends[sign][0])), 4), -float(ends[sign][2])))


def _tip(base, but=()):
    """The free end of a limb: (unit axis pointing out of it, the point where it ends, its radius there)."""
    objs = _objs(base)
    if len(objs) != 1 or objs[0].type != "MESH":
        raise HHError("stick(..., 'tip') needs ONE limb as the base - the arm for a hand, the leg for a foot.")
    o = objs[0]
    _sync()
    pts = _coords(o)
    bar = _bar(pts)
    if bar is None:
        raise HHError(f"'{o.name}' has no tip: it is not clearly longer than it is thick. Give a direction instead - "
                      "'left', 'top-front' or a vector (x, y, z) from its centre.")
    others = [x for x in _model_objects() if x != o and x not in but]
    rest = _bounds_or_none(others) if others else None
    sign = _free_end(bar, rest.center if rest is not None else None)
    end = _bar_end(pts, bar, sign)
    if end is None:
        raise HHError(f"'{o.name}' is bent, so its tip has no direction. Give one instead - 'left', 'top-front' or "
                      "a vector (x, y, z) from its centre.")
    return Vector(end[0].tolist()), Vector(end[1].tolist()), end[2]


def stick(target, base, direction, embed=0.15, align=False):
    """Attach `target` onto the surface of `base` in `direction` from the base's centre.

    Ideal for curved bases: eyes/ears/noses on a head, limbs on a body, knobs on a
    sphere.  direction is e.g. 'front', 'top-left' or a vector like (0.4, -1, 0.3).
    embed (0..1) is how far it sinks in (0 = just touching, 0.5 = half buried).
    align=True also rotates the target so its +Z axis follows the surface normal.

    direction='tip' with a limb as the base (an arm, a leg, a neck, a stem): the target is put on the limb's
    free end, centred on its axis, so that it begins where the limb ends - a hand on an arm, a foot on a leg.
    """
    objs = _objs(target)
    if not objs:
        return None
    if isinstance(direction, str) and direction.strip().lower() in ("tip", "end", "the tip", "the end"):
        # onwards from the free end of a limb: the part is centred on the limb's axis and BEGINS where the limb
        # ends (measured on its own vertices - a box around a slanted part would leave a gap)
        d, apex, r = _tip(base, objs)
        if align:
            q = Vector((0.0, 0.0, 1.0)).rotation_difference(d)
            _sync()
            pivot = bounds(objs).center
            t = Matrix.Translation(pivot) @ q.to_matrix().to_4x4() @ Matrix.Translation(-pivot)
            for o in _roots(objs):
                o.matrix_world = t @ o.matrix_world
        _sync()
        pts = np.vstack([_coords(o) for o in objs])
        along = pts @ np.array(d)
        embed = max(0.0, min(1.0, _f(embed, "embed")))
        sink = min(embed * float(along.max() - along.min()), 0.6 * r)   # never so deep that it swallows the end
        off = bounds(objs).center - apex
        off -= d * off.dot(d)
        _translate(objs, d * (apex.dot(d) - sink - float(along.min())) - off)
        names = ", ".join(o.name for o in objs[:4])
        _note(f"stick: {names} begins at the tip of '{_objs(base)[0].name}' now ({_way(d)} of it), sunk in "
              f"{sink:.3f} m")
        return _first(target, objs)
    loc, nrm = _surface_hit(base, direction)
    d = _direction(direction).normalized()
    if align:
        q = Vector((0.0, 0.0, 1.0)).rotation_difference(nrm)
        _sync()
        pivot = bounds(objs).center
        t = Matrix.Translation(pivot) @ q.to_matrix().to_4x4() @ Matrix.Translation(-pivot)
        for o in _roots(objs):
            o.matrix_world = t @ o.matrix_world
        _sync()
        d = nrm
    a = bounds(objs)
    half = 0.5 * (abs(d.x) * a.size.x + abs(d.y) * a.size.y + abs(d.z) * a.size.z)
    embed = max(0.0, min(1.0, _f(embed, "embed")))
    _translate(objs, (loc + d * half * (1.0 - 2.0 * embed)) - a.center)
    return _first(target, objs)


def rotate(target, rx=0.0, ry=0.0, rz=0.0, pivot=None):
    """Rotate object(s) by degrees about the world X, Y, Z axes around `pivot` (default: their centre).

    pivot may be a point or an anchor name such as 'bottom'.
    """
    objs = _objs(target)
    if not objs:
        return None
    if not isinstance(rx, (int, float)):
        r = _vec3(rx, "rotation")
        rx, ry, rz = r.x, r.y, r.z
    _sync()
    b = bounds(objs)
    p = b.point(pivot) if isinstance(pivot, str) else (b.center if pivot is None else _vec3(pivot, "pivot"))
    rot = Euler((math.radians(_f(rx)), math.radians(_f(ry)), math.radians(_f(rz))), "XYZ").to_matrix().to_4x4()
    t = Matrix.Translation(p) @ rot @ Matrix.Translation(-p)
    for o in _roots(objs):
        o.matrix_world = t @ o.matrix_world
    _sync()
    return _first(target, objs)


def _scale_world(objs, factors, pivot):
    _sync()
    s = Matrix.Diagonal((factors[0], factors[1], factors[2], 1.0))
    t = Matrix.Translation(pivot) @ s @ Matrix.Translation(-pivot)
    for o in list(objs):
        if o.type == "MESH":
            o = _ensure_mesh(o)
            mw = o.matrix_world.copy()
            o.data.transform(mw.inverted() @ t @ mw)
            if factors[0] * factors[1] * factors[2] < 0:
                o.data.flip_normals()
            o.data.update()
            _origin_to_center(o)
            _reshade(o)
        else:
            o.matrix_world = t @ o.matrix_world
    _sync()


def scale(target, factor, pivot=None):
    """Scale object(s) by a factor or (sx, sy, sz) along world axes, around `pivot` (default centre).

    pivot may be a point or an anchor name: scale(obj, 1.5, pivot='bottom') grows it upward.
    """
    objs = _objs(target)
    if not objs:
        return None
    f = (_f(factor),) * 3 if isinstance(factor, (int, float)) else tuple(_vec3(factor, "factor"))
    if any(abs(c) < 1e-9 for c in f):
        raise HHError("scale factor must not be zero")
    b = bounds(objs)
    p = b.point(pivot) if isinstance(pivot, str) else (b.center if pivot is None else _vec3(pivot, "pivot"))
    _scale_world(objs, f, p)
    return _first(target, objs)


def resize(target, size=None, x=None, y=None, z=None, anchor="center"):
    """Set the world bounding-box size of object(s). Unspecified axes keep their size.

    resize(obj, z=0.9, anchor='bottom') -> exactly 0.9 m tall, bottom stays put.
    """
    objs = _objs(target)
    if not objs:
        return None
    b = bounds(objs)
    number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    if number(size) and number(x) and number(y) and z is None:
        size, x, y = (size, x, y), None, None             # resize(obj, 0.2, 0.1, 0.3): the three sizes in a row
    want = [x, y, z]
    if size is not None:
        if isinstance(size, (int, float)):
            raise HHError("resize(size=...) needs (x, y, z); use hh.fit(height=...) for uniform scaling.")
        seq = list(tuple(size))
        if len(seq) != 3:
            raise HHError("resize(size=...) needs 3 values (use None to keep an axis).")
        want = [seq[i] if seq[i] is not None else want[i] for i in range(3)]
    f = []
    for i in range(3):
        cur = b.size[i]
        f.append(1.0 if want[i] is None or cur < 1e-9 else max(abs(_f(want[i], "size")), 1e-6) / cur)
    _scale_world(objs, f, b.point(anchor))
    return _first(target, objs)


def fit(height=None, width=None, depth=None, max_dim=None, target=None):
    """Uniformly rescale the whole model (or `target`) so one dimension matches; keeps it on its base."""
    objs = _objs(target)
    if not objs:
        return None
    b = bounds(objs)
    if height is not None:
        cur, want = b.size.z, height
    elif width is not None:
        cur, want = b.size.x, width
    elif depth is not None:
        cur, want = b.size.y, depth
    elif max_dim is not None:
        cur, want = max(b.size), max_dim
    else:
        raise HHError("fit() needs height=, width=, depth= or max_dim=")
    if cur < 1e-9:
        return None
    f = abs(_f(want)) / cur
    _scale_world(objs, (f, f, f), b.point("bottom"))
    if target is None and abs(f - 1.0) > 1e-9:
        import hh_texture
        hh_texture.rescale(f)                       # the pattern of a texture keeps its size on the model
    return f


def ground(target=None):
    """Drop the whole model (or `target`) so its lowest point rests on the ground plane z=0."""
    objs = _objs(target)
    b = _bounds_or_none(objs) if objs else None
    if b is None:
        return None
    _translate(objs, Vector((0.0, 0.0, -b.min.z)))
    return -b.min.z


def center(target=None, axes="xy"):
    """Centre the whole model (or `target`) on the world origin along the given axes."""
    objs = _objs(target)
    b = _bounds_or_none(objs) if objs else None
    if b is None:
        return None
    delta = Vector((0.0, 0.0, 0.0))
    for ch in str(axes).lower():
        if ch in "xyz":
            delta["xyz".index(ch)] = -b.center["xyz".index(ch)]
    _translate(objs, delta)
    return delta


def parent(children, par):
    """Parent object(s) to `par`, keeping their world transforms."""
    p = obj(par)
    _sync()
    for c in _objs(children):
        if c != p:
            _parent_keep(c, p)
    _sync()
    return p


# --------------------------------------------------------------------------- duplication

_SWAPS = [(".L", ".R"), ("_L", "_R"), ("-L", "-R"), (".l", ".r"), ("_l", "_r"),
          ("Left", "Right"), ("left", "right"), ("LEFT", "RIGHT")]


def _mirror_name(name):
    for a, b in _SWAPS:
        for x, y in ((a, b), (b, a)):
            if len(x) == 2:
                if name.endswith(x):
                    return name[:-2] + y
                idx = name.find(x + "_")
                if idx < 0:
                    idx = name.find(x + ".")
                if idx >= 0:
                    return name[:idx] + y + name[idx + 2:]
            elif x in name:
                return name.replace(x, y, 1)
    return name + "_mirror"


def _mirror_part(name):
    """Mirrored name of a part ('paw_L' -> 'paw_R'); names without a side stay as they are."""
    other = _mirror_name(name)
    return name if other == name + "_mirror" else other


def _remember(o, names):
    """Record blueprint parts that now live inside `o` (joined, fused, inlaid or painted on): they count as built."""
    have = [n for n in str(o.get("hh_merged", "")).split("|") if n]
    for n in names:
        if n and n not in have and n != o.name:
            have.append(n)
    if have:
        o["hh_merged"] = "|".join(have)[:4000]


def _mark_area(o, mat):
    """Remember that `mat` is a colour area painted onto `o` (not its base colour): paint() and gradient() keep it."""
    names = [n for n in str(o.get("hh_areas", "")).split("|") if n]
    if mat is not None and mat.name not in names:
        names.append(mat.name)
        o["hh_areas"] = "|".join(names)[:4000]


def _own_material(o, color, explicit, finish):
    """The material `o` already has in this colour, or None.

    Painting an area in a colour the object already wears must use that very material: the usual case is taking
    an area away again by painting it in the object's base colour. A new material of the same colour would
    differ in finish (roughness, metal), leave a visible outline and count as a colour area of its own.
    A generated texture is one material wherever it lies: the object wears it, or it does not.
    """
    key = _texture_of(explicit) or _texture_of(color)
    if key:
        mats = getattr(o.data, "materials", None) or []
        worn = next((m for m in mats if m is not None and str(m.get("hh_texture") or "") == key), None)
        if worn is not None and finish:
            _resolve_material(color, explicit, finish)          # its options are the texture's, wherever it lies
        return worn
    if explicit is not None or finish or color is None or not hasattr(o.data, "materials"):
        return None
    try:
        want = _hex(_rgb(color)).upper()
    except HHError:
        return None
    for m in o.data.materials:
        if m is not None and str(m.get("hh_hex", "")).upper() == want and not m.get("hh_gradient"):
            return m
    return None


def _is_area(o, mat):
    return mat is not None and mat.name in {n for n in str(o.get("hh_areas", "")).split("|") if n}


def _area_in_other_materials(o, mat):
    """Surface area (object units) of the faces of `o` that do not have material `mat`."""
    me = o.data
    if not hasattr(me, "polygons") or not len(me.polygons):
        return 0.0
    idx = np.empty(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get("material_index", idx)
    area = np.empty(len(me.polygons), dtype=np.float32)
    me.polygons.foreach_get("area", area)
    own = [i for i, m in enumerate(me.materials) if m == mat]
    return float(area[~np.isin(idx, own)].sum())


def _area_slots(o):
    """Material slots of `o` that hold painted colour areas and are in use."""
    names = {n for n in str(o.get("hh_areas", "")).split("|") if n}
    me = o.data
    if not names or not hasattr(me, "polygons") or len(me.materials) < 2:
        return set()
    idx = np.empty(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get("material_index", idx)
    used = set(np.unique(idx).tolist())
    return {i for i, m in enumerate(me.materials) if m is not None and m.name in names and i in used}


def _set_base_material(o, mat, keep_areas=True):
    """Give `o` the material `mat`; painted colour areas keep theirs unless keep_areas is False."""
    me = o.data
    mats = me.materials
    keep = sorted(_area_slots(o)) if keep_areas else []
    if keep and len(keep) < len(mats):
        idx = np.empty(len(me.polygons), dtype=np.int32)
        me.polygons.foreach_get("material_index", idx)
        remap = np.zeros(len(mats), dtype=np.int32)          # everything that is not an area becomes slot 0
        kept = []
        for new, old in enumerate(keep, 1):
            remap[old] = new
            kept.append(mats[old])
        idx = remap[np.clip(idx, 0, len(mats) - 1)]
        mats.clear()
        mats.append(mat)
        for m in kept:
            mats.append(m)
        me.polygons.foreach_set("material_index", idx)
        me.update()
        _note(f"'{o.name}' keeps its {len(keep)} painted colour area{'s' if len(keep) != 1 else ''}; "
              "only the base colour changed (keep_areas=False paints over them)")
        return
    mats.clear()
    mats.append(mat)
    if "hh_areas" in o.keys():
        del o["hh_areas"]


def _world_mesh_copy(o):
    """New mesh datablock holding the evaluated geometry of `o` in world space."""
    dg = bpy.context.evaluated_depsgraph_get()
    ev = o.evaluated_get(dg)
    me = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=dg)
    me.transform(ev.matrix_world)
    return me


def mirror(target, axis="x", plane=0.0, name=None):
    """Create a mirrored copy across the world plane `axis` = `plane` (default: x = 0).

    Names swap L/R or left/right automatically ('ear_left' -> 'ear_right'), else '_mirror' is appended.
    """
    objs = _objs(target)
    i = _axis_index(axis)
    plane = _f(plane, "plane")
    if name is not None and len(objs) > 1:
        raise HHError("mirror(name=...) only works for a single object.")
    _sync()
    out = []
    for o in objs:
        new_name = name or _mirror_name(o.name)
        if new_name == o.name:
            new_name = o.name + "_mirror"
        me = _world_mesh_copy(o)
        diag = [1.0, 1.0, 1.0, 1.0]
        diag[i] = -1.0
        offs = Vector((0.0, 0.0, 0.0))
        offs[i] = 2.0 * plane
        me.transform(Matrix.Translation(offs) @ Matrix.Diagonal(diag))
        me.flip_normals()
        me.update()
        new = _link_new(new_name, me)
        for k in o.keys():
            if k.startswith("hh_"):
                new[k] = o[k]
        if new.get("hh_merged"):
            new["hh_merged"] = "|".join(_mirror_part(n) for n in str(new["hh_merged"]).split("|") if n)
        _origin_to_center(new)
        _reshade(new)
        out.append(new)
    _sync()
    return out[0] if len(out) == 1 and isinstance(target, (str, bpy.types.Object)) else out


def copy(target, name, at=None, anchor="center"):
    """Duplicate an object under a new name, optionally placing the copy."""
    src = obj(target)
    if str(name) == src.name:
        raise HHError(f"copy(): the new name must differ from the source name {src.name!r}.")
    _sync()
    new_data = src.data.copy() if src.data is not None else None
    kids = _take_existing(str(name))
    new = src.copy()
    new.data = new_data
    new.name = str(name)
    if new_data is not None:
        new_data.name = str(name)
    bpy.context.scene.collection.objects.link(new)
    new.parent = None
    new.matrix_world = src.matrix_world.copy()
    _sync()
    for k in kids:
        if _alive(k):
            _parent_keep(k, new)
    if at is not None:
        place(new, at, anchor)
    return new


def radial(target, count, center=(0.0, 0.0, 0.0), axis="z", angle=360.0):
    """Repeat an object `count` times around an axis through `center` (legs, spokes, petals).

    Returns all instances including the original. Copies are named '<name>_2', '<name>_3', ...
    """
    src = obj(target)
    count = int(count)
    if count < 2:
        return [src]
    c = _vec3(center, "center")
    ax = Vector((0.0, 0.0, 0.0))
    ax[_axis_index(axis)] = 1.0
    total = _f(angle, "angle")
    step = math.radians(total) / (count if abs(total) >= 359.999 else count - 1)
    out = [src]
    for k in range(1, count):
        new = copy(src, f"{src.name}_{k + 1}")
        rot = Matrix.Rotation(step * k, 4, ax)
        new.matrix_world = Matrix.Translation(c) @ rot @ Matrix.Translation(-c) @ src.matrix_world
        out.append(new)
    _sync()
    return out


def delete(target):
    """Delete object(s). A name that is not in the scene is skipped with a note."""
    _sync()

    def present(item):
        # Deleting what is already gone is no reason to fail a whole step: hh.boolean has used up its cutter,
        # hh.join and hh.inlay the parts they were given, and tidy code deletes them once more.
        if item is None:
            return []
        if isinstance(item, bpy.types.Object):
            return [item] if _alive(item) else []
        if isinstance(item, str):
            try:
                return [obj(item)]
            except HHError:
                names = [x.name for x in bpy.data.objects if not x.name.startswith(HARNESS_PREFIX)]
                close = difflib.get_close_matches(item, names, n=3, cutoff=0.5)
                _note(f"delete(): there is no object {item!r}, nothing was deleted"
                      + (f" - did you mean {', '.join(repr(c) for c in close)}?" if close else
                         " (hh.boolean, hh.join and hh.inlay remove the objects they use up).") )
                return []
        try:
            items = list(item)
        except TypeError:
            raise HHError(f"Expected an object, a name or a list of them, got {item!r}") from None
        return [o for sub in items for o in present(sub)]

    for o in (_model_objects() if target is None else present(target)):
        if _alive(o):
            _remove_object(o)
    _sync()


def clear():
    """Delete every model object and unused data (start over)."""
    _sync()
    for o in list(_model_objects()):
        if _alive(o):
            _remove_object(o)
    for coll in (bpy.data.meshes, bpy.data.curves, bpy.data.materials):
        for block in list(coll):
            if block.users == 0:
                coll.remove(block)
    _sync()


# --------------------------------------------------------------------------- combining

def join(targets, name=None):
    """Merge several objects into one mesh (materials are kept). Returns the new object.

    A piece that has no colour yet takes the colour of the first piece that has one: fingers built without a
    colour and joined to a painted hand are skin, not grey.
    """
    objs = _objs(targets)
    if not objs:
        raise HHError("join(): nothing to join.")
    _sync()
    name = str(name) if name else objs[0].name
    props = {k: objs[0][k] for k in objs[0].keys() if k.startswith("hh_")}
    merged, areas = [], []
    for o in objs:
        for part in [o.name] + [x for x in str(o.get("hh_merged", "")).split("|") if x]:
            if part not in merged and part != name:
                merged.append(part)
        areas += [x for x in str(o.get("hh_areas", "")).split("|") if x and x not in areas]
    first = next(((o.name, m) for o in objs if o.type == "MESH" for m in o.data.materials if m is not None), None)
    was_fused = any(o.get("hh_fused") for o in objs)
    kids = [k for o in objs for k in o.children if k not in objs]
    mats, bm, bare = [], bmesh.new(), []
    try:
        for o in objs:
            me = _world_mesh_copy(o)
            slots = [m for m in me.materials]
            if first is not None and not any(m is not None for m in slots):
                slots = [first[1]]
                bare.append(o.name)
            remap = {}
            for si, m in enumerate(slots):
                if m is None:
                    m = material_default()
                if m not in mats:
                    mats.append(m)
                remap[si] = mats.index(m)
            before = len(bm.faces)
            bm.from_mesh(me)
            bm.faces.ensure_lookup_table()
            for f in bm.faces[before:]:
                f.material_index = remap.get(f.material_index, remap.get(0, 0))
            bpy.data.meshes.remove(me)
        for o in objs:
            _remove_object(o)
        new_me = bpy.data.meshes.new(name)
        bm.to_mesh(new_me)
    finally:
        bm.free()
    for m in mats:
        new_me.materials.append(m)
    new_me.update()
    new = _link_new(name, new_me)
    for k, v in props.items():
        new[k] = v
    new.pop("hh_merged", None)
    if was_fused:
        new["hh_fused"] = 1
    if bare:
        _note(f"join: {', '.join(bare[:6])}{' ...' if len(bare) > 6 else ''} had no colour and took "
              f"{first[1].get('hh_hex') or 'the colour'} of '{first[0]}'")
    _remember(new, merged)                             # the report counts these blueprint parts as built
    if areas:
        new["hh_areas"] = "|".join(areas)[:4000]
    _origin_to_center(new)
    _reshade(new)
    _sync()
    for k in kids:
        if _alive(k):
            _parent_keep(k, new)
    _sync()
    return new


def _way(v):
    """A direction in words: 'left-down', 'front'."""
    words = [name for value, (neg, pos) in zip(v, (("left", "right"), ("front", "back"), ("down", "up")))
             if abs(value) > 0.38 for name in ((pos if value > 0 else neg),)]
    return "-".join(words) or "nowhere"


def _onward(o, b):
    """Which way a hand's fingers go when nobody says: onwards from what the hand is attached to - the arm, or
    the body. A foot that stands on the ground points its toes to the front. A hand that is attached to nothing
    points away from the centre line."""
    everything = _bounds_or_none()
    c = b.center
    if everything is not None and b.min.z <= everything.min.z + 0.03 * max(everything.size.z, 1e-9):
        return Vector((0.0, -1.0, 0.0))
    best = None
    for other in _model_objects():
        if other == o:
            continue
        ob = _bounds_or_none(other)
        if ob is None:
            continue
        gap = max(max(ob.min[i] - b.max[i], b.min[i] - ob.max[i]) for i in range(3))
        if gap <= 0.25 * max(b.size) and (best is None or gap < best[0]):
            best = (gap, ob)
    if best is not None:
        away = c - best[1].center
        if away.length > 0.2 * max(b.size):
            return away.normalized()
    if everything is not None and abs(c.x - everything.center.x) > 0.05 * max(everything.size.x, 1e-9):
        return Vector((1.0 if c.x > everything.center.x else -1.0, 0.0, 0.0))
    return Vector((0.0, -1.0, 0.0))


def _material_near(o, point):
    """The material of the face of `o` that is nearest to a world point, or None when that cannot be told."""
    try:
        loc, _normal, index, _dist = _bvh(o).find_nearest(o.matrix_world.inverted() @ Vector(point))
        if loc is None or index is None or index >= len(o.data.polygons):
            return None
        slot = o.data.polygons[index].material_index
        return o.data.materials[slot] if slot < len(o.data.materials) else None
    except Exception:
        return None


def fingers(target, count=4, length=None, radius=None, direction=None, spread=None, thumb=True, tip=0.85,
            at=None, size=None, symmetry=None, **kw):
    """Give a hand that exists its fingers - or a foot its toes, a paw its claws.

    They are short round bars that grow out of the hand, fanned out, and become part of it (the object keeps
    its name, colour and finish). count = how many, without the thumb. direction = where they point: 'left',
    'front-down', a vector; omitted = onwards from the arm the hand is attached to (for a foot on the ground: to
    the front). length = how far they stand out of the hand, radius = their thickness; both default to what
    suits the size of the hand. spread = the angle of the fan in degrees. thumb=True adds a thumb at the side.
    tip = thickness at the end relative to the root: 0.85 for fingers, about 0.2 for claws. The fan lies across
    the thin side of the hand; a round hand shows its open palm to the front (palm down if the fingers point to
    the front themselves).

    hh.fingers('hand_L', 3)                                       # cartoon hand: three fingers and a thumb
    hh.fingers(['foot_L', 'foot_R'], 3, thumb=False, tip=0.2)     # claws on both feet
    Build one hand and hh.mirror it, or pass both.

    A hand that is no object of its own any more (fused or joined into the body) is given by its place:
    hh.fingers('body', 3, at=(-0.45, -0.05, 0.68), size=0.14, symmetry='x')
    at = the centre of the hand, size = its width (or (x, y, z) extents), symmetry='x' = the other hand as well.
    Without a direction the fingers then point away from the middle of the object.
    """
    for alias in ("n", "number", "fingers"):
        if alias in kw:
            count = kw.pop(alias)
    for alias in ("len", "finger_length"):
        if alias in kw:
            length = kw.pop(alias) if length is None else length
    for alias in ("r", "thickness", "finger_radius"):
        if alias in kw:
            radius = kw.pop(alias) if radius is None else radius
    _done(kw, "fingers")
    count = int(count)
    if count < 0 or count > 8 or (count == 0 and not thumb):
        raise HHError("fingers(): count is the number of fingers without the thumb, 1 to 8 (0 with thumb=True for a thumb only).")
    for name in [target] if isinstance(target, str) else [t for t in target if isinstance(t, str)] \
            if isinstance(target, (list, tuple)) else []:
        if bpy.data.objects.get(name) is None:
            host = next((x for x in _model_objects() if name in str(x.get("hh_merged", "")).split("|")), None)
            if host is not None:
                raise HHError(f"fingers(): '{name}' is part of '{host.name}' now (joined or fused), so it has no size of "
                              f"its own. Give its place instead: hh.fingers('{host.name}', {count}, at=(x, y, z) of the "
                              "hand's centre, size=its width, symmetry='x' for both hands).")
    objs = _objs(target)
    if not objs:
        raise HHError("fingers(): no hand given.")
    given = _direction(direction, "direction") if direction is not None else None
    if given is not None and given.length < 1e-9:
        raise HHError("fingers(): direction must point somewhere, e.g. 'left', 'front-down' or (1, -0.3, -0.5).")
    # the hands to work on: (object, centre, half extents, which way when no direction is given)
    hands = []
    if at is not None:
        if len(objs) != 1:
            raise HHError("fingers(): with at= give ONE object - the one the hand is part of.")
        o = objs[0]
        _sync()
        whole = bounds(o)
        centre = _vec3(at, "at")
        if size is None:
            half = Vector((1.0, 1.0, 1.0)) * (0.05 * max(whole.size))
        elif isinstance(size, (int, float)):
            half = Vector((1.0, 1.0, 1.0)) * (abs(float(size)) / 2.0)
        else:
            half = Vector([abs(v) / 2.0 for v in _size3(size, what="size")])
        if min(half) < 1e-6:
            raise HHError("fingers(): size is the width of the hand, e.g. size=0.12.")
        places = [centre]
        if symmetry is not None:
            if str(symmetry).lower() not in ("x", "true", "1", "yes"):
                raise HHError("fingers(): symmetry='x' makes the hand on the other side as well; nothing else is known.")
            if abs(centre.x) > 1e-6:
                places.append(Vector((-centre.x, centre.y, centre.z)))
        for place in places:
            away = place - whole.center
            hands.append((o, place, half, away.normalized() if away.length > 1e-6 else Vector((0.0, -1.0, 0.0))))
    else:
        if size is not None or symmetry is not None:
            raise HHError("fingers(): size= and symmetry= go with at= (a hand that is part of a bigger object). A hand "
                          "that is an object of its own has its size already; pass both hands as a list.")
        for o in objs:
            _sync()
            b = bounds(o)
            if min(b.size) < 2e-6:
                raise HHError(f"fingers(): '{o.name}' is flat - a hand needs some thickness.")
            hands.append((o, b.center.copy(), b.size / 2, None))
    first_side = None
    out = []
    for o, c, half, away in hands:
        if given is not None:
            d = given.normalized()
            side = 0 if abs(c.x) < 1e-6 else (1 if c.x > 0 else -1)
            if first_side is None:
                first_side = side
            elif side and first_side and side != first_side:
                d = Vector((-d.x, d.y, d.z))               # the twin on the other side of x = 0 points the other way
        else:
            d = away if away is not None else _onward(o, bounds(o))

        def reach(u):
            """How far the hand extends from its centre in direction u (as an ellipsoid in its box)."""
            return math.sqrt(sum((half[i] * u[i]) ** 2 for i in range(3)))

        # the palm is the thin side of the hand; the fingers fan out in the plane across it
        free = [i for i in range(3) if abs(d[i]) < 0.8] or [0, 1, 2]        # the axes that do not run along the fingers
        flat = min(free, key=lambda i: half[i])
        rest = [half[i] for i in free if i != flat]
        if rest and half[flat] > 0.85 * min(rest):
            # A ball has no thin side. An open hand is drawn with its palm to the viewer, so the fan lies in the
            # picture and reads as fingers; side by side from front to back they are one spike in the front
            # view. Fingers that point to the front themselves (a hand held out, toes) lie flat: palm down.
            flat = 1 if 1 in free else (2 if 2 in free else free[0])
        thin = Vector([1.0 if i == flat else 0.0 for i in range(3)])
        normal = (thin - d * thin.dot(d)).normalized()
        side_axis = d.cross(normal).normalized()
        # The fingers stand side by side across the hand, with a gap between them, and fan out a little: that is
        # what makes them read as fingers and not as a ridged mitten.
        across = 0.62 * reach(side_axis)                                    # the outermost roots, from the middle
        pitch = 2.0 * across / (count - 1) if count > 1 else 0.65 * reach(side_axis)
        r = abs(_f(radius, "radius")) if radius is not None else min(0.46 * pitch, 0.9 * reach(normal))
        if length is not None:
            long = abs(_f(length, "length"))
        elif _state["style"].get("name") == "realistic":
            long = min(1.7 * reach(d), 9.0 * r)           # a real finger is about as long as the palm
        else:
            long = max(min(1.1 * reach(d), 4.5 * r), 2.2 * r)   # stylised hands and paws: short and stubby
        fan = math.radians(_f(spread, "spread") if spread is not None else min(50.0, 12.0 * max(count - 1, 0)))
        taper = max(0.05, min(1.5, _f(tip, "tip")))
        if length is None and taper < 0.5:
            long *= 0.7                                   # claws and pointed toes are shorter than fingers
        mats = [m for m in getattr(o.data, "materials", []) if m is not None]
        here = _material_near(o, c) if at is not None else None      # a fused body has many colours: the hand's
        look = {"material": here or mats[0]} if (here or mats) else {}
        made = []
        for i in range(count):
            t = (2.0 * i / (count - 1) - 1.0) if count > 1 else 0.0          # -1 .. 1 across the hand
            angle = t * fan / 2.0
            f = (d * math.cos(angle) + side_axis * math.sin(angle)).normalized()
            own = long * (1.0 - 0.18 * t * t)                                # the middle ones are the longest
            root = c + d * (0.55 * reach(d)) + side_axis * (t * across)      # inside the hand, towards its far end
            end = root + f * max(0.45 * reach(d) + own - r * taper, 0.5 * r)
            made.append(limb(f"{o.name}_finger{i + 1}", root - f * (0.5 * r), end, r, radius_end=r * taper,
                             caps="round", **look))
        if thumb:
            # at the side that faces the front or the top; with the fingers pointing to the front: the inner side
            best = max((side_axis, -side_axis), key=lambda v: v.dot(Vector((0.0, -0.7, 0.7))))
            if abs(side_axis.dot(Vector((0.0, -0.7, 0.7)))) < 0.2 and abs(c.x) > 1e-6:
                best = side_axis if (side_axis.x > 0) != (c.x > 0) else -side_axis
            f = (d * 0.45 + best * 0.9).normalized()
            thick = min(1.15 * r, 0.9 * reach(normal))
            start = c + f * (0.5 * reach(f))
            end = c + f * (reach(f) + 0.7 * long - thick * taper)
            made.append(limb(f"{o.name}_thumb", start, end, thick, radius_end=thick * taper, caps="round", **look))
        name = o.name
        new = join([o] + made, name)
        where = f" at ({c.x:.2f}, {c.y:.2f}, {c.z:.2f})" if at is not None else ""
        _note(f"fingers: {count} finger{'s' if count != 1 else ''}{' and a thumb' if thumb else ''} on '{name}'{where}, "
              f"pointing {_way(d)} (they stand out {long:.3f} m, radius {r:.3f} m)")
        if at is not None:
            out = [new]                                                    # both hands are part of the one object,
            hands[:] = [(new, c2, h2, a2) for _o, c2, h2, a2 in hands]     # and the next one grows out of the joined one
        else:
            out.append(new)
    _sync()
    return out[0] if len(out) == 1 and isinstance(target, (str, bpy.types.Object)) else out


def boolean(target, cutter, op="difference", keep_cutter=False):
    """Boolean `target` with `cutter` object(s). op: 'difference' (cut), 'union', 'intersect'."""
    o = _ensure_mesh(obj(target))
    ops = {"difference": "DIFFERENCE", "subtract": "DIFFERENCE", "cut": "DIFFERENCE", "union": "UNION",
           "add": "UNION", "intersect": "INTERSECT", "intersection": "INTERSECT"}
    key = str(op).lower()
    if key not in ops:
        raise HHError(f"boolean op must be 'difference', 'union' or 'intersect', got {op!r}")
    cutters = [c for c in _objs(cutter) if c != o]
    for c in cutters:
        c = _ensure_mesh(c)
        mod = o.modifiers.new(HARNESS_PREFIX + "bool", "BOOLEAN")
        mod.operation = ops[key]
        mod.object = c
        try:
            mod.solver = "EXACT"
        except Exception:
            pass
        _sync()
        _apply_modifiers(o)
    if not keep_cutter:
        for c in cutters:
            if _alive(c):
                _remove_object(c)
    if not len(o.data.polygons):
        _note(f"boolean left '{o.name}' with no geometry (cutter covers it entirely?)")
    _origin_to_center(o)
    _reshade(o)
    _sync()
    return o


def fuse(targets, name=None, detail=None, smooth=2, voxel=None):
    """Melt overlapping objects into ONE seamless piece of clay (creatures, cartoon bodies, clouds, rocks).

    Colours are kept: every part of the new surface takes the colour of the part it came from.
    A single object works too: it becomes evenly dense clay, ready for hh.sculpt.
    detail = size of the smallest feature kept, in metres (default: set by the style, about 1/100 of the
             largest dimension).
    smooth = how strongly the seams are blended (0 = crisp).
    """
    import hh_sculpt
    objs = _objs(targets)
    if not objs:
        raise HHError("fuse(): nothing to fuse.")
    if detail is None:
        detail = voxel
    several = [x.name for x in objs] if len(objs) > 1 else []
    o = join(objs, name) if len(objs) > 1 or (name and str(name) != objs[0].name) else _ensure_mesh(objs[0])
    if not len(o.data.polygons):
        raise HHError(f"fuse(): '{o.name}' has no faces.")
    if several:
        # said every time: a part in the wrong size or place can be put right with one line before this, and
        # only by reshaping afterwards
        _note(f"fuse: {', '.join(several[:8])}{' ...' if len(several) > 8 else ''} are ONE object now ('{o.name}') "
              "and can no longer be moved or resized one by one. A region can still be shifted with "
              f"hh.sculpt('{o.name}', 'grab', at=(x, y, z), radius=r, move=(dx, dy, dz)).")
    b = bounds(o)
    biggest = max(b.size)
    v = abs(_f(detail, "detail")) if detail else biggest / max(24.0, float(_state["style"].get("fuse_res", 80)))
    v = max(v, biggest / max(24.0, float(_state["style"].get("fuse_max", 260))), 1e-5)
    colours = hh_sculpt.snapshot_colours(o)
    mod = o.modifiers.new(HARNESS_PREFIX + "remesh", "REMESH")
    mod.mode = "VOXEL"
    mod.voxel_size = v
    mod.use_smooth_shade = True
    _sync()
    _apply_modifiers(o)
    if not len(o.data.polygons):
        raise HHError(f"fuse(): nothing was left of '{o.name}' - detail={v:g} m is too coarse for an object "
                      f"{biggest:g} m in size, or the parts are open surfaces without volume.")
    hh_sculpt.restore_colours(o, colours)
    iters = max(0, min(int(smooth), 20))
    if iters:
        def _smooth(bm):
            for _ in range(iters):
                bmesh.ops.smooth_vert(bm, verts=bm.verts, factor=0.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
        _edit_bm(o, _smooth)
    _shade_one(o, "flat" if _state["style"]["shade"] == "flat" else "smooth")
    _origin_to_center(o)
    o["hh_fused"] = 1                # the report says so: what is one skin already is not melted a second time
    _sync()
    return o


# --------------------------------------------------------------------------- shaping

def shade(target, mode=None, angle=None):
    """Set shading: 'smooth', 'flat' or 'auto' (smooth with creases sharper than `angle` degrees)."""
    for o in _objs(target):
        if o.type == "MESH":
            _shade_one(o, mode or _state["style"]["shade"], angle)


def bevel(target, width, segments=None, angle=30.0):
    """Round all edges sharper than `angle` degrees by `width` metres."""
    w = abs(_f(width, "width"))
    for o in _objs(target):
        b = bounds(o)
        dims = [d for d in b.size if d > 1e-9] or [w]
        _edit_bm(o, lambda bm, ww=min(w, 0.45 * min(dims)): _bm_bevel(bm, ww, segments, angle))


def subsurf(target, levels=1):
    """Subdivision-surface smoothing (rounds and densifies the mesh). levels 1-3."""
    lv = max(1, min(int(levels), 3))
    for o in _objs(target):
        o = _ensure_mesh(o)
        if len(o.data.polygons) * (4 ** lv) > 1_500_000:
            _note(f"subsurf skipped on '{o.name}': result would exceed 1.5M faces")
            continue
        mod = o.modifiers.new(HARNESS_PREFIX + "subsurf", "SUBSURF")
        mod.levels = mod.render_levels = lv
        _sync()
        _apply_modifiers(o)
        if o.get("hh_shade") != "flat":
            _shade_one(o, "smooth")


def densify(target, cuts=1):
    """Add geometry without changing the shape (needed before bend/twist/deform/noise on coarse meshes)."""
    n = max(1, min(int(cuts), 6))
    for o in _objs(target):
        _edit_bm(o, lambda bm: bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=n, use_grid_fill=True))


def solidify(target, thickness):
    """Give a thin surface real thickness (metres). Positive grows outward."""
    t = _f(thickness, "thickness")
    for o in _objs(target):
        o = _ensure_mesh(o)
        mod = o.modifiers.new(HARNESS_PREFIX + "solid", "SOLIDIFY")
        mod.thickness = abs(t)
        mod.offset = 1.0 if t >= 0 else -1.0
        _sync()
        _apply_modifiers(o)
        _reshade(o)


def decimate(target, ratio=None, tris=None):
    """Reduce triangle count: ratio (0..1) or an approximate target `tris`."""
    for o in _objs(target):
        o = _ensure_mesh(o)
        o.data.calc_loop_triangles()
        cur = len(o.data.loop_triangles)
        if not cur:
            continue
        r = (float(tris) / cur) if tris else (_f(ratio, "ratio") if ratio is not None else 0.5)
        r = max(0.01, min(1.0, r))
        if r >= 0.999:
            continue
        mod = o.modifiers.new(HARNESS_PREFIX + "decimate", "DECIMATE")
        mod.ratio = r
        _sync()
        _apply_modifiers(o)
        _reshade(o)


def _slice_along(o, axis_i, count):
    """Insert edge loops perpendicular to a world axis so the mesh can bend smoothly."""
    o = _ensure_mesh(o)
    b = bounds(o)
    lo, hi = b.min[axis_i], b.max[axis_i]
    if hi - lo < 1e-9 or count < 2:
        return o
    _sync()
    mw = o.matrix_world
    inv = mw.inverted()
    n_world = Vector((0.0, 0.0, 0.0))
    n_world[axis_i] = 1.0
    n_local = (mw.to_3x3().transposed() @ n_world).normalized()

    def cut(bm):
        for k in range(1, count):
            p_world = b.center.copy()
            p_world[axis_i] = lo + (hi - lo) * k / count
            bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], dist=1e-7,
                                   plane_co=inv @ p_world, plane_no=n_local, clear_inner=False, clear_outer=False)
    return _edit_bm(o, cut)


def taper(target, top=0.5, bottom=1.0, axis="z"):
    """Scale the cross-section along `axis`: `bottom` factor at the low end to `top` factor at the high end."""
    i = _axis_index(axis)
    others = [k for k in range(3) if k != i]
    top, bottom = _f(top, "top"), _f(bottom, "bottom")
    for o in _objs(target):
        def fn(p, i=i):
            lo, hi = p[:, i].min(), p[:, i].max()
            if hi - lo < 1e-12:
                return p
            t = (p[:, i] - lo) / (hi - lo)
            s = bottom + (top - bottom) * t
            out = p.copy()
            for k in others:
                c = (p[:, k].min() + p[:, k].max()) / 2
                out[:, k] = c + (p[:, k] - c) * s
            return out
        _edit_world(o, fn)


def bend(target, angle, axis="z", toward="x"):
    """Bend an object by `angle` degrees along `axis`, curving toward `toward` ('x', '-x', 'y', ...).

    The low end along `axis` stays fixed. Edge loops are added automatically.
    """
    i = _axis_index(axis)
    d = _direction(toward, "toward")
    j = max((k for k in range(3) if k != i), key=lambda k: abs(d[k]))
    sign = 1.0 if d[j] >= 0 else -1.0
    theta = math.radians(_f(angle, "angle")) * sign
    if abs(theta) < 1e-9:
        return
    for o in _objs(target):
        o = _slice_along(o, i, 16)

        def fn(p, i=i, j=j):
            lo, hi = p[:, i].min(), p[:, i].max()
            length = hi - lo
            if length < 1e-12:
                return p
            k = theta / length
            radius = 1.0 / k
            c = (p[:, j].min() + p[:, j].max()) / 2
            s = p[:, i] - lo
            dj = p[:, j] - c
            ang = k * s
            out = p.copy()
            out[:, j] = c + radius - (radius - dj) * np.cos(ang)
            out[:, i] = lo + (radius - dj) * np.sin(ang)
            return out
        _edit_world(o, fn)


def twist(target, angle, axis="z"):
    """Twist an object by `angle` degrees from the low end to the high end of `axis`."""
    i = _axis_index(axis)
    a, b_ = [k for k in range(3) if k != i]
    total = math.radians(_f(angle, "angle"))
    for o in _objs(target):
        o = _slice_along(o, i, 16)

        def fn(p, i=i, a=a, b_=b_):
            lo, hi = p[:, i].min(), p[:, i].max()
            if hi - lo < 1e-12:
                return p
            t = (p[:, i] - lo) / (hi - lo) * total
            if i == 1:
                t = -t
            ca, cb = (p[:, a].min() + p[:, a].max()) / 2, (p[:, b_].min() + p[:, b_].max()) / 2
            da, db = p[:, a] - ca, p[:, b_] - cb
            out = p.copy()
            out[:, a] = ca + da * np.cos(t) - db * np.sin(t)
            out[:, b_] = cb + da * np.sin(t) + db * np.cos(t)
            return out
        _edit_world(o, fn)


def deform(target, fn, slices=0, axis="z"):
    """Free-form sculpt: fn(p, t) -> new position for every vertex.

    p = world position (x, y, z); t = position inside the bounding box, each 0..1
    (t.z = 0 at the bottom, 1 at the top). slices=N first adds N edge loops along `axis`.
    Example - pinch the waist: hh.deform(o, lambda p, t: (p.x*(1-0.3*math.sin(t.z*math.pi)), p.y, p.z))
    """
    if not callable(fn):
        raise HHError("deform(): fn must be a function (p, t) -> (x, y, z)")
    for o in _objs(target):
        if slices:
            o = _slice_along(o, _axis_index(axis), max(2, min(int(slices), 64)))

        def apply(pts):
            lo, hi = pts.min(axis=0), pts.max(axis=0)
            span = np.where((hi - lo) < 1e-12, 1.0, hi - lo)
            out = np.empty_like(pts)
            for k in range(len(pts)):
                p = Vector(pts[k].tolist())
                t = Vector(((pts[k] - lo) / span).tolist())
                out[k] = tuple(fn(p, t))
            return out
        _edit_world(o, apply)


def noise(target, strength=0.02, scale=1.0, seed=0):
    """Roughen a surface: push vertices along their normals by smooth noise (rocks, foliage, terrain)."""
    from mathutils import noise as mnoise
    st, sc = _f(strength, "strength"), max(1e-6, abs(_f(scale, "scale")))
    off = Vector((seed * 17.31, seed * 5.77, seed * 9.13))
    for o in _objs(target):
        def fn(bm):
            bm.normal_update()
            for v in bm.verts:
                n = mnoise.noise((v.co + off) / sc)
                v.co += v.normal * (n * st)
        _edit_bm(o, fn)
        _origin_to_center(o)


def sculpt(target, brush="draw", at=None, radius=None, strength=None, **options):
    """Sculpt the surface like clay: the brush acts around `at` and fades out at `radius` (metres).

    at = a point (x, y, z) | a list of points (a stroke) | a side of the object: 'front', 'top-left', ...
         Points are snapped onto the surface, so they only need to be close to it.
    brush:
      'draw'     raise a bump, or a ridge along a stroke; strength = metres (negative = dent)
      'inflate'  swell along the surface normals; strength = metres (negative = shrink)
      'grab'     drag the region like clay: move=(dx, dy, dz) in metres
      'smooth'   relax bumps, blend transitions; strength 0..1
      'flatten'  press flat; strength 0..1 (direction='up' fixes the plane's normal)
      'pinch'    pull the surface towards the stroke, tightening an edge; strength 0..1
      'crease'   cut a sharp groove along a stroke; strength = depth in metres (negative = sharp ridge)
      'twist'    rotate the region around the surface normal; strength = degrees
    symmetry='x' repeats the stroke mirrored on the other side (left/right).
    falloff = 'smooth' (default) | 'round' | 'sharp' | 'linear' | 'flat'.
    Detail is added under the brush automatically, so it works on any mesh; for organic bodies
    first melt the parts together with hh.fuse.
    Example - a nose:      hh.sculpt('head', 'grab', at='front', radius=0.05, move=(0, -0.04, 0))
    Example - eye sockets: hh.sculpt('head', 'draw', at=(0.05, -0.11, 1.52), radius=0.03, strength=-0.012, symmetry='x')
    """
    import hh_sculpt
    opts = dict(options)
    kw = {}
    for key, aliases in (("move", ("move", "offset", "delta", "vector", "by")), ("direction", ("direction", "normal", "axis", "along")),
                         ("symmetry", ("symmetry", "mirror", "symmetric", "sym")), ("falloff", ("falloff", "profile", "curve")),
                         ("detail", ("detail", "refine", "dyntopo")), ("repeat", ("repeat", "iterations", "times"))):
        for alias in aliases:
            if alias in opts:
                kw[key] = opts.pop(alias)
                break
    if radius is None:
        radius = opts.pop("size", opts.pop("r", None))
    if at is None:
        at = opts.pop("point", opts.pop("points", opts.pop("center", opts.pop("path", opts.pop("stroke", None)))))
    if strength is None:
        strength = opts.pop("amount", opts.pop("depth", opts.pop("height", None)))
    _done(opts, "sculpt")
    return hh_sculpt.sculpt(target, brush, at, radius, strength, **kw)


# --------------------------------------------------------------------------- materials

def _set_input(node, names, value):
    for n in names:
        sock = node.inputs.get(n)
        if sock is not None:
            try:
                sock.default_value = value
            except Exception:
                continue
            return True
    return False


def _principled(mat):
    try:
        mat.use_nodes = True
    except Exception:
        pass
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None) or nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(bsdf.outputs[0], out.inputs[0])
    return bsdf


def material(name, color=None, roughness=None, metallic=None, emission=None, emission_strength=None,
             alpha=None, transmission=None, finish=None):
    """Create or update a named PBR material. Colours are sRGB: '#RRGGBB', a colour name or (r, g, b) 0..1.

    roughness 0 = mirror-glossy .. 1 = matte.  metallic 1 for metals.  emission=colour makes it glow.
    alpha < 1 = see-through.  transmission 1 = glass.
    finish = what it is made of - 'plastic', 'metal', 'wood', 'fabric', 'fur', 'leather', 'stone', 'rubber',
             'ceramic', 'clay', 'skin', 'glass': the fine texture of the surface in the final render and the
             final textures. It also sets a fitting roughness (and metallic for 'metal') unless you give them.
    """
    name = str(name)
    if _texture_of(name):                     # the name of a generated texture: its material; a colour tints it
        import hh_texture
        name, color = hh_texture.material(name, tint=color).name, None
    mat = bpy.data.materials.get(name)
    fresh = mat is None
    if fresh:
        mat = bpy.data.materials.new(name)
    bsdf = _principled(mat)
    kind = None
    if finish is not None:
        import hh_finish
        kind = hh_finish.resolve(finish)
        if kind is None:
            _note(f"unknown finish {finish!r} - the surface stays plain. Finishes: {', '.join(hh_finish.NAMES)}")
        else:
            was, now = hh_finish.preset(hh_finish.of(mat)), hh_finish.preset(kind)
            if roughness is None:
                roughness = now.get("roughness")
            if metallic is None:            # 'metal' makes it a metal; leaving 'metal' makes it one no longer
                metallic = now.get("metallic", 0.0 if "metallic" in was else None)
            if transmission is None:
                transmission = now.get("transmission", 0.0 if "transmission" in was else None)
            hh_finish.note(mat, kind)
    if color is not None:
        lin = _to_linear(_rgb(color))
        _set_input(bsdf, ("Base Color",), (*lin, 1.0))
        mat.diffuse_color = (*lin, mat.diffuse_color[3])
        mat["hh_hex"] = _hex(_rgb(color))
    if roughness is None and fresh:
        roughness = _state["style"].get("roughness", 0.5)
    if roughness is not None:
        r = max(0.0, min(1.0, _f(roughness, "roughness")))
        _set_input(bsdf, ("Roughness",), r)
        mat.roughness = r
    if metallic is not None:
        m = max(0.0, min(1.0, _f(metallic, "metallic")))
        _set_input(bsdf, ("Metallic",), m)
        mat.metallic = m
    if emission is not None:
        _set_input(bsdf, ("Emission Color", "Emission"), (*_to_linear(_rgb(emission)), 1.0))
        _set_input(bsdf, ("Emission Strength",), _f(emission_strength if emission_strength is not None else 2.0))
    elif emission_strength is not None:
        _set_input(bsdf, ("Emission Strength",), _f(emission_strength))
    if alpha is not None:
        a = max(0.0, min(1.0, _f(alpha, "alpha")))
        _set_input(bsdf, ("Alpha",), a)
        mat.diffuse_color = (*tuple(mat.diffuse_color)[:3], a)
        if a < 0.999:
            if hasattr(mat, "surface_render_method"):
                try:
                    mat.surface_render_method = "BLENDED"
                except Exception:
                    pass
            if hasattr(mat, "blend_method"):
                try:
                    mat.blend_method = "BLEND"
                except Exception:
                    pass
    if transmission is not None:
        _set_input(bsdf, ("Transmission Weight", "Transmission"), max(0.0, min(1.0, _f(transmission, "transmission"))))
    return mat


def _resolve_material(color=None, material_=None, props=None):
    props = {k: v for k, v in (props or {}).items() if v is not None}
    for ref, tint in ((material_, color), (color, None)):
        if _texture_of(ref):                  # a generated texture is used like a colour
            return material(ref, color=tint, **props)

    def _is_colour(x):
        try:
            _rgb(x)
            return True
        except HHError:
            return False

    if material_ is not None:
        if isinstance(material_, bpy.types.Material):
            mat = material_
        elif isinstance(material_, str):
            mat = bpy.data.materials.get(material_)
            if mat is None and color is not None:
                return material(material_, color=color, **props)
            if mat is None and not _is_colour(material_):
                raise HHError(f"No material named {material_!r}. Create it first with "
                              f"hh.material({material_!r}, color='#RRGGBB') or pass color='#RRGGBB'.")
            if mat is None:
                color = material_
        else:
            raise HHError(f"material must be a material or its name, got {material_!r}")
        if mat is not None:
            if color is not None or props:
                material(mat.name, color=color, **props)
            return mat
    if color is None:
        raise HHError("paint(): give a colour or a material.")
    if isinstance(color, bpy.types.Material):
        return material(color.name, **props) if props else color
    if isinstance(color, str) and bpy.data.materials.get(color) is not None and not _is_colour(color):
        return material(color, **props) if props else bpy.data.materials[color]
    rgb = _rgb(color)
    tag = _hex(rgb)[1:]
    for key in ("roughness", "metallic", "alpha", "transmission", "emission_strength"):
        if key in props:
            tag += f"_{key[0]}{int(round(float(props[key]) * 100))}"
    if "emission" in props:
        tag += "_e" + _hex(_rgb(props["emission"]))[1:]
    if "finish" in props:
        import hh_finish
        kind = hh_finish.resolve(props["finish"])
        if kind is not None:                      # 'plain' too: meant to be plain is not the same as never said
            tag += "_" + (kind or "plain")
    return material("mat_" + tag, color=rgb, **props)


def paint(target, color=None, material=None, **props):
    """Give object(s) one colour or material: paint(obj, '#C83232', roughness=0.4) or paint(obj, material='wood').

    finish='fur' | 'fabric' | 'wood' | 'metal' ... says what it is made of (see hh.finish).
    Colour areas painted with hh.patch / hh.inlay / hh.paint_faces stay; keep_areas=False paints over them too.
    """
    props = dict(props)
    kw = {}
    for key in ("roughness", "metallic", "emission", "emission_strength", "alpha", "transmission", "finish"):
        val = _pop(props, key, _MISSING)
        if val is not _MISSING:
            kw[key] = val
    if color is None:
        color = _pop(props, "color")
    if material is None:
        material = _pop(props, "material")
    keep_areas = bool(props.pop("keep_areas", props.pop("keep_patches", True)))
    _done(props, "paint")
    if color is None and material is None and set(kw) == {"finish"}:
        finish(target, kw["finish"])               # only what it is made of: the colours stay
        return None
    mat = _resolve_material(color, material, kw)
    for o in _objs(target):
        if o.type not in MODEL_TYPES:
            continue
        _set_base_material(o, mat, keep_areas)
    return mat


def paint_faces(target, color=None, where=None, material=None, **props):
    """Paint only some faces of an object.

    where = 'top' | 'bottom' | 'front' | 'back' | 'left' | 'right' (faces pointing that way),
    or a function (center, normal) -> bool using world-space vectors,
    or a round patch on the surface: at=(x, y, z) (or a stroke of points, or a side name), radius=metres,
    symmetry='x' for the same patch on the other side.
    Example - snow on upward faces: hh.paint_faces(rock, 'white', where=lambda c, n: n.z > 0.6)
    Example - a lighter muzzle:     hh.paint_faces('creature', '#FBE3C2', at=(0, -0.2, 0.5), radius=0.06)
    """
    props = dict(props)
    at = props.pop("at", props.pop("center", props.pop("point", None)))
    radius = props.pop("radius", props.pop("r", None))
    size = props.pop("size", None)
    symmetry = props.pop("symmetry", props.pop("mirror", None))
    name = props.pop("name", None)
    corner = _patch_corner(props.pop("shape", props.pop("outline", None)), props.pop("corner", props.pop("corners", None)))
    finish = {k: v for k, v in props.items() if v is not None}
    if at is not None or ((radius is not None or size is not None) and isinstance(where, (tuple, list, Vector))):
        import hh_sculpt
        total = 0
        targets = [o for o in _objs(target) if o.type in MODEL_TYPES]
        done = {o.name for o in targets}
        fresh = []

        def area(o, where_, symmetry_, report, side=""):
            """Paint one area on `o`; returns the face count."""
            label = o.name
            own = _own_material(o, color, material, finish)
            if own is None and not fresh:
                fresh.append(_resolve_material(color, material, finish))
            mat = own if own is not None else fresh[0]
            erase = own is not None and not _is_area(o, own)        # the object's base colour: the area goes away
            report = {} if report is None else report
            other = _area_in_other_materials(o, own) if erase else 0.0
            count = hh_sculpt.paint_region(o, mat, where_, radius, symmetry_, size, report=report, fresh=not erase,
                                           corner=corner)
            if count and erase:
                if other - _area_in_other_materials(obj(label), own) > 1e-9 + 1e-4 * other:
                    _note(f"'{label}'{side}: {count} faces are back in the base colour of the object - "
                          "a colour area there is gone or smaller")
                else:
                    _note(f"'{label}'{side}: that part of the surface already had the object's own colour - "
                          "nothing changed. To take a colour area away, paint over the place where it is.")
            elif count:
                _note(f"colour area on '{label}'{side}: {count} faces, flush with the surface"
                      + (" (it replaces the older area of this colour there)" if report.pop("replaced", 0) else ""))
                _mark_area(obj(label), mat)
            return count

        for o in targets:
            label, found = o.name, {}
            count = area(o, at if at is not None else where, symmetry, found)
            if count:
                if name:
                    _remember(obj(label), [str(name)])
            else:
                _note(f"colour area on '{label}': nothing of its surface lies there - nothing was painted. "
                      "Give `at` as a point on that object, e.g. hh.surface_point(obj, 'front').")
            total += count
            if found.get("mirror") is not None:
                # symmetry on a one-sided object ('leg_L'): the mirrored area belongs to the object on the other side
                twin = _mirror_part(label)
                if twin != label and twin not in done and exists(twin) and obj(twin).type in MODEL_TYPES:
                    more = area(obj(twin), found["mirror"], None, None, " (the mirrored side)")
                    if more and name:
                        _remember(obj(twin), [_mirror_part(str(name))])
                    total += more
                elif twin not in done:
                    _note(f"symmetry: '{label}' has no surface on the other side and there is no '{twin}' - "
                          "the mirrored area was not painted. Paint the object on the other side by its own name.")
        return total
    if where is None:
        raise HHError("paint_faces(): say which faces - where='top' / 'front' / ..., where=lambda center, normal: ..., "
                      "or a patch with at=(x, y, z), radius=r.")
    if isinstance(where, str):
        d = _direction(where, "where").normalized()
        pred = lambda c, n: n.dot(d) > 0.5
    elif callable(where):
        try:
            argc = where.__code__.co_argcount
        except AttributeError:
            argc = 2
        pred = where if argc >= 2 else (lambda c, n: where(c))
    else:
        raise HHError("paint_faces(): `where` must be a direction name or a function.")
    total = 0
    new = None                                      # made when the first object needs a material it does not have yet
    for o in _objs(target):
        o = _ensure_mesh(o)
        me = o.data
        if not len(me.materials):
            me.materials.append(material_default())
        own = _own_material(o, color, material, finish)
        if own is None and new is None:
            new = _resolve_material(color, material, finish)
        mat = own if own is not None else new
        base = own is not None and not _is_area(o, own)      # the object's own colour: those faces are plain again
        idx = next((i for i, m in enumerate(me.materials) if m == mat), None)
        if idx is None:
            me.materials.append(mat)
            idx = len(me.materials) - 1
        _sync()
        mw = o.matrix_world
        nm = mw.to_3x3().inverted().transposed()
        count = 0
        for p in me.polygons:
            if pred(mw @ p.center, (nm @ p.normal).normalized()):
                p.material_index = idx
                count += 1
        me.update()
        if 0 < count < len(me.polygons) and not base:
            _mark_area(o, mat)
        total += count
        _note(f"paint_faces: {count}/{len(me.polygons)} faces of '{o.name}' painted")
    return total


_PATCH_OVALS = ("oval", "ellipse", "round", "circle", "disc", "disk", "spot", "dot")
_PATCH_RECTS = ("rect", "rectangle", "rectangular", "square", "box", "panel", "rounded", "rounded_rect", "label",
                "screen", "window")


def _patch_corner(shape, corner):
    """How a colour area is outlined: None = an oval, 0 .. 1 = a rectangle with corners rounded that much."""
    kind = "oval" if shape is None else str(shape).strip().lower().replace(" ", "_").replace("-", "_")
    if kind in _PATCH_OVALS and corner is None:
        return None
    if kind not in _PATCH_OVALS + _PATCH_RECTS:
        raise HHError(f"patch(): shape must be 'oval' or 'rect', got {shape!r}")
    if corner is None:                     # a faceted style wants sharp corners, a soft one rounded ones
        return 0.0 if _state["style"].get("shade") == "flat" else 0.25
    if isinstance(corner, bool) or not isinstance(corner, (int, float)):
        raise HHError(f"patch(): corner must be a number from 0 (sharp) to 1 (fully round), got {corner!r}")
    return min(max(float(corner), 0.0), 1.0)


def patch(target, color=None, at=None, size=None, **props):
    """Paint a FLUSH colour area onto the surface of an object - it follows the surface and has a clean outline.

    For everything that is a colour of the surface rather than a thing of its own: belly and chest patches, paw
    pads, muzzle and inner-ear colour, spots, stripes, blush, painted panels, labels.
    at   = the centre: a point (x, y, z) on or near the surface, or a side of the object such as 'front'.
           A list of points paints a stripe along that path.
    size = (width, height) of an oval as seen when looking straight at it; one number = a round area of that
           diameter (for a stripe: its width); a blueprint-style (x, y, z) extent works too.
    shape='rect' paints a rectangle of that size instead (a panel, screen, label, window); corner=0 .. 1 rounds
           its corners (0 = sharp).
    symmetry='x' paints the same area on the other side.  name='part' ticks off that blueprint part.
    Example - belly:    hh.patch('body', '#F5DEB3', at='front', size=(0.10, 0.12))
    Example - paw pad:  hh.patch('leg_L', '#F5DEB3', at=hh.bounds('leg_L').point('front'), size=0.035)
    Example - screen:   hh.patch('body', '#FFD75E', at='front', size=(0.16, 0.10), shape='rect')
    """
    props = dict(props)
    if at is None:
        at = props.pop("center", props.pop("point", props.pop("where", props.pop("on", None))))
    if size is None:
        size = props.pop("diameter", props.pop("width", None))
    radius = props.pop("radius", props.pop("r", None))
    if at is None:
        raise HHError("patch(): say where - at=(x, y, z) on the surface, or a side such as at='front'.")
    if size is None and radius is None:
        raise HHError("patch(): give size=(width, height) in metres, or one number for a round area.")
    return paint_faces(target, color, at=at, size=size, radius=radius, **props)


def inlay(part, onto=None):
    """Turn a part that sits on another object into a FLUSH colour area of that object's surface.

    Use it when a marking was built as a solid of its own (a belly ellipsoid, a paw-pad disc, a spot) and
    sticks out: wherever the part covers the surface of `onto`, that surface takes the part's colour; the
    part itself is removed.  onto = the object it lies on (default: the one it overlaps most).
    Example: hh.inlay('belly', 'body')     hh.inlay(['paw_L', 'paw_R'])
    """
    import hh_sculpt
    parts = _objs(part)
    if not parts:
        raise HHError("inlay(): give the part that should become a flush colour area.")
    done = None
    for p in parts:
        host = obj(onto) if onto is not None else _host_of(p, parts)
        names = [p.name] + [n for n in str(p.get("hh_merged", "")).split("|") if n]
        count = hh_sculpt.inlay(p, host)
        host = obj(host.name)
        label = p.name
        _mark_area(host, next((m for m in p.data.materials if m is not None), None) or material_default())
        _remove_object(p)
        _remember(host, names)
        _note(f"inlay: '{label}' is now a flush colour area of '{host.name}' ({count} faces)")
        done = host
    _sync()
    return done


def _host_of(part, exclude=()):
    """The object a part lies on: the one that holds most of it, otherwise the nearest one."""
    _sync()
    pts = _coords(part)
    if len(pts) > 160:
        pts = pts[np.linspace(0, len(pts) - 1, 160).astype(int)]
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    best = None
    for o in _model_objects():
        if o == part or o in exclude or o.type != "MESH" or not len(o.data.polygons):
            continue
        b = bounds(o)
        if any(b.min[i] > hi[i] or b.max[i] < lo[i] for i in range(3)):
            continue
        tree, inv = _bvh(o), o.matrix_world.inverted()
        held, nearest = 0, float("inf")
        for p in pts:
            q = inv @ Vector(p)
            loc, normal, _i, dist = tree.find_nearest(q)
            if loc is None:
                continue
            nearest = min(nearest, dist)
            if (q - loc).dot(normal) < 0.0:
                held += 1
        size = float(np.prod(np.maximum(np.array(b.size), 1e-6)))
        key = (held / len(pts) > 0.05, held / len(pts) if held else -nearest, size)
        if best is None or key > best[0]:
            best = (key, o)
    if best is None:
        raise HHError(f"inlay(): no other object touches '{part.name}'. Name the object it lies on: "
                      f"hh.inlay('{part.name}', 'body').")
    return best[1]


def _refinished(mat, kind):
    """The material `mat` with finish `kind` ('' = plain): a copy of its own, so other objects keep theirs."""
    import hh_finish
    if hh_finish.of(mat) == kind and (kind or hh_finish.said(mat)):
        return mat
    if mat.get("hh_texture"):                 # one texture is one material wherever it lies: so is its finish
        return material(mat.name, finish=kind or "plain")
    plain = re.sub(r"_(?:%s|plain)$" % "|".join(hh_finish.NAMES), "", mat.name)
    name = f"{plain}_{kind or 'plain'}"
    new = bpy.data.materials.get(name)
    if new is None:
        new = mat.copy()
        new.name = name
    was, now = hh_finish.preset(hh_finish.of(mat)), hh_finish.preset(kind)
    bsdf = _principled(new)
    for key, letter, names, plain_value in (("roughness", "r", ("Roughness",), _state["style"].get("roughness", 0.5)),
                                            ("metallic", "m", ("Metallic",), 0.0),
                                            ("transmission", "t", ("Transmission Weight", "Transmission"), 0.0)):
        if re.search(rf"_{letter}\d+(_|$)", name):          # asked for by number in the build: it stays
            continue
        if key in now or key in was:
            _set_input(bsdf, names, float(now.get(key, plain_value)))
    new.roughness = float(bsdf.inputs["Roughness"].default_value)
    new.metallic = float(bsdf.inputs["Metallic"].default_value)
    hh_finish.note(new, kind)
    return new


def finish(target, kind=None, areas=False):
    """Say what object(s) are made of: 'plastic', 'metal', 'wood', 'fabric', 'fur', 'leather', 'stone', 'rubber',
    'ceramic', 'clay', 'skin' or 'glass' (None = plain again).

    The finish is the fine texture of the surface - cloth weave, fur, wood grain, brush marks in metal - in the
    final render and the final textures. The step views stay plain. It also sets the roughness that goes with it.
    The same as finish='...' on a creator or on hh.paint. Colour areas keep their own unless areas=True.
    Example: hh.finish('body', 'fur')     hh.finish(['seat', 'backrest'], 'wood')
    """
    import hh_finish
    name = hh_finish.resolve(kind)
    if name is None:
        raise HHError(f"finish(): unknown finish {kind!r}. Use one of: {', '.join(hh_finish.NAMES)}.")
    done = []
    for o in _objs(target):
        mats = getattr(o.data, "materials", None)
        if o.type not in MODEL_TYPES or mats is None:
            continue
        if not len(mats):
            mats.append(material_default())
        area_names = [n for n in str(o.get("hh_areas", "")).split("|") if n]
        renamed = {}
        for i, m in enumerate(mats):
            if m is None or (m.name in area_names and not areas):
                continue
            new = _refinished(m, name)
            if new != m:
                renamed[m.name] = new.name
                mats[i] = new
        if renamed and area_names:
            o["hh_areas"] = "|".join(dict.fromkeys(renamed.get(n, n) for n in area_names))[:4000]
        done.append(o.name)
        kept = [m for m in mats if m is not None and m.name in str(o.get("hh_areas", "")).split("|")]
        if kept and not areas:
            _note(f"finish: '{o.name}' is {name or 'plain'} now. Its colour areas keep their own: "
                  + ", ".join(f"{m.get('hh_hex') or m.name} {hh_finish.of(m) or '(as the surface)'}" for m in kept[:4])
                  + (" ..." if len(kept) > 4 else "") + ". hh.finish(obj, kind, areas=True) changes them too.")
    return done


def finishes(target=None):
    """Without an argument: the names hh.finish and finish='...' accept.
    With object(s): what is set - {object name: {colour: finish}}, '' where none was given."""
    import hh_finish
    if target is None:
        return list(hh_finish.NAMES)
    found = {}
    for o in _objs(target):
        mats = [m for m in getattr(o.data, "materials", None) or [] if m is not None]
        found[o.name] = {str(m.get("hh_hex") or m.name): hh_finish.of(m) for m in mats}
    return found


def material_default():
    """The neutral grey material used for unpainted faces."""
    return bpy.data.materials.get("mat_default") or material("mat_default", color="#B8B8B8")


def gradient(target, bottom, top, axis="z", **props):
    """Blend the colour of object(s) from `bottom` to `top` along a world axis (stylised look).

    Colour areas painted with hh.patch / hh.inlay / hh.paint_faces stay; keep_areas=False paints over them too.
    """
    props = dict(props)
    keep_areas = bool(props.pop("keep_areas", props.pop("keep_patches", True)))
    i = _axis_index(axis)
    c0 = np.array(_to_linear(_rgb(bottom)))
    c1 = np.array(_to_linear(_rgb(top)))
    for o in _objs(target):
        o = _ensure_mesh(o)
        me = o.data
        if not len(me.vertices):
            continue
        _sync()
        co = np.empty(len(me.vertices) * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        mat_w = np.array(o.matrix_world, dtype=np.float64)
        pts = co.reshape(-1, 3).astype(np.float64) @ mat_w[:3, :3].T + mat_w[:3, 3]
        lo, hi = pts[:, i].min(), pts[:, i].max()
        t = (pts[:, i] - lo) / (hi - lo) if hi - lo > 1e-12 else np.zeros(len(pts))
        vcol = c0[None, :] + (c1 - c0)[None, :] * t[:, None]
        loops = np.empty(len(me.loops), dtype=np.int32)
        me.loops.foreach_get("vertex_index", loops)
        rgba = np.ones((len(loops), 4), dtype=np.float32)
        rgba[:, :3] = vcol[loops]
        attr = me.color_attributes.get("hh_gradient")
        if attr is not None and (attr.domain != "CORNER" or attr.data_type != "BYTE_COLOR"):
            me.color_attributes.remove(attr)
            attr = None
        if attr is None:
            attr = me.color_attributes.new("hh_gradient", "BYTE_COLOR", "CORNER")
        attr.data.foreach_set("color", rgba.ravel())
        try:
            me.color_attributes.active_color = attr
            me.color_attributes.render_color_index = list(me.color_attributes).index(attr)
        except Exception:
            pass
        mid = _to_srgb(tuple((c0 + c1) / 2))
        mat = material(f"{o.name}_gradient", color=mid, **{k: v for k, v in props.items() if v is not None})
        bsdf = _principled(mat)
        nt = mat.node_tree
        node = next((n for n in nt.nodes if n.type == "VERTEX_COLOR"), None) or nt.nodes.new("ShaderNodeVertexColor")
        node.layer_name = "hh_gradient"
        node.location = (bsdf.location.x - 260, bsdf.location.y)
        nt.links.new(node.outputs["Color"], bsdf.inputs["Base Color"])
        mat["hh_hex"] = f"{_hex(_to_srgb(tuple(c0)))}>{_hex(_to_srgb(tuple(c1)))}"
        _set_base_material(o, mat, keep_areas)
        me.update()


def _texture_hint(ref):
    """What an unknown colour is told when it may have been meant as a generated texture ('' otherwise)."""
    import hh_texture
    if not hh_texture.folder() or not hh_texture.texture_key(ref):
        return ""
    return " Or, if you mean a generated texture: " + hh_texture.missing(ref)


def _texture_of(ref):
    """The generated texture that `ref` names - a texture is used like a colour - or ''."""
    if not isinstance(ref, str) or not ref.strip():
        return ""
    import hh_texture
    key = hh_texture.texture_key(ref)
    return key if key and hh_texture.info(key) is not None else ""


def texture(target=None, name=None, size=None, relief=None, tint=None, **props):
    """Lay a generated texture on object(s): hh.texture('body', 'frog_skin', size=0.12).

    A texture is an image the harness had made for you - ask for one with a line `TEXTURE name: what the surface
    looks like` above the code block. It repeats seamlessly over the surface. Its name also works wherever a
    colour does: color='frog_skin' on a creator, hh.paint(obj, 'frog_skin'), hh.patch(obj, 'frog_skin', at, size).
    size   = metres that ONE repeat of the image covers (default: a quarter of the model); smaller = finer
    relief = 0 .. 1: dark parts of the image lie deeper, light ones stand out; 0 = flat, as a print is
    tint   = '#RRGGBB': shifts its colours so that their average is that colour ('none' takes the tint off)
    A texture has ONE size, relief and tint on the whole model: hh.texture(None, 'frog_skin', size=0.2) changes
    them wherever it lies. roughness=, metallic= and finish= work as on a colour.
    Colour areas painted with hh.patch / hh.inlay / hh.paint_faces stay; keep_areas=False covers them too.
    """
    import hh_texture
    props = dict(props)
    if size is None:
        size = props.pop("scale", props.pop("tile", props.pop("repeat", None)))
    if relief is None:
        relief = props.pop("bump", props.pop("depth", None))
    if tint is None:
        tint = _pop(props, "color")
    keep_areas = bool(props.pop("keep_areas", props.pop("keep_patches", True)))
    kw = {}
    for key in ("roughness", "metallic", "emission", "emission_strength", "alpha", "transmission", "finish"):
        val = _pop(props, key, _MISSING)
        if val is not _MISSING and val is not None:
            kw[key] = val
    _done(props, "texture")
    if name is None and _texture_of(target):
        target, name = None, target                 # hh.texture('frog_skin', size=0.1): only how it is laid on
    elif _texture_of(target) and not _texture_of(name) and not exists(target):
        target, name = name, target                 # the two the other way round
    if not hh_texture.folder():
        raise HHError(hh_texture.missing(next((n for n in (name, target) if isinstance(n, str)), "?")))
    if name is None:
        have = hh_texture.names()
        raise HHError("texture(): say which texture - hh.texture(obj, 'name'). "
                      + (f"The textures of this job: {', '.join(have)}." if have else
                         "No texture was made yet: ask for one with a line `TEXTURE name: what the surface looks "
                         "like` above the code block."))
    if not _texture_of(name):
        grey = hh_texture.stand_in(name)            # asked for with this step, and it could not be made
        if grey is None:
            raise HHError(hh_texture.missing(name))
        return paint(target, grey, keep_areas=keep_areas, **kw) if target is not None else None
    mat = hh_texture.material(name, size=size, relief=relief, tint=tint)
    if kw:
        material(name, **kw)
    if target is not None:
        for o in _objs(target):
            if o.type in MODEL_TYPES:
                _set_base_material(o, mat, keep_areas)
    return mat


def textures():
    """The names of the generated textures of this job (ask for one with a `TEXTURE name: ...` line)."""
    import hh_texture
    return hh_texture.names()


class HHAttributeError(HHError, AttributeError):
    """Unknown hh.<name>; still an AttributeError so hasattr() keeps working."""


# 1:1 synonyms that are forwarded (with a note) instead of failing the whole step
_FORWARD = {
    "cube": "box", "cuboid": "box", "block": "box", "ball": "sphere", "uv_sphere": "sphere", "icosphere": "sphere",
    "ico_sphere": "sphere", "ellipsoid": "sphere", "donut": "torus", "ring": "torus", "duplicate": "copy",
    "clone": "copy", "remove": "delete", "translate": "move", "revolve": "lathe", "colour": "paint",
    "color": "paint", "set_color": "paint", "set_colour": "paint", "bbox": "bounds", "get_bounds": "bounds",
    "bounding_box": "bounds", "get": "obj", "get_object": "obj", "attach": "stick", "put_on": "place_on",
    "snap_to_ground": "ground", "drop_to_ground": "ground", "subdivide": "subsurf", "smooth_shade": "shade",
    "set_material": "paint", "tube": "pipe", "pill": "capsule", "polygon": "extrude", "symmetrize": "mirror",
    "array_radial": "radial", "circular_array": "radial", "union": "join", "merge": "join",
    "remesh": "fuse", "voxel_remesh": "fuse", "melt": "fuse",
    "decal": "patch", "marking": "patch", "spot": "patch", "paint_area": "patch", "paint_patch": "patch",
    "imprint": "inlay", "flush": "inlay", "project": "inlay", "embed": "inlay", "make_flush": "inlay",
    "finger": "fingers", "toes": "fingers", "claws": "fingers", "add_fingers": "fingers", "hand": "fingers",
}
# near misses that need a different call shape: explain instead of guessing
_SUGGEST = {
    "plane": "hh.box(name, size=(x, y, 0.01)) for a thin slab", "pyramid": "hh.cone(name, radius, height, segments=4)",
    "cut": "hh.boolean(obj, cutter, 'difference')", "subtract": "hh.boolean(obj, cutter, 'difference')",
    "hole": "hh.boolean(obj, cutter, 'difference')", "array": "hh.radial(obj, count) or a Python loop with hh.copy",
    "curve": "hh.pipe(name, points, radius)", "arm": "hh.limb(name, start, end, radius)",
    "leg": "hh.limb(name, start, end, radius) or hh.beam(name, start, end, width)",
    "text": "there is no text helper - build letters from boxes or skip them",
    "render": "the harness renders for you", "export": "the harness exports for you", "save": "the harness saves for you",
    "smooth": "hh.shade(obj, 'smooth'), hh.subsurf(obj) or the brush hh.sculpt(obj, 'smooth', at, radius)",
    "shrinkwrap": "hh.inlay(part, onto) to make a part a flush colour area of the surface it lies on",
    "stripe": "hh.patch(obj, color, at=[(x, y, z), ...], size=width) - a list of points paints a stripe",
    "image": "hh.texture(obj, name) lays a generated texture on an object - there are no other images; "
             "colour areas are painted with hh.patch(obj, color, at, size)",
    "inflate": "hh.sculpt(obj, 'inflate', at, radius, strength)", "grab": "hh.sculpt(obj, 'grab', at, radius, move=(dx, dy, dz))",
    "draw": "hh.sculpt(obj, 'draw', at, radius, strength)", "crease": "hh.sculpt(obj, 'crease', [points], radius, strength)",
    "pinch": "hh.sculpt(obj, 'pinch', at, radius, strength)", "flatten": "hh.sculpt(obj, 'flatten', at, radius)",
    "brush": "hh.sculpt(obj, brush, at, radius, strength)",
    "metaball": "overlapping hh.sphere / hh.capsule parts melted together with hh.fuse([parts], name)", "dent": "hh.sculpt(obj, 'draw', at, radius, -depth)",
    "bulge": "hh.sculpt(obj, 'inflate', at, radius, strength)", "wedge": "hh.extrude(name, [(u, v), ...], depth) with a triangle outline",
    "prism": "hh.extrude(name, [(u, v), ...], depth)", "hemisphere": "hh.lathe(name, profile) or hh.sphere + hh.boolean",
    "dome": "hh.lathe(name, profile) or hh.sphere + hh.boolean", "select": "pass the object or its name directly to hh functions",
}


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    low = name.lower()
    if low in _FORWARD and not name.startswith("_"):
        target = _FORWARD[low]
        _note(f"hh.{name} is not part of the API; hh.{target} was used instead.")
        return globals()[target]
    public = [n for n in __all__ if n[0].islower()]
    if low in _SUGGEST:
        hint = f"Use {_SUGGEST[low]}."
    else:
        close = difflib.get_close_matches(low, public, n=3, cutoff=0.55)
        hint = ("Did you mean " + " or ".join(f"hh.{c}" for c in close) + "?") if close else ""
    raise HHAttributeError(f"hh.{name} does not exist. {hint} Available: {', '.join(public)}".replace("  ", " "))


__all__ = [
    "HHError", "Bounds", "align", "beam", "bend", "bevel", "blueprint", "boolean", "bounds", "box", "capsule",
    "center", "clear", "cone", "copy", "cylinder", "decimate", "deform", "delete", "densify", "exists", "extrude",
    "fingers", "finish", "finishes", "fit", "fuse", "gradient", "ground", "help", "inlay", "join", "lathe", "limb",
    "material", "mesh", "mirror",
    "move", "noise", "obj", "objects", "paint", "paint_faces", "parent", "patch", "pipe", "place", "place_on",
    "radial", "resize",
    "rotate", "scale", "sculpt", "shade", "solidify", "sphere", "stick", "style", "subsurf", "surface_point", "taper",
    "texture", "textures", "torus", "twist",
]
