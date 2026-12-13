"""Surface finishes: what a part is made of, as fine procedural detail (runs inside Blender).

A model built from plain colours looks like untouched plastic the moment it is seen close up or in a large render.
A finish - 'fur', 'fabric', 'wood', 'metal' ... - gives a material the small-scale look of what it is made of:
relief (a bump map), slight colour variation and slight roughness variation.

While the model is being built a finish is only a note on the material (`hh_finish`), so the working views, the
measurements and the step previews stay plain and fast.  `apply_all()` turns the notes into shader nodes right
before the final render and before the textures are baked; `strip_all()` takes them out again.

Sizes are relative to the model: a layer with scale 150 repeats about 150 times across the model's largest
dimension, however many metres that is.  That keeps the look the same for a toy and for a house, and it is the
scale at which the detail is visible at all - real cloth threads on a full-size figure would be far below a pixel.
"""
from __future__ import annotations

import math
import re

import bpy
import numpy as np

from hh_names import FINISH_NAMES, resolve_finish as resolve  # noqa: F401  (resolve is part of this module's API)

PREFIX = "HHF_"                 # every node made here; strip() removes exactly these
GRAIN = "hh_grain"              # mesh attribute: the direction fibres, grain and brush marks run in (world space)

# name -> the constants a material gets when nothing else was asked for, and its layers of detail.
# layer = (pattern, scale, stretch, octaves, relief, colour, rough)
#   pattern  noise | cells | lattice
#   scale    repeats across the model's largest dimension
#   stretch  > 1: drawn out that much along the grain (fibres, wood grain, brush marks)
#   relief   height of the bumps in thousandths of the model size
#   colour   how much lighter / darker the colour gets (0.1 = +-10 %)
#   rough    how much the roughness varies (absolute, +-)
FINISHES = {
    "plastic": {"preset": {"roughness": 0.35},
                "layers": [("noise", 230, 1, 2, 0.10, 0.012, 0.04)]},
    "clay": {"preset": {"roughness": 0.85},
             "layers": [("noise", 14, 1, 4, 0.55, 0.05, 0.06), ("noise", 170, 1, 2, 0.22, 0.02, 0.05)]},
    "metal": {"preset": {"roughness": 0.35, "metallic": 1.0},
              "layers": [("noise", 110, 45, 2, 0.08, 0.03, 0.12), ("noise", 6, 1, 3, 0.0, 0.03, 0.07)]},
    "wood": {"preset": {"roughness": 0.6},
             "layers": [("noise", 9, 16, 4, 0.45, 0.17, 0.08), ("noise", 75, 32, 2, 0.30, 0.07, 0.06)]},
    "fabric": {"preset": {"roughness": 0.9}, "sheen": 0.3,
               "layers": [("lattice", 150, 1, 0, 0.85, 0.07, 0.05), ("noise", 20, 1, 3, 0.25, 0.05, 0.0)]},
    "fur": {"preset": {"roughness": 0.95}, "sheen": 0.5,
            "layers": [("noise", 250, 7, 2, 2.0, 0.14, 0.0), ("noise", 18, 2, 3, 1.1, 0.10, 0.0)]},
    "leather": {"preset": {"roughness": 0.55},
                "layers": [("cells", 130, 1, 0, 0.9, 0.06, 0.10), ("noise", 12, 1, 3, 0.35, 0.05, 0.05)]},
    "stone": {"preset": {"roughness": 0.85},
              "layers": [("noise", 9, 1, 6, 2.2, 0.12, 0.08), ("cells", 60, 1, 0, 0.7, 0.06, 0.05)]},
    "rubber": {"preset": {"roughness": 0.8},
               "layers": [("noise", 260, 1, 2, 0.28, 0.02, 0.05)]},
    "ceramic": {"preset": {"roughness": 0.15},
                "layers": [("noise", 5, 1, 2, 0.22, 0.02, 0.03)]},
    "skin": {"preset": {"roughness": 0.55},
             "layers": [("cells", 210, 1, 0, 0.3, 0.02, 0.06), ("noise", 10, 1, 3, 0.18, 0.04, 0.04)]},
    "glass": {"preset": {"roughness": 0.05, "transmission": 1.0}, "layers": []},
}
NAMES = tuple(FINISHES)

assert set(FINISHES) == set(FINISH_NAMES), "hh_names.FINISH_WORDS and the catalogue here list different finishes"


def preset(kind):
    """The material constants that go with a finish."""
    return dict(FINISHES.get(kind or "", {}).get("preset", {}))


def of(mat):
    """The finish noted on a material ("" = plain)."""
    kind = str(mat.get("hh_finish", "")) if mat is not None else ""
    return kind if kind in FINISHES else ""


def note(mat, kind):
    """Remember the finish of a material; nothing is drawn yet. "" = plain, and meant to be."""
    mat["hh_finish"] = kind or "plain"


def said(mat):
    """Was a finish (or plain) asked for in the build? Otherwise the plan and the style decide."""
    return mat is not None and "hh_finish" in mat.keys()


# --------------------------------------------------------------------------- shader nodes

def _principled(mat):
    nt = mat.node_tree
    return next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None) if nt is not None else None


def _in(node, *names):
    for name in names:
        sock = node.inputs.get(name)
        if sock is not None:
            return sock
    return None


class _Builder:
    def __init__(self, mat):
        self.nt = mat.node_tree
        self.count = 0

    def node(self, kind, label, **props):
        n = self.nt.nodes.new(kind)
        self.count += 1
        n.name = f"{PREFIX}{label}_{self.count}"
        n.label = label
        n.location = (-1400 + 170 * (self.count % 8), -300 - 160 * (self.count // 8))
        for key, value in props.items():
            setattr(n, key, value)
        return n

    def link(self, out, inp):
        self.nt.links.new(out, inp)

    def math(self, op, a, b=None, c=None, clamp=False):
        """A Math node; a, b, c are sockets or numbers."""
        n = self.node("ShaderNodeMath", op.lower(), operation=op, use_clamp=clamp)
        for i, value in enumerate((a, b, c)):
            if value is None:
                continue
            if isinstance(value, (int, float)):
                n.inputs[i].default_value = float(value)
            else:
                self.link(value, n.inputs[i])
        return n.outputs[0]

    def vmath(self, op, a, b=None, scale=None):
        n = self.node("ShaderNodeVectorMath", op.lower(), operation=op)
        self.link(a, n.inputs[0])
        if b is not None:
            self.link(b, n.inputs[1])
        if scale is not None:
            sock = _in(n, "Scale") or n.inputs[3]
            if isinstance(scale, (int, float)):
                sock.default_value = float(scale)
            else:
                self.link(scale, sock)
        return n.outputs


def _pattern(b, kind, coords, scale, octaves):
    """One layer of detail: a socket that runs from about 0 to 1."""
    if kind == "cells":
        n = b.node("ShaderNodeTexVoronoi", "cells", voronoi_dimensions="3D", feature="F1", distance="EUCLIDEAN")
        b.link(coords, n.inputs["Vector"])
        n.inputs["Scale"].default_value = scale
        return b.math("MULTIPLY", n.outputs[0], 1.25, clamp=True)       # distance to the cell centre: 0 .. ~0.8
    if kind == "lattice":                                                # a woven look: bumps in rows and columns
        scaled = b.vmath("SCALE", coords, scale=scale * 2.0 * math.pi)[0]
        sep = b.node("ShaderNodeSeparateXYZ", "threads")
        b.link(scaled, sep.inputs[0])
        waves = [b.math("SINE", sep.outputs[i]) for i in range(3)]
        total = b.math("ADD", b.math("ADD", waves[0], waves[1]), waves[2])
        return b.math("MULTIPLY_ADD", total, 1.0 / 6.0, 0.5, clamp=True)
    n = b.node("ShaderNodeTexNoise", "noise", noise_dimensions="3D")
    b.link(coords, n.inputs["Vector"])
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = float(octaves)
    rough = _in(n, "Roughness")
    if rough is not None:
        rough.default_value = 0.55
    return n.outputs[0]


def strip(mat):
    """Take the finish nodes out of a material again; what fed its colour before feeds it once more."""
    nt = getattr(mat, "node_tree", None)
    if nt is None:
        return False
    ours = [n for n in nt.nodes if n.name.startswith(PREFIX)]
    if not ours:
        return False
    bsdf = _principled(mat)
    tint = next((n for n in ours if n.label == "tint"), None)
    before = tint.inputs[0].links[0].from_socket if tint is not None and tint.inputs[0].is_linked else None
    keep = before if before is not None and not before.node.name.startswith(PREFIX) else None
    relief = next((n for n in ours if n.label == "relief"), None)
    under = relief.inputs["Normal"].links[0].from_socket if relief is not None and relief.inputs["Normal"].is_linked else None
    keep_relief = under if under is not None and not under.node.name.startswith(PREFIX) else None
    for n in ours:
        nt.nodes.remove(n)
    if keep is not None and bsdf is not None:
        nt.links.new(keep, bsdf.inputs["Base Color"])
    if keep_relief is not None and bsdf is not None:
        nt.links.new(keep_relief, bsdf.inputs["Normal"])
    if bsdf is not None and "hh_sheen" in mat.keys():
        sheen = _in(bsdf, "Sheen Weight", "Sheen")
        if sheen is not None:
            sheen.default_value = float(mat["hh_sheen"])
        del mat["hh_sheen"]
    return True


def apply(mat, kind, size, strength=1.0, finest=None):
    """Build the shader nodes of finish `kind` into `mat`.

    size     the model's largest dimension in metres: the detail is sized relative to it
    strength 1 = full; a soft style uses less
    finest   the most repeats across the model that the output can still show (a texture of limited size);
             finer layers are drawn coarser instead of turning into noise
    Returns True when the material now has relief (so a normal map is worth baking).
    """
    strip(mat)
    spec = FINISHES.get(kind or "")
    bsdf = _principled(mat)
    if spec is None or bsdf is None or strength <= 0:
        return False
    size = max(float(size), 1e-6)
    b = _Builder(mat)
    geo = b.node("ShaderNodeNewGeometry", "position")
    unit = b.vmath("SCALE", geo.outputs["Position"], scale=1.0 / size)[0]        # 0 .. 1 across the model
    grain = b.node("ShaderNodeAttribute", "grain", attribute_type="GEOMETRY", attribute_name=GRAIN)
    along = b.vmath("DOT_PRODUCT", unit, grain.outputs["Vector"])[1]             # how far along the grain

    height = None            # relief, in thousandths of the model size
    tint = None              # colour factor, 1 = unchanged
    rough = None             # roughness offset
    for pattern, scale, stretch, octaves, relief, colour, roughness in spec["layers"]:
        if finest:
            scale = min(float(scale), float(finest))
        coords = unit
        if stretch > 1:
            # squeeze the coordinates along the grain: what is drawn there comes out long and thin
            shift = b.vmath("SCALE", grain.outputs["Vector"], scale=b.math("MULTIPLY", along, 1.0 / stretch - 1.0))[0]
            coords = b.vmath("ADD", unit, shift)[0]
        value = _pattern(b, pattern, coords, float(scale), octaves)
        if relief:
            part = b.math("MULTIPLY", value, relief * strength)
            height = part if height is None else b.math("ADD", height, part)
        if colour:
            amount = colour * strength
            part = b.math("MULTIPLY_ADD", value, 2.0 * amount, 1.0 - amount)
            tint = part if tint is None else b.math("MULTIPLY", tint, part)
        if roughness:
            amount = roughness * strength
            part = b.math("MULTIPLY_ADD", value, 2.0 * amount, -amount)
            rough = part if rough is None else b.math("ADD", rough, part)

    if tint is not None:
        base = bsdf.inputs["Base Color"]
        if base.is_linked:
            source = base.links[0].from_socket               # a gradient: vary what is already there
        else:
            rgb = b.node("ShaderNodeRGB", "colour")
            rgb.outputs[0].default_value = tuple(base.default_value)
            source = rgb.outputs[0]
        mix = b.node("ShaderNodeVectorMath", "tint", operation="SCALE")
        b.link(source, mix.inputs[0])
        b.link(tint, _in(mix, "Scale") or mix.inputs[3])
        b.link(mix.outputs[0], base)
    if rough is not None:
        sock = bsdf.inputs["Roughness"]
        if not sock.is_linked:
            b.link(b.math("ADD", rough, float(sock.default_value), clamp=True), sock)
    if height is not None:
        bump = b.node("ShaderNodeBump", "relief")
        bump.inputs["Strength"].default_value = 1.0
        bump.inputs["Distance"].default_value = size * 0.001
        b.link(height, bump.inputs["Height"])
        under = bsdf.inputs["Normal"]
        if under.is_linked:                                  # the relief of a generated texture: this one goes on top
            b.link(under.links[0].from_socket, bump.inputs["Normal"])
        b.link(bump.outputs[0], bsdf.inputs["Normal"])
    sheen = _in(bsdf, "Sheen Weight", "Sheen")
    if spec.get("sheen") and sheen is not None and not sheen.is_linked:
        mat["hh_sheen"] = float(sheen.default_value)
        sheen.default_value = float(spec["sheen"]) * min(1.0, strength)
    return height is not None


# --------------------------------------------------------------------------- the whole model

def _grain_axis(o):
    """The world direction a part is longest in - fibres, wood grain and brush marks run along it.

    Read off the points themselves: a tilted limb is longest along its own axis, whatever box surrounds it.
    Upright when the part is not clearly longer one way than the others.
    """
    me = o.data
    n = len(me.vertices)
    co = np.empty(n * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    pts = co.reshape(-1, 3).astype(np.float64)
    if n > 4000:
        pts = pts[np.linspace(0, n - 1, 4000).astype(int)]
    mw = np.array(o.matrix_world, dtype=np.float64)
    pts = pts @ mw[:3, :3].T
    pts -= pts.mean(axis=0)
    up = np.array([0.0, 0.0, 1.0])
    if n < 3:
        return up
    spread, axes = np.linalg.eigh(pts.T @ pts)          # ascending
    if spread[2] < 1.8 * max(spread[1], 1e-18):          # less than about a third longer: no clear direction
        return up
    axis = axes[:, 2]
    return axis if axis[2] >= 0 else -axis


def set_grain(objects):
    """Store on every mesh the direction its grain runs in."""
    for o in objects:
        me = getattr(o, "data", None)
        if o.type != "MESH" or me is None or not len(me.vertices):
            continue
        attr = me.attributes.get(GRAIN)
        if attr is not None and (attr.domain != "POINT" or attr.data_type != "FLOAT_VECTOR"):
            me.attributes.remove(attr)
            attr = None
        if attr is None:
            attr = me.attributes.new(GRAIN, "FLOAT_VECTOR", "POINT")
        attr.data.foreach_set("vector", np.tile(_grain_axis(o), len(me.vertices)).astype(np.float32))


def _nearest(colour, table, tolerance=0.16):
    """The finish planned for the colour closest to `colour` ('#RRGGBB'), if one is close enough."""
    try:
        rgb = np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.float64) / 255.0
    except (TypeError, ValueError, IndexError):
        return ""
    best, gap = "", tolerance
    for other, kind in table.items():
        try:
            o = np.array([int(other[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.float64) / 255.0
        except (TypeError, ValueError, IndexError):
            continue
        d = float(np.abs(rgb - o).max())
        if d < gap:
            best, gap = kind, d
    return best


def _special(mat):
    """Glass, glowing and see-through materials are not given a finish they were not asked to have."""
    bsdf = _principled(mat)
    if bsdf is None:
        return True
    for names, limit, above in ((("Alpha",), 0.999, False), (("Transmission Weight", "Transmission"), 0.001, True),
                                (("Emission Strength",), 0.001, True)):
        sock = _in(bsdf, *names)
        if sock is None or sock.is_linked:
            continue
        value = float(sock.default_value)
        if (value > limit) if above else (value < limit):
            if names[0] != "Emission Strength":
                return True
            colour = _in(bsdf, "Emission Color", "Emission")
            if colour is not None and max(tuple(colour.default_value)[:3]) > 0.001:
                return True
    return False


def _explicit(mat, letter):
    """Was this constant asked for in the build? The material's name records it ('mat_9B6B4A_r85')."""
    return re.search(rf"_{letter}\d+(_|$)", mat.name) is not None


_CONSTANTS = (("roughness", "r", ("Roughness",)), ("metallic", "m", ("Metallic",)),
              ("transmission", "t", ("Transmission Weight", "Transmission")))


def _constants(mat, kind, keys=("roughness", "metallic", "transmission")):
    """Give a material the constants that go with a finish - those the build did not ask for itself."""
    import hh
    bsdf = hh._principled(mat)
    for key, letter, names in _CONSTANTS:
        value = preset(kind).get(key)
        if key in keys and value is not None and not _explicit(mat, letter):
            hh._set_input(bsdf, names, value)
            if key in ("roughness", "metallic"):
                setattr(mat, key, value)                             # what the solid viewport and exporters read


def _main_material(o):
    """The material most of an object's surface has (the others are colour areas on it)."""
    me = o.data
    mats = list(me.materials)
    if len(mats) < 2 or not len(me.polygons):
        return mats[0] if mats else None
    index = np.empty(len(me.polygons), dtype=np.int32)
    area = np.empty(len(me.polygons), dtype=np.float32)
    me.polygons.foreach_get("material_index", index)
    me.polygons.foreach_get("area", area)
    share = np.bincount(np.clip(index, 0, len(mats) - 1), weights=area, minlength=len(mats))
    return mats[int(share.argmax())]


def settle(objects, by_colour=None, default=""):
    """Decide what every material of the model is made of, and note it on the material: {material name: finish}.

    A finish given in the build (finish='fur', or 'plain') stands. A material without one takes the finish the
    blueprint planned for its colour (`by_colour`, {'#RRGGBB': finish}) together with the constants that go with
    it - a part planned as metal becomes metallic - unless the build asked for its own. A colour area that is still
    open after that is the same stuff as the surface it lies on, in another colour: the belly of a fur bear is fur
    (it takes the roughness that goes with it, not more - a painted mark on metal is not metal). What is left gets
    the style's `default` surface, which changes no constants: how shiny a style is, is the style's business.
    Nothing is drawn here.
    """
    table = {str(k).upper(): resolve(v) for k, v in (by_colour or {}).items()}
    table = {k: v for k, v in table.items() if v}
    fallback = resolve(default) or ""
    objects = list(objects)
    chosen, undecided = {}, {}
    for o in objects:
        for mat in getattr(getattr(o, "data", None), "materials", None) or []:
            if mat is None or mat.name in chosen:
                continue
            kind = of(mat)
            if not kind and not said(mat):
                kind = _nearest(str(mat.get("hh_hex", "")).upper(), table)
                if kind:
                    _constants(mat, kind)
                    note(mat, kind)
                elif not _special(mat):
                    undecided[mat.name] = mat
            chosen[mat.name] = kind
    if undecided:
        beneath = {}                         # an open colour area -> what the surface around it is made of
        for o in objects:
            mats = [m for m in getattr(getattr(o, "data", None), "materials", None) or [] if m is not None]
            if len(mats) < 2:
                continue
            main = _main_material(o)
            kind = chosen.get(main.name, "") if main is not None else ""
            if not kind or kind == "glass" or _special(main):
                continue
            for m in mats:
                if m is not main and m.name in undecided:
                    beneath.setdefault(m.name, kind)
        for name, mat in undecided.items():
            kind = beneath.get(name) or fallback
            if name in beneath:
                _constants(mat, kind, keys=("roughness",))
            if kind:
                note(mat, kind)
            chosen[name] = kind
    return {name: kind for name, kind in chosen.items() if kind}


def apply_all(objects, size, by_colour=None, default="", strength=1.0, finest=None, grain=True):
    """Draw the finish of every material of the model. Returns {"finishes": {name: finish}, "relief": bool}.

    grain=False: the caller has stored the grain directions already (set_grain)."""
    objects = list(objects)
    used = settle(objects, by_colour, default)
    relief = False
    seen = set()
    for o in objects:
        for mat in getattr(getattr(o, "data", None), "materials", None) or []:
            if mat is None or mat.name in seen:
                continue
            seen.add(mat.name)
            kind = used.get(mat.name)
            if kind:
                relief = apply(mat, kind, size, strength, finest) or relief
            else:
                strip(mat)
    if used and grain:
        set_grain(objects)
    return {"finishes": used, "relief": relief}


def strip_all():
    count = 0
    for mat in bpy.data.materials:
        count += bool(strip(mat))
    return count
