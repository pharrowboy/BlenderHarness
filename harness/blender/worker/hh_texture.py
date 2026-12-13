"""Generated textures as materials (runs inside Blender).

The harness has an image generator paint surfaces for the model - seamless images of skin, cloth, wood grain ...
- and keeps them in the job's folder: textures/<name>.jpg with <name>.json beside it (see harness/textures.py).
Here such an image becomes a material that is used like a colour.

The image is laid on in world space from three sides and blended where the surface turns from one side to the
next. So no part needs UV coordinates, the pattern has the same size everywhere on the model, and it survives
everything the build does to a mesh: sculpting, fusing, joining, mirroring. The bake writes what is seen into
the model's own maps. An image need not be square (mending the edges of a pattern cuts it after whole repeats):
its size is the width of one repeat, and the height follows from the image - a check stays a square.

A glTF file cannot blend three projections. For the preview in the browser (and for a final model without baked
maps) the exporter gives the faces plain UV coordinates instead - each face seen from the side it faces most -
and a simple stand-in material: see preview().
"""
from __future__ import annotations

import json
import os

import bpy
import numpy as np

import hh
from hh_names import texture_key

PREFIX = "HHT_"                 # the nodes, images and stand-in materials made here
MATERIAL = "tex_"               # the material of texture 'frog_skin' is 'tex_frog_skin'
UV = "hh_tex"                   # the UV layer the preview export writes (and removes again)
# How quickly one projection gives way to the next where the surface turns: the share of each is the power of how
# much the surface faces its side. Where two of them mix, a surface without order just goes on; a regular pattern
# - checks, stripes - is two patterns on top of each other there, so it changes sides in a much narrower strip;
# and a print - flat shapes with hard edges, a cartoon's spots - in a line: a spot that is cut there looks right,
# the two pale ones on top of each other do not. (What a picture is, its <name>.json says: harness/textures.py.)
SHARP = 12.0
SHARP_REGULAR = 24.0
SHARP_PRINT = 48.0
RELIEF = 0.02                   # depth of the relief at relief = 1, as a share of the size of one repeat
DEFAULT_RELIEF = 0.2            # ... for a style that draws finishes at full strength
DEFAULT_SHARE = 0.25            # one repeat covers this share of the model when no size was given
BAKE_DENSITY = 2.0              # pixels of the image for one texel of the baked map, at most

STAND_IN = "#9A9A9A"            # what uses a texture that could not be made is this grey for the time being

_state = {"dir": None, "unmade": {}, "told": set(), "unsized": set()}


# --------------------------------------------------------------------------- the textures of the job

def configure(path):
    """Where the textures of this job are. None: the job has no generated textures."""
    _state["dir"] = str(path) if path else None


def folder():
    return _state["dir"]


def pending(unmade=None):
    """Before a step runs: the textures its reply asked for that could not be made, {name: why}. The step is not
    lost over them - see stand_in()."""
    _state["unmade"] = {texture_key(k): str(v) for k, v in dict(unmade or {}).items() if texture_key(k)}
    _state["told"] = set()
    _state["unsized"] = set()


def end_step():
    """After a step: a texture that was put to use without a size, and was not given one later in the step, is
    said to have the default one - once, with the way to change it."""
    for key in sorted(_state["unsized"]):
        mat = bpy.data.materials.get(MATERIAL + key)
        if mat is None or of(mat) != key or not mat.users:
            continue
        hh._note(f"texture '{key}': one repeat of the image covers {float(mat.get('hh_tex_size', 0.0)):.3g} m (a "
                 f"quarter of the model), as no size was given - hh.texture(None, '{key}', size=metres) makes the "
                 "pattern finer or coarser")
    pending(None)


def stand_in(ref):
    """The colour that stands for a texture which was asked for with this step and could not be made, or None.
    What was to wear the texture is built all the same, in a plain grey, and a note says so once."""
    if not isinstance(ref, str) or not _state["unmade"]:
        return None
    key = texture_key(ref)
    if not key or key not in _state["unmade"] or info(key) is not None:
        return None
    if key not in _state["told"]:
        _state["told"].add(key)
        hh._note(f"what was to wear texture {key!r} is plain grey ({STAND_IN}) for now, because that texture is not "
                 f"there ({_state['unmade'][key]}). Paint those parts with colours - or with the texture, once it has "
                 f"been made: hh.paint(obj, {key!r}).")
    return STAND_IN


def info(name):
    """What the harness wrote about a texture - {"file", "view", "mean", "stamp", ...} - or None when there is none."""
    key, folder_ = texture_key(name), _state["dir"]
    if not key or not folder_:
        return None
    try:
        with open(os.path.join(folder_, key + ".json"), encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not os.path.isfile(os.path.join(folder_, str(data.get("file") or ""))):
        return None
    data["name"] = key
    return data


def names():
    """The textures that exist, by name."""
    try:
        files = os.listdir(_state["dir"]) if _state["dir"] else []
    except OSError:
        return []
    found = [f[:-5] for f in files if f.endswith(".json")]
    return sorted(n for n in found if texture_key(n) == n and info(n) is not None)


def missing(name):
    """What the model is told when it uses a texture that does not exist."""
    if not _state["dir"]:
        return (f"There is no texture {name!r}: generated textures are not available in this job. Use colours, "
                "hh.patch, hh.gradient and finish= instead.")
    have = names()
    return (f"There is no texture named {name!r}"
            + (f" - the textures of this job are: {', '.join(have)}" if have else " - no texture was made yet")
            + ". A texture has to be asked for before it is used, on a line of its own above the code block: "
              f"TEXTURE {texture_key(name) or 'some_name'}: what the surface looks like and its colours")


def of(mat):
    """The texture a material shows ("" = none)."""
    try:
        return str(mat.get("hh_texture") or "") if mat is not None else ""
    except ReferenceError:
        return ""


# --------------------------------------------------------------------------- shader nodes

class _Nodes:
    def __init__(self, mat):
        self.nt = mat.node_tree
        self.count = 0

    def new(self, kind, label, **props):
        n = self.nt.nodes.new(kind)
        self.count += 1
        n.name = f"{PREFIX}{label}_{self.count}"
        n.label = label
        n.location = (-1500 + 180 * (self.count % 7), 500 - 170 * (self.count // 7))
        for key, value in props.items():
            setattr(n, key, value)
        return n

    def link(self, out, inp):
        self.nt.links.new(out, inp)

    def math(self, op, a, b=None):
        n = self.new("ShaderNodeMath", op.lower(), operation=op)
        for i, value in enumerate((a, b)):
            if value is None:
                continue
            if isinstance(value, (int, float)):
                n.inputs[i].default_value = float(value)
            else:
                self.link(value, n.inputs[i])
        return n.outputs[0]

    def vmath(self, op, a, b=None, scale=None):
        n = self.new("ShaderNodeVectorMath", op.lower(), operation=op)
        self.link(a, n.inputs[0])
        if b is not None:
            self.link(b, n.inputs[1])
        if scale is not None:
            sock = n.inputs.get("Scale") or n.inputs[3]
            if isinstance(scale, (int, float)):
                sock.default_value = float(scale)
            else:
                self.link(scale, sock)
        return n.outputs[0]


def _own(mat):
    nt = getattr(mat, "node_tree", None)
    return [n for n in nt.nodes if n.name.startswith(PREFIX)] if nt is not None else []


def _tall(img):
    """How high one repeat of an image is for its width (1 = square)."""
    try:
        wide, high = (int(v) for v in img.size)
    except Exception:
        return 1.0
    return high / wide if wide > 0 and high > 0 else 1.0


def tall(mat):
    """... of the texture that a material shows."""
    try:
        value = float(mat.get("hh_tex_tall", 1.0) or 1.0)
    except (TypeError, ValueError, ReferenceError):
        return 1.0
    return value if value > 1e-6 else 1.0


def _sharp(data):
    """How quickly the projections of the texture that `data` describes give way to each other - see SHARP."""
    if data.get("print"):
        return SHARP_PRINT
    return SHARP_REGULAR if data.get("regular") else SHARP


def _build(mat, img, size, relief, factor, sharp=SHARP):
    """The nodes that lay `img` onto whatever wears `mat`.

    size    metres that one repeat of the image covers across; how high it is follows from the image
    relief  -1 .. 1: the picture embosses the surface, dark = deep (negative: dark = raised); 0 = flat
    factor  None, or what the colours are multiplied by (r, g, b): a tint
    sharp   how quickly one projection gives way to the next - see SHARP
    """
    nt = mat.node_tree
    for n in _own(mat):
        nt.nodes.remove(n)
    bsdf = hh._principled(mat)
    b = _Nodes(mat)
    surface = b.new("ShaderNodeNewGeometry", "surface")
    spot = b.new("ShaderNodeSeparateXYZ", "position")
    b.link(b.vmath("SCALE", surface.outputs["Position"], scale=1.0 / size), spot.inputs[0])
    rise = spot                                                 # the same place, counted in repeats upwards
    if abs(_tall(img) - 1.0) > 1e-4:
        rise = b.new("ShaderNodeSeparateXYZ", "position")
        b.link(b.vmath("SCALE", surface.outputs["Position"], scale=1.0 / (size * _tall(img))), rise.inputs[0])
    facing = b.new("ShaderNodeSeparateXYZ", "facing")
    b.link(b.vmath("ABSOLUTE", surface.outputs["Normal"]), facing.inputs[0])
    share = [b.math("POWER", facing.outputs[i], float(sharp)) for i in range(3)]
    total = b.math("ADD", b.math("ADD", share[0], share[1]), share[2])
    colour = None
    for i, (u, v) in enumerate(((1, 2), (0, 2), (0, 1))):       # seen along X, along Y, along Z
        at = b.new("ShaderNodeCombineXYZ", "side")
        b.link(spot.outputs[u], at.inputs[0])
        b.link(rise.outputs[v], at.inputs[1])
        tex = b.new("ShaderNodeTexImage", "image", image=img, projection="FLAT", extension="REPEAT",
                    interpolation="Linear")
        b.link(at.outputs[0], tex.inputs["Vector"])
        part = b.vmath("SCALE", tex.outputs["Color"], scale=b.math("DIVIDE", share[i], total))
        colour = part if colour is None else b.vmath("ADD", colour, part)
    if factor is not None:
        tint = b.new("ShaderNodeVectorMath", "tint", operation="MULTIPLY")
        b.link(colour, tint.inputs[0])
        tint.inputs[1].default_value = tuple(float(f) for f in factor)
        colour = tint.outputs[0]
    b.link(colour, bsdf.inputs["Base Color"])
    if relief:
        grey = b.new("ShaderNodeRGBToBW", "height")
        b.link(colour, grey.inputs[0])
        bump = b.new("ShaderNodeBump", "relief", invert=relief < 0)
        bump.inputs["Strength"].default_value = 1.0
        bump.inputs["Distance"].default_value = abs(relief) * RELIEF * size
        b.link(grey.outputs[0], bump.inputs["Height"])
        b.link(bump.outputs[0], bsdf.inputs["Normal"])


def _same_file(img, path):
    try:
        have = os.path.normcase(os.path.abspath(bpy.path.abspath(img.filepath)))
    except Exception:
        return False
    return have == os.path.normcase(os.path.abspath(path))


def _image(key, data, view=False):
    """The Blender image of a texture's file: loaded once, read again when the harness made the texture anew."""
    path = os.path.join(_state["dir"], str((data.get("view") if view else None) or data["file"]))
    if not os.path.isfile(path):
        path = os.path.join(_state["dir"], str(data["file"]))
    name = PREFIX + key + (".view" if view else "")
    stamp = str(data.get("stamp") or "")
    img = bpy.data.images.get(name)
    if img is None:
        img = bpy.data.images.load(path, check_existing=False)
        img.name = name
    elif not _same_file(img, path):
        img.filepath = path
        img.reload()
    elif str(img.get("hh_stamp") or "") != stamp:
        img.reload()
    img["hh_stamp"] = stamp
    try:
        img.colorspace_settings.name = "sRGB"
    except Exception:
        pass
    return img


def _factor(mean, tint):
    """What the colours of a texture are multiplied by so that its average colour becomes `tint`."""
    have, want = hh._to_linear(hh._rgb(mean)), hh._to_linear(hh._rgb(tint))
    return tuple(min(20.0, max(0.05, w / max(h, 1e-4))) for h, w in zip(have, want))


def _default_size():
    """A quarter of the model: of the size the blueprint plans, else of what stands there now."""
    plan = hh.blueprint()
    extent = 0.0
    try:
        extent = max(float(v) for v in (plan or {}).get("dimensions") or [])
    except (AttributeError, TypeError, ValueError):
        pass
    if extent <= 1e-6:
        b = hh._bounds_or_none()
        extent = max(b.size) if b is not None else 0.0
    return DEFAULT_SHARE * extent if extent > 1e-6 else DEFAULT_SHARE


# --------------------------------------------------------------------------- the material

def material(name, size=None, relief=None, tint=None):
    """The material that shows texture `name`: made on first use, changed when an option is given.

    One texture is one material: its size, relief and tint are the same wherever it lies."""
    key = texture_key(name)
    data = info(key)
    if data is None:
        raise hh.HHError(missing(name))
    mat = bpy.data.materials.get(MATERIAL + key)
    fresh = mat is None or of(mat) != key
    if mat is None:
        mat = bpy.data.materials.new(MATERIAL + key)
    bsdf = hh._principled(mat)
    stamp = str(data.get("stamp") or "")
    rebuild = fresh or str(mat.get("hh_tex_stamp") or "") != stamp or not _own(mat)
    if size is None and (fresh or "hh_tex_size" not in mat.keys()):
        size = _default_size()
        _state["unsized"].add(key)                      # said at the end of the step, see end_step()
    elif size is not None:
        _state["unsized"].discard(key)
    if size is not None:
        if isinstance(size, (tuple, list)):
            size = max(size)
        size = abs(hh._f(size, "size"))
        if size < 1e-5:
            raise hh.HHError("texture(): size is the length in metres that one repeat of the image covers - "
                             "it must be larger than 0.")
        mat["hh_tex_size"], rebuild = float(size), True
    if relief is None and (fresh or "hh_tex_relief" not in mat.keys()):
        relief = DEFAULT_RELIEF * float(hh.style().get("finish", 1.0) or 0.0)
    if relief is not None:
        if isinstance(relief, bool):
            relief = DEFAULT_RELIEF if relief else 0.0
        mat["hh_tex_relief"], rebuild = max(-1.0, min(1.0, hh._f(relief, "relief"))), True
    if tint is not None:
        if tint is False or (isinstance(tint, str) and tint.strip().lower() in ("", "none", "off", "no")):
            if "hh_tex_tint" in mat.keys():
                del mat["hh_tex_tint"]
        else:
            mat["hh_tex_tint"] = hh._hex(hh._rgb(tint))
        rebuild = True
    if rebuild:
        mean = str(data.get("mean") or "#808080")
        shown = str(mat.get("hh_tex_tint") or "") or mean
        img = _image(key, data)
        _build(mat, img, float(mat["hh_tex_size"]), float(mat["hh_tex_relief"]),
               _factor(mean, shown) if shown != mean else None, _sharp(data))
        mat["hh_texture"], mat["hh_tex_stamp"], mat["hh_hex"] = key, stamp, hh._hex(hh._rgb(shown))
        mat["hh_tex_tall"] = _tall(img)
        average = (*hh._to_linear(hh._rgb(shown)), 1.0)        # for everything that cannot show an image: a solid
        hh._set_input(bsdf, ("Base Color",), average)          # viewport, an exporter that knows only colours
        mat.diffuse_color = (*average[:3], mat.diffuse_color[3])
    if fresh:
        import hh_finish
        rough = float(hh.style().get("roughness", 0.5))
        hh._set_input(bsdf, ("Roughness",), rough)
        hh._set_input(bsdf, ("Metallic",), 0.0)
        mat.roughness, mat.metallic = rough, 0.0
        hh_finish.note(mat, "")                 # the image is its surface: no finish is drawn over it unasked
    return mat


def relief(mat):
    """Does this material emboss its surface?"""
    return bool(of(mat)) and abs(float(mat.get("hh_tex_relief", 0.0) or 0.0)) > 1e-6


def rescale(factor):
    """The whole model was made `factor` times as large: so are the repeats of its textures."""
    for mat in list(bpy.data.materials):
        key = of(mat)
        if key and mat.name == MATERIAL + key and "hh_tex_size" in mat.keys() and info(key) is not None:
            material(key, size=float(mat["hh_tex_size"]) * float(factor))


def relink():
    """Images whose files are no longer where the scene left them are looked for in the job's texture folder
    (a job folder can be moved, and an export runs in another Blender)."""
    folder_ = _state["dir"]
    count = 0
    if not folder_:
        return count
    for img in bpy.data.images:
        if not img.name.startswith(PREFIX):
            continue
        try:
            had = bpy.path.abspath(img.filepath)
        except Exception:
            continue
        there = os.path.join(folder_, os.path.basename(had))
        if had and not os.path.isfile(had) and os.path.isfile(there):
            img.filepath = there
            img.reload()
            count += 1
    return count


def refresh():
    """Before a step runs and after a scene was loaded: every texture shows the image the job has of it now
    (a texture that was asked for again has a new one)."""
    if not _state["dir"]:
        return 0
    relink()
    count = 0
    for mat in list(bpy.data.materials):
        key = of(mat)
        if not key or mat.name != MATERIAL + key:
            continue
        data = info(key)
        if data is not None and str(mat.get("hh_tex_stamp") or "") != str(data.get("stamp") or ""):
            material(key)
            count += 1
    return count


def pack():
    """Put the images into the .blend that is saved next, so that the file can be opened anywhere."""
    for img in bpy.data.images:
        if img.name.startswith(PREFIX) and img.packed_file is None:
            try:
                img.pack()
            except Exception:
                pass


def for_bake(objects, texels_per_metre):
    """Get the textures ready for the bake of the model's own maps: {"count", "relief"}.

    A bake looks at one point for every texel. An image that is much finer than the map it is baked into would
    come out as noise, so such a texture is given a copy of its image at the fineness the map can show."""
    found = {"count": 0, "relief": False}
    seen = set()
    for o in objects:
        for mat in getattr(getattr(o, "data", None), "materials", None) or []:
            if mat is None or mat.name in seen or not of(mat):
                continue
            seen.add(mat.name)
            found["count"] += 1
            found["relief"] = found["relief"] or relief(mat)
            pictures = [n for n in _own(mat) if n.type == "TEX_IMAGE" and n.image is not None]
            size = float(mat.get("hh_tex_size", 0.0) or 0.0)
            if not pictures or size <= 0:
                continue
            img = pictures[0].image
            want = int(round(size * float(texels_per_metre) * BAKE_DENSITY))
            if 16 <= want < 0.75 * img.size[0]:
                try:
                    small = img.copy()
                    small.scale(want, max(1, int(round(want * _tall(img)))))
                except Exception:
                    continue
                for n in pictures:
                    n.image = small
    return found


# --------------------------------------------------------------------------- the preview for the browser

def _face_of_loop(me):
    npoly = len(me.polygons)
    start = np.empty(npoly, dtype=np.int32)
    total = np.empty(npoly, dtype=np.int32)
    me.polygons.foreach_get("loop_start", start)
    me.polygons.foreach_get("loop_total", total)
    order = np.argsort(start, kind="stable")
    face = np.repeat(order, total[order])
    return face if len(face) == len(me.loops) else None


def _uv(o, sizes, talls=None):
    """UV coordinates for the faces of `o` that wear a texture: each face seen from the side it faces most, at the
    scale of its texture. sizes = the size of one repeat for every material slot (0 = no texture); talls = how
    high one repeat is for its width (1 = square)."""
    me = o.data
    npoly, nloop = len(me.polygons), len(me.loops)
    face = _face_of_loop(me)
    if face is None:
        return None
    world = np.array(o.matrix_world, dtype=np.float64)
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    points = co.reshape(-1, 3).astype(np.float64) @ world[:3, :3].T + world[:3, 3]
    normal = np.empty(npoly * 3, dtype=np.float32)
    me.polygons.foreach_get("normal", normal)
    try:
        turn = np.linalg.inv(world[:3, :3]).T
    except np.linalg.LinAlgError:
        turn = np.eye(3)
    side = np.abs(normal.reshape(-1, 3).astype(np.float64) @ turn.T).argmax(axis=1)
    slot = np.empty(npoly, dtype=np.int32)
    me.polygons.foreach_get("material_index", slot)
    slot = np.clip(slot, 0, len(sizes) - 1)
    repeat = np.asarray(sizes, dtype=np.float64)[slot]
    high = np.asarray(talls if talls is not None else [1.0] * len(sizes), dtype=np.float64)[slot]
    vertex = np.empty(nloop, dtype=np.int32)
    me.loops.foreach_get("vertex_index", vertex)
    p, s, r, t = points[vertex], side[face], repeat[face], high[face]
    worn = r > 0
    r = np.where(worn, r, 1.0)
    t = np.where(worn & (t > 1e-6), t, 1.0)
    uv = np.zeros((nloop, 2), dtype=np.float32)
    uv[:, 0] = np.where(worn, np.where(s == 0, p[:, 1], p[:, 0]) / r, 0.0)
    uv[:, 1] = np.where(worn, np.where(s == 2, p[:, 1], p[:, 2]) / (r * t), 0.0)
    return uv


def _tinted(key, data, small, mat):
    """The image a stand-in material shows: the texture's own, or a tinted copy of it (a glTF material can darken
    an image but not brighten it, so the tint is put into the picture)."""
    img = _image(key, data, view=small)
    tint, mean = str(mat.get("hh_tex_tint") or ""), str(data.get("mean") or "#808080")
    if not tint or tint == mean:
        return img, False
    width, height = img.size
    px = np.empty(width * height * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(-1, 4)
    rgb = px[:, :3].astype(np.float64)
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4) * np.array(_factor(mean, tint))
    linear = np.clip(linear, 0.0, 1.0)
    px[:, :3] = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)
    copy = bpy.data.images.new(PREFIX + "tinted." + key, width, height, alpha=False)
    copy.pixels.foreach_set(px.ravel())
    folder_ = os.path.join(_state["dir"], "_tint")
    os.makedirs(folder_, exist_ok=True)
    copy.filepath_raw = os.path.join(folder_, f"{key}.{tint.lstrip('#')}{'.view' if small else ''}.jpg")
    copy.file_format = "JPEG"
    copy.save()
    return copy, True


class preview:
    """While this is open the textured faces of `objects` have UV coordinates and simple materials that a glTF file
    (or another exchange format) can carry. Afterwards the scene is as it was.

    small: the materials show the textures' small copies - the preview of every step should not weigh megabytes."""

    def __init__(self, objects, small=True):
        self.objects = [o for o in objects if getattr(o, "type", "") == "MESH"]
        self.small = small
        self.swapped = []           # (mesh, slot, the real material)
        self.layers = []            # (mesh, the UV layer that was the active one, the one that was rendered)
        self.made = []              # stand-in materials
        self.images = []            # tinted copies

    def __enter__(self):
        if not _state["dir"]:
            return self
        twins, done = {}, set()
        for o in self.objects:
            me = o.data
            if me.name in done:
                continue
            done.add(me.name)
            worn = {i: m for i, m in enumerate(me.materials) if of(m) and info(of(m)) is not None}
            if not worn or not len(me.polygons):
                continue
            sizes = [float(worn[i].get("hh_tex_size", 0.0) or 0.0) if i in worn else 0.0
                     for i in range(len(me.materials))]
            uv = _uv(o, sizes, [tall(worn[i]) if i in worn else 1.0 for i in range(len(me.materials))])
            if uv is None:
                continue
            old = me.uv_layers.get(UV)
            if old is not None:
                me.uv_layers.remove(old)
            active = me.uv_layers.active.name if me.uv_layers.active is not None else ""
            shown = next((layer.name for layer in me.uv_layers if layer.active_render), "")
            layer = me.uv_layers.new(name=UV, do_init=False)
            if layer is None:                   # a mesh holds eight UV layers at most
                continue
            layer.data.foreach_set("uv", uv.ravel())
            layer.active_render = True
            me.uv_layers.active = layer
            self.layers.append((me, active, shown))
            for i, mat in worn.items():
                if mat.name not in twins:
                    twins[mat.name] = self._twin(mat)
                self.swapped.append((me, i, mat))
                me.materials[i] = twins[mat.name]
            me.update()
        return self

    def _twin(self, mat):
        key = of(mat)
        img, own = _tinted(key, info(key), self.small, mat)
        if own:
            self.images.append(img)
        twin = bpy.data.materials.new(PREFIX + "view_" + key)
        self.made.append(twin)
        bsdf, real = hh._principled(twin), hh._principled(mat)
        nt = twin.node_tree
        coords = nt.nodes.new("ShaderNodeUVMap")
        coords.uv_map = UV
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        nt.links.new(coords.outputs[0], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        for name in ("Roughness", "Metallic", "Alpha"):
            if not real.inputs[name].is_linked:
                bsdf.inputs[name].default_value = float(real.inputs[name].default_value)
        for attr in ("surface_render_method", "blend_method"):
            if hasattr(mat, attr):
                try:
                    setattr(twin, attr, getattr(mat, attr))
                except Exception:
                    pass
        twin.diffuse_color = tuple(mat.diffuse_color)
        return twin

    def __exit__(self, *_exc):
        for me, i, mat in self.swapped:
            try:
                me.materials[i] = mat
            except Exception:
                pass
        for me, active, shown in self.layers:
            try:
                layer = me.uv_layers.get(UV)
                if layer is not None:
                    me.uv_layers.remove(layer)
                if active and me.uv_layers.get(active) is not None:
                    me.uv_layers.active = me.uv_layers[active]
                if shown and me.uv_layers.get(shown) is not None:
                    me.uv_layers[shown].active_render = True
            except Exception:
                pass
        for twin in self.made:
            try:
                bpy.data.materials.remove(twin)
            except Exception:
                pass
        for img in self.images:
            try:
                bpy.data.images.remove(img)
            except Exception:
                pass
        return False
