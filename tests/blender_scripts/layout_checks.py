"""Checks of the UV layout for the texture bake, and of steps that leave coordinates that are no numbers.

    blender --background --factory-startup --python layout_checks.py -- <worker_dir> <out_dir>

The model that matters here is a ball with 4,000 tufts of fur: 24,000 UV islands, which is more than a texture has
room for with the gap that small models get. Baked that way, every map came out black.

Prints one PASS/FAIL line per check and a final line `RESULT {"passed": n, "failed": [...]}`.
"""
import json
import math
import os
import sys
import traceback

argv = sys.argv[sys.argv.index("--") + 1:]
sys.path.insert(0, argv[0])
out_dir = argv[1]

import bpy
import numpy as np

import hh
import hh_bake
import hh_export
import hh_worker

CARTOON = {"name": "cartoon", "fuse_res": 110, "fuse_max": 260, "segments": 48, "sphere": "uv", "sphere_segments": 48,
           "ico_subdiv": 3, "shade": "auto", "auto_angle": 60.0, "bevel": 0.18, "bevel_segments": 5, "roughness": 0.42,
           "tube_sides": 24, "curve_res": 10, "round_caps": True, "finish": 0.7, "finish_default": "plastic"}
PLAN = {"dimensions": [0.5, 0.5, 0.5]}
TUFTS, SIDES = 4000, 5
GREEN, BROWN, RED, WHITE, DARK = "#3F8F3A", "#8A5A2B", "#D02020", "#E8E4D8", "#201810"

results = []


def check(name, cond, info=None):
    info = "" if info is None else str(info)
    results.append((name, bool(cond), info))
    print(("PASS " if cond else "FAIL ") + name + ("  " + info if info else ""))


def run(code, **more):
    return hh_worker.cmd_exec(code, step=1, **more)


def fur(name="fur", count=TUFTS, centre=(0.0, 0.0, 0.25), radius=0.2):
    """`count` small cones that stand on a ball: every side of a cone turns away from the next by about 72 degrees,
    so the unwrapping makes an island of nearly each - five or six islands a tuft."""
    verts, faces = [], []
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(count):
        z = 1.0 - 2.0 * (i + 0.5) / count
        r = math.sqrt(max(0.0, 1.0 - z * z))
        out = np.array([math.cos(golden * i) * r, math.sin(golden * i) * r, z])
        side = np.cross(out, [0.0, 0.0, 1.0] if abs(z) < 0.9 else [1.0, 0.0, 0.0])
        side /= np.linalg.norm(side)
        up = np.cross(out, side)
        foot = np.array(centre) + out * radius
        first = len(verts)
        for k in range(SIDES):
            a = 2.0 * math.pi * k / SIDES
            verts.append(tuple(foot + 0.004 * (math.cos(a) * side + math.sin(a) * up)))
        verts.append(tuple(foot + out * 0.03))
        for k in range(SIDES):
            faces.append((first + k, first + (k + 1) % SIDES, first + SIDES))
        faces.append(tuple(first + k for k in reversed(range(SIDES))))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o


def raw(name, verts, faces, colour=None):
    """A mesh made point by point: nothing rounds its edges."""
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    if colour:
        hh.paint(name, colour)
    return o


RAMP_AT, PITCH = (1.2, 0.0, 0.1), 0.12


def ramp(name="ramp", turns=1.3, steps=120, inner=0.15, outer=0.3):
    """A band that winds up around an axis like the ramp of a car park: one piece, and seen from above, what is
    beyond one turn lies over the beginning. Its first three tenths of a turn are green, all beyond one turn is red."""
    count = int(round(steps * turns))
    verts, faces = [], []
    for i in range(count + 1):
        angle = 2.0 * math.pi * turns * i / count
        z = RAMP_AT[2] + PITCH * turns * i / count
        verts += [(RAMP_AT[0] + inner * math.cos(angle), RAMP_AT[1] + inner * math.sin(angle), z),
                  (RAMP_AT[0] + outer * math.cos(angle), RAMP_AT[1] + outer * math.sin(angle), z)]
    for i in range(count):
        faces.append((2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2))
    raw(name, verts, faces, BROWN)
    hh.paint_faces(name, GREEN, where=lambda centre, _normal: centre.z < RAMP_AT[2] + 0.3 * PITCH)
    hh.paint_faces(name, RED, where=lambda centre, _normal: centre.z > RAMP_AT[2] + 1.0 * PITCH)
    return hh.obj(name)


def brick(name="brick", at=(0.5, 0.0, 0.05), size=(0.04, 0.03, 0.02)):
    x, y, z = (s / 2.0 for s in size)
    verts = [(at[0] + i * x, at[1] + j * y, at[2] + k * z) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]
    return raw(name, verts, [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)], BROWN)


def dice(name="dice", count=200, side=0.008):
    """`count` small cubes with one side in a second colour: small pieces that show something."""
    verts, faces = [], []
    h = side / 2.0
    for i in range(count):
        at = (0.03 * (i % 20) - 0.3, 0.9 + 0.03 * (i // 20), 0.02)
        first = len(verts)
        verts += [(at[0] + a * h, at[1] + b * h, at[2] + c * h) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
        faces += [tuple(first + k for k in f) for f in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))]
    o = raw(name, verts, faces, WHITE)
    dot = bpy.data.materials.new(name + "_dot")
    dot.use_nodes = True
    o.data.materials.append(dot)
    for i in range(0, len(o.data.polygons), 6):
        o.data.polygons[i].material_index = len(o.data.materials) - 1
    o.data.update()
    return o


def specks(name="specks", count=300, side=0.0004, radius=0.3):
    """`count` triangles, each a piece of its own and far smaller than a texel of the maps baked here."""
    verts, faces = [], []
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(count):
        z = 1.0 - 2.0 * (i + 0.5) / count
        r = math.sqrt(max(0.0, 1.0 - z * z))
        out = np.array([math.cos(golden * i) * r, math.sin(golden * i) * r, z])
        a = np.cross(out, [0.0, 0.0, 1.0] if abs(z) < 0.9 else [1.0, 0.0, 0.0])
        a /= np.linalg.norm(a)
        b = np.cross(out, a)
        middle = np.array([0.0, 0.0, 0.3]) + out * radius
        first = len(verts)
        verts += [tuple(middle), tuple(middle + a * side), tuple(middle + b * side)]
        faces.append((first, first + 1, first + 2))
    return raw(name, verts, faces, RED)


def eye(name="eye", at=(0.6, 0.0, 0.3), radius=0.02):
    """A small ball with a pupil: a second colour on the faces of its front."""
    hh.sphere(name, radius=radius, at=at, color=WHITE)
    o = hh.obj(name)
    pupil = bpy.data.materials.new(name + "_pupil")
    pupil.use_nodes = True
    next(n for n in pupil.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"].default_value = (0.012, 0.009, 0.005, 1.0)
    o.data.materials.append(pupil)
    middle = sum((p.center for p in o.data.polygons), type(o.data.polygons[0].center)()) / len(o.data.polygons)
    for p in o.data.polygons:
        if (p.center - middle).y < -0.75 * radius:
            p.material_index = len(o.data.materials) - 1
    o.data.update()
    return o


def share_per_metre(o):
    """The share of the texture that a part lies on, for each square metre of it."""
    me = o.data
    uv = hh_bake._uv(me).astype(np.float64)
    me.calc_loop_triangles()
    tri = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("loops", tri)
    tri = tri.reshape(-1, 3)
    a, b, c = (uv[tri[:, i]] for i in range(3))
    lies = float(np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])).sum() / 2)
    return lies / hh_bake._surface([o])


def smart(objs):
    """The first half of unwrap(): fresh UVs, cut by the angle between faces."""
    for o in objs:
        for layer in list(o.data.uv_layers):
            o.data.uv_layers.remove(layer)
        o.data.uv_layers.new(name="UVMap")
    bpy.context.scene.tool_settings.use_uv_select_sync = True
    hh_bake._edit(objs, lambda: hh_export._call(bpy.ops.uv.smart_project, angle_limit=math.radians(66.0),
                                                island_margin=hh_bake.SPACE, margin_method="ADD", area_weight=0.0,
                                                correct_aspect=True, scale_to_bounds=False))


def pixels(path):
    img = bpy.data.images.load(path)
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(h, w, 4)[:, :, :3]


def near(px, colour, within=0.16):
    """The share of the texels of a map that are about `colour` (a hex code, as it is stored: sRGB)."""
    want = np.array([int(colour[i:i + 2], 16) / 255.0 for i in (1, 3, 5)])
    return float((np.abs(px - want).max(axis=2) < within).mean())


try:
    # ---------------------------------------------------------------- the pieces of the count
    lab = hh_bake._groups(7, np.array([0, 1, 4, 5]), np.array([1, 2, 5, 6]))
    check("things that are tied to each other are one group", lab.tolist() == [0, 0, 0, 3, 4, 4, 4], lab.tolist())
    chain = np.arange(4999)
    lab = hh_bake._groups(5000, chain, chain + 1)
    check("... also at the far end of a long chain", int(lab.max()) == 0)
    check("... and without any tie everything is alone", hh_bake._groups(3, np.zeros(0, int), np.zeros(0, int)).tolist() == [0, 1, 2])
    check("the largest of each group", hh_bake._largest(np.array([2, 0, 2, 0]), np.array([1.0, 5.0, 3.0, 4.0]), 4).tolist()
          == [5.0, 0.0, 3.0, 0.0])
    low, high = hh_bake._extent(np.array([2, 0, 2, 0]), np.array([1.0, 5.0, 3.0, 4.0]), 4)
    check("... and how far each group reaches", low.tolist() == [4.0, np.inf, 1.0, np.inf] and high.tolist() == [5.0, -np.inf, 3.0, -np.inf],
          (low.tolist(), high.tolist()))

    hh_worker.cmd_reset(style=CARTOON, blueprint=PLAN, textures=None)
    hh.box('crate', size=(0.2, 0.2, 0.2), at=(0, 0, 0.1), color=GREEN)
    hh.box('lid', size=(0.1, 0.1, 0.1), at=(0.5, 0, 0.05), color=BROWN)
    hh.join(['crate', 'lid'], 'crate')
    crate = hh_bake._real_meshes()
    smart(crate)
    me = crate[0].data
    island, count = hh_bake._islands(me)
    check("a box is cut into its six sides: two boxes are twelve islands", count == 12 and len(island) == len(me.loops), count)
    piece, pieces = hh_bake._pieces(me)
    check("... and two pieces", pieces == 2 and len(piece) == len(me.vertices), pieces)
    start, _total = hh_bake._polygons(me)
    faces_of = np.bincount(island[start], minlength=count)
    check("... every face is in one island", int(faces_of.sum()) == len(me.polygons) and int(faces_of.min()) >= 1, faces_of.tolist())

    # ---------------------------------------------------------------- a model of a few parts is laid out as ever
    info = {}
    gap = hh_bake.unwrap(crate, 1024, info)
    check("a model of a few islands keeps the wide gap", abs(gap - 4.0 / 1024) < 1e-9 and info["flat"] == 0 and info["islands"] == 12,
          (gap, info))
    check("... and fills a good part of the texture", info["cover"] > 0.3 and hh_bake._fits(crate), info)
    check("... no part of it lies on another: nothing is cut off", info["apart"] == 0, info)
    gap = hh_bake.unwrap(crate, 4096, {})
    check("... at a large size the gap is two thousandths of the texture", abs(gap - hh_bake.GAP) < 1e-9, gap)

    # ---------------------------------------------------------------- fur: more islands than there is room for
    hh_worker.cmd_reset(style=CARTOON, blueprint=PLAN, textures=None)
    hh.sphere('body', radius=0.2, at=(0, 0, 0.25), color=GREEN)
    fur()
    hh.paint('fur', BROWN)
    objs = hh_bake._real_meshes()
    furry = next(o for o in objs if o.name == "fur")
    check("the model is a ball and its fur", sorted(o.name for o in objs) == ["body", "fur"])
    smart(objs)
    _, cut = hh_bake._islands(furry.data)
    check("the unwrapping cuts every tuft into five or six islands", TUFTS * SIDES <= cut <= TUFTS * (SIDES + 1), cut)
    _, tufts = hh_bake._pieces(furry.data)
    check("... of as many pieces as there are tufts", tufts == TUFTS, tufts)

    wanted = 4.0 / 1024
    hh_bake._edit(objs, lambda: bpy.ops.uv.average_islands_scale())
    hh_bake._edit(objs, lambda: hh_bake._pack(wanted))
    old = hh_bake._uv_cover(objs)
    check("with the gap of a small model there is no room: the islands get no size, or lie beyond the texture",
          old < 0.01 or not hh_bake._fits(objs), (old, hh_bake._fits(objs)))

    # ---------------------------------------------------------------- ... so the small pieces are laid out flat
    smart(objs)
    before = hh_bake._uv(furry.data).copy()
    done = hh_bake._flatten(furry.data, 0.002)
    _, after = hh_bake._islands(furry.data)
    check("flat, a tuft is two islands: its front and its back", done["pieces"] == TUFTS and after == 2 * TUFTS, (done["pieces"], after))
    check("... which is what was counted on", done["saved"] == cut - after, (done["saved"], cut - after))
    flat = hh_bake._uv(furry.data)
    check("... every corner of them was laid out anew", bool(done["corners"].all()) and not np.allclose(flat, before))
    start, total = hh_bake._polygons(furry.data)
    tri = np.stack([start, start + 1, start + 2], axis=1)[total == 3]
    a, b, c = (flat[tri[:, i]].astype(np.float64) for i in range(3))
    signed = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    mirrored = float(-signed[signed < 0].sum() / np.abs(signed).sum())
    check("... and none of their faces is mirrored in the texture", mirrored < 1e-4, mirrored)
    check("a piece that is not small stays as it was cut",
          hh_bake._flatten(next(o for o in objs if o.name == "body").data, 0.002)["corners"] is None)
    smart(objs)
    check("... and so does one that is in few islands", hh_bake._flatten(furry.data, 1e-9)["corners"] is None)

    info = {}
    gap = hh_bake.unwrap(objs, 1024, info)
    check("the whole layout: the tufts flat, a narrower gap", info["flat"] == TUFTS and info["islands"] > cut and gap < wanted,
          (gap, info))
    check("... never narrower than two texels", gap * 1024 >= hh_bake.MIN_GAP - 1e-6, gap * 1024)
    check("... it lies on the texture and covers a part of it worth baking", hh_bake._fits(objs) and info["cover"] >= hh_bake.POOR_COVER,
          info)
    whole = sum(hh_bake._islands(o.data)[1] for o in objs)
    check("... of about two islands a tuft", 2 * TUFTS < whole < 2 * TUFTS + 200, whole)
    tuft_uv = hh_bake._uv(furry.data).astype(np.float64)
    me = furry.data
    me.calc_loop_triangles()
    tri = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("loops", tri)
    tri = tri.reshape(-1, 3)
    a, b, c = (tuft_uv[tri[:, i]] for i in range(3))
    fur_uv = float(np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])).sum() / 2)
    density = (fur_uv / hh_bake._surface([furry])) / ((info["cover"] - fur_uv) / hh_bake._surface([o for o in objs if o is not furry]))
    check("... the tufts at half the texels per metre of the ball: a quarter of the texels for their surface",
          0.15 < density < 0.3, density)

    # ---------------------------------------------------------------- a layout that cannot be used is no layout
    cover = hh_bake._uv_cover
    hh_bake._uv_cover = lambda _objs: 0.0
    try:
        hh_bake.unwrap(objs, 1024, {})
        said = ""
    except RuntimeError as exc:
        said = str(exc)
    finally:
        hh_bake._uv_cover = cover
    check("a layout that covers nothing fails, and says so", "no UV layout" in said and "islands" in said, said)

    # ---------------------------------------------------------------- the bake of the furry ball
    hh_worker.cmd_reset(style=CARTOON, blueprint=PLAN, textures=None)
    hh.sphere('body', radius=0.2, at=(0, 0, 0.25), color=GREEN)
    fur()
    hh.paint('fur', BROWN)
    final = os.path.join(out_dir, "furry")
    baked = hh_worker.cmd_bake(final, size=1024, viewer_size=512, finishes={"on": False})
    check("the furry ball is baked", not baked.get("empty") and baked["flat"] == TUFTS and baked["islands"] > cut, {
        k: baked.get(k) for k in ("islands", "flat", "gap", "uv_cover", "written", "texels_per_metre", "viewer_size")})
    base = pixels(baked["files"]["texture_basecolor"])
    filled = float((base.max(axis=2) > 40.0 / 255.0).mean())
    check("... its base colour map is not black", filled > baked["uv_cover"], (filled, baked["uv_cover"]))
    check("... it holds the green of the ball and the brown of the fur", near(base, GREEN) > 0.02 and near(base, BROWN) > 0.02,
          (near(base, GREEN), near(base, BROWN)))
    # the faces and the gap around them - more than the faces alone, and not the whole texture
    check("... and the bake knows how much of the texture it filled", baked["uv_cover"] < baked["written"] < 0.95, baked["written"])
    check("... a model this short of texels gets a larger copy for the browser",
          baked["texels_per_metre"] * 512 / 1024 < hh_bake.VIEWER_DETAIL and baked["viewer_size"] == 1024
          and baked["files"]["glb_view"] == baked["files"]["glb_full"], (baked["texels_per_metre"], baked["viewer_size"]))
    check("... the scene is put back afterwards", sorted(hh.objects()) == ["body", "fur"] and not hh.obj("fur").data.uv_layers)

    # ---------------------------------------------------------------- small parts that show something, bricks, slivers
    hh_worker.cmd_reset(style=CARTOON, blueprint=PLAN, textures=None)
    hh.sphere('body', radius=0.2, at=(0, 0, 0.3), color=GREEN)
    fur(count=1500, centre=(0.0, 0.0, 0.3))
    hh.paint('fur', BROWN)
    eye(radius=0.008)
    brick(size=(0.016, 0.012, 0.008))
    hh.sphere('badge', radius=0.008, at=(-0.6, 0, 0.3), color=WHITE)
    hh.obj('badge').data.materials[0]["hh_texture"] = "made_up"          # as if it wore a generated texture
    objs = hh_bake._real_meshes()
    part = {o.name: o for o in objs}
    check("the model: a furry ball, an eye, a badge and a brick", sorted(part) == ["badge", "body", "brick", "eye", "fur"])
    hh_bake._apply_transforms(objs)
    smart(objs)
    done = hh_bake._flatten(part["eye"].data, 0.01)
    check("a small part of two colours is not laid out flat", done["corners"] is None and done["pieces"] == 0, done["pieces"])
    check("... it is one of those that show something", done["shown"] is not None and bool(done["shown"].all())
          and abs(done["shown_area"] - hh_bake._surface([part["eye"]])) < 1e-9, done["shown_area"])
    done = hh_bake._flatten(part["badge"].data, 0.01)
    check("... and so is one that wears a picture", done["corners"] is None and done["shown"] is not None and bool(done["shown"].all()))
    done = hh_bake._flatten(part["brick"].data, 0.01)
    check("a brick is cut into its six sides", hh_bake._islands(part["brick"].data)[1] == 6)
    check("... and stays that way: flat, four of its sides would get no texels", done["corners"] is None and done["shown"] is None,
          done)
    done = hh_bake._flatten(part["body"].data, 0.01)
    check("what is not small is neither", done["corners"] is None and done["shown"] is None)
    hh.obj('badge').data.materials[0].pop("hh_texture")
    info = {}
    hh_bake.unwrap(objs, 1024, info)
    per = {name: share_per_metre(o) for name, o in part.items()}
    check("in the layout the eye gets twice the texels per metre of the ball: four times the texels",
          info["more"] == hh_bake.SHOWN_DENSITY and 3.3 < per["eye"] / per["body"] < 4.8, (info["more"], per["eye"] / per["body"]))
    check("... the brick as many as the ball", 0.8 < per["brick"] / per["body"] < 1.25, per["brick"] / per["body"])
    check("... the tufts a quarter", 0.18 < per["fur"] / per["body"] < 0.32, per["fur"] / per["body"])
    check("... and a badge of one colour without a picture is plain again: flat, a quarter",
          0.15 < per["badge"] / per["body"] < 0.35, per["badge"] / per["body"])
    check("... the eye is still in several islands", hh_bake._islands(part["eye"].data)[1] >= 3, hh_bake._islands(part["eye"].data)[1])

    # a model of nothing but small parts with something on them: they cannot all have twice the texels
    hh_worker.cmd_reset(style=CARTOON, blueprint=PLAN, textures=None)
    fur(count=1200, centre=(0.0, 0.0, 0.3))
    hh.paint('fur', BROWN)
    dice()
    objs = hh_bake._real_meshes()
    hh_bake._apply_transforms(objs)
    info = {}
    hh_bake.unwrap(objs, 1024, info)
    check("where the parts that show something are much of the model, they get less than twice",
          1.0 < info["more"] < hh_bake.SHOWN_DENSITY - 0.2, info["more"])
    lies = sum(share_per_metre(o) * hh_bake._surface([o]) for o in objs if o.name == "dice")
    spent = lies * (1.0 - 1.0 / info["more"] ** 2) / info["cover"]
    check("... what they get on top is a tenth of the texture's texels at most", spent <= hh_bake.SHOWN_SHARE + 0.02, spent)

    # islands that are narrower than a texel
    hh_worker.cmd_reset(style=CARTOON, blueprint=PLAN, textures=None)
    sliver = raw("slivers", [(0, 0, 0), (1, 0, 0), (0, 1, 0), (3, 0, 0), (4, 0, 0), (3, 1, 0), (6, 0, 0), (7, 0, 0), (6, 1, 0)],
                 [(0, 1, 2), (3, 4, 5), (6, 7, 8)])
    sliver.data.uv_layers.new(name="UVMap")
    texels = np.array([[10.20, 20.10], [10.60, 20.10], [10.40, 20.40],        # a speck between four texel centres
                       [30.0, 30.0], [45.0, 30.0], [30.0, 45.0],              # a large island
                       [5.0, 50.10], [17.0, 50.10], [5.0, 50.40]])            # a sliver between two rows of them
    hh_bake._set_uv(sliver.data, texels / 64.0)
    moved = hh_bake._seat([sliver], 64)
    now = hh_bake._uv(sliver.data).astype(np.float64) * 64.0
    middle = now.reshape(3, 3, 2).mean(axis=1)
    check("an island smaller than a texel is moved onto the centre of one", moved == 2 and np.allclose(middle[0], [10.5, 20.5], atol=1e-3),
          (moved, middle[0].tolist()))
    check("... by less than a texel, and whole", np.allclose(now[:3] - texels[:3], now[0] - texels[0], atol=1e-3)
          and float(np.abs(now[0] - texels[0]).max()) <= 0.5 + 1e-3, (now[0] - texels[0]).tolist())
    check("... a sliver only across: onto a row of centres", np.allclose(middle[2], [9.0, 50.5], atol=1e-3), middle[2].tolist())
    check("... and a large island stays where it is", np.allclose(now[3:6], texels[3:6], atol=1e-4))
    check("... a second look moves nothing", hh_bake._seat([sliver], 64) == 0)

    # ... in a bake: every one of 300 specks has its own colour on the model
    hh_worker.cmd_reset(style=CARTOON, blueprint=PLAN, textures=None)
    hh.sphere('body', radius=0.2, at=(0, 0, 0.3), color=GREEN)
    specks()

    def reds(folder, seat=True):
        """Bake, and read on the model that was written out which of the specks show their red."""
        keep = hh_bake._seat
        if not seat:
            hh_bake._seat = lambda _objs, _size: 0
        try:
            got = hh_worker.cmd_bake(os.path.join(out_dir, folder), size=1024, viewer_size=1024, finishes={"on": False})
        finally:
            hh_bake._seat = keep
        image = pixels(got["files"]["texture_basecolor"])
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=got["files"]["glb_full"])
        new = [o for o in bpy.data.objects if o not in before]
        me = next(o for o in new if o.type == "MESH" and len(o.data.polygons) == 300).data
        centre = hh_bake._uv(me).astype(np.float64).reshape(300, 3, 2).mean(axis=1)
        high, wide = image.shape[:2]
        colour = image[np.clip((centre[:, 1] * high).astype(int), 0, high - 1), np.clip((centre[:, 0] * wide).astype(int), 0, wide - 1)]
        for o in new:
            bpy.data.objects.remove(o, do_unlink=True)
        red = (colour[:, 0] > 0.45) & (colour[:, 1] < 0.35) & (colour[:, 2] < 0.35)
        return float(red.mean()), got

    share, baked = reds("specks")
    check("a speck is far smaller than a texel", baked["texels_per_metre"] * 0.0004 < 0.8 and baked["seated"] >= 300,
          (baked["texels_per_metre"], baked["seated"]))
    check("... and still every speck has a texel of its own colour", share >= 0.97, share)
    lost, _ = reds("specks_unseated", seat=False)
    check("... which it has from being moved onto one: left where they lie, most are lost", lost < 0.6, lost)
    check("... the scene is put back afterwards", sorted(hh.objects()) == ["body", "specks"])

    white = hh_bake._image("white_check", 16, True, white=True)
    px = np.empty(16 * 16 * 4, dtype=np.float32)
    white.pixels.foreach_get(px)
    check("the occlusion map begins white: no face, nothing in the way", float(px.reshape(-1, 4)[:, :3].min()) > 0.99, float(px.min()))
    bpy.data.images.remove(white)

    # ---------------------------------------------------------------- a surface that hangs over itself
    hh_worker.cmd_reset(style=CARTOON, blueprint=PLAN, textures=None)
    hh.sphere('body', radius=0.4, at=(0, 0, 0.5), color=WHITE)
    for i in range(30):
        hh.box(f'crate{i}', size=(0.1, 0.14, 0.04 + 0.01 * i), at=(0.2 * (i % 6) - 0.5, -1.0 - 0.2 * (i // 6), 0.1), color=BROWN)
    ramp()
    objs = hh_bake._real_meshes()
    hh_bake._apply_transforms(objs)
    part = {o.name: o for o in objs}
    smart(objs)
    whole = sum(hh_bake._islands(o.data)[1] for o in objs)
    check("a ramp that winds a little more than once around is unwrapped as one island", hh_bake._islands(part["ramp"].data)[1] == 1,
          hh_bake._islands(part["ramp"].data)[1])
    cut = hh_bake._apart(objs)
    check("its end lies on its beginning: both are taken out of the island", cut == 2 and hh_bake._islands(part["ramp"].data)[1] == 3,
          (cut, hh_bake._islands(part["ramp"].data)[1]))
    check("... and nothing else is cut: islands that are neighbours do not count as lying on each other",
          sum(hh_bake._islands(o.data)[1] for o in objs) == whole + 2, (whole, sum(hh_bake._islands(o.data)[1] for o in objs)))
    check("... a second look finds nothing more", hh_bake._apart(objs) == 0)

    def own(folder, cut=True):
        """Bake, and read on the model that was written out how many faces of the two ends show their own colour."""
        keep = hh_bake._apart
        if not cut:
            hh_bake._apart = lambda _objs: 0
        try:
            got = hh_worker.cmd_bake(os.path.join(out_dir, folder), size=1024, viewer_size=1024, finishes={"on": False})
        finally:
            hh_bake._apart = keep
        image = pixels(got["files"]["texture_basecolor"])
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=got["files"]["glb_full"])
        new = [o for o in bpy.data.objects if o not in before]
        o = next(o for o in new if o.type == "MESH" and o.name.startswith("ramp"))
        me = o.data
        faces = len(me.polygons)
        centre = hh_bake._uv(me).astype(np.float64).reshape(faces, 3, 2).mean(axis=1)
        co = np.empty(len(me.vertices) * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        world = np.array(o.matrix_world)
        height = (co.reshape(-1, 3).astype(np.float64) @ world[:3, :3].T + world[:3, 3])[:, 2]
        turn = (height[hh_bake._corner_vertices(me).reshape(faces, 3)].mean(axis=1) - RAMP_AT[2]) / PITCH
        high, wide = image.shape[:2]
        colour = image[np.clip((centre[:, 1] * high).astype(int), 0, high - 1), np.clip((centre[:, 0] * wide).astype(int), 0, wide - 1)]
        for o in new:
            bpy.data.objects.remove(o, do_unlink=True)
        red = (colour[:, 0] > 0.45) & (colour[:, 1] < 0.35) & (colour[:, 2] < 0.35)
        green = (colour[:, 1] > colour[:, 0] + 0.08) & (colour[:, 1] > colour[:, 2] + 0.08)
        first, last = turn < 0.27, turn > 1.03
        return float(np.concatenate([green[first], red[last]]).mean()), int(first.sum()), int(last.sum()), got

    right, greens, reds_, baked = own("ramp")
    check("the model that is written out has the ramp's green beginning and its red end", greens >= 60 and reds_ >= 60, (greens, reds_))
    check("in the bake the two parts are taken out as well", baked["apart"] == 2, baked["apart"])
    check("... and every face of both shows its own colour", right >= 0.97, right)
    wrong, _g, _r, _b = own("ramp_uncut", cut=False)
    check("... left in one island they share their texels, and one shows the colour of the other", wrong < 0.8, wrong)

    hh_worker.cmd_reset(style=CARTOON, blueprint=PLAN, textures=None)
    hh.sphere('body', radius=0.4, at=(0, 0, 0.5), color=WHITE)
    ramp(turns=2.2)
    objs = hh_bake._real_meshes()
    hh_bake._apply_transforms(objs)
    info = {}
    hh_bake.unwrap(objs, 1024, info)
    twice = next(o for o in objs if o.name == "ramp")
    check("a ramp of two turns lies on itself everywhere: no part can be taken out, it stays one island",
          info["apart"] == 0 and hh_bake._islands(twice.data)[1] == 1, (info["apart"], hh_bake._islands(twice.data)[1]))

    # ---------------------------------------------------------------- a bake that wrote nothing is no model
    hh_worker.cmd_reset(style=CARTOON, blueprint=PLAN, textures=None)
    hh.sphere('body', radius=0.2, at=(0, 0, 0.25), color=GREEN)
    fur()
    hh.paint('fur', BROWN)
    black = bpy.data.images.new("black", 256, 256, alpha=False)
    check("an empty map holds nothing", hh_bake._written(black) == 0.0)
    bpy.data.images.remove(black)
    written = hh_bake._written
    hh_bake._written = lambda _img: 0.0
    try:
        hh_worker.cmd_bake(os.path.join(out_dir, "empty"), size=1024, viewer_size=512, finishes={"on": False})
        said = ""
    except RuntimeError as exc:
        said = str(exc)
    finally:
        hh_bake._written = written
    check("a bake that filled nothing fails instead of handing out black maps", "left the maps empty" in said, said)
    check("... and the scene is put back all the same", sorted(hh.objects()) == ["body", "fur"])

    # ---------------------------------------------------------------- coordinates that are no numbers
    hh_worker.cmd_reset(style=CARTOON, blueprint=PLAN, textures=None)
    hh.box('good', size=(0.2, 0.2, 0.2), at=(0, 0, 0.1), color=GREEN)
    hh.box('bad', size=(0.2, 0.2, 0.2), at=(0.5, 0, 0.1), color=BROWN)
    check("a sound model has none", hh._not_numbers() == [])
    out = run("import numpy as np\n"
              "me = hh.obj('bad').data\n"
              "P = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', P)\n"
              "P = P.reshape(-1, 3)\n"
              "P[:3, 0] *= np.array([-1.0, -2.0, -3.0]) ** 0.5\n"
              "me.vertices.foreach_set('co', P.ravel()); me.update()\n"
              "print('written')")
    err = out["error"] or {}
    check("a step that leaves NaN in a mesh fails", not out["ok"] and err.get("type") == "InvalidCoordinates", err.get("type"))
    count = len(hh.obj('bad').data.vertices)
    check("... it names the part and how much of it", f"'bad' (3 of its {count:,} vertices)" in err.get("message", "")
          and "'good'" not in err.get("message", ""), err.get("message", "")[:200])
    check("... and the line numpy warned about", err.get("line") == 5 and "** 0.5" in (err.get("source") or ""), (err.get("line"), err.get("source")))
    check("... with what to write instead", "np.clip(x, 0, None) ** p" in err.get("message", "") and "np.isfinite" in err.get("message", ""))
    check("... the output of the step is kept", "written" in out["stdout"])
    hh_worker.cmd_reset(style=CARTOON, blueprint=PLAN, textures=None)
    hh.box('good', size=(0.2, 0.2, 0.2), at=(0, 0, 0.1), color=GREEN)
    out = run("hh.obj('good').location.x = float('nan')")
    err = out["error"] or {}
    check("a part that is placed nowhere fails as well", not out["ok"] and "'good' (its position, rotation or scale)" in err.get("message", ""),
          err.get("message", "")[:160])
    hh_worker.cmd_reset(style=CARTOON, blueprint=PLAN, textures=None)
    out = run("hh.box('fine', size=(0.2, 0.2, 0.2), at=(0, 0, 0.1), color='#888888')\nprint(1 / 3)")
    check("a sound step is not held up", out["ok"] and out["error"] is None, out["error"])
except Exception:
    traceback.print_exc()
    results.append(("script ran to the end", False, traceback.format_exc()[-900:]))

failed = [f"{n} {i}" for n, ok, i in results if not ok]
print("RESULT " + json.dumps({"passed": sum(1 for _, ok, _ in results if ok), "failed": failed}))
