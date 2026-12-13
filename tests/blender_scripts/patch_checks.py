"""Checks of hh.patch / hh.inlay and the colour-area measurements that run inside Blender.

    blender --background --factory-startup --python patch_checks.py -- <worker_dir> <out_dir>

Prints one PASS/FAIL line per check and a final line `RESULT {"passed": n, "failed": [...]}`.
tests/test_blender.py runs this file and reads that line.
"""
import json
import math
import os
import sys
import time
import traceback

argv = sys.argv[sys.argv.index("--") + 1:]
sys.path.insert(0, argv[0])
out_dir = argv[1]
os.makedirs(out_dir, exist_ok=True)

import bpy
import numpy as np

import hh
import hh_export
import hh_sculpt
import hh_spatial

CARTOON = {"name": "cartoon", "fuse_res": 110, "segments": 48, "sphere": "uv", "sphere_segments": 48, "ico_subdiv": 3,
           "shade": "auto", "auto_angle": 60.0, "bevel": 0.18, "bevel_segments": 5, "roughness": 0.42,
           "tube_sides": 24, "curve_res": 10, "round_caps": True}
LOWPOLY = {"name": "lowpoly", "fuse_res": 48, "segments": 8, "sphere": "ico", "sphere_segments": 8, "ico_subdiv": 2,
           "shade": "flat", "auto_angle": 30.0, "bevel": 0.0, "bevel_segments": 1, "roughness": 0.8,
           "tube_sides": 6, "curve_res": 4, "round_caps": False}

results = []
def check(name, cond, info=""):
    results.append((name, bool(cond), info))
    print(("PASS " if cond else "FAIL ") + name + ("  " + str(info) if info else ""))

def reset(style=CARTOON):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    hh._configure(style)

def tris(o):
    o.data.calc_loop_triangles()
    return len(o.data.loop_triangles)

def box_of(o):
    b = hh.bounds(o)
    return np.array([*b.min, *b.max])

def faces_by_colour(o):
    """{hex: face count}"""
    me = o.data
    idx = np.empty(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get("material_index", idx)
    out = {}
    for i, n in enumerate(np.bincount(idx, minlength=len(me.materials)).tolist()):
        if n and me.materials[i] is not None:
            out[me.materials[i].name.replace("mat_", "#")] = n
    return out

def outline_points(o, slot_name):
    """World positions of the vertices on the border between one material and the rest."""
    me = o.data
    slot = [m.name for m in me.materials].index(slot_name)
    sides = {}
    for p in me.polygons:
        for a, b in p.edge_keys:
            sides.setdefault((a, b), set()).add(p.material_index == slot)
    ids = sorted({v for e, s in sides.items() if len(s) == 2 for v in e})
    co = hh._coords(o)
    return co[ids]

def painted_area(o, slot_name):
    """Surface (m2) of the faces that carry one material."""
    me = o.data
    slot = [m.name for m in me.materials].index(slot_name)
    return float(sum(p.area for p in me.polygons if p.material_index == slot))

def glb_colours(path):
    """{mesh name: {material name: (min, max) of COLOR_0, or None when the primitive has no colours}}"""
    import struct
    data = open(path, "rb").read()
    n = struct.unpack("<I", data[12:16])[0]
    doc = json.loads(data[20:20 + n])
    blob = data[20 + n + 8:]
    out = {}
    for m in doc["meshes"]:
        for p in m["primitives"]:
            name = doc["materials"][p["material"]]["name"]
            index = p["attributes"].get("COLOR_0")
            if index is None:
                out.setdefault(m["name"], {})[name] = None
                continue
            acc = doc["accessors"][index]
            view = doc["bufferViews"][acc["bufferView"]]
            width = {"VEC3": 3, "VEC4": 4}[acc["type"]]
            dtype, scale = {5126: (np.float32, 1.0), 5123: (np.uint16, 65535.0), 5121: (np.uint8, 255.0)}[acc["componentType"]]
            offset = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
            stride = view.get("byteStride") or np.dtype(dtype).itemsize * width
            raw = np.frombuffer(blob, dtype=np.uint8, count=stride * (acc["count"] - 1) + np.dtype(dtype).itemsize * width, offset=offset)
            rows = np.stack([np.frombuffer(raw[i * stride:i * stride + np.dtype(dtype).itemsize * width].tobytes(), dtype=dtype)
                             for i in range(acc["count"])]).astype(np.float64) / scale
            out.setdefault(m["name"], {})[name] = (round(float(rows[:, :3].min()), 3), round(float(rows[:, :3].max()), 3))
    return out


def areas_of(name):
    raw = hh_spatial.analyze()
    o = next(o for o in raw["objects"] if o["name"] == name)
    return o.get("areas") or [], raw

def bear():
    hh.sphere('body', size=(0.17, 0.15, 0.19), at=(0, 0.02, 0.145), color='#9B6B4A')
    hh.sphere('head', size=(0.18, 0.17, 0.17), at=(0, -0.01, 0.305), color='#9B6B4A')
    hh.sphere('belly', size=(0.10, 0.05, 0.12), at=(0, -0.06, 0.135), color='#F5DEB3')
    hh.limb('leg_L', (-0.045, 0.0, 0.06), (-0.05, -0.13, 0.035), 0.034, color='#9B6B4A')
    hh.sphere('paw_L', size=(0.04, 0.028, 0.036), at=(-0.05, -0.155, 0.033), color='#F5DEB3')
    hh.mirror('leg_L')
    hh.mirror('paw_L')

try:
    # ---- an oval patch on a sphere: flush, the requested size, a clean outline
    reset()
    ball = hh.sphere('ball', radius=0.1, at=(0, 0, 0.1), color='#9B6B4A')
    before, t0 = box_of(ball), tris(ball)
    n = hh.patch('ball', '#F5DEB3', at=(0, -0.2, 0.1), size=(0.08, 0.12))
    ball = hh.obj('ball')
    check("patch returns the painted face count", isinstance(n, int) and n > 20, n)
    check("patch is flush: the bounds do not change", np.abs(box_of(ball) - before).max() < 1e-6, np.abs(box_of(ball) - before).max())
    check("patch adds detail only where needed", t0 < tris(ball) < t0 * 4, f"{t0} -> {tris(ball)}")
    colours = faces_by_colour(ball)
    check("two colours on the object", set(colours) == {"#9B6B4A", "#F5DEB3"}, colours)
    pts = outline_points(ball, "mat_F5DEB3")
    # the outline is the ellipse (x/0.04)^2 + ((z-0.1)/0.06)^2 = 1 in the tangent plane of the front
    q = (pts[:, 0] / 0.04) ** 2 + ((pts[:, 2] - 0.1) / 0.06) ** 2
    check("outline has many points", len(pts) >= 24, len(pts))
    check("outline follows the oval exactly", np.abs(np.sqrt(q) - 1).max() < 0.03, f"max deviation {np.abs(np.sqrt(q) - 1).max():.4f}")
    check("outline is on the front of the sphere", pts[:, 1].max() < 0.0, pts[:, 1].max())
    radial = np.linalg.norm(pts - np.array([0, 0, 0.1]), axis=1)
    check("outline points stay on the surface", np.abs(radial - 0.1).max() < 0.0012, np.abs(radial - 0.1).max())
    areas, raw = areas_of('ball')
    check("analysis reports one colour area", len(areas) == 1 and areas[0]["hex"] == "#F5DEB3", areas)
    a = areas[0]
    check("the area is where it was asked for", abs(a["center"][0]) < 0.004 and abs(a["center"][2] - 0.1) < 0.004 and a["center"][1] < -0.08, a["center"])
    big, small = sorted(a["size"], reverse=True)[:2]
    check("the area has the requested size", abs(big - 0.12) < 0.012 and abs(small - 0.08) < 0.012, a["size"])
    check("a note says it is flush", any("flush" in x for x in hh._take_notes()))

    # ---- one number = a round area; symmetry paints both sides; a side name works as position
    reset()
    hh.sphere('head', radius=0.1, at=(0, 0, 0.3), color='#9B6B4A')
    hh.patch('head', '#3A2414', at=(0.05, -0.08, 0.33), size=0.03, symmetry='x')
    areas, _ = areas_of('head')
    xs = sorted(a["center"][0] for a in areas)
    check("symmetry paints a mirrored pair", len(areas) == 2 and xs[0] < -0.03 and xs[1] > 0.03 and abs(xs[0] + xs[1]) < 0.003, xs)
    check("round area has the given diameter", all(abs(max(a["size"]) - 0.03) < 0.006 for a in areas), [a["size"] for a in areas])
    hh.patch('head', '#F5DEB3', at='front', size=(0.09, 0.06))
    areas, _ = areas_of('head')
    muzzle = next((a for a in areas if a["hex"] == "#F5DEB3"), None)
    check("at='front' paints the middle of the front", muzzle is not None and abs(muzzle["center"][0]) < 0.004 and muzzle["center"][1] < -0.08, muzzle)
    check("a wide oval is wider than tall", muzzle is not None and muzzle["size"][0] > muzzle["size"][2] * 1.2, muzzle and muzzle["size"])

    # ---- a stripe along points
    reset()
    hh.sphere('ball', radius=0.1, at=(0, 0, 0.1), color='#2E6FD9')
    path = [(0.1 * math.sin(t), -0.1 * math.cos(t), 0.1) for t in np.linspace(-1.0, 1.0, 9)]
    hh.patch('ball', '#FFFFFF', at=path, size=0.02)
    areas, _ = areas_of('ball')
    check("a list of points paints one stripe", len(areas) == 1, len(areas))
    s = areas[0]["size"] if areas else [0, 0, 0]
    check("the stripe is long and thin", s[0] > 0.14 and s[2] < 0.03, s)

    # ---- a rectangle instead of an oval: panels, screens, labels
    reset()
    hh.box('crate', size=(0.2, 0.2, 0.2), at=(0, 0, 0), anchor='bottom', bevel=0, color='#9C6B3F')
    hh.patch('crate', '#FFD75E', at='front', size=(0.12, 0.06), shape='rect', corner=0)
    hh.patch('crate', '#2A9D8F', at='top', size=(0.1, 0.1), shape='rect')
    crate = hh.obj('crate')
    areas, _ = areas_of('crate')
    panel = next((a for a in areas if a["hex"] == "#FFD75E"), None)
    check("a rectangle has the given width and height", panel is not None and abs(panel["size"][0] - 0.12) < 0.004 and abs(panel["size"][2] - 0.06) < 0.004, panel)
    full = painted_area(crate, 'mat_FFD75E')
    check("a rectangle with sharp corners is filled to its corners", abs(full - 0.0072) < 0.03 * 0.0072, round(full, 6))
    pts = outline_points(crate, "mat_FFD75E")
    q = np.maximum(np.abs(pts[:, 0]) / 0.06, np.abs(pts[:, 2] - 0.1) / 0.03)
    check("its outline runs along the four sides", len(pts) >= 12 and np.abs(q - 1).max() < 0.03, f"{len(pts)} points, {np.abs(q - 1).max():.4f}")
    soft = painted_area(crate, 'mat_2A9D8F')
    want = 0.01 - (4 - math.pi) * (0.25 * 0.05) ** 2
    check("the corners are rounded a little by default", abs(soft - want) < 0.02 * want and soft > 1.2 * math.pi / 4 * 0.01, (round(soft, 6), round(want, 6)))
    check("a panel on a crate stays cheap", tris(crate) < 4000, tris(crate))
    try:
        hh.patch('crate', '#FFFFFF', at='left', size=0.05, shape='star')
        check("an unknown outline is refused", False)
    except hh.HHError as exc:
        check("an unknown outline is refused", "'oval' or 'rect'" in str(exc), exc)
    reset()
    hh.sphere('ball', radius=0.1, at=(0, 0, 0.1), color='#2E6FD9')
    hh.patch('ball', '#FFFFFF', at=(0, -0.1, 0.1), size=(0.08, 0.05))
    oval = painted_area(hh.obj('ball'), 'mat_FFFFFF')
    hh.patch('ball', '#FFD75E', at=(0, 0.1, 0.1), size=(0.08, 0.05), shape='rect', corner=0)
    rect = painted_area(hh.obj('ball'), 'mat_FFD75E')
    check("on a round surface a rectangle covers more than the oval of its size", 1.15 < rect / oval < 1.4, round(rect / oval, 3))
    reset(LOWPOLY)
    hh.box('crate', size=(0.2, 0.2, 0.2), at=(0, 0, 0), anchor='bottom', bevel=0, color='#9C6B3F')
    hh.patch('crate', '#FFD75E', at='front', size=(0.12, 0.06), shape='rect')
    sharp = painted_area(hh.obj('crate'), 'mat_FFD75E')
    check("a faceted style gets sharp corners", abs(sharp - 0.0072) < 0.03 * 0.0072, round(sharp, 6))

    # ---- a thin line (a mouth) must stay cheap: only the surface along it is made finer
    reset()
    hh.sphere('head', size=(0.46, 0.42, 0.38), at=(0, 0, 0.78), color='#FFD9AC')

    def on_head(x, z):
        """The point of the front of the head at this x and z."""
        return (x, -0.21 * math.sqrt(1.0 - (x / 0.23) ** 2 - ((z - 0.78) / 0.19) ** 2), z)

    corners = [(-0.07, 0.715), (-0.035, 0.70), (0.0, 0.695), (0.035, 0.70), (0.07, 0.715)]
    smile = [on_head(x, z) for x, z in corners]
    curve = np.array([on_head(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
                      for a, b in zip(corners[:-1], corners[1:]) for t in np.linspace(0.0, 1.0, 25)])

    def faces_away(o, limit=0.05):
        co = hh._coords(o)
        centres = np.array([co[list(p.vertices)].mean(axis=0) for p in o.data.polygons])
        return int((hh_sculpt._polyline_distance(centres, np.array(smile)) > limit).sum())

    t0, away0 = tris(hh.obj('head')), faces_away(hh.obj('head'))
    hh.patch('head', '#B0503C', at=smile, size=0.012)
    head = hh.obj('head')
    areas, _ = areas_of('head')
    line = areas[0]["size"] if areas else [0, 0, 0]
    check("a thin line is one long area", len(areas) == 1 and line[0] > 0.13 and line[2] < 0.045, line)
    check("a thin line leaves the rest of the surface as it was", faces_away(head) - away0 <= 0.05 * away0, (away0, faces_away(head)))
    check("a thin line costs few faces", tris(head) - t0 < 3000, tris(head) - t0)
    border = hh_sculpt._polyline_distance(outline_points(head, 'mat_B0503C'), curve)
    check("the outline of a thin line is still exact", len(border) > 40 and float(np.abs(border - 0.006).max()) < 0.0012,
          (len(border), round(float(border.min()), 4), round(float(border.max()), 4)))
    hh.patch('head', '#B0503C', at=[on_head(x, z + 0.01) for x, z in corners], size=0.010)
    check("painting a line a second time stays cheap", tris(hh.obj('head')) - t0 < 5000, tris(hh.obj('head')) - t0)

    # ---- flat faces: a label on a box that has only 6 faces
    reset()
    crate = hh.box('crate', size=(0.2, 0.2, 0.2), at=(0, 0, 0), anchor='bottom', bevel=0, color='#9C6B3F')
    before = box_of(crate)
    hh.patch('crate', '#FFFFFF', at='front', size=(0.12, 0.06))
    hh.patch('crate', '#D62828', at='top', size=0.1)
    crate = hh.obj('crate')
    check("box stays a box", np.abs(box_of(crate) - before).max() < 1e-6)
    areas, _ = areas_of('crate')
    label = next((a for a in areas if a["hex"] == "#FFFFFF"), None)
    dot = next((a for a in areas if a["hex"] == "#D62828"), None)
    check("label on the front face", label is not None and abs(label["center"][1] + 0.1) < 1e-4 and abs(label["size"][0] - 0.12) < 0.012 and abs(label["size"][2] - 0.06) < 0.012, label)
    check("dot on the top face", dot is not None and abs(dot["center"][2] - 0.2) < 1e-4 and abs(dot["size"][0] - 0.1) < 0.012, dot)
    pts = outline_points(crate, "mat_FFFFFF")
    q = np.sqrt((pts[:, 0] / 0.06) ** 2 + ((pts[:, 2] - 0.1) / 0.03) ** 2)
    check("label outline is an exact oval", len(pts) >= 20 and np.abs(q - 1).max() < 0.03, f"{len(pts)} points, {np.abs(q - 1).max():.4f}")
    check("crate stays cheap", tris(crate) < 3000, tris(crate))

    # ---- inlay: a stuck-on ellipsoid becomes a flush colour area of the body
    reset()
    bear()
    raw = hh_spatial.analyze()
    pair = next((p for p in raw["pairs"] if {p["a"], p["b"]} == {"body", "belly"}), None)
    # the belly ellipsoid is 0.05 deep and its middle lies 5 mm in front of the body's surface
    check("analysis says how far the belly sticks out of the body", pair is not None and pair.get("small") == "belly"
          and 0.02 < pair.get("out", 0) < 0.04 and 0.05 < pair.get("held", 0) < 0.5, pair)
    before = box_of(hh.obj('body'))
    host = hh.inlay('belly', 'body')
    body = hh.obj('body')
    check("inlay removes the part", not hh.exists('belly'))
    check("inlay returns the painted object", host is not None and host.name == 'body')
    check("inlay paints the body", faces_by_colour(body).get("#F5DEB3", 0) > 20, faces_by_colour(body))
    check("the body keeps its shape", np.abs(box_of(body) - before).max() < 1e-6)
    check("the part is remembered as built", body.get("hh_merged") == "belly", body.get("hh_merged"))
    areas, raw = areas_of('body')
    a = areas[0] if areas else {"center": [9, 9, 9], "size": [0, 0, 0]}
    check("the area is the footprint of the part", len(areas) == 1 and abs(a["center"][0]) < 0.004 and abs(a["center"][2] - 0.135) < 0.012
          and 0.07 < a["size"][0] < 0.105 and 0.08 < a["size"][2] < 0.125, areas)
    check("analysis lists the merged name", next(o for o in raw["objects"] if o["name"] == "body").get("merged") == ["belly"])
    # the host is found automatically; left and right go to their own leg
    hh.inlay(['paw_L', 'paw_R'])
    check("paws are gone", not hh.exists('paw_L') and not hh.exists('paw_R'))
    check("each leg got its own pad", hh.obj('leg_L').get("hh_merged") == "paw_L" and hh.obj('leg_R').get("hh_merged") == "paw_R",
          (hh.obj('leg_L').get("hh_merged"), hh.obj('leg_R').get("hh_merged")))
    left, _ = areas_of('leg_L')
    right, _ = areas_of('leg_R')
    check("pads are at the feet, mirrored", len(left) == 1 and len(right) == 1 and left[0]["center"][1] < -0.13
          and abs(left[0]["center"][0] + right[0]["center"][0]) < 0.003, (left, right))
    notes = hh._take_notes()
    check("notes explain the inlays", sum("flush colour area" in x for x in notes) == 3, notes)

    # ---- inlay of something that does not touch the surface is refused, and nothing is lost
    reset()
    hh.sphere('body', radius=0.1, at=(0, 0, 0.1), color='#9B6B4A')
    hh.sphere('moon', radius=0.02, at=(0.4, 0, 0.4), color='#FFFFFF')
    try:
        hh.inlay('moon', 'body')
        check("inlay far from the surface is refused", False)
    except hh.HHError as exc:
        check("inlay far from the surface is refused", "hh.patch" in str(exc), str(exc)[:120])
    check("the part is still there after the refusal", hh.exists('moon') and len(hh.obj('body').data.materials) == 1)

    # ---- colour areas survive fusing, and the names with them
    reset()
    bear()
    hh.inlay('belly', 'body')
    hh.inlay(['paw_L', 'paw_R'])
    hh.patch('head', '#F5DEB3', at=(0, -0.2, 0.275), size=(0.09, 0.06), name='muzzle')
    started = time.time()
    hh.fuse(['body', 'head', 'leg_L', 'leg_R'], 'bear')
    took = time.time() - started
    fused = hh.obj('bear')
    areas, raw = areas_of('bear')
    info = next(o for o in raw["objects"] if o["name"] == "bear")
    check("fused bear keeps four colour areas", len(areas) == 4 and all(a["hex"] == "#F5DEB3" for a in areas), [(a["hex"], a["faces"]) for a in areas])
    check("fused bear remembers every part", set(info.get("merged") or []) == {"body", "head", "leg_L", "leg_R", "belly", "paw_L", "paw_R", "muzzle"}, info.get("merged"))
    check("fusing is quick and fine", took < 20 and 15000 < tris(fused) < 150000, f"{took:.1f} s, {tris(fused)} triangles")
    belly = min(areas, key=lambda a: abs(a["center"][2] - 0.135) + abs(a["center"][0]))
    check("the belly area is still an oval of the same size", 0.065 < belly["size"][0] < 0.11 and 0.075 < belly["size"][2] < 0.13, belly["size"])

    # ---- mirror carries the names of painted parts to the other side
    reset()
    hh.limb('leg_L', (-0.045, 0.0, 0.06), (-0.05, -0.13, 0.035), 0.034, color='#9B6B4A')
    hh.patch('leg_L', '#F5DEB3', at=(-0.05, -0.2, 0.035), size=0.04, name='paw_L')
    hh.mirror('leg_L')
    check("mirror renames painted parts", hh.obj('leg_R').get("hh_merged") == "paw_R", hh.obj('leg_R').get("hh_merged"))
    right, _ = areas_of('leg_R')
    check("the mirrored copy has the area", len(right) == 1 and right[0]["center"][0] > 0.03, right)

    # ---- low poly: still flat shaded, only a little detail added
    reset(LOWPOLY)
    rock = hh.sphere('rock', radius=0.1, at=(0, 0, 0.1), color='#7D8A99')
    t0 = tris(rock)
    hh.patch('rock', '#E9C46A', at='front', size=0.1)
    rock = hh.obj('rock')
    check("low poly patch paints faces", faces_by_colour(rock).get("#E9C46A", 0) >= 4, faces_by_colour(rock))
    check("low poly stays low", tris(rock) < max(600, t0 * 6), f"{t0} -> {tris(rock)}")
    smooth = np.zeros(len(rock.data.polygons), dtype=bool)
    rock.data.polygons.foreach_get("use_smooth", smooth)
    check("low poly stays flat shaded", not smooth.any())

    # ---- symmetry on a one-sided object: the mirrored area goes to the object on the other side
    reset()
    hh.limb('leg_L', (-0.07, -0.04, 0.12), (-0.17, -0.15, 0.05), 0.05, color='#7D5A3C')
    hh.mirror('leg_L')
    hh._take_notes()
    n = hh.patch('leg_L', '#F0D8A8', at=(-0.18, -0.19, 0.04), size=(0.06, 0.05), symmetry='x', name='pad_L')
    left, _ = areas_of('leg_L')
    right, _ = areas_of('leg_R')
    check("symmetry does not paint a second area on the same leg", len(left) == 1 and left[0]["center"][0] < -0.1, left)
    check("the mirrored area is on the other leg", len(right) == 1 and abs(right[0]["center"][0] + left[0]["center"][0]) < 0.004
          and abs(right[0]["center"][2] - left[0]["center"][2]) < 0.004, (left, right))
    check("both areas are counted", n == left[0]["faces"] + right[0]["faces"], (n, left[0]["faces"], right[0]["faces"]))
    check("both legs remember their pad", hh.obj('leg_L').get("hh_merged") == "pad_L" and hh.obj('leg_R').get("hh_merged") == "pad_R",
          (hh.obj('leg_L').get("hh_merged"), hh.obj('leg_R').get("hh_merged")))
    check("a note names the mirrored side", any("'leg_R' (the mirrored side)" in x for x in hh._take_notes()))
    hh.delete('leg_R')
    hh.patch('leg_L', '#FFFFFF', at=(-0.12, -0.10, 0.13), size=0.03, symmetry='x')
    left, _ = areas_of('leg_L')
    check("without a partner nothing is painted in the wrong place", len(left) == 2 and all(a["center"][0] < 0 for a in left), left)
    check("and a note says so", any("was not painted" in x for x in hh._take_notes()))
    hh.patch(['leg_L'], '#22AA44', at=[(-0.10, -0.08, 0.14), (-0.14, -0.12, 0.11)], size=0.012, symmetry='x')
    left, _ = areas_of('leg_L')
    check("a mirrored stripe is not forced onto the same leg either", sum(a["hex"] == "#22AA44" for a in left) == 1, [a["hex"] for a in left])

    # ---- the smooth brush relaxes the shape, not the mesh: an outline under it stays a clean curve
    reset()
    ball = hh.sphere('ball', radius=0.1, at=(0, 0, 0.1), color='#9B6B4A')
    hh.patch('ball', '#F5DEB3', at=(0, -0.2, 0.1), size=(0.08, 0.12))
    hh.sculpt('ball', 'draw', at=(0.0, -0.09, 0.05), radius=0.03, strength=0.012)        # a bump across the outline
    hh.sculpt('ball', 'smooth', at=(0.0, -0.09, 0.05), radius=0.05, strength=0.9)
    hh.sculpt('ball', 'smooth', at=(0.03, -0.09, 0.1), radius=0.04, strength=0.9)
    pts = outline_points(hh.obj('ball'), "mat_F5DEB3")
    q = np.sqrt((pts[:, 0] / 0.04) ** 2 + ((pts[:, 2] - 0.1) / 0.06) ** 2)
    order = np.argsort(np.arctan2(pts[:, 2] - 0.1, pts[:, 0]))
    ragged = np.abs(np.diff(q[order], append=q[order][:1])).max()
    check("smoothing keeps the outline where it was", np.abs(q - 1).max() < 0.06, f"max deviation {np.abs(q - 1).max():.4f}")
    check("smoothing does not make the outline ragged", ragged < 0.02, f"largest jump between neighbours {ragged:.4f}")
    radial = np.linalg.norm(pts - np.array([0, 0, 0.1]), axis=1)
    check("the bump was smoothed away", np.abs(radial - 0.1).max() < 0.006, np.abs(radial - 0.1).max())

    # ---- a second attempt in a later step REPLACES the area instead of adding to it
    def spot_sizes(name="ball"):
        return sorted((round(max(a["size"]), 3), round(a["center"][0], 3), round(a["center"][2], 3)) for a in areas_of(name)[0])

    reset()
    ball = hh.sphere('ball', radius=0.1, at=(0, 0, 0.1), color='#F2F2F2')
    hh.patch('ball', '#E0352B', at=(0, -0.2, 0.1), size=(0.10, 0.12))
    first = spot_sizes()
    hh._begin_step()                                                   # ---------------- next step
    hh._take_notes()
    hh.patch('ball', '#E0352B', at=(0, -0.2, 0.1), size=(0.05, 0.06))  # the same spot, but smaller
    small = spot_sizes()
    check("a smaller area takes the place of the bigger one", len(small) == 1 and 0.05 < small[0][0] < 0.068 < first[0][0], (first, small))
    check("a note says that it replaced the older area", any("replaces the older area" in x for x in hh._take_notes()))
    hh._begin_step()                                                   # ---------------- next step
    hh.patch('ball', '#E0352B', at=(0.01, -0.099, 0.11), size=(0.05, 0.06))   # nudged (a point on the surface)
    moved = spot_sizes()
    check("a nudged area does not leave the old one behind", len(moved) == 1 and abs(moved[0][1] - 0.01) < 0.004
          and abs(moved[0][2] - 0.11) < 0.004 and moved[0][0] < 0.066, moved)
    pts = outline_points(hh.obj('ball'), "mat_E0352B")
    q = np.sqrt(((pts[:, 0] - 0.01) / 0.025) ** 2 + ((pts[:, 2] - 0.11) / 0.03) ** 2)
    check("and its outline is the clean new oval", np.abs(q - 1).max() < 0.06, f"max deviation {np.abs(q - 1).max():.3f}")
    hh._begin_step()                                                   # ---------------- next step
    hh.patch('ball', '#E0352B', at=(-0.07, -0.2, 0.06), size=0.03)     # somewhere else: an additional spot
    check("an area somewhere else is simply added", len(spot_sizes()) == 2, spot_sizes())

    reset()
    ball = hh.sphere('ball', radius=0.1, at=(0, 0, 0.1), color='#F2F2F2')
    hh.patch('ball', '#E0352B', at=(0, -0.2, 0.1), size=0.08)
    hh._begin_step()
    hh.patch('ball', '#202020', at=(0, -0.2, 0.1), size=0.03)          # another colour inside: a detail on top
    both = areas_of('ball')[0]
    check("another colour on top keeps the area below", sorted(a["hex"] for a in both) == ["#202020", "#E0352B"]
          and max(a["size"][0] for a in both) > 0.07, both)
    hh._begin_step()
    hh.patch('ball', '#E0352B', at=(0.05, -0.0866, 0.1), size=(0.05, 0.03))    # touches the red spot from the side
    red = [a for a in areas_of('ball')[0] if a["hex"] == "#E0352B"]
    check("a part added at the edge extends the area", len(red) == 1 and red[0]["size"][0] > 0.105, red)

    reset()
    ball = hh.sphere('ball', radius=0.1, at=(0, 0, 0.1), color='#F2F2F2')
    hh.patch('ball', '#E0352B', at=(0, -0.2, 0.1), size=(0.10, 0.04))
    hh.patch('ball', '#E0352B', at=(0, -0.2, 0.1), size=(0.04, 0.10))  # same step: a cross made of two ovals
    cross = areas_of('ball')[0]
    check("shapes painted in one step add up", len(cross) == 1 and min(sorted(cross[0]["size"])[1:]) > 0.085, cross)
    hh._begin_step()
    hh.inlay(hh.sphere('blob', radius=0.03, at=(0, -0.1, 0.1), color='#E0352B'), 'ball')
    after = areas_of('ball')[0]
    check("an inlay replaces the older area it lies within", len(after) == 1 and max(after[0]["size"]) < 0.075, after)

    # ---- painting an area in the object's own colour takes the area away again
    reset()
    ball = hh.sphere('ball', radius=0.1, at=(0, 0, 0.1))
    hh.paint(ball, '#7D5A3C', roughness=0.45)
    hh.patch('ball', '#F0D8A8', at=(0, -0.2, 0.1), size=(0.08, 0.12))
    slots = [m.name for m in hh.obj('ball').data.materials]
    hh._take_notes()
    hh.patch('ball', '#7D5A3C', at=(0, -0.2, 0.1), size=(0.1, 0.14))
    ball = hh.obj('ball')
    check("no second brown material appears", [m.name for m in ball.data.materials] == slots, [m.name for m in ball.data.materials])
    check("the cream area is gone", len(faces_by_colour(ball)) == 1 and next(iter(faces_by_colour(ball))).startswith("#7D5A3C"),
          faces_by_colour(ball))
    check("the analysis sees no colour area any more", areas_of('ball')[0] == [], areas_of('ball')[0])
    check("a note says that the base colour was used", any("base colour" in x and "gone" in x for x in hh._take_notes()))
    hh.patch('ball', '#7D5A3C', at=(0, 0.2, 0.1), size=(0.05, 0.05))
    notes = hh._take_notes()
    check("painting the base colour where no area is says that nothing changed",
          any("nothing changed" in x for x in notes) and not any("gone" in x for x in notes), notes)
    hh.patch('ball', '#7d5a3c', at=(0.05, -0.2, 0.1), size=0.03, roughness=0.9)
    check("an explicit finish is still a new material", len(hh.obj('ball').data.materials) == len(slots) + 1,
          [m.name for m in hh.obj('ball').data.materials])

    # ---- repainting the base colour keeps the painted areas
    reset()
    hh.sphere('ball', radius=0.1, at=(0, 0, 0.1), color='#9B6B4A')
    hh.patch('ball', '#F5DEB3', at='front', size=0.08)
    hh._take_notes()
    hh.paint('ball', '#3366CC')
    colours = faces_by_colour(hh.obj('ball'))
    check("paint keeps the colour area", set(colours) == {"#3366CC", "#F5DEB3"}, colours)
    check("paint says so", any("keeps its 1 painted colour area" in n for n in hh._take_notes()))
    hh.gradient('ball', '#222222', '#EEEEEE')
    areas, _ = areas_of('ball')
    check("gradient keeps the colour area", len(areas) == 1 and areas[0]["hex"] == "#F5DEB3", areas)
    hh.sphere('other', radius=0.05, at=(0.3, 0, 0.05), color='#9B6B4A')
    hh.join(['ball', 'other'], 'both')
    hh.paint('both', '#22AA44')
    colours = faces_by_colour(hh.obj('both'))
    check("joining keeps the areas known", set(colours) == {"#22AA44", "#F5DEB3"} and len(hh.obj('both').data.materials) == 2
          and sum(colours.values()) == len(hh.obj('both').data.polygons), (colours, len(hh.obj('both').data.materials)))
    hh.paint('both', '#3366CC', keep_areas=False)
    check("keep_areas=False paints over everything", set(faces_by_colour(hh.obj('both'))) == {"#3366CC"}, faces_by_colour(hh.obj('both')))
    hh.patch('both', '#FFFFFF', at=(0, -0.1, 0.1), size=0.05)
    check("a new area after painting over works", set(faces_by_colour(hh.obj('both'))) == {"#3366CC", "#FFFFFF"})

    # ---- exported file: a colour area on a gradient object must not be tinted by the gradient's vertex colours
    reset()
    hh.sphere('ball', radius=0.1, at=(0, 0, 0.1), color='#9B6B4A')
    hh.gradient('ball', '#402010', '#C08050')
    hh.patch('ball', '#F5DEB3', at='front', size=0.08)
    hh.sphere('plain', radius=0.05, at=(0.12, 0, 0.05), color='#2E6FD9')
    hh.join(['ball', 'plain'], 'toy')
    hh.sphere('alone', radius=0.05, at=(-0.3, 0, 0.05), color='#22AA44')
    path = os.path.join(out_dir, "colours.glb")
    hh_export.export_glb(path)
    cols = glb_colours(path)
    toy = cols.get("toy", {})
    shaded = next((v for k, v in toy.items() if k.endswith("_gradient")), None)
    check("the gradient keeps its colours in the file", shaded is not None and shaded[0] < 0.1 and 0.3 < shaded[1] < 0.9, toy)
    check("the colour area is not tinted in the file", toy.get("mat_F5DEB3") in (None, (1.0, 1.0)), toy)
    check("a joined plain part is not tinted either", toy.get("mat_2E6FD9") in (None, (1.0, 1.0)), toy)
    check("objects without a gradient carry no vertex colours", cols.get("alone", {}).get("mat_22AA44") is None, cols.get("alone"))
    areas, _ = areas_of('toy')
    check("the scene still measures the same areas after the export", {a["hex"] for a in areas} == {"#F5DEB3", "#2E6FD9"}, [a["hex"] for a in areas])

    # ---- names the model may guess are forwarded
    reset()
    hh.sphere('ball', radius=0.1, at=(0, 0, 0.1), color='#9B6B4A')
    hh.decal('ball', '#FFFFFF', at='front', size=0.05)
    hh.paint_faces('ball', '#111111', at=(0, 0.1, 0.1), radius=0.02)
    areas, _ = areas_of('ball')
    check("hh.decal and paint_faces(at, radius) paint areas", len(areas) == 2, areas)
    hh.sphere('spot', size=(0.05, 0.02, 0.05), at=(0.1, 0, 0.1), color='#00AA55')
    hh.make_flush('spot', 'ball')
    check("hh.make_flush is inlay", not hh.exists('spot') and len(areas_of('ball')[0]) == 3)

    # ---- whole faces by direction or by a rule (no patch: no cut into the mesh)
    reset(LOWPOLY)
    hh.box('crate', size=(0.4, 0.4, 0.4), at=(0, 0, 0.2), color='#8B5A2B')
    crate = hh.obj('crate')
    faces = len(crate.data.polygons)

    def painted(hex_):
        return sum(n for key, n in faces_by_colour(hh.obj('crate')).items() if key.startswith(hex_))

    n_top = hh.paint_faces('crate', '#FFFFFF', where='top')
    check("paint_faces(where='top') paints the faces that point up", n_top >= 1 and painted('#FFFFFF') == n_top, (n_top, faces_by_colour(crate)))
    check("... without changing the mesh", len(crate.data.polygons) == faces)
    n_front = hh.paint_faces('crate', '#2244AA', where=lambda c, n: n.y < -0.5)
    check("paint_faces(where=function of centre and normal)", n_front >= 1 and painted('#2244AA') == n_front, (n_front, faces_by_colour(crate)))
    n_low = hh.paint_faces('crate', '#22AA44', where=lambda c: c.z < 0.01)
    check("paint_faces(where=function of the centre alone)", n_low >= 1 and painted('#22AA44') == n_low, (n_low, faces_by_colour(crate)))
    areas, _ = areas_of('crate')
    check("faces painted by direction count as colour areas", {a["hex"] for a in areas} == {"#FFFFFF", "#2244AA", "#22AA44"}, [a["hex"] for a in areas])
    slots = len(crate.data.materials)
    back = hh.paint_faces('crate', '#8B5A2B', where='top')
    check("painting them in the object's own colour gives them back to it",
          back == n_top and painted('#FFFFFF') == 0 and len(hh.obj('crate').data.materials) <= slots
          and "#FFFFFF" not in {a["hex"] for a in areas_of('crate')[0]}, (back, faces_by_colour(hh.obj('crate'))))
    try:
        hh.paint_faces('crate', '#FFFFFF')
        check("paint_faces without `where` is an error", False)
    except hh.HHError as exc:
        check("paint_faces without `where` is an error", "where" in str(exc), str(exc)[:80])

    # ---- patch on something that is not there
    try:
        hh.patch('nothing', '#FFFFFF', at='front', size=0.05)
        check("patch on a missing object is an error", False)
    except hh.HHError as exc:
        check("patch on a missing object is an error", "nothing" in str(exc), str(exc)[:100])
except Exception:
    traceback.print_exc()
    results.append(("script ran to the end", False, traceback.format_exc()[-600:]))

failed = [f"{n} {i}" for n, ok, i in results if not ok]
print("RESULT " + json.dumps({"passed": sum(1 for _, ok, _ in results if ok), "failed": failed}))
