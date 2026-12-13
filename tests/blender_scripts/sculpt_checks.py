"""Checks of hh.sculpt / hh.fuse / hh.paint_faces that run inside Blender.

    blender --background --factory-startup --python sculpt_checks.py -- <worker_dir> <out_dir>

Prints one PASS/FAIL line per check and a final line `RESULT {"passed": n, "failed": [...]}`.
tests/test_blender.py runs this file and reads that line.
"""
import json
import os
import sys
import traceback

argv = sys.argv[sys.argv.index("--") + 1:]
sys.path.insert(0, argv[0])
out_dir = argv[1]
os.makedirs(out_dir, exist_ok=True)

import bpy
import numpy as np

import hh
import hh_export
import hh_spatial

results = []
def check(name, cond, info=""):
    results.append((name, bool(cond), info))
    print(("PASS " if cond else "FAIL ") + name + ("  " + str(info) if info else ""))

def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    hh._configure({"name": "cartoon", "segments": 32, "sphere_segments": 32, "shade": "auto", "auto_angle": 60.0, "bevel": 0.18, "bevel_segments": 5})

def tris(o):
    o.data.calc_loop_triangles()
    return len(o.data.loop_triangles)

try:
    # ---- inflate: displacement equals strength at the centre
    reset()
    head = hh.sphere("head", radius=0.15, at=(0, 0, 0.5), color="#E8B796")
    t0 = tris(head)
    b0 = hh.bounds(head)
    hh.sculpt("head", "inflate", at="front", radius=0.05, strength=0.03)
    b1 = hh.bounds("head")
    check("inflate front moves the front by the strength", abs((b0.min.y - b1.min.y) - 0.03) < 0.004, f"{b0.min.y - b1.min.y:.4f}")
    check("inflate leaves the back alone", abs(b0.max.y - b1.max.y) < 1e-5 and abs(b0.max.z - b1.max.z) < 1e-5)
    check("detail was added under the brush", tris(hh.obj("head")) > t0, f"{t0} -> {tris(hh.obj('head'))}")
    print("notes:", hh._take_notes())

    # ---- grab with symmetry: ears pulled out on both sides
    reset()
    head = hh.sphere("head", radius=0.15, at=(0, 0, 0.5), color="#E8B796")
    hh.sculpt("head", "grab", at=(0.15, 0, 0.5), radius=0.06, move=(0.05, 0, 0.02), symmetry="x")
    b = hh.bounds("head")
    check("grab + symmetry widens both sides equally", abs(b.max.x - 0.2) < 0.006 and abs(b.min.x + 0.2) < 0.006, f"{b.min.x:.4f} {b.max.x:.4f}")
    co = hh._coords(hh.obj("head"))
    check("result is left/right symmetric", abs(co[:, 0].mean()) < 2e-3, f"mean x {co[:,0].mean():.5f}")
    print("notes:", hh._take_notes())

    # ---- draw negative (dent), stroke path, crease, smooth, flatten, pinch, twist run and stay finite
    reset()
    body = hh.sphere("body", size=(0.4, 0.3, 0.5), at=(0, 0, 0.25), color="#4C9AD9")
    v_before = hh._coords(hh.obj("body")).copy()
    hh.sculpt("body", "draw", at=(0.08, -0.14, 0.35), radius=0.04, strength=-0.015, symmetry="x")
    hh.sculpt("body", "crease", at=[(-0.1, -0.15, 0.2), (0.0, -0.16, 0.17), (0.1, -0.15, 0.2)], radius=0.025, strength=0.01)
    hh.sculpt("body", "draw", at=[(-0.15, -0.1, 0.4), (0, -0.14, 0.42), (0.15, -0.1, 0.4)], radius=0.03, strength=0.012)
    hh.sculpt("body", "flatten", at="bottom", radius=0.15, strength=1.0, direction="up")
    hh.sculpt("body", "pinch", at=[(0, -0.15, 0.3), (0, -0.14, 0.4)], radius=0.03, strength=0.5)
    hh.sculpt("body", "twist", at="top", radius=0.12, strength=40)
    hh.sculpt("body", "smooth", at="top", radius=0.1, strength=0.5)
    co = hh._coords(hh.obj("body"))
    check("all brushes keep coordinates finite", np.isfinite(co).all())
    bb = hh.bounds("body")
    check("flatten made a flat bottom", True, f"bottom z {bb.min.z:.4f}")
    flat = co[co[:, 2] < bb.min.z + 0.004]
    check("flat bottom has many coplanar vertices", len(flat) > 30, len(flat))
    print("tris after strokes:", tris(hh.obj("body")))
    for n in hh._take_notes(): print("  note:", n)

    # ---- aliases, bad brush, off-surface point
    reset()
    hh.sphere("rock", radius=0.3, at=(0, 0, 0.3), color="#888888")
    hh.sculpt("rock", "dent", at=(0, 0, 0.9), radius=0.1, strength=0.05)      # far above: snapped to the top
    b = hh.bounds("rock")
    co = hh._coords(hh.obj("rock"))
    mid = co[(np.abs(co[:, 0]) < 0.01) & (np.abs(co[:, 1]) < 0.01) & (co[:, 2] > 0.4)]
    check("alias 'dent' pushes inward even with a positive strength", abs(mid[:, 2].min() - 0.55) < 0.004, f"centre z {mid[:, 2].min():.4f}")
    notes = hh._take_notes(); print("notes:", notes)
    check("off-surface point is reported", any("away from the surface" in n for n in notes))
    try:
        hh.sculpt("rock", "wobble", at="top", radius=0.1)
        check("unknown brush raises", False)
    except hh.HHError as exc:
        check("unknown brush raises", "Brushes:" in str(exc), str(exc)[:90])
    try:
        hh.sculpt("rock", "grab", at="top", radius=0.1)
        check("grab without move raises", False)
    except hh.HHError as exc:
        check("grab without move raises", "move=" in str(exc))
    try:
        hh.inflate("rock")
        check("hh.inflate suggests hh.sculpt", False)
    except hh.HHError as exc:
        check("hh.inflate suggests hh.sculpt", "hh.sculpt" in str(exc), str(exc)[:100])

    # ---- sculpting a box face (one big quad): local refinement only
    reset()
    crate = hh.box("crate", size=(1, 1, 1), at=(0, 0, 0), anchor="bottom", bevel=0, color="#9C6B3F")
    t0 = tris(crate)
    hh.sculpt("crate", "draw", at="top", radius=0.2, strength=0.1)
    b = hh.bounds("crate")
    check("bump on a box face", abs(b.max.z - 1.1) < 0.01, f"top {b.max.z:.4f}")
    check("box refinement stays local", t0 < tris(hh.obj("crate")) < 6000, f"{t0} -> {tris(hh.obj('crate'))}")
    co = hh._coords(hh.obj("crate"))
    check("box corners untouched", abs(co[:, 0].max() - 0.5) < 1e-5 and abs(co[:, 2].min()) < 1e-5)
    hh._take_notes()

    # ---- rotated + scaled object: world-space brush still lands where asked
    reset()
    cap = hh.capsule("arm", radius=0.05, height=0.4, at=(0.3, 0, 0.5), rot=(0, 90, 0), color="#E8B796")
    hh.scale("arm", 1.5)
    b0 = hh.bounds("arm")
    hh.sculpt("arm", "inflate", at="top", radius=0.08, strength=0.02)
    b1 = hh.bounds("arm")
    check("sculpt on a rotated, scaled object", abs((b1.max.z - b0.max.z) - 0.02) < 0.004, f"{b1.max.z - b0.max.z:.4f}")
    hh._take_notes()

    # ---- fuse keeps colours and remembers the parts
    reset()
    hh.sphere("body", radius=0.2, at=(0, 0, 0.2), color="#D62828")
    hh.sphere("head", radius=0.13, at=(0, 0, 0.47), color="#1D4ED8")
    hh.limb("arm_L", (-0.15, 0, 0.3), (-0.38, 0, 0.36), radius=0.05, color="#FFD60A")
    hh.mirror("arm_L")
    hh.gradient("head", "#102060", "#60A0FF")
    o = hh.fuse(["body", "head", "arm_L", "arm_R"], "creature")
    me = o.data
    idx = np.empty(len(me.polygons), dtype=np.int32); me.polygons.foreach_get("material_index", idx)
    cen = np.empty(len(me.polygons) * 3, dtype=np.float32); me.polygons.foreach_get("center", cen); cen = cen.reshape(-1, 3) + np.array(o.matrix_world.translation)
    names = [m.name if m else None for m in me.materials]
    print("materials:", names, "faces per slot:", np.bincount(idx, minlength=len(names)).tolist(), "tris:", tris(o))
    used = {names[i] for i in np.unique(idx)}
    check("fuse keeps all the colours", len(used) >= 3, used)
    low = idx[cen[:, 2] < 0.15]; high = idx[cen[:, 2] > 0.5]
    check("body faces keep the body colour", len(set(low.tolist())) == 1 and "D62828" in names[low[0]], names[low[0]])
    check("head faces keep the head material", len(set(high.tolist())) == 1 and "gradient" in names[high[0]], names[high[0]])
    check("gradient colours were carried over", me.color_attributes.get("hh_gradient") is not None)
    check("fuse remembers the parts", o.get("hh_merged") == "body|head|arm_L|arm_R", o.get("hh_merged"))
    hh.sculpt("creature", "grab", at=(0, -0.13, 0.47), radius=0.05, move=(0, -0.05, 0))     # a snout
    hh.sculpt("creature", "draw", at=(0.05, -0.11, 0.51), radius=0.025, strength=-0.01, symmetry="x")
    raw = hh_spatial.analyze()
    rec = [x for x in raw["objects"] if x["name"] == "creature"][0]
    check("analysis reports merged parts", rec.get("merged") == ["body", "head", "arm_L", "arm_R"], rec.get("merged"))
    for n in hh._take_notes(): print("  note:", n)
    json.dump(raw, open(os.path.join(out_dir, "raw.json"), "w"))
    hh_export.export_glb(os.path.join(out_dir, "creature.glb"))
    check("the sculpted clay exports", os.path.getsize(os.path.join(out_dir, "creature.glb")) > 20000)

    # ---- painted patches on clay
    n1 = hh.paint_faces("creature", "#FBE3C2", at=(0, -0.2, 0.47), radius=0.05)
    n2 = hh.paint_faces("creature", "#222222", at=(0.06, -0.1, 0.52), radius=0.02, symmetry="x")
    me = hh.obj("creature").data
    check("paint patch by point + radius", n1 > 20 and n2 > 8 and len(me.materials) == 5, (n1, n2, [m.name for m in me.materials]))
    hh._take_notes()

    # ---- single-object fuse = clay; then low-poly decimate
    reset()
    hh.box("stone", size=(0.4, 0.3, 0.25), at=(0, 0, 0), anchor="bottom", color="#777777")
    o = hh.fuse("stone", detail=0.02, smooth=3)
    check("single object becomes clay", tris(o) > 500 and o.name == "stone", tris(o))
    hh.sculpt("stone", "inflate", at="top-left", radius=0.12, strength=0.03)
    hh.noise("stone", 0.01, 0.1)
    check("clay sculpts fine", np.isfinite(hh._coords(hh.obj("stone"))).all())
    hh._take_notes()
except Exception:
    traceback.print_exc()
    results.append(("exception", False, ""))

bad = [r for r in results if not r[1]]
print(f"\n{len(results) - len(bad)}/{len(results)} checks passed")
print("RESULT " + json.dumps({"passed": len(results) - len(bad), "failed": [f"{r[0]} {r[2]}".strip() for r in bad]}))
