"""Checks of surface finishes, texture baking and mesh detail that run inside Blender.

    blender --background --factory-startup --python finish_checks.py -- <worker_dir> <out_dir>

Prints one PASS/FAIL line per check and a final line `RESULT {"passed": n, "failed": [...]}`.
tests/test_blender.py runs this file and reads that line; it also opens the files written to <out_dir>.
"""
import json
import os
import struct
import sys
import traceback

argv = sys.argv[sys.argv.index("--") + 1:]
sys.path.insert(0, argv[0])
out_dir = argv[1]
os.makedirs(out_dir, exist_ok=True)

import bpy
import numpy as np

import hh
import hh_finish
import hh_names
import hh_spatial
import hh_worker

REAL = {"name": "realistic", "fuse_res": 140, "fuse_max": 260, "segments": 64, "sphere": "uv", "sphere_segments": 64,
        "ico_subdiv": 4, "shade": "auto", "auto_angle": 40.0, "bevel": 0.025, "bevel_segments": 3, "roughness": 0.5,
        "tube_sides": 24, "curve_res": 12, "round_caps": False, "finish": 1.0, "finish_default": ""}
CARTOON = {"name": "cartoon", "fuse_res": 110, "fuse_max": 260, "segments": 48, "sphere": "uv", "sphere_segments": 48,
           "ico_subdiv": 3, "shade": "auto", "auto_angle": 60.0, "bevel": 0.18, "bevel_segments": 5, "roughness": 0.42,
           "tube_sides": 24, "curve_res": 10, "round_caps": True, "finish": 0.7, "finish_default": "plastic"}
LOWPOLY = {"name": "lowpoly", "fuse_res": 48, "fuse_max": 260, "segments": 8, "sphere": "ico", "sphere_segments": 8,
           "ico_subdiv": 2, "shade": "flat", "auto_angle": 30.0, "bevel": 0.0, "bevel_segments": 1, "roughness": 0.8,
           "tube_sides": 6, "curve_res": 4, "round_caps": False, "finish": 0.0, "finish_default": ""}
LOOK = {"backdrop": "#DDE1E6", "world_strength": 0.55, "key": 2.0, "fill": 0.6, "rim": 0.9}

results = []
def check(name, cond, info=None):
    info = "" if info is None else str(info)
    results.append((name, bool(cond), info))
    print(("PASS " if cond else "FAIL ") + name + ("  " + info if info else ""))

def reset(style=REAL):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    hh._configure(style)

def mat_of(name, slot=0):
    return hh.obj(name).data.materials[slot]

def value(mat, *names):
    bsdf = hh._principled(mat)
    for n in names:
        s = bsdf.inputs.get(n)
        if s is not None:
            return round(float(s.default_value), 3)
    return None

def finish_nodes(mat=None):
    mats = [mat] if mat is not None else list(bpy.data.materials)
    return sum(1 for m in mats if m.node_tree for n in m.node_tree.nodes if n.name.startswith(hh_finish.PREFIX))

def tris(o):
    o = hh._ensure_mesh(o)
    o.data.calc_loop_triangles()
    return len(o.data.loop_triangles)

def glb_json(path):
    with open(path, "rb") as fh:
        data = fh.read()
    n = struct.unpack("<I", data[12:16])[0]
    return json.loads(data[20:20 + n])

def pixels(path):
    img = bpy.data.images.load(path)
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(h, w, 4)[:, :, :3]

def share(px, rgb, tol=0.06):
    """Share of the pixels that have about this colour (rgb 0..1, as stored in the file)."""
    return float((np.abs(px - np.array(rgb, dtype=np.float32)[None, None, :]).max(axis=2) < tol).mean())

def srgb(hex_):
    return [int(hex_[i:i + 2], 16) / 255.0 for i in (1, 3, 5)]

try:
    # ================================================================ the names
    check("the catalogue and the shared name list agree", set(hh_finish.FINISHES) == set(hh_names.FINISH_NAMES))
    check("hh.finishes() lists them", hh.finishes() == list(hh_finish.NAMES) and "fur" in hh.finishes(), hh.finishes())
    check("words are understood", [hh_finish.resolve(w) for w in ("Fur", "brushed steel", "soft plush", "plain", None, "banana")]
          == ["fur", "metal", "fur", "", "", None])

    # ================================================================ a finish is a note on the material
    reset()
    hh.sphere("body", radius=0.1, at=(0, 0, 0.1), color="#9B6B4A", finish="fur")
    m = mat_of("body")
    check("finish= names the material after it", m.name == "mat_9B6B4A_fur", m.name)
    check("... notes it on the material", m.get("hh_finish") == "fur" and hh_finish.of(m) == "fur")
    check("... sets the roughness that goes with it", value(m, "Roughness") == 0.95, value(m, "Roughness"))
    check("... draws nothing while the model is being built", finish_nodes() == 0, finish_nodes())
    hh.sphere("plain_one", radius=0.05, at=(0.3, 0, 0.05), color="#9B6B4A")
    check("the same colour without a finish is another material", mat_of("plain_one").name == "mat_9B6B4A"
          and not hh_finish.said(mat_of("plain_one")), mat_of("plain_one").name)
    hh.box("plate", size=(0.2, 0.02, 0.1), at=(0, 0.3, 0.05), color="#B9BCC2", finish="metal")
    check("'metal' makes it metallic", value(mat_of("plate"), "Metallic") == 1.0 and value(mat_of("plate"), "Roughness") == 0.35,
          (value(mat_of("plate"), "Metallic"), value(mat_of("plate"), "Roughness")))
    hh.box("dull", size=(0.1, 0.1, 0.1), at=(0.5, 0, 0.05), color="#B9BCC2", finish="brushed steel", roughness=0.6)
    check("a roughness given by number wins over the finish's", value(mat_of("dull"), "Roughness") == 0.6
          and hh_finish.of(mat_of("dull")) == "metal", (mat_of("dull").name, value(mat_of("dull"), "Roughness")))
    hh.sphere("pane", radius=0.05, at=(-0.3, 0, 0.05), color="#CFE8F2", finish="glass")
    check("'glass' lets light through", value(mat_of("pane"), "Transmission Weight", "Transmission") == 1.0)
    hh._take_notes()
    hh.sphere("odd", radius=0.05, at=(-0.5, 0, 0.05), color="#334455", finish="banana")
    notes = hh._take_notes()
    check("an unknown finish is a note, not an error", any("banana" in n and "fur" in n for n in notes)
          and not hh_finish.of(mat_of("odd")), notes)

    # ---- hh.finish: what it is made of, keeping the colours
    hh.sphere("a", radius=0.05, at=(0, -0.3, 0.05), color="#3F6FB5")
    hh.sphere("b", radius=0.05, at=(0.2, -0.3, 0.05), color="#3F6FB5")
    done = hh.finish("a", "fabric")
    check("hh.finish gives one object its finish", done == ["a"] and mat_of("a").name == "mat_3F6FB5_fabric"
          and hh_finish.of(mat_of("a")) == "fabric", (done, mat_of("a").name))
    check("... and leaves the other object of that colour alone", mat_of("b").name == "mat_3F6FB5" and not hh_finish.of(mat_of("b")))
    check("... keeping the colour", mat_of("a").get("hh_hex") == "#3F6FB5", mat_of("a").get("hh_hex"))
    hh.finish(["a", "b"], "wood")
    check("hh.finish takes a list and replaces the finish", mat_of("a").name == mat_of("b").name == "mat_3F6FB5_wood",
          (mat_of("a").name, mat_of("b").name))
    hh.finish("a", "metal")
    hh.finish("a", "plastic")
    check("leaving 'metal' makes it a metal no longer", value(mat_of("a"), "Metallic") == 0.0, value(mat_of("a"), "Metallic"))
    hh.finish("a", None)
    check("hh.finish(obj, None) makes it plain - and meant to be", not hh_finish.of(mat_of("a")) and hh_finish.said(mat_of("a"))
          and mat_of("a").name == "mat_3F6FB5_plain", (mat_of("a").name, mat_of("a").get("hh_finish")))
    hh.sphere("c", radius=0.05, at=(0.4, -0.3, 0.05), color="#3F6FB5")
    check("... which is not the material of a part that never said", mat_of("c").name == "mat_3F6FB5" and not hh_finish.said(mat_of("c")),
          mat_of("c").name)
    try:
        hh.finish("a", "banana")
        check("hh.finish with an unknown name is an error that lists the names", False)
    except hh.HHError as exc:
        check("hh.finish with an unknown name is an error that lists the names", "leather" in str(exc), str(exc)[:90])
    hh.paint("b", finish="leather")
    check("hh.paint with only finish= keeps the colour", mat_of("b").name == "mat_3F6FB5_leather", mat_of("b").name)
    hh.paint("b", "#6B4028", finish="leather")
    check("hh.paint with a colour and a finish", mat_of("b").name == "mat_6B4028_leather"
          and hh_finish.of(mat_of("b")) == "leather", mat_of("b").name)
    hh.material("seat_wood", color="#9C6B3F", finish="wood")
    hh.box("seat", size=(0.2, 0.2, 0.03), at=(0, 0.6, 0.2), material="seat_wood")
    check("a named material carries a finish", hh_finish.of(mat_of("seat")) == "wood" and mat_of("seat").name == "seat_wood")

    # ---- colour areas keep their own finish
    hh.sphere("bear", radius=0.1, at=(1.0, 0, 0.1), color="#9B6B4A")
    hh.patch("bear", "#F5DEB3", at="front", size=0.08, finish="fabric")
    names = sorted(m.name for m in hh.obj("bear").data.materials)
    check("a patch can have its own finish", "mat_F5DEB3_fabric" in names, names)
    hh.finish("bear", "fur")
    names = sorted(m.name for m in hh.obj("bear").data.materials)
    check("hh.finish leaves colour areas alone", names == ["mat_9B6B4A_fur", "mat_F5DEB3_fabric"], names)
    hh.finish("bear", "fur", areas=True)
    names = sorted(m.name for m in hh.obj("bear").data.materials)
    check("... unless areas=True", names == ["mat_9B6B4A_fur", "mat_F5DEB3_fur"], names)
    areas = [a for o in hh_spatial.analyze()["objects"] if o["name"] == "bear" for a in o.get("areas", [])]
    check("the area is still measured as a colour area", len(areas) == 1 and areas[0]["hex"] == "#F5DEB3", areas)

    # ---- the measurements name the finish
    info = {o["name"]: o for o in hh_spatial.analyze()["objects"]}
    check("the scene report names the finish", info["body"]["materials"][0].get("finish") == "fur"
          and info["plain_one"]["materials"][0].get("finish") == "" and info["a"]["materials"][0].get("finish") == "",
          (info["body"]["materials"][0], info["a"]["materials"][0]))

    # ================================================================ deciding the finishes at the end
    reset(CARTOON)
    hh.box("leg", size=(0.05, 0.05, 0.4), at=(0, 0, 0.2), color="#9C6B3F")                    # planned as wood
    hh.box("tray", size=(0.3, 0.2, 0.02), at=(0, 0, 0.41), color="#B9BCC0")                   # planned as metal (nearly that colour)
    hh.box("grip", size=(0.05, 0.05, 0.05), at=(0.3, 0, 0.03), color="#B9BCC2", roughness=0.8)  # metal, own roughness
    hh.box("toy", size=(0.05, 0.05, 0.05), at=(-0.3, 0, 0.03), color="#22AA44")               # nothing planned
    hh.box("bare", size=(0.05, 0.05, 0.05), at=(-0.5, 0, 0.03), color="#9C6B3F", finish="plain")  # explicitly plain
    hh.sphere("lamp", radius=0.03, at=(0.5, 0, 0.03), color="#FFEE88", emission="#FFEE88")
    hh.sphere("lens", radius=0.03, at=(0.6, 0, 0.03), color="#88CCEE", alpha=0.4)
    plan = {"#9C6B3F": "wood", "#B9BCC2": "metal", "#123456": "unknownium"}
    chosen = hh_finish.settle(hh._model_objects(), plan, "plastic")
    check("the plan gives a colour its finish", chosen.get("mat_9C6B3F") == "wood" and hh_finish.of(mat_of("leg")) == "wood", chosen)
    check("... also a colour that is only close to the planned one", chosen.get("mat_B9BCC0") == "metal", chosen)
    check("... with the constants that go with it", value(mat_of("tray"), "Metallic") == 1.0 and value(mat_of("tray"), "Roughness") == 0.35,
          (value(mat_of("tray"), "Metallic"), value(mat_of("tray"), "Roughness")))
    check("... but a roughness given in the build stays", value(mat_of("grip"), "Roughness") == 0.8 and value(mat_of("grip"), "Metallic") == 1.0,
          (mat_of("grip").name, value(mat_of("grip"), "Roughness")))
    check("what the plan does not cover gets the style's surface", chosen.get("mat_22AA44") == "plastic", chosen)
    check("... without touching its roughness", value(mat_of("toy"), "Roughness") == 0.42, value(mat_of("toy"), "Roughness"))
    check("a part built as plain stays plain", not any("plain" in k and v for k, v in chosen.items())
          and not hh_finish.of(mat_of("bare")), chosen)
    check("glowing and see-through materials are left alone", not hh_finish.of(mat_of("lamp")) and not hh_finish.of(mat_of("lens")),
          (mat_of("lamp").name, mat_of("lens").name))
    again = hh_finish.settle(hh._model_objects(), plan, "plastic")
    check("deciding twice changes nothing", again == chosen, again)

    # ---- drawing them and taking them out again
    colour_before = tuple(round(c, 4) for c in hh._principled(mat_of("leg")).inputs["Base Color"].default_value)
    drawn = hh_finish.apply_all(hh._model_objects(), 0.45, plan, "plastic", 0.7)
    wood = mat_of("leg")
    check("apply_all draws the finishes as shader nodes", finish_nodes(wood) > 5 and drawn["relief"] is True
          and drawn["finishes"] == chosen, (finish_nodes(wood), drawn))
    bsdf = hh._principled(wood)
    check("... relief into the normal, variation into colour and roughness", bsdf.inputs["Normal"].is_linked
          and bsdf.inputs["Base Color"].is_linked and bsdf.inputs["Roughness"].is_linked)
    check("... and nothing on a plain part", finish_nodes(mat_of("bare")) == 0 and finish_nodes(mat_of("lamp")) == 0)
    leg = hh.obj("leg").data
    grain = leg.attributes.get(hh_finish.GRAIN)
    g = np.array(grain.data[0].vector) if grain is not None else np.zeros(3)
    check("the grain of an upright post runs up", grain is not None and abs(g[2]) > 0.99, g)
    hh_finish.apply_all(hh._model_objects(), 0.45, plan, "plastic", 0.7)
    count = finish_nodes(wood)
    hh_finish.apply_all(hh._model_objects(), 0.45, plan, "plastic", 0.7)
    check("drawing them again does not pile up nodes", finish_nodes(wood) == count, (count, finish_nodes(wood)))
    removed = hh_finish.strip_all()
    after = tuple(round(c, 4) for c in hh._principled(mat_of("leg")).inputs["Base Color"].default_value)
    check("strip_all takes every finish node out again", finish_nodes() == 0 and removed >= 3
          and not hh._principled(mat_of("leg")).inputs["Base Color"].is_linked and after == colour_before, (removed, after, colour_before))
    check("... and the finish stays noted", hh_finish.of(mat_of("leg")) == "wood")

    # ---- a gradient keeps its colours under a finish
    hh.sphere("ball", radius=0.1, at=(0, 0.5, 0.1), color="#FFFFFF")
    hh.gradient("ball", "#224488", "#88CCFF")
    hh.finish("ball", "fabric")
    gm = mat_of("ball")
    source = hh._principled(gm).inputs["Base Color"].links[0].from_node.type
    hh_finish.apply_all([hh.obj("ball")], 0.2)
    via = hh._principled(gm).inputs["Base Color"].links[0].from_node.name
    hh_finish.strip(gm)
    link = hh._principled(gm).inputs["Base Color"].links
    check("a gradient is varied by the finish, and comes back when it is stripped",
          source == "VERTEX_COLOR" and via.startswith(hh_finish.PREFIX) and len(link) == 1 and link[0].from_node.type == "VERTEX_COLOR",
          (source, via, [l.from_node.type for l in link]))

    # ---- a colour area is the same stuff as the surface it lies on
    reset(REAL)
    hh.sphere("teddy", radius=0.2, at=(0, 0, 0.2), color="#9B6B4A", finish="fur")
    hh.patch("teddy", "#FFF3B6", at="front", size=(0.16, 0.2), symmetry=None)                # the belly: nothing said
    hh.patch("teddy", "#FFD99B", at="top", size=0.08, symmetry=None, roughness=0.3)          # its own roughness
    hh.patch("teddy", "#111111", at="back", size=0.05, symmetry=None, finish="plastic")      # its own finish
    hh.sphere("planned", radius=0.2, at=(0.6, 0, 0.2), color="#7A5230")                       # fur by the plan
    hh.patch("planned", "#EEDDCC", at="front", size=0.15, symmetry=None)
    hh.sphere("bowl", radius=0.2, at=(1.2, 0, 0.2), color="#CFE8F2", finish="glass")
    hh.patch("bowl", "#CC2222", at="front", size=0.1, symmetry=None)                          # a label on glass
    hh.sphere("ball", radius=0.2, at=(1.8, 0, 0.2), color="#3355AA")                          # nothing said anywhere
    hh.patch("ball", "#FFFFFF", at="front", size=0.1, symmetry=None)
    def by_hex(name, hex_):
        return next(m for m in hh.obj(name).data.materials if str(m.get("hh_hex", "")).upper() == hex_)
    rough_before = value(by_hex("teddy", "#FFF3B6"), "Roughness")
    chosen = hh_finish.settle(hh._model_objects(), {"#7A5230": "fur"}, "plastic")
    check("a colour area takes the finish of the surface it lies on", hh_finish.of(by_hex("teddy", "#FFF3B6")) == "fur"
          and hh_finish.of(by_hex("planned", "#EEDDCC")) == "fur", {k: v for k, v in chosen.items()})
    check("... and the roughness that goes with it", rough_before != 0.95
          and value(by_hex("teddy", "#FFF3B6"), "Roughness") == 0.95 and value(by_hex("teddy", "#FFF3B6"), "Metallic") == 0.0,
          (rough_before, value(by_hex("teddy", "#FFF3B6"), "Roughness")))
    check("... but keeps a roughness of its own", hh_finish.of(by_hex("teddy", "#FFD99B")) == "fur"
          and value(by_hex("teddy", "#FFD99B"), "Roughness") == 0.3, value(by_hex("teddy", "#FFD99B"), "Roughness"))
    check("... and a finish of its own", hh_finish.of(by_hex("teddy", "#111111")) == "plastic", hh_finish.of(by_hex("teddy", "#111111")))
    check("a label on glass does not turn into glass", hh_finish.of(by_hex("bowl", "#CC2222")) == "plastic"
          and value(by_hex("bowl", "#CC2222"), "Transmission Weight", "Transmission") == 0.0, hh_finish.of(by_hex("bowl", "#CC2222")))
    check("on a surface nobody described, an area gets the style's surface like it", hh_finish.of(by_hex("ball", "#FFFFFF")) == "plastic"
          and hh_finish.of(by_hex("ball", "#3355AA")) == "plastic", (hh_finish.of(by_hex("ball", "#FFFFFF")), hh_finish.of(by_hex("ball", "#3355AA"))))
    check("deciding the areas twice changes nothing", hh_finish.settle(hh._model_objects(), {"#7A5230": "fur"}, "plastic") == chosen)

    # ---- the direction of the grain
    reset()
    hh.box("post", size=(0.05, 0.05, 0.5), at=(0, 0, 0.25), color="#9C6B3F", finish="wood")
    hh.box("plank", size=(0.5, 0.05, 0.05), at=(0, 0.3, 0.03), color="#9C6B3F", finish="wood")
    hh.limb("arm", (0.2, 0, 0.1), (0.5, 0, 0.5), 0.03, color="#9B6B4A", finish="fur")
    hh.sphere("ball", radius=0.1, at=(-0.3, 0, 0.1), color="#9B6B4A", finish="fur")
    hh.box("turned", size=(0.4, 0.04, 0.04), at=(0, -0.3, 0.3), rot=(0, 0, 90), color="#9C6B3F", finish="wood")
    axes = {n: hh_finish._grain_axis(hh._ensure_mesh(hh.obj(n))) for n in ("post", "plank", "arm", "ball", "turned")}
    want = np.array([0.3, 0, 0.4]) / 0.5
    check("grain: an upright post", abs(axes["post"][2]) > 0.999, axes["post"])
    check("grain: a lying plank", abs(axes["plank"][0]) > 0.999, axes["plank"])
    check("grain: a tilted limb runs along the limb", abs(float(np.dot(axes["arm"], want))) > 0.995, axes["arm"])
    check("grain: a ball has none - upright", abs(axes["ball"][2]) > 0.999, axes["ball"])
    check("grain: a turned object is read where it is now", abs(axes["turned"][1]) > 0.999, axes["turned"])

    # ================================================================ the final files
    reset()
    hh._configure(REAL, {"parts": []})
    hh.box("table", size=(0.6, 0.4, 0.04), at=(0, 0, 0.42), color="#9C6B3F")           # planned as wood
    hh.box("leg_a", size=(0.04, 0.04, 0.4), at=(0.25, 0.15, 0.2), color="#B9BCC2")     # planned as metal
    hh.mirror("leg_a", axis="x")
    hh.sphere("orb", radius=0.08, at=(0, 0, 0.52), color="#D8432F", finish="plain", roughness=0.8)
    hh.sphere("pom", radius=0.07, at=(0.18, 0.1, 0.51), color="#6B4028", finish="leather")
    hh.sphere("tuft", radius=0.04, at=(-0.18, 0.1, 0.48), color="#9B6B4A", finish="fur")
    hh.patch("orb", "#FFFFFF", at="front", size=0.06)
    hh.sphere("bulb", radius=0.03, at=(0.2, 0, 0.47), color="#FFEE88", emission="#FFEE88")
    hh.sphere("drop", radius=0.03, at=(-0.2, 0, 0.47), color="#CFE8F2", finish="glass")
    hh.tube("handle", [(-0.1, -0.2, 0.44), (0, -0.26, 0.44), (0.1, -0.2, 0.44)], radius=0.008, color="#2B2B2E", finish="rubber")
    def state():
        return (sorted(hh.objects()), sorted({m.name for o in hh.objects() for m in hh.obj(o).data.materials}),
                {o: tris(hh.obj(o)) for o in hh.objects()}, {o: len(hh.obj(o).data.uv_layers) for o in hh.objects()})
    before = state()
    plan = {"by_colour": {"#9C6B3F": "wood", "#B9BCC2": "metal"}}
    fin_dir = os.path.join(out_dir, "final")
    res = hh_worker.cmd_finalize(fin_dir, az=20, el=12, look=LOOK, size=512, engine="eevee", samples=16, finishes=plan)
    check("finalize reports the finishes it drew", res.get("finishes", {}).get("mat_9C6B3F") == "wood"
          and res["finishes"].get("mat_B9BCC2") == "metal" and "finish_error" not in res, res.get("finishes") or res.get("finish_error"))
    check("finalize still writes the model, the render and the .blend", all(os.path.exists(res["files"].get(k, "")) for k in ("glb", "render", "blend")),
          list(res["files"]))
    check("the scene is left without finish nodes or studio", finish_nodes() == 0 and not any(o.name.startswith("HH_") for o in bpy.data.objects))
    flat = glb_json(res["files"]["glb"])
    by_name = {m["name"]: m for m in flat["materials"]}
    metal = by_name.get("mat_B9BCC2", {}).get("pbrMetallicRoughness", {})
    check("the plain GLB has no images", not flat.get("images"), flat.get("images"))
    check("... and a part planned as metal is metallic in it", metal.get("metallicFactor", 1) == 1 and abs(metal.get("roughnessFactor", 1) - 0.35) < 0.01, metal)

    # ---- the studio of the final render is not part of the model
    import hh_render
    before_objects, before_size = hh.objects(), tuple(round(v, 4) for v in hh._bounds_or_none().size)
    hh_render.render_final(os.path.join(out_dir, "again_1.png"), size=256, engine="eevee", samples=4, az=20, el=12, look=LOOK)
    first = (bpy.context.scene.camera.matrix_world.translation - hh._bounds_or_none().center).length
    key = bpy.data.objects["HH_Key"].data
    check("the backdrop of the final render does not count as a model object", hh.objects() == before_objects
          and tuple(round(v, 4) for v in hh._bounds_or_none().size) == before_size, (hh.objects(), tuple(hh._bounds_or_none().size)))
    hh_render.render_final(os.path.join(out_dir, "again_2.png"), size=256, engine="eevee", samples=4, az=20, el=12, look=LOOK)
    second = (bpy.context.scene.camera.matrix_world.translation - hh._bounds_or_none().center).length
    check("rendering the final image twice frames the model the same way", abs(first - second) < 1e-4 * first, (first, second))
    if hasattr(key, "use_shadow_jitter"):
        fine = bpy.data.objects["HH_Key"].data
        check("the key light casts soft shadows as fine as the picture", fine.use_shadow_jitter
              and fine.shadow_maximum_resolution < 0.02, (fine.use_shadow_jitter, fine.shadow_maximum_resolution))
    old = bpy.data.collections.get(hh.STUDIO)
    for o in list(old.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.collections.remove(old)

    baked = hh_worker.cmd_bake(fin_dir, size=1024, viewer_size=512, finishes=plan)
    files = baked.get("files", {})
    check("bake writes the full model, the viewer model and three maps",
          all(os.path.exists(files.get(k, "")) for k in ("glb_full", "glb_view", "texture_basecolor", "texture_normal", "texture_orm")),
          {k: os.path.basename(v) for k, v in files.items()})
    check("... named after their size", os.path.basename(files.get("glb_full", "")) == "model_1k.glb"
          and os.path.basename(files.get("texture_basecolor", "")) == "model_basecolor_1k.jpg", files.get("glb_full"))
    check("... and says what it did", baked.get("size") == 1024 and baked.get("viewer_size") == 512 and baked.get("relief") is True
          and baked.get("maps") == ["basecolor", "normal", "orm"] and baked.get("occlusion") is True and baked.get("device"),
          {k: baked.get(k) for k in ("size", "viewer_size", "relief", "maps", "occlusion", "device", "uv_cover")})
    after = state()
    check("the scene is as it was before the bake", after == before, (after[0], after[1], after[3]))
    check("... no bake images or baked materials left behind", not any(i.name.startswith(("HHB_", "model_")) for i in bpy.data.images)
          and not any(m.name.startswith("HH_Baked") for m in bpy.data.materials), [i.name for i in bpy.data.images])
    check("the style and the plan survive the bake", hh.style().get("name") == "realistic" and hh.blueprint() == {"parts": []})
    g = glb_json(files["glb_full"])
    mats = g.get("materials", [])
    textured = [m for m in mats if "baseColorTexture" in m.get("pbrMetallicRoughness", {})]
    check("every material of the baked GLB is textured", mats and len(textured) == len(mats), [m.get("name") for m in mats])
    check("... with roughness/metallic, normal and occlusion maps", all(
        "metallicRoughnessTexture" in m["pbrMetallicRoughness"] and "normalTexture" in m and "occlusionTexture" in m for m in mats),
        [sorted(m) for m in mats])
    check("... three JPEG images", sorted(i.get("mimeType") for i in g.get("images", [])) == ["image/jpeg"] * 3, g.get("images"))
    orm_index = {m["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"] for m in mats}
    occ_index = {m["occlusionTexture"]["index"] for m in mats}
    check("occlusion, roughness and metallic share one image", {g["textures"][i]["source"] for i in orm_index}
          == {g["textures"][i]["source"] for i in occ_index} and len({g["textures"][i]["source"] for i in orm_index}) == 1)
    prims = [p for me in g["meshes"] for p in me["primitives"]]
    check("every mesh has UVs and tangents", all("TEXCOORD_0" in p["attributes"] and "TANGENT" in p["attributes"] for p in prims),
          [sorted(p["attributes"]) for p in prims][:2])
    check("no vertex colours that would tint the texture", not any("COLOR_0" in p["attributes"] for p in prims))
    check("glass keeps letting light through", any("KHR_materials_transmission" in m.get("extensions", {}) for m in mats),
          [m.get("extensions") for m in mats])
    check("a glowing part keeps glowing", any(max(m.get("emissiveFactor", [0])) > 0 for m in mats), [m.get("emissiveFactor") for m in mats])
    check("fur keeps the sheen of its fibres", any("KHR_materials_sheen" in m.get("extensions", {}) for m in mats)
          and not all("KHR_materials_sheen" in m.get("extensions", {}) for m in mats), [sorted(m.get("extensions", {})) for m in mats])
    sheens = [m["extensions"]["KHR_materials_sheen"].get("sheenColorFactor") for m in mats
              if "KHR_materials_sheen" in m.get("extensions", {})]
    check("... at the strength it has here, not at full strength: a glTF file carries the weight in the sheen's colour",
          bool(sheens) and all(s is not None and 0.2 < max(s) < 0.75 and max(s) - min(s) < 1e-6 for s in sheens), sheens)
    check("the number of baked materials is small", len(mats) <= 5, len(mats))

    base = pixels(files["texture_basecolor"])
    orm = pixels(files["texture_orm"])
    nrm = pixels(files["texture_normal"])
    on = orm[:, :, 1] > 0.02                      # where the model is: nothing has roughness 0
    cover = float(on.mean())
    check("the base colour map has the asked size", base.shape[:2] == (1024, 1024), base.shape)
    check("the maps are well filled", 0.35 < cover < 0.98 and abs(cover - baked.get("uv_cover", 0)) < 0.25, (round(cover, 3), baked.get("uv_cover")))
    red, white = share(base, srgb("#D8432F"), 0.03), share(base, srgb("#FFFFFF"), 0.03)
    check("a plain colour arrives in the map as that colour", red > 0.01, round(red, 4))
    check("a colour area painted on it too", 0.0005 < white < red, round(white, 5))
    wood = share(base, srgb("#9C6B3F"), 0.2)
    exact = share(base, srgb("#9C6B3F"), 0.006)
    check("a finish varies the colour around the material's own", wood > 0.05 and exact < wood * 0.8, (round(wood, 4), round(exact, 4)))
    rough = orm[:, :, 1]
    check("roughness 0.8 arrives in the green channel", float(((rough > 0.77) & (rough < 0.83)).mean()) > 0.005,
          round(float(((rough > 0.77) & (rough < 0.83)).mean()), 4))
    check("metal arrives in the blue channel", 0.005 < float((orm[:, :, 2] > 0.95).mean()) < 0.6, round(float((orm[:, :, 2] > 0.95).mean()), 4))
    occl = orm[:, :, 0][on]
    check("occlusion is in the red channel: mostly open, darker in the corners", float((occl > 0.85).mean()) > 0.5
          and 0.003 < float((occl < 0.7).mean()) < 0.3, (round(float((occl > 0.85).mean()), 3), round(float((occl < 0.7).mean()), 4)))
    bent = np.abs(nrm - np.array([0.5, 0.5, 1.0], dtype=np.float32)).max(axis=2)
    check("the normal map is flat where the surface is plain", float((bent[~on] < 0.02).mean()) > 0.98, round(float((bent[~on] < 0.02).mean()), 3))
    check("... and has relief where a finish is", float((bent[on] > 0.02).mean()) > 0.02, round(float((bent[on] > 0.02).mean()), 3))
    check("the bake is quick", baked.get("total_seconds", 999) < 120, baked.get("seconds"))

    # ---- no occlusion, on request
    dry = hh_worker.cmd_bake(os.path.join(out_dir, "dry"), size=1024, viewer_size=1024, finishes=plan, occlusion=False)
    orm2 = pixels(dry["files"]["texture_orm"])
    covered = orm2[:, :, 1] > 0.02
    check("without occlusion the red channel is white where the model is", dry.get("occlusion") is False
          and float((orm2[:, :, 0][covered] > 0.9).mean()) > 0.97, round(float((orm2[:, :, 0][covered] > 0.9).mean()), 3))
    check("a viewer size as large as the maps means one file", dry["files"]["glb_view"] == dry["files"]["glb_full"], dry["files"])

    # ---- a style without finishes: flat colours, no normal map
    reset(LOWPOLY)
    hh.box("crate", size=(0.3, 0.3, 0.3), at=(0, 0, 0.15), color="#8B5A2B", finish="wood")
    hh.cone("roof", radius=0.25, height=0.2, at=(0, 0, 0.4), color="#C0392B")
    low_dir = os.path.join(out_dir, "low")
    res = hh_worker.cmd_finalize(low_dir, look=LOOK, size=256, engine="eevee", samples=8, finishes={"by_colour": {"#C0392B": "stone"}})
    check("a faceted style draws no finishes", not res.get("finishes") and "finish_error" not in res, res.get("finishes"))
    low = hh_worker.cmd_bake(low_dir, size=1024, viewer_size=1024, finishes={"by_colour": {"#C0392B": "stone"}})
    check("... and bakes colour and roughness only", low.get("maps") == ["basecolor", "orm"] and low.get("relief") is False
          and not low.get("finishes"), {k: low.get(k) for k in ("maps", "relief", "finishes")})
    lg = glb_json(low["files"]["glb_full"])
    check("... into a GLB without a normal map", all("normalTexture" not in m for m in lg["materials"])
          and all("baseColorTexture" in m["pbrMetallicRoughness"] for m in lg["materials"]))
    lb = pixels(low["files"]["texture_basecolor"])
    check("... with the flat colours in the map", share(lb, srgb("#8B5A2B"), 0.03) > 0.05 and share(lb, srgb("#C0392B"), 0.03) > 0.01,
          (round(share(lb, srgb("#8B5A2B"), 0.03), 3), round(share(lb, srgb("#C0392B"), 0.03), 3)))

    # ---- relief too faint to see is not worth a map: smooth plastic bakes to flat blue
    reset(REAL)
    hh.box("case", size=(0.3, 0.2, 0.25), at=(0, 0, 0.125), color="#3F6FB5", finish="plastic")
    hh.sphere("knob", radius=0.04, at=(0, -0.1, 0.2), color="#F2F2F2", finish="plastic")
    smooth = hh_worker.cmd_bake(os.path.join(out_dir, "smooth"), size=1024, viewer_size=1024)
    sg = glb_json(smooth["files"]["glb_full"])
    check("smooth plastic gets no normal map", smooth.get("maps") == ["basecolor", "orm"] and smooth.get("relief") is False
          and set(smooth.get("finishes", {}).values()) == {"plastic"} and "relief check" in smooth.get("seconds", {}),
          {k: smooth.get(k) for k in ("maps", "relief", "finishes", "seconds")})
    check("... and its GLB carries no tangents", all("normalTexture" not in m for m in sg["materials"])
          and all("TANGENT" not in p["attributes"] for m in sg["meshes"] for p in m["primitives"]),
          [sorted(p["attributes"]) for m in sg["meshes"] for p in m["primitives"]][:2])
    hh.sphere("strap", radius=0.05, at=(0.2, 0, 0.1), color="#6B4028", finish="leather")
    rough = hh_worker.cmd_bake(os.path.join(out_dir, "rough"), size=1024, viewer_size=1024)
    check("one part with real relief brings the normal map back", rough.get("maps") == ["basecolor", "normal", "orm"]
          and rough.get("relief") is True, {k: rough.get(k) for k in ("maps", "relief", "finishes")})

    # ---- nothing to bake
    reset()
    check("an empty scene bakes nothing", hh_worker.cmd_bake(os.path.join(out_dir, "none"), size=1024) == {"empty": True})

    # ================================================================ mesh detail
    def body(style):
        reset(style)
        hh.sphere("torso", size=(0.3, 0.25, 0.35), at=(0, 0, 0.3), color="#9B6B4A")
        hh.sphere("head", radius=0.12, at=(0, 0, 0.58), color="#9B6B4A")
        hh.limb("arm", (0.12, 0, 0.4), (0.3, 0, 0.25), 0.04, color="#9B6B4A")
        ball = tris(hh.obj("head"))
        limb = tris(hh.obj("arm"))
        fused = hh.fuse(["torso", "head", "arm"], name="bear")
        return ball, limb, tris(fused)
    fine = dict(CARTOON, segments=96, sphere_segments=96, tube_sides=48, curve_res=20, fuse_res=220, fuse_max=520,
                bevel_segments=8, ico_subdiv=4, mesh_detail=2.0)          # what Style.with_detail(2) makes of cartoon
    ball1, limb1, fused1 = body(CARTOON)
    ball2, limb2, fused2 = body(fine)
    check("mesh detail x2: a ball has four times the faces", 3.5 < ball2 / ball1 < 4.5, (ball1, ball2))
    check("mesh detail x2: a limb is finer as well", limb2 / limb1 > 2.5, (limb1, limb2))
    check("mesh detail x2: a fused body has about four times the faces", 3.0 < fused2 / fused1 < 5.0, (fused1, fused2))
except Exception:
    traceback.print_exc()
    results.append(("script ran to the end", False, traceback.format_exc()[-600:]))

failed = [f"{n} {i}" for n, ok, i in results if not ok]
print("RESULT " + json.dumps({"passed": sum(1 for _, ok, _ in results if ok), "failed": failed}))
