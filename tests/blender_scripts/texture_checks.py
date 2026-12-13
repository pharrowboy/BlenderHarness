"""Checks of generated textures that run inside Blender: the material, its use as a colour, exports and the bake.

    blender --background --factory-startup --python texture_checks.py -- <worker_dir> <out_dir>

<out_dir>/textures holds the textures that tests/test_blender.py made with harness/textures.py: 'frog_skin'
(green with dark dots), 'bark' (brown stripes) and 'ribbon' (bands of three colours; its repeat is not square).

Prints one PASS/FAIL line per check and a final line `RESULT {"passed": n, "failed": [...]}`.
"""
import json
import os
import shutil
import struct
import sys
import traceback

argv = sys.argv[sys.argv.index("--") + 1:]
sys.path.insert(0, argv[0])
out_dir = argv[1]
tex_dir = os.path.join(out_dir, "textures")

import bpy
import numpy as np

import hh
import hh_export
import hh_texture
import hh_worker

CARTOON = {"name": "cartoon", "fuse_res": 110, "fuse_max": 260, "segments": 48, "sphere": "uv", "sphere_segments": 48,
           "ico_subdiv": 3, "shade": "auto", "auto_angle": 60.0, "bevel": 0.18, "bevel_segments": 5, "roughness": 0.42,
           "tube_sides": 24, "curve_res": 10, "round_caps": True, "finish": 0.7, "finish_default": "plastic"}
PLAN = {"dimensions": [0.6, 0.5, 0.8]}

results = []


def check(name, cond, info=None):
    info = "" if info is None else str(info)
    results.append((name, bool(cond), info))
    print(("PASS " if cond else "FAIL ") + name + ("  " + info if info else ""))


def fails(fn):
    """The message of the HHError that `fn` raises ('' when it raises none)."""
    try:
        fn()
    except hh.HHError as exc:
        return str(exc)
    return ""


def mats(name):
    return [m.name for m in hh.obj(name).data.materials]


def run(code, **more):
    return hh_worker.cmd_exec(code, step=1, **more)


def glb_json(path):
    with open(path, "rb") as fh:
        fh.read(12)
        length, _kind = struct.unpack("<I4s", fh.read(8))
        return json.loads(fh.read(length))


def pixels(path):
    img = bpy.data.images.load(path, check_existing=False)
    w, h = img.size
    a = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(a)
    bpy.data.images.remove(img)
    return a.reshape(h, w, 4)


def info_of(name):
    with open(os.path.join(tex_dir, name + ".json"), encoding="utf-8") as fh:
        return json.load(fh)


try:
    frog, bark = info_of("frog_skin"), info_of("bark")

    # ---------------------------------------------------------------- a texture is used like a colour
    hh_worker.cmd_reset(style=CARTOON, blueprint=PLAN, textures=tex_dir)
    check("the textures of the job are listed", hh.textures() == ["bark", "frog_skin", "ribbon"], hh.textures())
    r = run("""
hh.sphere('body', size=(0.5, 0.42, 0.5), at=(0, 0, 0.3), color='frog_skin')
hh.sphere('head', size=(0.42, 0.36, 0.3), at=(0, -0.02, 0.62), color='frog_skin')
hh.limb('arm_L', (-0.2, 0, 0.4), (-0.36, -0.05, 0.2), 0.05, color='frog_skin')
hh.mirror('arm_L')
hh.box('crate', size=(0.25, 0.25, 0.25), at=(0.55, 0, 0), anchor='bottom', color='#CC3333')
""")
    check("a creator takes the name of a texture as its colour", r["ok"], r.get("error"))
    skin = bpy.data.materials.get("tex_frog_skin")
    check("one texture is one material", skin is not None and mats("body") == ["tex_frog_skin"] == mats("head")
          and len([m for m in bpy.data.materials if m.get("hh_texture")]) == 1)
    check("the material says what it shows", skin.get("hh_texture") == "frog_skin" and skin.get("hh_hex") == frog["mean"]
          and skin.get("hh_tex_stamp") == frog["stamp"], dict(skin.items()))
    said = [n for n in r["notes"] if "one repeat of the image covers 0.2 m" in n]
    check("the default size is a quarter of the planned model, and the model is told once",
          abs(skin["hh_tex_size"] - 0.2) < 1e-9 and len(said) == 1 and "hh.texture(None, 'frog_skin', size=metres)" in said[0],
          r["notes"])
    images = [n for n in skin.node_tree.nodes if n.type == "TEX_IMAGE"]
    check("the image is laid on from three sides, repeating",
          len(images) == 3 and all(n.projection == "FLAT" and n.extension == "REPEAT" for n in images)
          and {os.path.basename(n.image.filepath) for n in images} == {"frog_skin.jpg"})
    powers = {round(n.inputs[1].default_value, 3) for n in skin.node_tree.nodes if n.type == "MATH" and n.operation == "POWER"}
    check("where the surface turns, one projection gives way to the next - a print of flat spots in a line",
          powers == {hh_texture.SHARP_PRINT} and frog.get("print") is True and not frog.get("regular"), powers)
    check("... a surface without order in a wide strip, a regular pattern in a narrower one",
          hh_texture._sharp({}) == hh_texture.SHARP < hh_texture._sharp({"regular": True}) == hh_texture.SHARP_REGULAR
          < hh_texture._sharp({"regular": True, "print": True}) == hh_texture.SHARP_PRINT)
    bsdf = hh._principled(skin)
    bump = bsdf.inputs["Normal"].links[0].from_node if bsdf.inputs["Normal"].links else None
    check("a style that draws finishes gets a light relief from the image",
          abs(skin["hh_tex_relief"] - 0.2 * 0.7) < 1e-9 and bump is not None and bump.type == "BUMP"
          and abs(bump.inputs["Distance"].default_value - 0.14 * 0.02 * 0.2) < 1e-7)
    check("no finish is drawn over a texture unasked", skin.get("hh_finish") in ("", "plain") and "hh_finish" in skin.keys(),
          skin.get("hh_finish"))
    check("the mirrored twin wears it too", mats("arm_R") == ["tex_frog_skin"], mats("arm_R"))

    r = run("hh.paint('crate', 'bark')\nhh.texture(None, 'bark', size=0.3)")
    check("hh.paint takes a texture", r["ok"] and mats("crate") == ["tex_bark"], r.get("error") or mats("crate"))
    powers = {round(n.inputs[1].default_value, 3) for n in bpy.data.materials["tex_bark"].node_tree.nodes
              if n.type == "MATH" and n.operation == "POWER"}
    check("... a regular pattern with a grain in a narrow strip: there two patterns would lie on top of each other",
          bark.get("regular") is True and bark.get("print") is False and powers == {hh_texture.SHARP_REGULAR}, powers)
    check("a step that gives the size itself is not told about the default one",
          abs(bpy.data.materials["tex_bark"]["hh_tex_size"] - 0.3) < 1e-9 and not [n for n in r["notes"] if "no size was given" in n],
          r["notes"])
    r = run("hh.paint('crate', '#CC3333')")
    check("... and a colour takes it off again", r["ok"] and mats("crate") == ["mat_CC3333"], mats("crate"))

    r = run("hh.patch('body', '#F3E7B0', at='front', size=(0.26, 0.3))")
    check("a colour area on a textured part leaves the texture as its base",
          r["ok"] and mats("body")[0] == "tex_frog_skin" and "mat_F3E7B0" in mats("body"), r.get("error") or mats("body"))
    r = run("hh.patch('crate', 'bark', at='front', size=0.12)")
    check("an area of a texture on a plain part", r["ok"] and mats("crate")[0] == "mat_CC3333" and "tex_bark" in mats("crate"),
          r.get("error") or mats("crate"))

    # ---------------------------------------------------------------- how it is laid on
    r = run("hh.texture(None, 'frog_skin', size=0.1, relief=0, tint='#3366CC')")
    check("size, relief and tint are set for the whole texture",
          r["ok"] and abs(skin["hh_tex_size"] - 0.1) < 1e-9 and skin["hh_tex_relief"] == 0.0
          and skin.get("hh_tex_tint") == "#3366CC" and skin.get("hh_hex") == "#3366CC", r.get("error") or dict(skin.items()))
    check("relief 0 is flat", not hh._principled(skin).inputs["Normal"].links)
    check("a tint multiplies the colours", any(n.type == "VECT_MATH" and n.operation == "MULTIPLY" and n.label == "tint"
                                              for n in skin.node_tree.nodes))
    check("the three projections are the only image nodes after a change",
          len([n for n in skin.node_tree.nodes if n.type == "TEX_IMAGE"]) == 3)
    r = run("hh.texture('frog_skin', size=0.3, tint='none')")
    check("the name alone changes the settings; tint='none' takes the tint off",
          r["ok"] and abs(skin["hh_tex_size"] - 0.3) < 1e-9 and "hh_tex_tint" not in skin.keys()
          and skin.get("hh_hex") == frog["mean"], r.get("error") or dict(skin.items()))
    r = run("hh.texture('frog_skin', 'crate', relief=0.5)")
    check("target and name the other way round are understood", r["ok"] and mats("crate")[0] == "tex_frog_skin",
          r.get("error") or mats("crate"))
    r = run("hh.texture(['crate'], 'bark', size=0.15, roughness=0.9)")
    barkm = bpy.data.materials["tex_bark"]
    check("a list of objects, and roughness as on a colour",
          r["ok"] and mats("crate")[0] == "tex_bark" and abs(hh._principled(barkm).inputs["Roughness"].default_value - 0.9) < 1e-6,
          r.get("error"))
    r = run("hh.material('bark', color='#884422', metallic=0.2)")
    check("hh.material with a texture's name changes that texture; its colour is the tint",
          r["ok"] and barkm.get("hh_tex_tint") == "#884422" and "bark" not in bpy.data.materials, r.get("error"))
    r = run("hh.finish('body', 'skin')")
    check("a finish is noted on the texture's own material",
          r["ok"] and mats("body")[0] == "tex_frog_skin" and skin.get("hh_finish") == "skin", r.get("error") or mats("body"))
    r = run("hh.finish('body', 'plain')")

    # ---------------------------------------------------------------- what the model is told when it goes wrong
    said = fails(lambda: hh.texture('body', 'scales'))
    check("an unknown texture says how to ask for one",
          "There is no texture named 'scales'" in said and "bark, frog_skin, ribbon" in said and "TEXTURE scales:" in said, said)
    said = fails(lambda: hh.sphere('x', radius=0.1, color='scales'))
    check("an unknown colour says so too", "Unknown colour 'scales'" in said and "TEXTURE scales:" in said, said)
    said = fails(lambda: hh.texture('body'))
    check("no name at all lists the textures there are", "say which texture" in said and "bark, frog_skin, ribbon" in said, said)
    said = fails(lambda: hh.texture('body', 'frog_skin', size=0))
    check("a size of nothing is refused", "larger than 0" in said, said)

    r = run("""
hh.sphere('fish', radius=0.08, at=(1.0, 0, 0.08), color='scales')
hh.box('tank', size=(0.2, 0.2, 0.2), at=(1.0, 0.4, 0.1), color='scales')
hh.texture('tank', 'scales', size=0.05)
""", unmade={"scales": "the image generator failed"})
    told = [n for n in r["notes"] if "what was to wear texture 'scales' is plain grey (#9A9A9A) for now" in n]
    check("a texture that could not be made does not cost the step: grey, and one note",
          r["ok"] and mats("fish") == ["mat_9A9A9A"] == mats("tank") and len(told) == 1
          and "the image generator failed" in told[0] and "#9A9A9A" in told[0], r.get("error") or r["notes"])
    r = run("hh.sphere('fish2', radius=0.08, at=(1.3, 0, 0.08), color='scales')")
    check("... only in the step that asked for it", not r["ok"] and "There is no texture named 'scales'" in r["error"]["message"],
          r.get("error"))
    run("hh.delete('fish'); hh.delete('tank')")

    # ---------------------------------------------------------------- what the harness measures and shows
    seen = {o["name"]: o for o in hh_worker.cmd_analyze()["objects"]}
    first = seen["body"]["materials"][0]
    check("the report names the texture of a part",
          first["texture"] == "frog_skin" and first["hex"] == frog["mean"] and first["gradient"] is False, first)
    views = hh_worker.cmd_render_views([{"name": "front", "kind": "ortho", "az": 0.0, "el": 0.0}],
                                       os.path.join(out_dir, "views"), size=320)
    shot = pixels(views["views"][0]["file"])
    body = shot[110:150, 120:200, :3]
    check("the working views show the pattern, not one flat colour",
          float(body.std(axis=(0, 1)).max()) > 0.03 and float(body[..., 1].mean()) > float(body[..., 0].mean()),
          body.std(axis=(0, 1)).round(3).tolist())

    glb = hh_worker.cmd_export_glb(os.path.join(out_dir, "preview.glb"))
    doc = glb_json(glb["file"])
    textured = [m for m in doc["materials"] if "baseColorTexture" in m.get("pbrMetallicRoughness", {})]
    check("the preview for the browser carries the image over UV coordinates",
          len(doc.get("images") or []) >= 1 and textured
          and any("TEXCOORD_0" in p["attributes"] for m in doc["meshes"] for p in m["primitives"]),
          [m["name"] for m in doc["materials"]])
    check("... a small copy of it", os.path.getsize(glb["file"]) < 900_000, os.path.getsize(glb["file"]))
    check("... and leaves the scene as it was",
          not any(o.data.uv_layers for o in hh._model_objects()) and mats("body")[0] == "tex_frog_skin"
          and not [m.name for m in bpy.data.materials if m.name.startswith("HHT_")],
          [m.name for m in bpy.data.materials])

    obj = hh_export.export_as(os.path.join(out_dir, "exports", "model.obj"), "obj")
    with open(os.path.join(out_dir, "exports", "model.mtl"), encoding="utf-8") as fh:
        maps = [line.split()[-1] for line in fh if line.lower().startswith("map_kd")]
    check("an OBJ export names the images and has them beside it",
          not obj["empty"] and maps and all(os.path.isfile(os.path.join(out_dir, "exports", m)) for m in maps), maps)
    usd = hh_export.export_as(os.path.join(out_dir, "usd", "model.usdc"), "usdc")
    beside = sorted(os.listdir(os.path.join(out_dir, "usd", "textures"))) if os.path.isdir(os.path.join(out_dir, "usd", "textures")) else []
    check("a USD export has the images in a folder beside it", not usd["empty"] and beside
          and all(name.lower().endswith((".jpg", ".png")) for name in beside), beside or os.listdir(os.path.join(out_dir, "usd")))
    fbx = hh_export.export_as(os.path.join(out_dir, "exports", "model.fbx"), "fbx")
    check("an FBX export carries the images inside", not fbx["empty"] and fbx["bytes"] > 60_000, fbx)

    # ---------------------------------------------------------------- what happens to it during a build
    r = run("hh.fuse(['body', 'head', 'arm_L', 'arm_R'], 'frog')")
    check("fused parts keep the texture and the colour area",
          r["ok"] and mats("frog")[0] == "tex_frog_skin" and "mat_F3E7B0" in mats("frog"), r.get("error") or mats("frog"))
    before, height = float(skin["hh_tex_size"]), float(hh.bounds().size[2])
    r = run("hh.fit(height=1.6)")
    check("a model that is rescaled keeps the look of its texture",
          r["ok"] and abs(skin["hh_tex_size"] / before - 1.6 / height) < 0.01, (before, height, skin["hh_tex_size"]))
    before = float(skin["hh_tex_size"])

    ckpt = os.path.join(out_dir, "ckpt.blend")
    hh_worker.cmd_checkpoint(ckpt)
    check("a checkpoint does not carry the image itself", os.path.getsize(ckpt) < 2_000_000, os.path.getsize(ckpt))
    # the harness makes the texture anew while the scene is at the checkpoint
    shutil.copyfile(os.path.join(tex_dir, "bark.jpg"), os.path.join(tex_dir, "frog_skin.jpg"))
    with open(os.path.join(tex_dir, "frog_skin.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(frog, stamp="9999999999.000", mean=bark["mean"]), fh)
    hh_worker.cmd_reset(style=CARTOON, blueprint=PLAN, textures=tex_dir)
    back = hh_worker.cmd_restore(ckpt)
    skin = bpy.data.materials["tex_frog_skin"]
    check("a restored scene shows the texture as it is now",
          "frog" in back["objects"] and skin.get("hh_tex_stamp") == "9999999999.000" and skin.get("hh_hex") == bark["mean"]
          and abs(skin["hh_tex_size"] - before) < 1e-6 and len([n for n in skin.node_tree.nodes if n.type == "TEX_IMAGE"]) == 3,
          dict(skin.items()))

    # ---------------------------------------------------------------- the final model
    final = os.path.join(out_dir, "final")
    done = hh_worker.cmd_finalize(final, size=320, engine="eevee", samples=8)
    check("the final export and render work with a texture", not done.get("empty") and not done.get("render_error")
          and os.path.isfile(os.path.join(final, "model.glb")), {k: done.get(k) for k in ("render_error", "finish_error")})
    doc = glb_json(os.path.join(final, "model.glb"))
    check("the final model without baked maps still carries the image",
          any("baseColorTexture" in m.get("pbrMetallicRoughness", {}) for m in doc["materials"]))
    baked = hh_worker.cmd_bake(final, size=1024, viewer_size=1024)
    check("the bake knows that generated textures are part of the model", baked.get("generated") == 2 and baked.get("relief"),
          {k: baked.get(k) for k in ("generated", "relief", "maps")})
    colour = pixels(baked["files"]["texture_basecolor"])[..., :3]
    used = colour[colour.sum(axis=2) > 0.02]
    check("the baked base colour shows the pattern", "normal" in baked["maps"] and used.size and float(used.std(axis=0).max()) > 0.04,
          used.std(axis=0).round(3).tolist() if used.size else "empty")
    check("the scene is left without stand-ins after the bake",
          not [m.name for m in bpy.data.materials if m.name.startswith("HHT_view_")])

    # ---------------------------------------------------------------- a repeat that is not square
    ribbon = info_of("ribbon")
    wide, high = ribbon["shape"]
    hh_worker.cmd_reset(style=CARTOON, blueprint=PLAN, textures=tex_dir)
    r = run("hh.box('flag', size=(0.4, 0.04, 0.4), at=(0, 0, 0.2), color='ribbon')\n"
            "hh.texture(None, 'ribbon', size=0.2, relief=0)")
    band = bpy.data.materials.get("tex_ribbon")
    check("a repeat that is not square is as high as its image says",
          r["ok"] and band is not None and high < 0.7 * wide and abs(hh_texture.tall(band) - high / wide) < 0.01
          and abs(band["hh_tex_size"] - 0.2) < 1e-9, r.get("error") or (wide, high, band and dict(band.items())))
    views = hh_worker.cmd_render_views([{"name": "front", "kind": "ortho", "az": 0.0, "el": 0.0}],
                                       os.path.join(out_dir, "views_flag"), size=320)
    shot = pixels(views["views"][0]["file"])[..., :3]
    column = shot[:, shot.shape[1] // 2 - 2:shot.shape[1] // 2 + 3].mean(axis=1)
    red = (column[:, 0] > column[:, 1] + 0.2) & (column[:, 0] > column[:, 2] + 0.2)
    edges = np.flatnonzero(red[1:] != red[:-1])
    bands = sum(1 for a, b in zip(edges[::2], edges[1::2]) if b - a >= 10) if not red[0] else -1
    # 0.4 m of a pattern that repeats every 0.2 m x 300 / 512: 3.4 repeats, each with one red band (a rounded edge
    # of the box may show a few pixels more of one). Were the image taken for a square there would be 2.
    check("... on the model: the bands are as wide as in the image", bands in (3, 4), (bands, edges.tolist()))
    uv = hh_texture._uv(hh.obj("flag"), [0.2], [hh_texture.tall(band)])
    # the front is 0.4 m wide and 0.4 m high: 2 repeats across, 2 x 512 / 300 upwards from the ground
    check("... and in the preview for the browser",
          abs(float(np.ptp(uv[:, 0])) - 2.0) < 0.05 and abs(float(uv[:, 1].max()) - 2.0 * wide / high) < 0.1,
          (float(np.ptp(uv[:, 0])), float(uv[:, 1].max())))
    ready = hh_texture.for_bake([hh.obj("flag")], 500.0)
    sizes = {tuple(n.image.size) for n in band.node_tree.nodes if n.type == "TEX_IMAGE"}
    check("... and in the copy that a coarse bake is given", ready["count"] == 1 and sizes == {(200, int(round(200 * high / wide)))},
          sizes)

    # ---------------------------------------------------------------- a job without generated textures
    hh_worker.cmd_reset(style=CARTOON, blueprint=PLAN, textures=None)
    hh.sphere('ball', radius=0.1, at=(0, 0, 0.1), color='#336699')
    said = fails(lambda: hh.texture('ball', 'frog_skin'))
    check("without textures the helper says that there are none", "not available in this job" in said, said)
    said = fails(lambda: hh.paint('ball', 'frog_skin'))
    check("... and an unknown colour does not send the model after one", "Unknown colour" in said and "TEXTURE" not in said, said)
    check("... and none is listed", hh.textures() == [])
except Exception:
    traceback.print_exc()
    results.append(("script ran to the end", False, traceback.format_exc()[-900:]))

failed = [f"{n} {i}" for n, ok, i in results if not ok]
print("RESULT " + json.dumps({"passed": sum(1 for _, ok, _ in results if ok), "failed": failed}))
