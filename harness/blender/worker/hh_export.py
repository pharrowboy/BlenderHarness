"""Model export helpers (runs inside Blender)."""
from __future__ import annotations

import os

import bpy
import numpy as np

import hh


def _select_model():
    objs = hh._model_objects()
    vl = bpy.context.view_layer
    for o in vl.objects:
        try:
            o.select_set(False)
        except Exception:
            pass
    picked = []
    for o in objs:
        try:
            o.select_set(True)
            picked.append(o)
        except Exception:
            pass
    if picked:
        vl.objects.active = picked[0]
    return picked


def _call(op, **kwargs):
    """Call an operator with only the keyword arguments this Blender version knows."""
    try:
        known = set(op.get_rna_type().properties.keys())
    except Exception:
        known = set(kwargs)
    return op(**{k: v for k, v in kwargs.items() if k in known})


def _reads_vertex_colour(mat):
    return bool(mat is not None and mat.node_tree is not None
                and any(n.type == "VERTEX_COLOR" for n in mat.node_tree.nodes))


def neutralise_vertex_colours(objects):
    """Make faces that do not use the gradient colours carry white ones. Returns the number of meshes changed.

    glTF has one COLOR_0 per mesh and viewers multiply it into EVERY material of that mesh. In Blender only the
    gradient material reads the colours, so a flush colour area (hh.patch / hh.inlay) on an object with a
    gradient, or a plain part joined to one, would look right here and come out tinted or black in the file.
    """
    changed = 0
    for o in objects:
        me = getattr(o, "data", None)
        attrs = getattr(me, "color_attributes", None)
        attr = attrs.get("hh_gradient") if attrs is not None else None
        if attr is None or attr.domain != "CORNER" or not len(me.polygons):
            continue
        reads = np.array([_reads_vertex_colour(m) for m in me.materials] or [False], dtype=bool)
        if reads.all() or not reads.any():
            continue                      # every face uses the colours, or none does (then they are not exported)
        slot = np.empty(len(me.polygons), dtype=np.int32)
        me.polygons.foreach_get("material_index", slot)
        total = np.empty(len(me.polygons), dtype=np.int32)
        me.polygons.foreach_get("loop_total", total)
        start = np.empty(len(me.polygons), dtype=np.int32)
        me.polygons.foreach_get("loop_start", start)
        plain_face = ~reads[np.clip(slot, 0, len(reads) - 1)]
        plain = np.zeros(len(me.loops), dtype=bool)
        order = np.argsort(start, kind="stable")
        loops_of = np.repeat(order, total[order])               # the face of every loop, in loop order
        if len(loops_of) != len(plain):
            continue
        plain[:] = plain_face[loops_of]
        colour = np.empty(len(me.loops) * 4, dtype=np.float32)
        attr.data.foreach_get("color", colour)
        colour = colour.reshape(-1, 4)
        if not plain.any() or np.allclose(colour[plain], 1.0, atol=2e-3):
            continue
        colour[plain] = 1.0
        attr.data.foreach_set("color", colour.ravel())
        me.update()
        changed += 1
    return changed


def export_glb(path, small=True):
    """Export the model (never cameras, lights or harness helpers) as a binary glTF.

    Generated textures go along as plain images over UV coordinates (hh_texture.preview): their small copies for
    the preview of a step, the images themselves with small=False."""
    import hh_texture
    picked = _select_model()
    if not picked:
        return {"empty": True}
    neutralise_vertex_colours(picked)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with hh_texture.preview(picked, small=small):
        _call(
            bpy.ops.export_scene.gltf,
            filepath=path, export_format="GLB", use_selection=True, export_apply=True, export_yup=True,
            export_cameras=False, export_lights=False, export_animations=False, export_extras=False,
            export_materials="EXPORT", export_vertex_color="MATERIAL", export_normals=True, export_texcoords=True,
        )
    return {"empty": False, "file": path, "bytes": os.path.getsize(path) if os.path.exists(path) else 0,
            "objects": len(picked)}


def export_as(path, fmt):
    """Export the model in another interchange format."""
    fmt = str(fmt).lower().lstrip(".")
    picked = _select_model()
    if not picked:
        return {"empty": True}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if fmt in ("glb", "gltf"):
        return export_glb(path, small=False)
    if fmt not in ("fbx", "obj", "stl", "ply", "usd", "usdc", "usda", "usdz"):
        raise ValueError(f"unsupported export format: {fmt}")
    import hh_texture
    with hh_texture.preview(picked, small=False):       # generated textures: as images over UV coordinates
        if fmt == "fbx":
            _call(bpy.ops.export_scene.fbx, filepath=path, use_selection=True, use_mesh_modifiers=True,
                  mesh_smooth_type="FACE", bake_anim=False, object_types={"MESH", "OTHER"}, path_mode="COPY",
                  embed_textures=True)
        elif fmt == "obj":                               # the images are copied next to the file
            _call(bpy.ops.wm.obj_export, filepath=path, export_selected_objects=True, apply_modifiers=True,
                  export_materials=True, export_normals=True, export_uv=True, path_mode="COPY")
        elif fmt == "stl":
            _call(bpy.ops.wm.stl_export, filepath=path, export_selected_objects=True, apply_modifiers=True)
        elif fmt == "ply":
            _call(bpy.ops.wm.ply_export, filepath=path, export_selected_objects=True, apply_modifiers=True,
                  export_colors="SRGB")
        else:
            _call(bpy.ops.wm.usd_export, filepath=path, selected_objects_only=True, export_materials=True)
    if not os.path.exists(path):
        raise RuntimeError(f"exporter produced no file for format {fmt}")
    return {"empty": False, "file": path, "bytes": os.path.getsize(path)}


def save_blend(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=path, copy=True, check_existing=False)
    return {"file": path}
