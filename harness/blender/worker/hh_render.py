"""Feedback multi-view rendering and the final studio render (runs inside Blender).

Feedback views are rendered with a transparent film so the host gets the model's
silhouette for free (alpha) and can composite rulers, a ground grid and labels
underneath/over the image using the world->clip matrix returned per view.
"""
from __future__ import annotations

import math
import os

import bpy
from mathutils import Matrix, Vector

import hh

_P = hh.HARNESS_PREFIX
_working_engine = {}


def _engine_candidates(pref):
    pref = (pref or "auto").lower()
    eevee = ["BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"]
    if pref == "workbench":
        return ["BLENDER_WORKBENCH"]
    if pref == "cycles":
        return ["CYCLES"]
    if pref == "eevee":
        return eevee
    return eevee + ["BLENDER_WORKBENCH", "CYCLES"]


def _set_engine(scene, name):
    try:
        scene.render.engine = name
        return scene.render.engine == name
    except Exception:
        return False


def _sync_viewport_colors():
    """Workbench shows material.diffuse_color - mirror the Principled base colour into it."""
    for mat in bpy.data.materials:
        nt = getattr(mat, "node_tree", None)
        if nt is None:
            continue
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue
        sock = bsdf.inputs.get("Base Color")
        if sock is not None and not sock.is_linked:
            c = tuple(sock.default_value)
            mat.diffuse_color = (c[0], c[1], c[2], mat.diffuse_color[3])


class _State:
    """Snapshot/restore of every scene setting the renderer touches."""

    def __init__(self, scene):
        self.scene = scene
        r, v = scene.render, scene.view_settings
        self.saved = {
            "engine": r.engine, "rx": r.resolution_x, "ry": r.resolution_y, "rp": r.resolution_percentage,
            "film": r.film_transparent, "path": r.filepath, "fmt": r.image_settings.file_format,
            "mode": r.image_settings.color_mode, "vt": v.view_transform, "look": v.look,
            "exposure": v.exposure, "gamma": v.gamma, "camera": scene.camera, "world": scene.world,
        }
        self.hidden = []
        for o in scene.objects:
            if o.type in ("LIGHT", "CAMERA") and not o.name.startswith(_P) and not o.hide_render:
                o.hide_render = True
                self.hidden.append(o.name)

    def restore(self):
        s, scene = self.saved, self.scene
        r, v = scene.render, scene.view_settings
        for fn in (
            lambda: setattr(r, "engine", s["engine"]),
            lambda: setattr(r, "resolution_x", s["rx"]),
            lambda: setattr(r, "resolution_y", s["ry"]),
            lambda: setattr(r, "resolution_percentage", s["rp"]),
            lambda: setattr(r, "film_transparent", s["film"]),
            lambda: setattr(r, "filepath", s["path"]),
            lambda: setattr(r.image_settings, "file_format", s["fmt"]),
            lambda: setattr(r.image_settings, "color_mode", s["mode"]),
            lambda: setattr(v, "view_transform", s["vt"]),
            lambda: setattr(v, "look", s["look"]),
            lambda: setattr(v, "exposure", s["exposure"]),
            lambda: setattr(v, "gamma", s["gamma"]),
            lambda: setattr(scene, "camera", s["camera"]),
            lambda: setattr(scene, "world", s["world"]),
        ):
            try:
                fn()
            except Exception:
                pass
        for name in self.hidden:
            o = bpy.data.objects.get(name)
            if o is not None:
                o.hide_render = False


def _purge_rig():
    for o in [o for o in bpy.data.objects if o.name.startswith(_P)]:
        data = o.data
        bpy.data.objects.remove(o, do_unlink=True)
        if data is not None and data.users == 0:
            if isinstance(data, bpy.types.Camera):
                bpy.data.cameras.remove(data)
            elif isinstance(data, bpy.types.Light):
                bpy.data.lights.remove(data)
    for w in [w for w in bpy.data.worlds if w.name.startswith(_P)]:
        bpy.data.worlds.remove(w)


def _world(name, color, strength):
    world = bpy.data.worlds.new(name)
    try:
        world.use_nodes = True
    except Exception:
        pass
    nt = world.node_tree
    bg = next((n for n in nt.nodes if n.type == "BACKGROUND"), None) if nt else None
    if bg is not None:
        bg.inputs[0].default_value = (*color, 1.0)
        bg.inputs[1].default_value = strength
    world.color = color
    return world


def _direction(az, el):
    a, e = math.radians(az), math.radians(el)
    return Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))


def _look_quat(center, pos):
    return (center - pos).to_track_quat("-Z", "Y")


def _corners(b):
    mn, mx = b.min, b.max
    return [Vector((x, y, z)) for x in (mn.x, mx.x) for y in (mn.y, mx.y) for z in (mn.z, mx.z)]


def _light_quat(cam_quat, travel):
    return cam_quat @ Vector((0.0, 0.0, -1.0)).rotation_difference(Vector(travel).normalized())


def _setup_color(scene, transform="Standard", look=None):
    v = scene.view_settings
    for t in (transform, "Standard"):
        try:
            v.view_transform = t
            break
        except Exception:
            continue
    for candidate in ([look] if look else []) + ["None"]:
        try:
            v.look = candidate
            break
        except Exception:
            continue
    v.exposure = 0.0
    v.gamma = 1.0


def _configure_engine(scene, engine, samples):
    if engine.startswith("BLENDER_EEVEE"):
        try:
            scene.eevee.taa_render_samples = int(samples)
        except Exception:
            pass
    elif engine == "BLENDER_WORKBENCH":
        _sync_viewport_colors()
        sh = scene.display.shading
        sh.light = "STUDIO"
        sh.color_type = "MATERIAL"
        sh.show_cavity = True
        sh.show_shadows = False
        sh.show_object_outline = True
        sh.show_specular_highlight = False
        try:
            scene.display.render_aa = "8"
        except Exception:
            pass
    elif engine == "CYCLES":
        scene.cycles.samples = int(max(samples, 8))
        try:
            scene.cycles.use_denoising = int(samples) >= 32
        except Exception:
            pass
        _cycles_gpu(scene)


def _cycles_gpu(scene):
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for kind in ("OPTIX", "CUDA", "METAL", "HIP", "ONEAPI"):
            try:
                prefs.compute_device_type = kind
            except Exception:
                continue
            try:
                prefs.refresh_devices()
            except Exception:
                try:
                    prefs.get_devices()
                except Exception:
                    pass
            devs = [d for d in prefs.devices if d.type == kind]
            if devs:
                for d in prefs.devices:
                    d.use = d.type == kind
                scene.cycles.device = "GPU"
                return kind
        scene.cycles.device = "CPU"
    except Exception:
        pass
    return "CPU"


def render_views(views, out_dir, size=448, engine="auto", samples=16, prefix="view"):
    """Render the model from several directions. Returns per-view files and world->clip matrices."""
    scene = bpy.context.scene
    b = hh._bounds_or_none()
    if b is None:
        return {"empty": True, "views": []}
    os.makedirs(out_dir, exist_ok=True)
    size = int(max(64, min(size, 2048)))
    state = _State(scene)
    _purge_rig()
    result = {"empty": False, "views": [], "size": size}
    try:
        cam_data = bpy.data.cameras.new(_P + "cam")
        cam = bpy.data.objects.new(_P + "cam", cam_data)
        scene.collection.objects.link(cam)
        key_d = bpy.data.lights.new(_P + "key", "SUN")
        key_d.energy = 2.3
        key_d.angle = math.radians(14)
        key = bpy.data.objects.new(_P + "key", key_d)
        scene.collection.objects.link(key)
        fill_d = bpy.data.lights.new(_P + "fill", "SUN")
        fill_d.energy = 0.75
        fill_d.use_shadow = False
        fill = bpy.data.objects.new(_P + "fill", fill_d)
        scene.collection.objects.link(fill)
        scene.world = _world(_P + "world", (1.0, 1.0, 1.0), 0.36)
        scene.camera = cam

        r = scene.render
        r.resolution_x = r.resolution_y = size
        r.resolution_percentage = 100
        r.film_transparent = True
        r.image_settings.file_format = "PNG"
        r.image_settings.color_mode = "RGBA"
        try:
            r.image_settings.compression = 15
        except Exception:
            pass
        _setup_color(scene, "Standard")

        center = b.center
        radius = max(b.size.length / 2, 1e-4)
        corners = _corners(b)

        # one shared scale for all orthographic views, like an engineering drawing
        ortho_ext = 0.0
        frames = []
        for v in views:
            d = _direction(float(v.get("az", 0.0)), float(v.get("el", 0.0)))
            quat = _look_quat(center, center + d)
            right, up = quat @ Vector((1, 0, 0)), quat @ Vector((0, 1, 0))
            xs = [(c - center).dot(right) for c in corners]
            ys = [(c - center).dot(up) for c in corners]
            ext = max(max(xs) - min(xs), max(ys) - min(ys), 1e-4)
            frames.append((v, d, quat, right, up, ext))
            if str(v.get("kind", "ortho")).lower().startswith("o"):
                ortho_ext = max(ortho_ext, ext)

        candidates = _engine_candidates(engine)
        if _working_engine.get(engine) in candidates:
            candidates = [_working_engine[engine]] + [c for c in candidates if c != _working_engine[engine]]
        chosen = None
        for eng in candidates:
            if not _set_engine(scene, eng):
                continue
            _configure_engine(scene, eng, samples)
            out_views = []
            try:
                for v, d, quat, right, up, ext in frames:
                    kind = "ortho" if str(v.get("kind", "ortho")).lower().startswith("o") else "persp"
                    margin = float(v.get("margin", 1.14))
                    if kind == "ortho":
                        dist = radius * 3.0 + 1.0
                        cam_data.type = "ORTHO"
                        scale = (ortho_ext if v.get("shared_scale", True) else ext) * margin
                        cam_data.ortho_scale = scale
                        cam_data.clip_start = 0.001
                        cam_data.clip_end = dist + radius * 4.0 + 10.0
                        cam.matrix_world = Matrix.LocRotScale(center + d * dist, quat, None)
                    else:
                        cam_data.type = "PERSP"
                        cam_data.lens = float(v.get("lens", 50.0))
                        cam_data.sensor_width = 36.0
                        tan_half = (36.0 / 2.0) / cam_data.lens
                        dist = radius / math.sin(math.atan(tan_half)) * 1.05
                        target = 1.0 / margin
                        for _ in range(5):
                            mw = Matrix.LocRotScale(center + d * dist, quat, None)
                            inv = mw.inverted()
                            m = 0.0
                            for c in corners:
                                pc = inv @ c
                                z = -pc.z
                                if z <= 1e-6:
                                    m = 10.0
                                    break
                                m = max(m, abs(pc.x) / z / tan_half, abs(pc.y) / z / tan_half)
                            if abs(m - target) < 0.01:
                                break
                            dist *= max(0.2, min(5.0, m / target))
                        cam_data.clip_start = max(dist * 0.01, 1e-4)
                        cam_data.clip_end = dist + radius * 6.0 + 10.0
                        cam.matrix_world = Matrix.LocRotScale(center + d * dist, quat, None)
                        scale = None
                    key.matrix_world = Matrix.LocRotScale(center, _light_quat(quat, (0.55, -0.62, -0.56)), None)
                    fill.matrix_world = Matrix.LocRotScale(center, _light_quat(quat, (-0.75, -0.05, -0.66)), None)
                    path = os.path.join(out_dir, f"{prefix}_{v['name']}.png")
                    r.filepath = path
                    bpy.context.view_layer.update()
                    bpy.ops.render.render(write_still=True)
                    if not os.path.exists(path):
                        raise RuntimeError(f"render produced no file for view {v['name']}")
                    dg = bpy.context.evaluated_depsgraph_get()
                    proj = cam.calc_matrix_camera(dg, x=size, y=size)
                    clip = proj @ cam.matrix_world.inverted()
                    out_views.append({
                        "name": v["name"], "kind": kind, "az": float(v.get("az", 0.0)), "el": float(v.get("el", 0.0)),
                        "file": path, "matrix": [list(row) for row in clip], "ortho_scale": scale,
                        "right": list(right), "up": list(up), "toward_camera": list(d),
                    })
                chosen = eng
                result["views"] = out_views
                break
            except Exception as exc:  # engine unavailable (e.g. no GPU): try the next one
                result.setdefault("engine_errors", []).append(f"{eng}: {exc}")
                continue
        if chosen is None:
            raise RuntimeError("no render engine worked: " + "; ".join(result.get("engine_errors", [])))
        _working_engine[engine] = chosen
        result["engine"] = chosen
        result["bounds"] = {"min": list(b.min), "max": list(b.max), "center": list(b.center), "size": list(b.size)}
    finally:
        state.restore()
        _purge_rig()
        bpy.context.view_layer.update()
    return result


# --------------------------------------------------------------------------- final studio render

_STUDIO = hh.STUDIO


def _hex_lin(value, default):
    try:
        return hh._to_linear(hh._rgb(value))
    except Exception:
        return hh._to_linear(hh._rgb(default))


def build_studio(az=35.0, el=16.0, look=None, lens=70.0):
    """Create a persistent camera + lights + backdrop for the final render / saved .blend."""
    look = look or {}
    scene = bpy.context.scene
    b = hh._bounds_or_none()
    if b is None:
        return None
    old = bpy.data.collections.get(_STUDIO)
    if old is not None:
        for o in list(old.objects):
            bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.collections.remove(old)
    coll = bpy.data.collections.new(_STUDIO)
    scene.collection.children.link(coll)
    center = b.center
    radius = max(b.size.length / 2, 1e-4)
    ground_z = b.min.z
    a = math.radians(az)
    right = Vector((math.cos(a), math.sin(a), 0.0))
    behind = Vector((-math.sin(a), math.cos(a), 0.0))
    base = Vector((center.x, center.y, ground_z))

    # seamless backdrop: floor that curves up into a wall behind the model
    half_w, front, back, bend, wall = radius * 16, radius * 12, radius * 4.5, radius * 5, radius * 16
    profile = [(-front, 0.0), (back, 0.0)]
    for i in range(1, 13):
        t = math.radians(90.0 * i / 12)
        profile.append((back + bend * math.sin(t), bend - bend * math.cos(t)))
    profile.append((back + bend, wall))
    verts, faces = [], []
    for v, z in profile:
        for u in (-half_w, half_w):
            verts.append(tuple(base + right * u + behind * v + Vector((0, 0, z))))
    for i in range(len(profile) - 1):
        faces.append((2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2))
    me = bpy.data.meshes.new("HH_Backdrop")
    me.from_pydata(verts, [], faces)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()
    backdrop = bpy.data.objects.new("HH_Backdrop", me)
    coll.objects.link(backdrop)
    backdrop.hide_select = True
    mat = bpy.data.materials.get("HH_Backdrop") or bpy.data.materials.new("HH_Backdrop")
    bsdf = hh._principled(mat)
    col = _hex_lin(look.get("backdrop"), "#DCDFE5")
    hh._set_input(bsdf, ("Base Color",), (*col, 1.0))
    hh._set_input(bsdf, ("Roughness",), 0.95)
    hh._set_input(bsdf, ("Specular IOR Level", "Specular"), 0.1)
    mat.diffuse_color = (*col, 1.0)
    me.materials.append(mat)
    normal_up = me.polygons[0].normal.z if len(me.polygons) else 1.0
    if normal_up < 0:
        me.flip_normals()

    cam_data = bpy.data.cameras.new("HH_Camera")
    cam_data.lens = lens
    cam_data.sensor_width = 36.0
    cam = bpy.data.objects.new("HH_Camera", cam_data)
    coll.objects.link(cam)
    d = _direction(az, el)
    quat = _look_quat(center, center + d)
    tan_half = (36.0 / 2.0) / lens
    dist = radius / math.sin(math.atan(tan_half)) * 1.05
    corners = _corners(b)
    for _ in range(5):
        inv = Matrix.LocRotScale(center + d * dist, quat, None).inverted()
        m = 0.0
        for c in corners:
            pc = inv @ c
            z = -pc.z
            if z <= 1e-6:
                m = 10.0
                break
            m = max(m, abs(pc.x) / z / tan_half, abs(pc.y) / z / tan_half)
        if abs(m - 0.8) < 0.01:
            break
        dist *= max(0.2, min(5.0, m / 0.8))
    cam.matrix_world = Matrix.LocRotScale(center + d * dist, quat, None)
    cam_data.clip_start = max(dist * 0.01, 1e-4)
    cam_data.clip_end = dist + radius * 60 + 10
    scene.camera = cam

    def sun(name, travel, energy, color, angle, shadow=True):
        data = bpy.data.lights.new(name, "SUN")
        data.energy = energy
        data.color = _hex_lin(color, "#FFFFFF")
        data.angle = math.radians(angle)
        data.use_shadow = shadow
        ob = bpy.data.objects.new(name, data)
        coll.objects.link(ob)
        ob.matrix_world = Matrix.LocRotScale(center + Vector((0, 0, radius * 3)), _light_quat(quat, travel), None)
        return ob

    sun("HH_Key", (0.62, -0.66, -0.42), float(look.get("key", 3.0)), look.get("key_color", "#FFF3E2"), 18)
    sun("HH_Fill", (-0.8, -0.12, -0.58), float(look.get("fill", 0.9)), look.get("fill_color", "#DCE8FF"), 40, shadow=False)
    sun("HH_Rim", (-0.25, -0.5, 0.83), float(look.get("rim", 1.3)), look.get("rim_color", "#FFFFFF"), 20, shadow=False)
    old_world = bpy.data.worlds.get("HH_World")
    if old_world is not None:
        bpy.data.worlds.remove(old_world)
    scene.world = _world("HH_World", _hex_lin(look.get("world"), "#F2F4F8"), float(look.get("world_strength", 0.55)))
    bpy.context.view_layer.update()
    return cam


def _soft_shadows(scene, size):
    """Shadows that hold up in a large render.

    EEVEE's shadow maps have a fixed grain (1 mm by default): on a 30 cm model rendered 4096 pixels wide that is a
    staircase ten pixels high. Tie the grain to the picture instead and let every render sample take the shadow
    from a slightly different place, which gives the soft edge a light of that size really casts."""
    b = hh._bounds_or_none()                  # the model alone: the studio around it does not count
    if b is None:
        return
    grain = max(b.size.length / float(max(size, 512)), 1e-5)
    for o in scene.objects:
        if o.type != "LIGHT" or not o.name.startswith("HH_") or not o.data.use_shadow:
            continue
        for attr, val in (("use_shadow_jitter", True), ("shadow_jitter_overblur", 10.0),
                          ("shadow_maximum_resolution", grain)):
            if hasattr(o.data, attr):
                try:
                    setattr(o.data, attr, val)
                except Exception:
                    pass
    if size > 2048 and hasattr(scene.eevee, "shadow_pool_size"):
        try:
            scene.eevee.shadow_pool_size = "1024"
        except Exception:
            pass


def render_final(path, size=1024, engine="eevee", samples=64, az=35.0, el=16.0, look=None):
    """Build the studio and render the final image. The studio is left in the scene (for saving)."""
    look = look or {}
    scene = bpy.context.scene
    if build_studio(az=az, el=el, look=look) is None:
        return {"empty": True}
    r = scene.render
    r.resolution_x = r.resolution_y = int(max(128, min(size, 4096)))
    try:
        _soft_shadows(scene, r.resolution_x)
    except Exception:
        pass
    r.resolution_percentage = 100
    r.film_transparent = False
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    _setup_color(scene, look.get("view_transform", "Standard"), look.get("look"))
    errors, chosen = [], None
    for eng in _engine_candidates(engine):
        if not _set_engine(scene, eng):
            continue
        _configure_engine(scene, eng, samples)
        if eng.startswith("BLENDER_EEVEE"):
            for attr, val in (("use_raytracing", True), ("use_gtao", True), ("use_shadows", True)):
                try:
                    setattr(scene.eevee, attr, val)
                except Exception:
                    pass
        try:
            r.filepath = path
            bpy.ops.render.render(write_still=True)
            if not os.path.exists(path):
                raise RuntimeError("render produced no file")
            chosen = eng
            break
        except Exception as exc:
            errors.append(f"{eng}: {exc}")
    if chosen is None:
        raise RuntimeError("final render failed: " + "; ".join(errors))
    return {"empty": False, "file": path, "engine": chosen, "size": r.resolution_x}
