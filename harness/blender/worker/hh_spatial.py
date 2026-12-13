"""Geometry queries for the spatial report (runs inside Blender).

Only raw facts are gathered here - bounding boxes, triangle counts, materials and
precise pairwise relations (intersecting / touching / enclosed / gap).  The
reasoning on top of these facts (floating parts, symmetry, blueprint deviations,
style lint, text formatting) lives host-side in harness/spatial.py.
"""
from __future__ import annotations

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

import hh

MAX_BVH_TRIS = 120_000      # per object; denser meshes fall back to box-only relations
FLAT = 1.6                  # a bar whose cross-section is this much wider than thick is a plank, not a limb
MAX_PRECISE_OBJECTS = 90    # beyond this only box relations are computed
SAMPLES = 220


def _mat_info(mat):
    col = tuple(mat.diffuse_color)[:3]
    rough = float(getattr(mat, "roughness", 0.5))
    metal = float(getattr(mat, "metallic", 0.0))
    alpha, textured, emissive = 1.0, False, False
    nt = getattr(mat, "node_tree", None)
    if nt is not None:
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is not None:
            sock = bsdf.inputs.get("Base Color")
            if sock is not None:
                if sock.is_linked:
                    textured = True
                else:
                    col = tuple(sock.default_value)[:3]
            for key, name in (("rough", "Roughness"), ("metal", "Metallic"), ("alpha", "Alpha")):
                s = bsdf.inputs.get(name)
                if s is not None and not s.is_linked:
                    if key == "rough":
                        rough = float(s.default_value)
                    elif key == "metal":
                        metal = float(s.default_value)
                    else:
                        alpha = float(s.default_value)
            es = bsdf.inputs.get("Emission Strength")
            ec = bsdf.inputs.get("Emission Color") or bsdf.inputs.get("Emission")
            if es is not None and ec is not None and not es.is_linked:
                emissive = float(es.default_value) > 0 and max(tuple(ec.default_value)[:3]) > 0.001
    hexv = mat.get("hh_hex") if textured else None
    generated = str(mat.get("hh_texture") or "")          # a generated texture: its average colour stands for it
    return {
        "name": mat.name,
        "hex": hexv or hh._hex(hh._to_srgb(col)),
        "roughness": round(rough, 2),
        "metallic": round(metal, 2),
        "alpha": round(alpha, 2),
        "gradient": bool(textured and mat.get("hh_hex") and not generated),
        "textured": bool(textured and not mat.get("hh_hex")),
        "texture": generated,
        "emissive": bool(emissive),
        "finish": str(mat.get("hh_finish") or "").replace("plain", ""),
    }


def _colour_areas(me, mat, limit=8):
    """Connected regions of a mesh that carry another material than most of it: patches, markings, stripes.

    Returns [{hex, center, size, faces, share}] in world space, largest first.
    """
    npoly = len(me.polygons)
    slots = list(me.materials)
    if npoly < 2 or len(slots) < 2:
        return []
    idx = np.empty(npoly, dtype=np.int32)
    me.polygons.foreach_get("material_index", idx)
    idx = np.clip(idx, 0, len(slots) - 1)
    area = np.empty(npoly, dtype=np.float32)
    me.polygons.foreach_get("area", area)
    area = area.astype(np.float64)
    whole = float(area.sum())
    if whole <= 0.0:
        return []
    main = int(np.bincount(idx, weights=area, minlength=len(slots)).argmax())
    sel = idx != main
    if not sel.any():
        return []
    centre = np.empty(npoly * 3, dtype=np.float32)
    me.polygons.foreach_get("center", centre)
    centre = centre.reshape(-1, 3).astype(np.float64) @ mat[:3, :3].T + mat[:3, 3]
    start = np.empty(npoly, dtype=np.int32)
    me.polygons.foreach_get("loop_start", start)
    total = np.empty(npoly, dtype=np.int32)
    me.polygons.foreach_get("loop_total", total)
    edge = np.empty(len(me.loops), dtype=np.int32)
    me.loops.foreach_get("edge_index", edge)
    order = np.argsort(start, kind="stable")
    face = np.repeat(order, total[order]).astype(np.int32)       # the face of every loop
    if len(face) != len(edge):
        return []
    keep = sel[face]
    e, f = edge[keep], face[keep]
    by_edge = np.argsort(e, kind="stable")
    e, f = e[by_edge], f[by_edge]
    same = e[1:] == e[:-1]
    fa, fb = f[:-1][same], f[1:][same]
    joined = idx[fa] == idx[fb]
    parent = {}

    def find(x):
        root = x
        while parent.get(root, root) != root:
            root = parent[root]
        while parent.get(x, x) != root:
            parent[x], x = root, parent[x]
        return root

    for a, b in zip(fa[joined].tolist(), fb[joined].tolist()):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    groups = {}
    for i in np.nonzero(sel)[0].tolist():
        groups.setdefault(find(i), []).append(i)
    scale = abs(float(np.linalg.det(mat[:3, :3]))) ** (2.0 / 3.0)
    out = []
    for members in groups.values():
        ids = np.array(members, dtype=np.int64)
        a = float(area[ids].sum())
        slot = slots[int(idx[ids[0]])]
        if a < 0.002 * whole or slot is None:
            continue
        pts = centre[ids]
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        mid = (pts * area[ids][:, None]).sum(axis=0) / a
        out.append({"hex": _mat_info(slot)["hex"], "center": [round(float(v), 5) for v in mid],
                    "size": [round(float(v), 5) for v in (hi - lo)], "faces": int(len(ids)),
                    "share": round(a / whole, 4), "area": round(a * scale, 7)})
    out.sort(key=lambda r: -r["share"])
    return out[:limit]


def _planes(me, npoly):
    """The shares of the surface that lie in its seven biggest planes, biggest first (each 0..1): next to nothing
    for a ball or a capsule; six big ones and then next to nothing for a box - a rounded one too; one or two
    very big ones for a slab or a disc; two lids and then many small ones of one size for a cylinder."""
    nor = np.empty(npoly * 3, dtype=np.float32)
    cen = np.empty(npoly * 3, dtype=np.float32)
    area = np.empty(npoly, dtype=np.float32)
    me.polygons.foreach_get("normal", nor)
    me.polygons.foreach_get("center", cen)
    me.polygons.foreach_get("area", area)
    total = float(area.sum())
    if total <= 0.0:
        return [0.0] * 7
    nor = nor.reshape(-1, 3).astype(np.float64)
    cen = cen.reshape(-1, 3).astype(np.float64)
    span = float(np.linalg.norm(cen.max(axis=0) - cen.min(axis=0))) or 1.0
    off = np.clip((nor * cen).sum(axis=1) / span, -1.0, 1.0)
    best = np.zeros(7)
    for shift in (0.0, 0.5):                        # twice, so that no plane is split by the border of a cell
        q = np.floor((nor + 1.0) * 50.0 + shift).astype(np.int64)        # cells of about one degree
        d = np.floor((off + 1.0) * 250.0 + shift).astype(np.int64)
        key = ((q[:, 0] * 128 + q[:, 1]) * 128 + q[:, 2]) * 1024 + d
        _, inv = np.unique(key, return_inverse=True)
        top = np.sort(np.bincount(inv, weights=area))[::-1][:7]
        best = np.maximum(best, np.pad(top, (0, 7 - len(top))))
    return [round(min(float(v) / total, 1.0), 3) for v in best]


def _gather(o, dg):
    ev = o.evaluated_get(dg)
    mat = np.array(ev.matrix_world, dtype=np.float64)
    me = None
    try:
        me = ev.to_mesh()
    except Exception:
        me = None
    info = {"name": o.name, "type": o.type, "verts": 0, "faces": 0, "tris": 0, "shading": "flat",
            "parent": o.parent.name if o.parent else None, "modifiers": [m.type for m in o.modifiers]}
    merged = [x for x in str(o.get("hh_merged", "")).split("|") if x]
    if merged:
        info["merged"] = merged       # parts that hh.join / hh.fuse melted into this object
    if o.get("hh_fused"):
        info["fused"] = True          # it went through hh.fuse: one seamless skin
    world, tris = None, None
    try:
        if me is not None and len(me.vertices):
            nv = len(me.vertices)
            co = np.empty(nv * 3, dtype=np.float32)
            me.vertices.foreach_get("co", co)
            world = co.reshape(-1, 3).astype(np.float64) @ mat[:3, :3].T + mat[:3, 3]
            me.calc_loop_triangles()
            nt = len(me.loop_triangles)
            if nt:
                tri = np.empty(nt * 3, dtype=np.int32)
                me.loop_triangles.foreach_get("vertices", tri)
                tris = tri.reshape(-1, 3)
            npoly = len(me.polygons)
            smooth_frac = 0.0
            if npoly:
                sm = np.empty(npoly, dtype=bool)
                me.polygons.foreach_get("use_smooth", sm)
                smooth_frac = float(sm.mean())
            sharp_frac = 0.0
            ne = len(me.edges)
            if ne and smooth_frac > 0.5:
                try:
                    sh = np.empty(ne, dtype=bool)
                    me.edges.foreach_get("use_edge_sharp", sh)
                    sharp_frac = float(sh.mean())
                except Exception:
                    sharp_frac = 0.0
            if smooth_frac < 0.5 or sharp_frac > 0.9:
                shading = "flat"
            elif sharp_frac > 0.02:
                shading = "auto"
            else:
                shading = "smooth"
            info.update(verts=nv, faces=npoly, tris=nt, shading=shading)
            try:
                info["planes"] = _planes(me, npoly) if npoly else [0.0] * 7
            except Exception:
                info["planes"] = [0.0] * 7
            try:
                areas = _colour_areas(me, mat)
            except Exception:
                areas = []
            if areas:
                info["areas"] = areas     # colour areas painted on the surface (hh.patch, hh.inlay, hh.paint_faces)
    finally:
        if me is not None:
            ev.to_mesh_clear()
    if world is None:
        corners = np.array([tuple(c) for c in ev.bound_box], dtype=np.float64)
        world = corners @ mat[:3, :3].T + mat[:3, 3]
    mn, mx = world.min(axis=0), world.max(axis=0)
    info["min"] = [round(float(v), 5) for v in mn]
    info["max"] = [round(float(v), 5) for v in mx]
    info["center"] = [round(float(v), 5) for v in (mn + mx) / 2]
    info["size"] = [round(float(v), 5) for v in (mx - mn)]
    mats = []
    data = o.data
    if data is not None and hasattr(data, "materials"):
        for m in data.materials:
            if m is not None:
                mats.append(_mat_info(m))
    info["materials"] = mats
    return info, world, tris, mn, mx


def _samples(world, limit=SAMPLES):
    n = len(world)
    if n <= limit:
        return world
    idx = set(np.linspace(0, n - 1, limit, dtype=int).tolist())
    for axis in range(3):
        idx.add(int(world[:, axis].argmin()))
        idx.add(int(world[:, axis].argmax()))
    return world[sorted(idx)]


def _sample_dist(samples, tree):
    """Min distance from sample points to a mesh, and the fraction lying inside it."""
    best, inside, count = float("inf"), 0, 0
    for p in samples:
        v = Vector(p.tolist())
        loc, normal, _idx, dist = tree.find_nearest(v)
        if loc is None:
            continue
        count += 1
        if dist < best:
            best = dist
        if (v - loc).dot(normal) < -1e-7:
            inside += 1
    return best, (inside / count if count else 0.0)


def _box_gap(amin, amax, bmin, bmax):
    d = np.maximum(0.0, np.maximum(amin - bmax, bmin - amax))
    return float(np.linalg.norm(d))


def _protrusion(samples, tree):
    """How far sample points stick out of a mesh (largest distance outside it) and the fraction inside it."""
    out, inside, count = 0.0, 0, 0
    for p in samples:
        v = Vector(p.tolist())
        loc, normal, _idx, dist = tree.find_nearest(v)
        if loc is None:
            continue
        count += 1
        if (v - loc).dot(normal) < -1e-7:
            inside += 1
        elif dist > out:
            out = dist
    return out, (inside / count if count else 0.0)


def _bar_ends(items, pairs, tree_of):
    """Parts that go on from the END of a round bar - a hand on an arm, a foot on a leg, a knob on a stick.

    Such a part either begins where the bar ends, or it is thick enough to hide the bar's end inside it. For each
    one that does neither - it reaches back along the bar, and the bar's rounded end is still to be seen - this
    says how far it reaches back from the very end ("depth"), the bar's radius there and its length, half of the
    part's own width across the bar's axis ("wide": a dot on the end is narrower than the bar, a hand is not),
    how much of the end is to be seen ("shows", 0..1), the direction out of that end and whether it is the bar's
    free end ("tip").

    Left out, because there the overlap is how the thing is made: flat bars (a sole, a plank, a strip of cloth -
    parts lie ON those), another bar that meets this one at an angle or is thinner (a joint, a corner of a frame),
    and a part that lies along most of the bar (then the bar is the one that lies on it).
    """
    by_name = {it["info"]["name"]: it for it in items}
    touching = {}
    for p in pairs:
        if p["kind"] in ("intersects", "touching"):
            touching.setdefault(p["a"], []).append(p["b"])
            touching.setdefault(p["b"], []).append(p["a"])
    bars = {}

    def bar_of(it):
        name = it["info"]["name"]
        if name not in bars:
            bars[name] = hh._bar(it["world"]) if it["world"] is not None and it["tris"] is not None else None
        return bars[name]

    out = []
    for it in items:
        name = it["info"]["name"]
        near = [by_name[n] for n in touching.get(name, [])]
        bar = bar_of(it) if near else None
        if bar is None or bar[4] > FLAT:
            continue
        length = float(bar[2].max() - bar[2].min())
        for sign in (1.0, -1.0):
            end = hh._bar_end(it["world"], bar, sign)
            if end is None:
                continue
            axis, apex, r, cap = end
            for other in near:
                tree = tree_of(other)
                if other["world"] is None or tree is None:
                    continue
                rel = (other["world"] - apex) @ axis                 # along the bar from its end; > 0 = beyond it
                reach, depth = float(rel.max()), -float(rel.min())
                if reach < -0.25 * r or depth <= r:
                    continue            # it ends before the bar does (a cuff, a ring), or it begins at the end
                if depth >= 0.75 * length:
                    continue            # it lies along most of the bar: the bar is the one that lies on it
                theirs = bar_of(other)
                if theirs is not None and (float(theirs[3].max()) <= 1.1 * r or abs(float(theirs[1] @ bar[1])) < 0.7):
                    continue            # a thinner bar that goes on from this one, or one at an angle: a joint
                # The rounded end is to be seen where nothing covers it: looking straight out of it, neither
                # that part (however far away - it may be hollow) nor anything else close by is in the way.
                centre = apex - axis * r
                seen, points = 0, _samples(it["world"][cap], 96)
                others = [t for t in (tree_of(x) for x in near if x is not other) if t is not None]
                for q in points:
                    n = q - centre
                    far = float(np.linalg.norm(n))
                    if far < 1e-9:
                        continue
                    n = Vector((n / far).tolist())
                    origin = Vector(q.tolist()) + n * (0.02 * r)
                    if tree.ray_cast(origin, n)[0] is not None:
                        continue
                    if any(t.ray_cast(origin, n, 3.0 * r)[0] is not None for t in others):
                        continue
                    seen += 1
                if not seen:
                    continue
                rest = [x for x in items if x is not it and x is not other]
                middle = ((np.min([x["min"] for x in rest], axis=0) + np.max([x["max"] for x in rest], axis=0)) / 2
                          if rest else None)
                side = (other["world"] - apex) - np.outer(rel, axis)
                side -= side.mean(axis=0)
                out.append({"bar": name, "part": other["info"]["name"], "depth": round(depth, 5),
                            "radius": round(r, 5), "length": round(length, 5),
                            "wide": round(float(np.linalg.norm(side, axis=1).max()), 5),
                            "shows": round(seen / len(points), 3),
                            "dir": [round(float(v), 3) for v in axis],
                            "tip": bool(hh._free_end(bar, middle) == sign)})
    return out


def analyze():
    """Return raw spatial facts about the current model."""
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    objs = hh._model_objects()
    if not objs:
        return {"empty": True, "objects": [], "pairs": [], "counts": {"objects": 0, "tris": 0, "verts": 0, "materials": 0}}
    items = []
    for o in objs:
        info, world, tris, mn, mx = _gather(o, dg)
        items.append({"info": info, "world": world, "tris": tris, "min": mn, "max": mx, "tree": None, "samples": None})
    allmin = np.min([it["min"] for it in items], axis=0)
    allmax = np.max([it["max"] for it in items], axis=0)
    diag = float(np.linalg.norm(allmax - allmin)) or 1.0
    tol = max(diag * 0.006, 1e-5)
    near = diag * 0.18
    precise = len(items) <= MAX_PRECISE_OBJECTS
    sample_limit = SAMPLES if len(items) <= 25 else (120 if len(items) <= 50 else 60)

    def tree_of(it):
        if it["tree"] is None and it["tris"] is not None and len(it["tris"]) <= MAX_BVH_TRIS:
            try:
                it["tree"] = BVHTree.FromPolygons(it["world"].tolist(), it["tris"].tolist(), all_triangles=True)
            except Exception:
                it["tree"] = False
        return it["tree"] or None

    def samples_of(it):
        if it["samples"] is None:
            it["samples"] = _samples(it["world"], sample_limit)
        return it["samples"]

    pairs = []
    n = len(items)
    for i in range(n):
        a = items[i]
        for j in range(i + 1, n):
            b = items[j]
            gap_box = _box_gap(a["min"], a["max"], b["min"], b["max"])
            if gap_box > near:
                continue
            kind, gap = None, gap_box
            ta = tree_of(a) if precise else None
            tb = tree_of(b) if precise else None
            if ta is not None and tb is not None:
                if gap_box <= tol and ta.overlap(tb):
                    kind, gap = "intersects", 0.0
                else:
                    d_ab, in_ab = _sample_dist(samples_of(a), tb)
                    d_ba, in_ba = _sample_dist(samples_of(b), ta)
                    gap = min(d_ab, d_ba)
                    # the nearest-face-normal test is only meaningful when one box contains the other
                    a_in_box = bool(np.all(a["min"] >= b["min"] - tol) and np.all(a["max"] <= b["max"] + tol))
                    b_in_box = bool(np.all(b["min"] >= a["min"] - tol) and np.all(b["max"] <= a["max"] + tol))
                    if a_in_box and in_ab > 0.95:
                        kind = "a_inside_b"
                    elif b_in_box and in_ba > 0.95:
                        kind = "b_inside_a"
                    elif gap <= tol:
                        kind = "touching"
                    else:
                        kind = "near"
            else:
                kind = "intersects" if gap_box <= 1e-9 else ("touching" if gap_box <= tol else "near")
            pair = {"a": a["info"]["name"], "b": b["info"]["name"], "kind": kind,
                    "gap": round(float(gap), 5), "precise": bool(ta is not None and tb is not None)}
            if kind in ("intersects", "touching") and ta is not None and tb is not None:
                # the smaller part sits on / in the bigger one: how far does it stick out of it?
                small, big, tree = (a, b, tb) if float(np.prod(a["max"] - a["min"])) <= float(np.prod(b["max"] - b["min"])) else (b, a, ta)
                out, held = _protrusion(samples_of(small), tree)
                pair.update(small=small["info"]["name"], out=round(float(out), 5), held=round(float(held), 3))
            pairs.append(pair)

    try:
        ends = _bar_ends(items, pairs, tree_of) if precise else []
    except Exception:
        ends = []                      # a measurement on top of the others: the report does not depend on it
    mats = {m["name"] for it in items for m in it["info"]["materials"]}
    for idx, it in enumerate(items, 1):
        it["info"]["id"] = idx
    return {
        "empty": False,
        "objects": [it["info"] for it in items],
        "pairs": pairs,
        "ends": ends,
        "bounds": {
            "min": [round(float(v), 5) for v in allmin],
            "max": [round(float(v), 5) for v in allmax],
            "size": [round(float(v), 5) for v in (allmax - allmin)],
            "center": [round(float(v), 5) for v in (allmin + allmax) / 2],
        },
        "tolerance": round(tol, 6),
        "counts": {
            "objects": len(items),
            "tris": int(sum(it["info"]["tris"] for it in items)),
            "verts": int(sum(it["info"]["verts"] for it in items)),
            "materials": len(mats),
        },
    }
