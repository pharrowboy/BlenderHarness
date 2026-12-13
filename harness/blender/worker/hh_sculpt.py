"""hh_sculpt - sculpting for a headless Blender.

Blender's sculpt mode needs an interactive viewport and mouse strokes, neither of
which exists with `--background`.  This module implements the brushes directly on
the mesh instead, addressed the way a language model thinks: every brush acts on
the surface around a 3D point (or along a stroke of points) and fades out at
`radius`.  Where the mesh is too coarse to hold the shape, triangles are added
under the brush first (the equivalent of dynamic topology).

Also here: carrying colours across a voxel remesh, which is what lets `hh.fuse`
turn separately coloured parts into one piece of clay without losing them.

Imported lazily by `hh`, never by model code.
"""
from __future__ import annotations

import math

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

import hh as _hh

HHError = _hh.HHError

# brush -> what `strength` means (shown in error messages)
BRUSHES = {
    "draw": "raise a bump or a ridge along the stroke; strength = metres (negative = dent)",
    "inflate": "swell the surface along its normals; strength = metres (negative = shrink)",
    "grab": "drag the region like clay; move=(dx, dy, dz) in metres",
    "smooth": "relax bumps and blend transitions; strength 0..1",
    "flatten": "press the region flat; strength 0..1",
    "pinch": "pull the surface towards the stroke to tighten an edge; strength 0..1",
    "crease": "cut a sharp groove along the stroke; strength = depth in metres (negative = sharp ridge)",
    "twist": "rotate the region around the surface normal; strength = degrees",
}
# other words models use for the same thing: name -> (brush, sign of the strength; 0 = as given)
_ALIASES = {
    "bump": ("draw", 1), "ridge": ("draw", 1), "clay": ("draw", 1), "clay_strips": ("draw", 1), "add": ("draw", 1),
    "build": ("draw", 1), "raise": ("draw", 1), "dent": ("draw", -1), "carve": ("draw", -1), "dig": ("draw", -1),
    "push": ("draw", -1), "subtract": ("draw", -1), "indent": ("draw", -1),
    "bulge": ("inflate", 1), "swell": ("inflate", 1), "puff": ("inflate", 1), "blob": ("inflate", 1),
    "deflate": ("inflate", -1), "shrink": ("inflate", -1),
    "move": ("grab", 0), "pull": ("grab", 0), "drag": ("grab", 0), "nudge": ("grab", 0), "snake_hook": ("grab", 0),
    "elastic": ("grab", 0), "stretch": ("grab", 0),
    "relax": ("smooth", 0), "soften": ("smooth", 0), "blur": ("smooth", 0), "polish": ("smooth", 0),
    "press": ("flatten", 0), "scrape": ("flatten", 0), "flat": ("flatten", 0), "plane": ("flatten", 0),
    "sharpen": ("pinch", 0), "tighten": ("pinch", 0),
    "groove": ("crease", 1), "cut": ("crease", 1), "line": ("crease", 1), "wrinkle": ("crease", 1),
    "rotate": ("twist", 0), "swirl": ("twist", 0),
}
_FALLOFFS = ("smooth", "round", "sharp", "linear", "flat")
MAX_NEW_VERTS = 80_000      # detail one call may add under the brush
MAX_STROKE_POINTS = 400


# --------------------------------------------------------------------------- small helpers

def _brush(name):
    key = str(name or "").strip().lower().replace(" ", "_").replace("-", "_")
    if key in BRUSHES:
        return key, 0
    if key in _ALIASES:
        return _ALIASES[key]
    listing = "; ".join(f"'{k}' = {v}" for k, v in BRUSHES.items())
    raise HHError(f"Unknown sculpt brush {name!r}. Brushes: {listing}.")


def _falloff(t, kind):
    """Brush profile: 1 on the stroke, 0 at the radius.  t = distance / radius, clipped to 0..1."""
    t = np.clip(t, 0.0, 1.0)
    if kind == "round":
        return np.sqrt(np.maximum(0.0, 1.0 - t * t))
    if kind == "sharp":
        return (1.0 - t) ** 2
    if kind == "linear":
        return 1.0 - t
    if kind == "flat":
        return np.where(t < 1.0, 1.0, 0.0)
    return 1.0 - t * t * (3.0 - 2.0 * t)


def _symmetry_axis(symmetry):
    if symmetry is None or symmetry is False or symmetry == "":
        return None
    if symmetry is True:
        return 0
    key = str(symmetry).strip().lower().lstrip("+-")
    if key in ("x", "y", "z"):
        return "xyz".index(key)
    if key in ("none", "off", "no", "false"):
        return None
    if key in ("on", "yes", "true", "mirror", "lr", "leftright", "left_right", "left-right"):
        return 0
    raise HHError(f"symmetry must be 'x' (left/right), 'y', 'z' or None, got {symmetry!r}")


def _bake(o):
    """Bake rotation and scale into the mesh so that the object's matrix is a pure translation."""
    o = _hh._ensure_mesh(o)
    _hh._sync()
    mw = o.matrix_world.copy()
    lin = mw.to_3x3()
    if all(abs(lin[i][j] - (1.0 if i == j else 0.0)) < 1e-7 for i in range(3) for j in range(3)):
        return o
    kids = [(k, k.matrix_world.copy()) for k in o.children]
    me = o.data
    me.transform(lin.to_4x4())
    if lin.determinant() < 0:
        me.flip_normals()
    o.matrix_world = Matrix.Translation(mw.translation)
    _hh._sync()
    for k, kmw in kids:
        k.matrix_world = kmw
    me.update()
    _hh._sync()
    return o


def _surface(o):
    """(BVH tree in object space, object translation) of a baked object."""
    _hh._sync()
    tree = BVHTree.FromObject(o, bpy.context.evaluated_depsgraph_get())
    return tree, o.matrix_world.translation.copy()


def _arrays(o):
    """World positions, world normals and edges of a baked mesh object."""
    me = o.data
    n = len(me.vertices)
    co = np.empty(n * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    loc = np.array(o.matrix_world.translation, dtype=np.float64)
    pos = co.reshape(-1, 3).astype(np.float64) + loc
    no = np.empty(n * 3, dtype=np.float32)
    try:
        me.vertices.foreach_get("normal", no)
    except Exception:
        me.vertex_normals.foreach_get("vector", no)
    nrm = no.reshape(-1, 3).astype(np.float64)
    edges = np.empty(len(me.edges) * 2, dtype=np.int32)
    me.edges.foreach_get("vertices", edges)
    return pos, nrm, edges.reshape(-1, 2), loc


def _neighbour_sum(values, edges, n):
    out = np.zeros_like(values)
    a, b = edges[:, 0], edges[:, 1]
    for k in range(values.shape[1]):
        out[:, k] = (np.bincount(a, weights=values[b, k], minlength=n)
                     + np.bincount(b, weights=values[a, k], minlength=n))
    return out


def _unit(vectors):
    length = np.linalg.norm(vectors, axis=1)
    length[length < 1e-12] = 1.0
    return vectors / length[:, None]


def _area_normals(nrm, edges, mask, rounds=6):
    """Normals averaged over their neighbourhood - what a brush 'feels' as the surface direction."""
    n = len(nrm)
    near = edges[mask[edges[:, 0]] | mask[edges[:, 1]]]
    out = nrm
    for _ in range(rounds):
        out = _unit(out + _neighbour_sum(out, near, n))
    return out


# --------------------------------------------------------------------------- strokes

def _stroke_points(o, at):
    """`at` (a point, a list of points, or a side of the object such as 'front') -> list of world Vectors."""
    if at is None:
        raise HHError("sculpt(): `at` is required - a point (x, y, z), a list of points for a stroke, "
                      "or a side of the object such as 'front' or 'top-left'.")

    def one(p):
        if isinstance(p, str):
            return Vector(_hh._surface_hit(o, p)[0])
        return _hh._vec3(p, "at")

    if isinstance(at, (str, Vector, _hh.Bounds)):
        return [one(at)]
    try:
        seq = list(at)
    except TypeError:
        raise HHError(f"sculpt(): `at` must be a point (x, y, z), a list of points or a side name, got {at!r}") from None
    if not seq:
        raise HHError("sculpt(): `at` is an empty list.")
    if len(seq) == 3 and all(isinstance(c, (int, float, np.integer, np.floating)) for c in seq):
        return [one(seq)]
    return [one(p) for p in seq]


def _follow_surface(tree, loc, points, radius):
    """Put the stroke on the surface: snap its points and add points in between so it hugs curved forms.

    Returns (points (m, 3) array, largest distance a given point had to be moved).
    """
    def snap(p):
        hit = tree.find_nearest(p - loc)
        return (hit[0] + loc) if hit[0] is not None else p

    snapped, moved = [], 0.0
    for p in points:
        q = snap(p)
        moved = max(moved, (q - p).length)
        snapped.append(q)
    out = [snapped[0]]
    step = max(radius * 0.5, 1e-6)
    for a, b in zip(snapped, snapped[1:]):
        pieces = min(int(math.ceil((b - a).length / step)), 64)
        for k in range(1, pieces):
            out.append(snap(a.lerp(b, k / pieces)))
        out.append(b)
    if len(out) > MAX_STROKE_POINTS:
        keep = np.linspace(0, len(out) - 1, MAX_STROKE_POINTS).round().astype(int)
        out = [out[i] for i in keep]
    return np.array([tuple(p) for p in out], dtype=np.float64), moved


def _stroke_region(pos, path, radius):
    """Vertices within `radius` of a stroke: (indices, distance / radius, nearest point on the stroke)."""
    lo, hi = path.min(axis=0) - radius, path.max(axis=0) + radius
    idx = np.nonzero(np.all((pos >= lo) & (pos <= hi), axis=1))[0]
    if not len(idx):
        return idx, np.zeros(0), np.zeros((0, 3))
    p = pos[idx]
    best = np.linalg.norm(p - path[0], axis=1)
    near = np.repeat(path[:1], len(p), axis=0)
    for a, b in zip(path[:-1], path[1:]):
        ab = b - a
        length2 = float(ab @ ab)
        t = np.clip(((p - a) @ ab) / length2, 0.0, 1.0) if length2 > 1e-18 else np.zeros(len(p))
        q = a + t[:, None] * ab
        d = np.linalg.norm(p - q, axis=1)
        closer = d < best
        best[closer] = d[closer]
        near[closer] = q[closer]
    inside = best < radius
    return idx[inside], best[inside] / radius, near[inside]


# --------------------------------------------------------------------------- detail under the brush

def _refine(o, paths, radius, edge, budget=MAX_NEW_VERTS):
    """Split edges longer than `edge` on the faces the brush touches, until the surface can hold the shape.

    Works on any topology; only the touched area gets denser.  Returns the number of vertices added.
    """
    me = o.data
    loc = o.matrix_world.translation.copy()
    centres = [Vector(p) - loc for path in paths for p in path]
    reach = radius * 1.1
    limit2 = (edge * 1.4) ** 2
    added = 0
    bm = bmesh.new()
    bm.from_mesh(me)
    try:
        for _ in range(8):
            bm.faces.ensure_lookup_table()
            bm.faces.index_update()
            tree = BVHTree.FromBMesh(bm, epsilon=0.0)
            touched = set()
            for c in centres:
                for found in tree.find_nearest_range(c, reach):
                    touched.add(found[2])
            long_edges = set()
            for i in touched:
                for e in bm.faces[i].edges:
                    if (e.verts[0].co - e.verts[1].co).length_squared > limit2:
                        long_edges.add(e)
            if not long_edges:
                break
            if added + len(long_edges) > budget:
                _hh._note(f"sculpt: '{o.name}' was not refined any further (detail limit) - use a larger radius "
                          "for cleaner results")
                break
            bmesh.ops.subdivide_edges(bm, edges=list(long_edges), cuts=1, use_grid_fill=True)
            added += len(long_edges)
            ngons = [f for f in bm.faces if len(f.verts) > 4]
            if ngons:
                bmesh.ops.triangulate(bm, faces=ngons)
        if added:
            bm.normal_update()
            bm.to_mesh(me)
            me.update()
    finally:
        bm.free()
    return added


# --------------------------------------------------------------------------- the brushes

def _stroke_start(strokes, mirrored):
    """Pivot of a twist: the first point of the (mirrored) stroke."""
    for path, is_mirror in strokes:
        if is_mirror == mirrored:
            return path[0]
    return strokes[0][0][0]


def sculpt(target, brush="draw", at=None, radius=None, strength=None, move=None, direction=None,
           symmetry=None, falloff="smooth", detail=True, repeat=None):
    objs = _hh._objs(target) if target is not None else []
    if not objs:
        raise HHError("sculpt(): give the object to sculpt as the first argument.")
    name, sign = _brush(brush)
    kind = str(falloff or "smooth").strip().lower()
    if kind not in _FALLOFFS:
        raise HHError(f"falloff must be one of {', '.join(_FALLOFFS)}, got {falloff!r}")
    out = None
    for o in objs:
        out = _sculpt_one(o, name, sign, at, radius, strength, move, direction, symmetry, kind, detail, repeat)
    return out


def _sculpt_one(o, brush, sign, at, radius, strength, move, direction, symmetry, falloff, detail, repeat):
    if o.type not in _hh.MODEL_TYPES:
        raise HHError(f"'{o.name}' is a {o.type} object and cannot be sculpted.")
    o = _bake(o)
    if not len(o.data.polygons):
        raise HHError(f"'{o.name}' has no faces to sculpt.")
    b = _hh.bounds(o)
    diag = max(b.size.length, 1e-6)
    r = abs(_hh._f(radius, "radius")) if radius is not None else 0.15 * max(b.size)
    r = min(max(r, diag * 1e-4, 1e-5), diag)

    # ---- what the brush should do
    s = None if strength is None else _hh._f(strength, "strength")
    if brush in ("draw", "inflate", "crease"):
        s = (0.35 if brush != "crease" else 0.25) * r if s is None else s
        if abs(s) > 3.0 * r:
            _hh._note(f"sculpt {brush}: strength {s:g} m is much larger than the radius {r:g} m and makes a spike - "
                      "strength is the displacement in metres")
    elif brush in ("smooth", "flatten", "pinch"):
        s = {"smooth": 0.6, "flatten": 0.8, "pinch": 0.5}[brush] if s is None else s
        s = max(0.0, min(1.0, abs(s)))
    elif brush == "twist":
        s = 30.0 if s is None else s
    if sign and s is not None:
        s = sign * abs(s)
    dirv = None
    if direction is not None:
        dirv = _hh._direction(direction, "direction")
        if dirv.length < 1e-9:
            raise HHError("sculpt(): direction has zero length")
        dirv = np.array(dirv.normalized(), dtype=np.float64)
    mv = None
    if brush == "grab":
        if move is not None:
            mv = np.array(_hh._vec3(move, "move"), dtype=np.float64)
        elif dirv is not None:
            mv = dirv * (s if s is not None else 0.5 * r)
        else:
            raise HHError("sculpt(obj, 'grab', ...) needs move=(dx, dy, dz) in metres - how far to drag the region, "
                          "for example move=(0, -0.03, 0) pulls it 3 cm towards the front.")

    # ---- where: the stroke on the surface, and its mirror image
    tree, loc = _surface(o)
    given = _stroke_points(o, at)
    path, off = _follow_surface(tree, loc, given, r)
    if off > max(0.5 * r, 0.01 * diag):
        p = path[0]
        _hh._note(f"sculpt: a stroke point was {off:.3f} m away from the surface of '{o.name}'; the nearest surface "
                  f"point ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}) was used. hh.surface_point(obj, 'front') gives exact points.")
    axis = _symmetry_axis(symmetry)
    strokes = [(path, False)]
    if axis is not None:
        if float(np.abs(path[:, axis]).max()) > 0.2 * r:
            mirrored = [Vector(p) for p in path]
            for p in mirrored:
                p[axis] = -p[axis]
            strokes.append((_follow_surface(tree, loc, mirrored, r)[0], True))
        elif mv is not None:
            mv[axis] = 0.0        # a stroke on the mirror plane stays on it

    # ---- enough geometry to hold the shape
    added = 0
    if detail:
        added = _refine(o, [st[0] for st in strokes], r, max(r / 6.0, diag / 600.0))
    pos, nrm, edges, loc_np = _arrays(o)
    n = len(pos)
    regions = [(_stroke_region(pos, st[0], r), st[1]) for st in strokes]
    mask = np.zeros(n, dtype=bool)
    for (idx, _t, _near), _m in regions:
        mask[idx] = True
    if not mask.any():
        _hh._note(f"sculpt {brush}: nothing of '{o.name}' lies inside the brush (radius {r:g} m) - nothing changed")
        return o
    flip = np.ones(3)
    if axis is not None:
        flip[axis] = -1.0

    new = pos.copy()
    if brush == "smooth":
        weight = np.zeros(n)
        for (idx, t, _near), _m in regions:
            weight[idx] = np.maximum(weight[idx], _falloff(t, falloff))
        near_edges = edges[mask[edges[:, 0]] | mask[edges[:, 1]]]
        degree = np.maximum(np.bincount(near_edges.ravel(), minlength=n), 1)[:, None]
        rounds = int(repeat) if repeat else int(round(4 + 16 * s))
        factor = (0.45 + 0.35 * s) * weight[:, None]
        # Relax the SHAPE, not the mesh: each vertex only moves along the surface direction. Sliding vertices
        # sideways towards their neighbours would also even out the mesh - and with it drag the outline of
        # every colour area under the brush into a ragged line.
        along = _area_normals(nrm, edges, mask)
        for _ in range(max(1, min(rounds, 200))):
            step = (_neighbour_sum(new, near_edges, n) / degree - new) * factor
            new += along * np.einsum("ij,ij->i", step, along)[:, None]
    else:
        soft = _area_normals(nrm, edges, mask) if brush in ("draw", "crease", "flatten", "twist") else None
        delta = np.zeros_like(pos)
        for (idx, t, near), mirrored in regions:
            if not len(idx):
                continue
            w = _falloff(t, falloff)
            d = None if dirv is None else (dirv * flip if mirrored else dirv)
            if brush == "inflate":
                delta[idx] += nrm[idx] * (s * w)[:, None]
            elif brush == "draw":
                delta[idx] += (soft[idx] if d is None else d[None, :]) * (s * w)[:, None]
            elif brush == "grab":
                delta[idx] += (mv * flip if mirrored else mv)[None, :] * w[:, None]
            elif brush == "pinch":
                delta[idx] += (near - pos[idx]) * (s * w)[:, None]
            elif brush == "crease":
                sharp = w * w
                delta[idx] += -soft[idx] * (s * sharp)[:, None] + (near - pos[idx]) * (0.3 * sharp)[:, None]
            elif brush in ("flatten", "twist"):
                normal = d if d is not None else (soft[idx] * w[:, None]).sum(axis=0)
                length = float(np.linalg.norm(normal))
                if length < 1e-12:
                    continue
                normal = normal / length
                if brush == "flatten":
                    centre = (pos[idx] * w[:, None]).sum(axis=0) / max(float(w.sum()), 1e-12)
                    height = (pos[idx] - centre) @ normal
                    delta[idx] += -normal[None, :] * (height * s * w)[:, None]
                else:
                    centre = _stroke_start(strokes, mirrored)
                    angle = math.radians(s) * w * (-1.0 if mirrored else 1.0)
                    v = pos[idx] - centre
                    cos, sin = np.cos(angle)[:, None], np.sin(angle)[:, None]
                    turned = v * cos + np.cross(normal[None, :], v) * sin + normal[None, :] * (v @ normal)[:, None] * (1 - cos)
                    delta[idx] += turned - v
        new = pos + delta

    if not np.isfinite(new).all():
        raise HHError("sculpt(): the brush produced invalid coordinates - nothing was changed.")
    moved = np.linalg.norm(new - pos, axis=1)
    me = o.data
    me.vertices.foreach_set("co", (new - loc_np).astype(np.float32).ravel())
    me.update()
    _hh._origin_to_center(o)
    _hh._reshade(o)
    _hh._sync()
    text = f"sculpt {brush} on '{o.name}': {int((moved > 1e-7).sum())} vertices moved, at most {float(moved.max()):.3f} m"
    if len(strokes) > 1:
        text += " (both sides)"
    if added:
        text += f"; {added} vertices of detail added"
    _hh._note(text)
    return o


# --------------------------------------------------------------------------- clean colour borders

def _relax_borders(o, slot=None, pairs=20):
    """Straighten the stair-stepped borders between differently coloured faces.

    Faces can only change colour along mesh edges, so the border of a colour patch follows the grid of the
    mesh.  The border vertices are slid along the surface (Taubin smoothing, which does not shrink the
    patch) until the border is a smooth curve.  slot = only borders of that material slot.
    """
    me = o.data
    if len(me.materials) < 2 or not len(me.polygons):
        return 0
    bm = bmesh.new()
    bm.from_mesh(me)
    try:
        chain: dict = {}
        for e in bm.edges:
            faces = e.link_faces
            if len(faces) != 2:
                continue
            a, b = faces[0].material_index, faces[1].material_index
            if a == b or (slot is not None and a != slot and b != slot):
                continue
            v0, v1 = e.verts
            chain.setdefault(v0, []).append(v1)
            chain.setdefault(v1, []).append(v0)
        movable = [(v, ns[0], ns[1]) for v, ns in chain.items() if len(ns) == 2]
        if not movable:
            return 0
        bm.faces.ensure_lookup_table()
        surface = BVHTree.FromBMesh(bm, epsilon=0.0)
        for _ in range(max(1, pairs)):
            for factor in (0.5, -0.52):
                moved = [(v, v.co + ((a.co + b.co) * 0.5 - v.co) * factor) for v, a, b in movable]
                for v, p in moved:
                    hit = surface.find_nearest(p)
                    v.co = hit[0] if hit[0] is not None else p
        bm.normal_update()
        bm.to_mesh(me)
        me.update()
        return len(movable)
    finally:
        bm.free()


# --------------------------------------------------------------------------- colour areas with a clean outline

def _polyline_distance(points, path):
    """Distance from each point (n, 3) to a polyline (m, 3)."""
    best = np.linalg.norm(points - path[0], axis=1)
    for a, b in zip(path[:-1], path[1:]):
        ab = b - a
        length2 = float(ab @ ab)
        if length2 < 1e-18:
            continue
        t = np.clip(((points - a) @ ab) / length2, 0.0, 1.0)
        best = np.minimum(best, np.linalg.norm(points - (a + t[:, None] * ab), axis=1))
    return best


def _slot(me, material):
    """Index of `material` on the mesh (added when missing; an unpainted mesh first gets the neutral grey)."""
    if not len(me.materials):
        me.materials.append(_hh.material_default())
    for i, m in enumerate(me.materials):
        if m == material:
            return i
    me.materials.append(material)
    return len(me.materials) - 1


def _drop_unused_slot(me, material):
    """Take back the slot that was added for a colour area which stayed empty."""
    last = len(me.materials) - 1
    if last < 1 or me.materials[last] != material:
        return
    idx = np.empty(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get("material_index", idx)
    if not (idx == last).any():
        me.materials.pop(index=last)


def _outline_edge(radius, diag, line=False):
    """Longest edge allowed along the outline of an area of this radius, in the active style.

    A round area needs many short edges to look round.  The sides of a line (radius = half its width) run
    almost straight and are cut exactly wherever they cross an edge, so much longer edges do: with the edge
    for a round area a 12 mm mouth line cost several thousand faces.  Only its two round ends get coarser.
    """
    lowpoly = _hh._state["style"].get("shade") == "flat"
    if line:
        return max(radius / (1.5 if lowpoly else 2.0), diag / 700.0)
    return max(radius / (2.5 if lowpoly else 6.0), diag / 700.0)


NEW_LAYER = "hh_new"      # per face: painted as a colour area during the step that is running


def begin_step():
    """Before a step runs: every colour area painted so far is 'older work' from now on."""
    for me in bpy.data.meshes:
        attr = me.attributes.get(NEW_LAYER)
        if attr is not None and attr.domain == "FACE" and attr.data_type == "INT" and len(attr.data):
            attr.data.foreach_set("value", np.zeros(len(attr.data), dtype=np.int32))


def _replace_older(bm, layer, slot, inside, c_local, reach, loc_np):
    """A new area takes the place of an older area of the same colour that it mostly covers or lies within.

    Without this a second attempt could only ever ADD to the first: moving an area or making it smaller left
    the old one showing around it, and after a few attempts the area was a ragged blob. Areas painted earlier
    in the same step are left alone - several overlapping shapes in one step are meant to form one area.
    Returns the number of faces that went back to the colour around them.
    """
    pool = {f for f in bm.faces if f.material_index == slot and not f[layer]}
    if not pool:
        return 0
    bm.normal_update()
    bm.faces.ensure_lookup_table()
    bm.faces.index_update()
    tree = BVHTree.FromBMesh(bm, epsilon=0.0)
    near = [bm.faces[i] for i in {hit[2] for hit in tree.find_nearest_range(c_local, reach)}]
    if not near:
        return 0
    pos = np.array([f.calc_center_median()[:] for f in near], dtype=np.float64) + loc_np
    nrm = np.array([f.normal[:] for f in near], dtype=np.float64)
    hit = np.asarray(inside(pos, nrm), dtype=bool)
    covered = {f for f, yes in zip(near, hit.tolist()) if yes}
    new_area = float(sum(f.calc_area() for f in covered))
    if new_area <= 0.0:
        return 0
    seen, doomed = set(), []
    for seed in covered & pool:
        if seed in seen:
            continue
        seen.add(seed)
        part, stack, around = [seed], [seed], {}
        while stack:
            f = stack.pop()
            for e in f.edges:
                for g in e.link_faces:
                    if g in pool:
                        if g not in seen:
                            seen.add(g)
                            part.append(g)
                            stack.append(g)
                    elif g.material_index != slot:
                        around[g.material_index] = around.get(g.material_index, 0) + 1
        total = float(sum(f.calc_area() for f in part))
        shared = float(sum(f.calc_area() for f in part if f in covered))
        if total > 0.0 and (shared >= 0.5 * total or shared >= 0.7 * new_area):
            doomed.append((part, max(around, key=around.get) if around else 0))
    count = 0
    for part, base in doomed:
        for f in part:
            f.material_index = base
        count += len(part)
    return count


def _cut_area(o, slot, inside, centre, reach, radius, edge, budget=MAX_NEW_VERTS, fresh=True, info=None,
              distance=None):
    """Give the part of the surface where `inside` holds the material `slot` - with an exact outline.

    inside(points (n, 3), normals (n, 3)) -> bool (n,), in world space.  Only the surface within `reach` of
    `centre` is looked at.  Faces can only change colour along mesh edges, so the faces the outline crosses
    are first made small (`edge`) and then split exactly where the outline runs: the area gets a clean curve
    as its border on any topology, instead of a staircase of whole faces.  radius = rough size of the area.
    fresh = this is a new colour area (not the base colour coming back): it replaces an older area of the same
    colour at that place; info["replaced"] receives the number of faces of that older area.
    distance(points (n, 3)) -> (n,) = how far each point is from the middle line of a long thin area whose
    half-width is `radius`.  The ball of `reach` around such an area takes in a large part of the object;
    with the distance to go by, only the faces along the area itself are made small.
    Returns the number of faces in the area.
    """
    me = o.data
    loc = o.matrix_world.translation.copy()
    loc_np = np.array(loc, dtype=np.float64)
    c_local = Vector(centre) - loc
    fine2 = (edge * 1.4) ** 2
    coarse2 = (max(radius * 0.7, edge) * 1.4) ** 2
    added = 0
    bm = bmesh.new()
    bm.from_mesh(me)
    try:
        layer = bm.faces.layers.int.get(NEW_LAYER) or bm.faces.layers.int.new(NEW_LAYER)
        replaced = _replace_older(bm, layer, slot, inside, c_local, reach, loc_np) if fresh else 0
        if info is not None and replaced:
            info["replaced"] = info.get("replaced", 0) + replaced
        mark = 1 if fresh else 0
        def survey():
            """(faces within reach, {vertex: inside?}).  Rebuilt after every edit: bmesh.ops.subdivide_edges
            invalidates the Python references to existing vertices, so nothing is kept across it."""
            bm.normal_update()
            bm.faces.ensure_lookup_table()
            bm.faces.index_update()
            tree = BVHTree.FromBMesh(bm, epsilon=0.0)
            faces = [bm.faces[i] for i in {hit[2] for hit in tree.find_nearest_range(c_local, reach)}]
            verts = list({v for f in faces for v in f.verts})
            if not verts:
                return faces, {}
            pos = np.array([v.co[:] for v in verts], dtype=np.float64) + loc_np
            nrm = np.array([v.normal[:] for v in verts], dtype=np.float64)
            return faces, dict(zip(verts, np.asarray(inside(pos, nrm), dtype=bool).tolist()))

        def crossed(faces, state):
            return [f for f in faces if len({state.get(v, False) for v in f.verts}) == 2]

        def length2(e):
            return (e.verts[0].co - e.verts[1].co).length_squared

        def can_hold(faces):
            """The faces that can contain a piece of the area - only those must not be bigger than the area.
            Any point of a face is within the face's longest edge of its nearest corner, so a face that holds
            a point of the area has a corner closer to the middle line than `radius` plus that edge."""
            if distance is None or not faces:
                return faces
            verts = list({v for f in faces for v in f.verts})
            pos = np.array([v.co[:] for v in verts], dtype=np.float64) + loc_np
            far = dict(zip(verts, np.asarray(distance(pos), dtype=np.float64).tolist()))
            return [f for f in faces
                    if min(far[v] for v in f.verts) <= radius + math.sqrt(max(length2(e) for e in f.edges))]

        # 1. enough faces: none bigger than the area itself, small ones where the outline runs
        for _ in range(16):
            faces, state = survey()
            long_edges = {e for f in crossed(faces, state) for e in f.edges if length2(e) > fine2}
            long_edges |= {e for f in can_hold(faces) for e in f.edges if length2(e) > coarse2}
            if not long_edges:
                break
            if added + len(long_edges) > budget:
                _hh._note(f"the outline of the colour area on '{o.name}' is coarse (detail limit reached)")
                break
            bmesh.ops.subdivide_edges(bm, edges=list(long_edges), cuts=1, use_grid_fill=True)
            added += len(long_edges)
            ngons = [f for f in bm.faces if len(f.verts) > 4]
            if ngons:
                bmesh.ops.triangulate(bm, faces=ngons)

        # 2. split the crossed faces exactly along the outline (as triangles: each is crossed on two edges).
        #    Only triangulate and bmesh.utils are used from here on - they keep element references valid.
        faces, state = survey()
        polys = [f for f in crossed(faces, state) if len(f.verts) > 3]
        if polys:
            bmesh.ops.triangulate(bm, faces=polys)
        ends = {}
        for f in crossed({f for v in state for f in v.link_faces}, state):
            for e in f.edges:
                a, b = e.verts
                if state.get(a, False) != state.get(b, False):
                    ends[e] = (a, b) if state.get(a, False) else (b, a)          # (inside end, outside end)
        cut = set()
        if ends:
            keys = list(ends)
            p_in = np.array([ends[e][0].co[:] for e in keys], dtype=np.float64) + loc_np
            p_out = np.array([ends[e][1].co[:] for e in keys], dtype=np.float64) + loc_np
            n_in = np.array([ends[e][0].normal[:] for e in keys], dtype=np.float64)
            n_out = np.array([ends[e][1].normal[:] for e in keys], dtype=np.float64)
            lo, hi = np.zeros(len(keys)), np.ones(len(keys))
            for _ in range(10):                                                  # bisect each edge for the crossing
                mid = (lo + hi) / 2.0
                here = np.asarray(inside(p_in + (p_out - p_in) * mid[:, None],
                                         _unit(n_in + (n_out - n_in) * mid[:, None])), dtype=bool)
                lo, hi = np.where(here, mid, lo), np.where(here, hi, mid)
            where = np.clip((lo + hi) / 2.0, 0.06, 0.94)                         # no sliver faces
            for e, t, a, b in zip(keys, where.tolist(), p_in, p_out):
                _half, v = bmesh.utils.edge_split(e, ends[e][0], t)
                v.co = Vector(a + (b - a) * t) - loc
                cut.add(v)
            for f in {f for v in cut for f in v.link_faces}:
                on = [v for v in f.verts if v in cut]
                if len(on) == 2 and not any(on[0] in e.verts and on[1] in e.verts for e in f.edges):
                    try:
                        bmesh.utils.face_split(f, on[0], on[1])
                    except (ValueError, RuntimeError):
                        pass

        # 3. paint: after the cut every face lies on one side of the outline
        count = 0
        unsure = []
        for f in {f for v in state for f in v.link_faces} | {f for v in cut for f in v.link_faces}:
            flags = [state.get(v, False) for v in f.verts if v not in cut]
            if not flags:
                unsure.append(f)
            elif all(flags):
                f.material_index = slot
                f[layer] = mark
                count += 1
        if unsure:
            bm.normal_update()
            pos = np.array([f.calc_center_median()[:] for f in unsure], dtype=np.float64) + loc_np
            nrm = np.array([f.normal[:] for f in unsure], dtype=np.float64)
            for f, yes in zip(unsure, np.asarray(inside(pos, nrm), dtype=bool).tolist()):
                if yes:
                    f.material_index = slot
                    f[layer] = mark
                    count += 1
        if count or added or cut or replaced:
            bm.normal_update()
            bm.to_mesh(me)
            me.update()
        return count
    finally:
        bm.free()


def _tangent_frame(normal):
    """(right, up) on the surface: `up` is world up projected onto it (world back for a top or bottom face)."""
    n = np.asarray(normal, dtype=np.float64)
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    up = np.array([0.0, 0.0, 1.0]) - n * n[2]
    if float(np.linalg.norm(up)) < 0.35:
        up = np.array([0.0, 1.0, 0.0]) - n * n[1]
    up = up / max(float(np.linalg.norm(up)), 1e-12)
    return np.cross(up, n), up, n


def _mean_normal(o, tree, centre_local, first, radius):
    """The direction the surface faces on average within `radius` of a point (area weighted).

    One face's own normal would tilt the whole area on a faceted mesh: on a sphere of 48 segments it is up to
    4 degrees off, which shifts the outline of a belly patch by millimetres.
    """
    polys = o.data.polygons
    seen, total = set(), Vector((0.0, 0.0, 0.0))
    for _loc, normal, index, _dist in tree.find_nearest_range(centre_local, radius):
        if index in seen or normal.dot(first) <= 0.0:
            continue
        seen.add(index)
        total += normal * (polys[index].area if index < len(polys) else 1.0)
    return total.normalized() if total.length > 1e-12 else first


def _oval(centre, normal, size, corner=None):
    """Predicate for an oval area around `centre`.  size = (width, height) on the surface, or (x, y, z) extents.

    corner = None: an oval.  A number 0 .. 1: a rectangle with upright sides, its corners rounded with that share
    of its shorter half side (0 = sharp corners, 1 = a pill).
    """
    right, up, n = _tangent_frame(normal)
    if len(size) == 3:
        s = np.abs(np.asarray(size, dtype=np.float64))
        width, height = float(np.linalg.norm(right * s)), float(np.linalg.norm(up * s))
    else:
        width, height = abs(float(size[0])), abs(float(size[1]))
    a, b = max(width / 2.0, 1e-6), max(height / 2.0, 1e-6)
    c = np.asarray(centre, dtype=np.float64)
    depth = max(a, b)

    bend = None if corner is None else min(max(float(corner), 0.0), 1.0) * min(a, b)

    def inside(points, normals):
        q = points - c
        if bend is None:
            flat = ((q @ right) / a) ** 2 + ((q @ up) / b) ** 2 < 1.0
        else:
            x, y = np.abs(q @ right), np.abs(q @ up)
            out_x, out_y = np.maximum(x - (a - bend), 0.0), np.maximum(y - (b - bend), 0.0)
            flat = (x < a) & (y < b) & (out_x ** 2 + out_y ** 2 <= bend ** 2)
        return flat & (np.abs(q @ n) < depth) & ((normals @ n) > -0.2)     # not the far side of a thin part
    return inside, a, b


def paint_region(o, material, at, radius=None, symmetry=None, size=None, report=None, fresh=True, corner=None):
    """Paint a flush colour area on the surface of `o`.  Returns the number of faces in it.

    at = a point / a side of the object (a round or oval area) or a list of points (a stripe).
    radius = radius of a round area, or half the width of a stripe.
    size = (width, height) of an oval, one number for a diameter, or (x, y, z) extents as in a blueprint.
    corner = None for an oval; 0 .. 1 for a rectangle of that size with corners rounded that much (see _oval).
    symmetry paints the mirrored area too - if it lies on this object.  A left leg has no surface where its
    mirror image would be: then report["mirror"] receives the mirrored position, for the object on the other side.
    fresh=False paints the base colour back (no area is created); report["replaced"] counts the faces of an
    older area of the same colour that the new one took the place of.
    """
    o = _bake(o)
    me = o.data
    if not len(me.polygons):
        return 0
    b = _hh.bounds(o)
    diag = max(b.size.length, 1e-6)
    tree, loc = _surface(o)
    given = _stroke_points(o, at)
    axis = _symmetry_axis(symmetry)
    shape = None
    if size is not None:
        try:
            shape = [abs(_hh._f(v, "size")) for v in size]
        except TypeError:
            radius = abs(_hh._f(size, "size")) / 2.0
        if shape is not None and len(shape) not in (2, 3):
            raise HHError(f"size must be (width, height), one number (a diameter) or (x, y, z), got {size!r}")
        if shape is not None and len(given) > 1:
            radius, shape = min(shape) / 2.0, None            # a stripe: only its width matters
    r = abs(_hh._f(radius, "radius")) if radius is not None else 0.1 * max(b.size)
    r = min(max(r, diag * 1e-4, 1e-5), diag)
    slot = _slot(me, material)
    total = 0

    def mirrored(points):
        out = [Vector(p) for p in points]
        for p in out:
            p[axis] = -p[axis]
        return out

    small = (min(shape[:2]) / 2.0 if shape is not None and len(shape) == 2 else r) if shape is not None else r
    near = max(0.5 * small, diag * 2e-3)              # how far a mirrored area may be from the surface

    if len(given) == 1:
        first = tree.find_nearest(given[0] - loc)
        hits = [first]
        if axis is not None and first[0] is not None and abs(given[0][axis]) > 0.2 * r:
            twin = mirrored([first[0] + loc])[0]      # the mirror image of where the area really is
            other = tree.find_nearest(twin - loc)
            if other[0] is not None and (other[0] + loc - twin).length <= near:
                hits.append(other)
            elif report is not None:
                report["mirror"] = mirrored(given)[0]
        for hit in hits:
            if hit[0] is None:
                continue
            spot = np.array(hit[0] + loc, dtype=np.float64)
            facing = _mean_normal(o, tree, hit[0], hit[1], 0.6 * (max(shape) / 2.0 if shape is not None else r))
            inside, a, bb = _oval(spot, facing, shape if shape is not None else (2.0 * r, 2.0 * r), corner)
            if corner is None:
                reach, edge = max(a, bb) * 1.3, _outline_edge(min(a, bb), diag)
            else:
                # the corners of a rectangle lie further out than its sides, and a corner can only be as sharp
                # as the faces it is cut into are small - in every style
                reach, edge = math.hypot(a, bb) * 1.15, max(min(a, bb) / 8.0, diag / 700.0)
            total += _cut_area(o, slot, inside, spot, reach, min(a, bb), edge, fresh=fresh, info=report)
    else:
        paths = [_follow_surface(tree, loc, given, r)[0]]
        if axis is not None and float(np.abs(paths[0][:, axis]).max()) > 0.2 * r:
            twin, moved = _follow_surface(tree, loc, mirrored(paths[0]), r)
            if moved <= max(0.5 * r, diag * 2e-3):
                paths.append(twin)
            elif report is not None:
                report["mirror"] = mirrored(given)
        for path in paths:
            lo, hi = path.min(axis=0), path.max(axis=0)
            total += _cut_area(o, slot, lambda pts, _n, path=path: _polyline_distance(pts, path) < r,
                               (lo + hi) / 2.0, float(np.linalg.norm(hi - lo)) / 2.0 + r * 1.3, r,
                               _outline_edge(r, diag, line=True), fresh=fresh, info=report,
                               distance=lambda pts, path=path: _polyline_distance(pts, path))
    if not total:
        _drop_unused_slot(o.data, material)
    _hh._reshade(o)
    return total


def inlay(part, host):
    """Turn `part`, which sits on the surface of `host`, into a flush colour area of that surface.

    The area is the footprint of the part on the host: wherever the part covers the surface (seen along the
    surface normal) the host takes the part's colour.  The part itself is removed.  Returns the face count.
    """
    part = _hh._ensure_mesh(part)
    host = _bake(host)
    if part == host:
        raise HHError("inlay(): the part and the object it lies on are the same object.")
    if not len(part.data.polygons) or not len(host.data.polygons):
        raise HHError("inlay(): both objects need faces.")
    _hh._sync()
    world = _hh._coords(part)
    polygons = [tuple(p.vertices) for p in part.data.polygons]
    try:
        cover = BVHTree.FromPolygons(world.tolist(), polygons)
    except Exception:
        raise HHError(f"inlay(): could not read the shape of '{part.name}'.") from None
    lo, hi = world.min(axis=0), world.max(axis=0)
    centre = (lo + hi) / 2.0
    extent = hi - lo
    reach = float(extent.max())
    back = 0.03 * reach

    def inside(points, normals):
        out = np.zeros(len(points), dtype=bool)
        for i in range(len(points)):
            n = Vector(normals[i])
            if n.length_squared < 1e-14:
                continue
            n.normalize()
            out[i] = cover.ray_cast(Vector(points[i]) - n * back, n, reach + back)[0] is not None
        return out

    material = next((m for m in part.data.materials if m is not None), None) or _hh.material_default()
    footprint = float(np.sort(extent)[1]) / 2.0            # half the smaller of the two large dimensions
    diag = max(_hh.bounds(host).size.length, 1e-6)
    count = _cut_area(host, _slot(host.data, material), inside, centre, float(np.linalg.norm(extent)) / 2.0 * 1.15,
                      max(footprint, 1e-5), _outline_edge(max(footprint, 1e-5), diag))
    if not count:
        _drop_unused_slot(host.data, material)
        raise HHError(f"inlay(): '{part.name}' does not cover any of the surface of '{host.name}'. It has to sit on "
                      "(or be sunk into) that surface. To paint an area directly use "
                      "hh.patch(obj, color, at=(x, y, z), size=(width, height)).")
    _hh._reshade(host)
    return count


# --------------------------------------------------------------------------- colours across a remesh

def snapshot_colours(o):
    """Remember which colour sits where on a mesh object, to put it back after its topology was rebuilt."""
    me = o.data
    snap = {"materials": list(me.materials), "tree": None, "face_material": None, "kd": None, "vertex_colour": None}
    if not len(me.polygons):
        return snap
    if len({m.name for m in me.materials if m is not None}) > 1:
        _hh._sync()
        indices = np.empty(len(me.polygons), dtype=np.int32)
        me.polygons.foreach_get("material_index", indices)
        snap["tree"] = BVHTree.FromObject(o, bpy.context.evaluated_depsgraph_get())
        snap["face_material"] = indices
    attr = me.color_attributes.get("hh_gradient")
    if attr is not None and attr.domain == "CORNER" and len(me.loops):
        nl, nv = len(me.loops), len(me.vertices)
        colour = np.empty(nl * 4, dtype=np.float32)
        attr.data.foreach_get("color", colour)
        colour = colour.reshape(-1, 4).astype(np.float64)
        corner = np.empty(nl, dtype=np.int32)
        me.loops.foreach_get("vertex_index", corner)
        count = np.maximum(np.bincount(corner, minlength=nv), 1)[:, None]
        mean = np.stack([np.bincount(corner, weights=colour[:, k], minlength=nv) for k in range(4)], axis=1) / count
        co = np.empty(nv * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        kd = KDTree(nv)
        for i, p in enumerate(co.reshape(-1, 3).tolist()):
            kd.insert(p, i)
        kd.balance()
        snap["kd"], snap["vertex_colour"] = kd, mean
    return snap


def restore_colours(o, snap):
    """Give every face of the rebuilt mesh the material of the nearest original face (and gradients likewise)."""
    me = o.data
    me.materials.clear()
    for m in snap["materials"]:
        me.materials.append(m)
    n = len(me.polygons)
    if snap["tree"] is not None and n:
        centres = np.empty(n * 3, dtype=np.float32)
        me.polygons.foreach_get("center", centres)
        find, source = snap["tree"].find_nearest, snap["face_material"]
        out = np.zeros(n, dtype=np.int32)
        for i, c in enumerate(centres.reshape(-1, 3).tolist()):
            hit = find(c)
            if hit[2] is not None and hit[2] < len(source):
                out[i] = source[hit[2]]
        me.polygons.foreach_set("material_index", out)
        me.update()
        _relax_borders(o)
    if snap["kd"] is not None and len(me.loops):
        nv = len(me.vertices)
        co = np.empty(nv * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        find, source = snap["kd"].find, snap["vertex_colour"]
        per_vertex = np.ones((nv, 4), dtype=np.float32)
        for i, p in enumerate(co.reshape(-1, 3).tolist()):
            per_vertex[i] = source[find(p)[1]]
        corner = np.empty(len(me.loops), dtype=np.int32)
        me.loops.foreach_get("vertex_index", corner)
        attr = me.color_attributes.get("hh_gradient")
        if attr is not None and (attr.domain != "CORNER" or attr.data_type != "BYTE_COLOR"):
            me.color_attributes.remove(attr)
            attr = None
        if attr is None:
            attr = me.color_attributes.new("hh_gradient", "BYTE_COLOR", "CORNER")
        attr.data.foreach_set("color", per_vertex[corner].ravel())
        try:
            me.color_attributes.active_color = attr
            me.color_attributes.render_color_index = list(me.color_attributes).index(attr)
        except Exception:
            pass
    me.update()
