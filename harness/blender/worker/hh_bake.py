"""Bake the finished model into texture maps and export it with them (runs inside Blender).

The model is built from plain materials, flush colour areas and procedural finishes.  A glTF file can carry none
of the latter: what a viewer or a game engine understands is images laid over the surface.  So the model gets one
UV atlas and three maps of the chosen size (up to 8192 x 8192):

    base colour   colours, colour areas, gradients, generated textures and the colour variation of the finishes
    normal        the relief of the finishes and of generated textures (only when there is any)
    ORM           ambient occlusion (R), roughness (G), metallic (B) - the layout glTF expects

The atlas has room for a limited number of islands: every island needs a strip of free texels around it. Fur, hair
and chain mail are thousands of small pieces, and the unwrapping cuts each of them into several islands - see
unwrap() for what is done about that, and what it costs.

Everything here changes the scene for good (real meshes, applied transforms, baked materials): the caller keeps
a copy of the scene and puts it back afterwards.
"""
from __future__ import annotations

import hashlib
import math
import os
import shutil
import time

import bpy
import numpy as np

import hh
import hh_export
import hh_finish
import hh_render
import hh_texture

P = "HHB_"                       # nodes and images made here
SIZES = (1024, 2048, 4096, 8192)
# A normal map is baked when at least RELIEF_SHARE of the surface tilts by more than RELIEF_TILT (in the units of
# the map, where 0.5 is a full right angle; 0.016 is about one degree). Measured on finished models: smooth plastic
# tilts nowhere that much, leather, fabric, wood, fur and stone on a third to four fifths of their surface.
RELIEF_TILT, RELIEF_SHARE = 0.016, 0.002
GLTF_OUTPUT = "glTF Material Output"       # the node group the glTF exporter reads the occlusion map from

# The UV layout - see unwrap(). Measured on a character with fur trims, hair and chain mail (165 objects, 4.5 million
# triangles, 39 m2 of surface, 147,000 islands), baked at 8192 px:
#   the gap of 0.002 that small models get      nothing: the islands shrink to points, the maps come out black
#   a gap of 0.0005                              420 texels per metre
#   the small plain pieces flat, at half the
#   density, and the gap that then fits          580 texels per metre on the body, the face, the armour
GAP = 0.002                 # between islands, as a share of the texture - and never less than 4 texels
LOAD = 0.1                  # the gap times the square root of the number of islands: what part of a row of islands
#                             is gap. Up to here the islands lose little; at 0.2 they have lost half their size, from
#                             0.5 on no size is left for them at all
MIN_GAP = 2.0               # texels: less, and the colours of neighbours run into each other at the seams
FLAT_ISLANDS = 3            # a small piece is laid out flat when the unwrapping cut it into at least this many
FLAT_DENSITY = 0.5          # ... and gets this share of the texels per metre that the rest of the model gets
STEEP = 0.2                 # a face stands on edge to the side a piece is flattened from: the cosine of its angle to it
FLAT_STEEP = 0.3            # ... and a piece with more of its surface on edge than this is not laid out flat
SHOWN_DENSITY = 2.0         # a small piece that shows something (several colours, a picture) gets so many times the
SHOWN_SHARE = 0.1           # texels per metre - as long as that takes no more than this share of the texture
THIN = 2.0                  # texels: an island narrower than this can lie between the centres of the texels
SPACE = 0.001               # metres between the islands as the unwrapping leaves them. Without it they touch, and
#                             the rounding of their coordinates makes neighbours reach into each other by a
#                             ten-millionth of the layout: then _apart() finds faces that lie on each other everywhere
APART = 2.0                 # a part that is cut off its island is moved this far (the layout is 1 wide): see _apart()
APART_MOST = 0.25           # ... unless more of the surface than this lies on itself: then it is not a few overhangs
POOR_COVER = 0.05           # a layout that covers less of the texture than this is packed again with a smaller gap
NO_COVER = 0.002            # ... and one that covers less than this is no layout: nothing could be baked on it
WRITTEN = 0.25              # of the texels that faces lie on, a bake has to fill this share at least
VIEWER_DETAIL = 300.0       # texels per metre: a copy for the browser that shows less gets maps of twice the size,
VIEWER_MAX = 4096           # ... up to this


# --------------------------------------------------------------------------- preparing the meshes

def _select(objs, active=None):
    vl = bpy.context.view_layer
    for o in vl.objects:
        try:
            o.select_set(False)
        except Exception:
            pass
    for o in objs:
        try:
            o.hide_set(False)
        except Exception:
            pass
        o.hide_select = False
        o.select_set(True)
    vl.objects.active = active or (objs[0] if objs else None)


def _real_meshes():
    """The model as plain meshes with nothing pending: no modifiers, no shared data, rotation and scale applied."""
    names = [o.name for o in hh._model_objects()]
    objs = []
    for name in names:
        o = bpy.data.objects.get(name)
        if o is None:
            continue
        try:
            o = hh._ensure_mesh(o)
        except hh.HHError:
            continue
        if not len(o.data.polygons):
            continue
        if not len(o.data.materials):
            o.data.materials.append(hh.material_default())
        for i, m in enumerate(o.data.materials):
            if m is None:
                o.data.materials[i] = hh.material_default()
        objs.append(o)
    return objs


def _apply_transforms(objs):
    """Unwrapping measures faces in the mesh's own space: with the scale applied all parts get the same texel size."""
    _select(objs)
    try:
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    except Exception:
        pass


def _surface(objs):
    """World-space surface area of the model."""
    total = 0.0
    for o in objs:
        me = o.data
        area = np.empty(len(me.polygons), dtype=np.float32)
        me.polygons.foreach_get("area", area)
        total += float(area.sum())
    return total


def _uv_cover(objs):
    """The share of the texture that faces lie on (0 .. 1)."""
    total = 0.0
    for o in objs:
        me = o.data
        layer = me.uv_layers.active
        if layer is None or not len(me.loops):
            continue
        uv = np.empty(len(me.loops) * 2, dtype=np.float32)
        layer.data.foreach_get("uv", uv)
        uv = uv.reshape(-1, 2).astype(np.float64)
        me.calc_loop_triangles()
        tri = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
        me.loop_triangles.foreach_get("loops", tri)
        a, b, c = (uv[tri.reshape(-1, 3)[:, i]] for i in range(3))
        total += float(np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])).sum() / 2)
    return total


def _uv(me):
    """The UV of every corner of a mesh, (corners, 2)."""
    uv = np.empty(len(me.loops) * 2, dtype=np.float32)
    me.uv_layers.active.data.foreach_get("uv", uv)
    return uv.reshape(-1, 2)


def _set_uv(me, uv):
    me.uv_layers.active.data.foreach_set("uv", np.ascontiguousarray(uv, dtype=np.float32).ravel())
    me.update()


def _groups(count, a, b):
    """The group of each of `count` things, when a[i] and b[i] belong together: the smallest number in the group."""
    lab = np.arange(count, dtype=np.int64)
    if not len(a):
        return lab
    ends = np.concatenate([a, b]).astype(np.int64)
    order = np.argsort(ends, kind="stable")
    ends = ends[order]
    first = np.flatnonzero(np.concatenate([[True], ends[1:] != ends[:-1]]))
    things = ends[first]
    for _ in range(100000):
        low = np.minimum(lab[a], lab[b])
        new = lab.copy()
        new[things] = np.minimum(new[things], np.minimum.reduceat(np.concatenate([low, low])[order], first))
        for _hop in range(8):                              # a group's number travels the whole way in a few rounds
            new = new[new]
        if np.array_equal(new, lab):
            break
        lab = new
    return lab


def _numbered(lab):
    """Groups numbered 0, 1, 2 ... and how many there are."""
    if not len(lab):
        return np.zeros(0, dtype=np.int64), 0
    _, number = np.unique(lab, return_inverse=True)
    number = number.reshape(-1).astype(np.int64)
    return number, int(number.max()) + 1


def _largest(group, value, groups):
    """The largest value in each of `groups` groups (0 for a group without any)."""
    out = np.zeros(groups)
    if len(group):
        order = np.argsort(group, kind="stable")
        sorted_group = group[order]
        first = np.flatnonzero(np.concatenate([[True], sorted_group[1:] != sorted_group[:-1]]))
        out[sorted_group[first]] = np.maximum.reduceat(value[order], first)
    return out


def _extent(group, value, groups):
    """The smallest and the largest value in each of `groups` groups (inf and -inf for a group without any)."""
    low = np.full(groups, np.inf)
    high = np.full(groups, -np.inf)
    if len(group):
        order = np.argsort(group, kind="stable")
        sorted_group = group[order]
        first = np.flatnonzero(np.concatenate([[True], sorted_group[1:] != sorted_group[:-1]]))
        low[sorted_group[first]] = np.minimum.reduceat(value[order], first)
        high[sorted_group[first]] = np.maximum.reduceat(value[order], first)
    return low, high


_SEEN = {}                  # the name of a mesh -> (what it and its UVs were, its islands, how many): see _islands()


def _polygons(me):
    """The first corner and the number of corners of every face."""
    start = np.empty(len(me.polygons), dtype=np.int32)
    total = np.empty(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get("loop_start", start)
    me.polygons.foreach_get("loop_total", total)
    return start.astype(np.int64), total.astype(np.int64)


def _corner_vertices(me):
    vert = np.empty(len(me.loops), dtype=np.int32)
    me.loops.foreach_get("vertex_index", vert)
    return vert.astype(np.int64)


def _islands(me):
    """The UV island of every corner of a mesh (numbered from 0) and how many islands there are.

    The corners of a vertex that carry the same UV are one point of the layout; the sides of a face tie its points
    together; what hangs together is an island.

    On a mesh of a million faces this takes seconds, and the layout is asked several times while it stands still:
    the answer is kept for as long as the mesh and its UVs are the same, bit for bit (_SEEN). Nobody may write
    into what this returns."""
    n = len(me.loops)
    if not n or not len(me.polygons):
        return np.zeros(n, dtype=np.int64), 0
    uv = np.ascontiguousarray(_uv(me))
    vert = _corner_vertices(me)
    start, total = _polygons(me)
    mark = hashlib.blake2b(digest_size=16)
    for part in (uv, vert, start, total):
        mark.update(np.ascontiguousarray(part))
    mark = (n, mark.digest())
    seen = _SEEN.get(me.name)
    if seen is not None and seen[0] == mark:
        return seen[1], seen[2]
    bits = uv.view(np.uint32).reshape(-1, 2).astype(np.uint64)
    place, _ = _numbered((bits[:, 0] << np.uint64(32)) | bits[:, 1])
    point, points = _numbered((vert.astype(np.uint64) << np.uint64(32)) | place.astype(np.uint64))
    after = np.arange(1, n + 1, dtype=np.int64)
    after[start + total - 1] = start                       # the corner that follows each corner around its face
    island, count = _numbered(_groups(points, point, point[after])[point])
    _SEEN[me.name] = (mark, island, count)
    return island, count


def _apart(objs):
    """Cut the islands where they lie on themselves; returns how many parts were cut off.

    The unwrapping lays a group of faces out as they are seen from one side. Where the surface hangs over itself
    there - a brow over an eye socket, the rim of a nostril, a fold of cloth - two parts of one island lie on the
    same texels, and both show what the bake wrote there last: a patch of the wrong colour on the model. Every part
    that lies on another is taken out of its island: moved out of the layout as it is, it hangs together with
    nothing but itself, and the packing gives it a place of its own.

    Not cut: a surface that winds over itself in one piece, like a spiral ramp of two turns. All of it lies on
    itself, there is no part to take out, and it stays as it was."""
    def find():
        bpy.ops.mesh.select_all(action="DESELECT")
        bpy.ops.uv.select_overlap()

    try:
        _edit(objs, find)
    except Exception:                                      # the check is not to be had: the layout stays as it is
        return 0
    found, whole, lying = [], 0.0, 0.0
    for o in objs:
        me = o.data
        hit = np.zeros(len(me.polygons), dtype=bool)
        me.polygons.foreach_get("select", hit)
        area = np.empty(len(me.polygons), dtype=np.float32)
        me.polygons.foreach_get("area", area)
        whole += float(area.sum())
        if hit.any():
            lying += float(area[hit].sum())
            found.append((me, hit))
    if not found or lying > APART_MOST * whole:
        return 0
    parts = 0
    for me, hit in found:
        before = _islands(me)[1]
        _start, total = _polygons(me)
        uv = _uv(me).copy()
        uv[np.repeat(hit, total), 0] += APART
        _set_uv(me, uv)
        parts += _islands(me)[1] - before
    return parts


def _pieces(me):
    """The connected piece of every vertex of a mesh (numbered from 0) and how many pieces there are."""
    ends = np.empty(len(me.edges) * 2, dtype=np.int32)
    me.edges.foreach_get("vertices", ends)
    ends = ends.reshape(-1, 2).astype(np.int64)
    return _numbered(_groups(len(me.vertices), ends[:, 0], ends[:, 1]))


def _pictured(mat):
    """Does a material show a picture - a generated texture, or any other image?"""
    if mat is None:
        return False
    if hh_texture.of(mat):
        return True
    tree = getattr(mat, "node_tree", None)
    return tree is not None and any(n.type == "TEX_IMAGE" for n in tree.nodes)


def _plain(me, of_face, pieces):
    """Which pieces of a mesh are of one plain colour: one material on all their faces, and no picture on it.

    An eye with its iris and pupil, a badge, a strap of patterned leather: there the texels carry what is to be
    seen. On a tuft of fur they carry one colour."""
    slot = np.empty(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get("material_index", slot)
    count = len(me.materials)
    slot = np.clip(slot.astype(np.int64), 0, count)        # a slot beyond the list: no material
    colours = np.bincount(np.unique((of_face << np.int64(32)) | slot) >> np.int64(32), minlength=pieces)
    pictured = np.array([_pictured(m) for m in me.materials] + [False], dtype=np.float64)
    return (colours == 1) & (np.bincount(of_face, weights=pictured[slot], minlength=pieces) == 0)


def _flatten(me, limit):
    """Lay the small pieces of a mesh out flat. Returns {"corners": which corners were laid out anew, "pieces": how
    many pieces that is, "saved": the islands fewer, "area": their surface, "shown": the corners of the small pieces
    that were left alone because they show something, "shown_area": their surface}.

    A tuft of fur, a ring of mail, a rivet: the unwrapping cuts such a piece wherever its faces turn by more than its
    angle, into eight islands and more - each with its strip of free texels around it, which is most of what it
    takes. Seen from the side it is flattest from, the piece is two islands: its front and its back. Its faces
    lose texels where they turn away from that side, so this is only done where nothing is lost with them: to a
    piece of one plain colour (_plain), and not to one with much of its surface on edge to that side - a brick seen
    from above has its four walls there, and they would get no texels at all.

    limit: the surface area below which a piece counts as small."""
    none = {"corners": None, "pieces": 0, "saved": 0, "area": 0.0, "shown": None, "shown_area": 0.0}
    faces = len(me.polygons)
    if not faces or not len(me.vertices):
        return none
    piece, pieces = _pieces(me)
    vert = _corner_vertices(me)
    start, total = _polygons(me)
    of_face = piece[vert[start]]                           # the piece of every face
    area = np.empty(faces, dtype=np.float32)
    me.polygons.foreach_get("area", area)
    area = area.astype(np.float64)
    size = np.bincount(of_face, weights=area, minlength=pieces)
    island, _count = _islands(me)
    pairs = np.unique((of_face << np.int64(32)) | island[start])
    cut = np.bincount(pairs >> np.int64(32), minlength=pieces)        # islands in each piece
    small = (size < limit) & (size > 0)
    if not small.any():
        return none
    plain = _plain(me, of_face, pieces)
    corner_piece = piece[vert]
    found = dict(none)
    shown = small & ~plain
    if shown.any():
        found.update(shown=shown[corner_piece], shown_area=float(size[shown].sum()))
    small &= plain & (cut >= FLAT_ISLANDS)
    if not small.any():
        return found
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3).astype(np.float64)
    members = np.bincount(piece, minlength=pieces).astype(np.float64)
    middle = np.stack([np.bincount(piece, weights=co[:, i], minlength=pieces) for i in range(3)], axis=1) / members[:, None]
    off = co - middle[piece]
    spread = np.zeros((pieces, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            spread[:, i, j] = spread[:, j, i] = np.bincount(piece, weights=off[:, i] * off[:, j], minlength=pieces)
    _, axes = np.linalg.eigh(spread)                       # per piece, ascending: the side it is flattest from first
    # the three axes of a piece turn left or right as it happens; seen from the flat side, they have to turn one way
    turn = np.sign((np.cross(axes[:, :, 2], axes[:, :, 1]) * axes[:, :, 0]).sum(axis=1))
    turn[turn == 0] = 1.0
    across = (off * axes[piece, :, 2]).sum(axis=1) * turn[piece]
    along = (off * axes[piece, :, 1]).sum(axis=1)
    reach = _largest(piece, np.abs(across), pieces)
    normal = np.empty(faces * 3, dtype=np.float32)
    me.polygons.foreach_get("normal", normal)
    facing = (normal.reshape(-1, 3) * axes[of_face, :, 0]).sum(axis=1)     # 1: the face looks straight at that side
    on_edge = np.bincount(of_face, weights=area * (np.abs(facing) < STEEP), minlength=pieces)
    small &= on_edge <= FLAT_STEEP * size
    if not small.any():
        return found
    back = np.repeat(facing < 0, total)                    # per corner: its face looks away from that side
    flat = np.stack([across[vert], along[vert]], axis=1)
    # the back is seen from behind - mirrored, so that it is not a mirror image in the texture - and lies beside the front
    flat[back, 0] = 3.0 * reach[corner_piece[back]] + 1e-4 - flat[back, 0]
    corners = small[corner_piece]
    if not np.isfinite(flat[corners]).all():
        return found
    uv = _uv(me).copy()
    uv[corners] = flat[corners]
    _set_uv(me, uv)
    found.update(corners=corners, pieces=int(small.sum()), saved=int(cut[small].sum()) - 2 * int(small.sum()),
                 area=float(size[small].sum()))
    return found


def _edit(objs, work):
    """Call work() with all faces of the objects selected in edit mode."""
    _select(objs)
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        bpy.ops.mesh.reveal(select=False)
        bpy.ops.mesh.select_all(action="SELECT")
        work()
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")


def _pack(gap):
    try:
        hh_export._call(bpy.ops.uv.pack_islands, rotate=True, margin=gap, margin_method="FRACTION",
                        shape_method="AABB")
    except (TypeError, RuntimeError):
        bpy.ops.uv.pack_islands(margin=gap)


def _seat(objs, size):
    """Move the islands that are narrower than a texel onto the centres of texels; returns how many were moved.

    A texel belongs to the face that its centre lies in. The unwrapping leaves slivers - islands a face or two wide,
    thousands of them on a sculpted head - and the flat strands of fur are hardly wider. Such an island can lie
    between the centres: no texel is its own, and on the model it is a black speck or a black hairline. Moved by
    less than a texel, so that the middle of its largest face is the centre of a texel, it gets one - and the margin
    of the bake carries that colour over the rest of it."""
    moved = 0
    for o in objs:
        me = o.data
        if not len(me.loops) or not len(me.polygons):
            continue
        island, count = _islands(me)
        at = _uv(me).astype(np.float64) * float(size)      # in texels
        left, right = _extent(island, at[:, 0], count)
        low, high = _extent(island, at[:, 1], count)
        thin = np.stack([right - left < THIN, high - low < THIN], axis=1)
        if not thin.any():
            continue
        me.calc_loop_triangles()
        tri = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
        me.loop_triangles.foreach_get("loops", tri)
        tri = tri.reshape(-1, 3).astype(np.int64)
        if not len(tri):
            continue
        a, b, c = (at[tri[:, i]] for i in range(3))
        area = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))
        of_tri = island[tri[:, 0]]
        order = np.lexsort((area, of_tri))                 # by island, the largest face of each last
        last = order[np.flatnonzero(np.concatenate([of_tri[order][1:] != of_tri[order][:-1], [True]]))]
        middle = np.full((count, 2), np.nan)
        middle[of_tri[last]] = ((a + b + c) / 3.0)[last]
        shift = np.where(thin & np.isfinite(middle), np.floor(middle) + 0.5 - middle, 0.0)
        shift[np.abs(shift) < 1e-3] = 0.0                  # it lies there already
        if not shift.any():
            continue
        _set_uv(me, (at + shift[island]) / float(size))
        moved += int(shift.any(axis=1).sum())
    return moved


def _fits(objs):
    """Whether the layout lies on the texture: a gap that leaves no room throws the islands beyond its edge."""
    for o in objs:
        if not len(o.data.loops):
            continue
        uv = _uv(o.data)
        if not np.isfinite(uv).all() or float(uv.min()) < -0.001 or float(uv.max()) > 1.001:
            return False
    return True


def unwrap(objs, size, info=None):
    """Give all objects one shared UV atlas: every face has its own place, at the same scale everywhere.
    Returns the gap between the islands (as a share of the texture).

    Every island has that gap around it, for its colours to bleed into. A model of thousands of islands - fur, hair,
    mail - has no room for them: with 147,000 islands and the usual gap, the gaps alone are wider than the texture,
    the packing gives the islands no size at all, and every map comes out black. So the islands are counted. When
    there are too many of them, the small pieces of one plain colour are laid out flat, as two islands each and at
    half the texels per metre (their detail is their shape; the texels they leave go to the large surfaces, and
    first to the small pieces that show something - an eye, a badge - which get twice the texels per metre), and the
    gap gets as narrow as the number of islands asks for. Then the result is looked at: a layout that does not lie on the
    texture, or covers next to nothing of it, is packed again with half the gap - and when nothing helps, this
    fails, because a bake on it would be a black model.

    info: a dict that gets what was done - "islands", "apart" (parts of islands that lay on another part and were
          made islands of their own: _apart), "flat" (pieces laid out flat), "gap", "cover", "seated" (islands
          narrower than a texel that were moved onto one: _seat), "more" (how many times the texels per metre the
          small pieces that show something got)."""
    for o in objs:
        me = o.data
        for layer in list(me.uv_layers):
            me.uv_layers.remove(layer)
        me.uv_layers.new(name="UVMap")
    _SEEN.clear()
    ts = bpy.context.scene.tool_settings
    sync = ts.use_uv_select_sync
    ts.use_uv_select_sync = True                     # "all faces selected" then also means "all UVs selected"
    wanted = max(GAP, 4.0 / float(size))             # between islands: room for the colours to bleed into
    try:
        _edit(objs, lambda: hh_export._call(bpy.ops.uv.smart_project, angle_limit=math.radians(66.0), island_margin=SPACE,
                                            margin_method="ADD", area_weight=0.0, correct_aspect=True,
                                            scale_to_bounds=False))
        apart = _apart(objs)
        islands = count = sum(_islands(o.data)[1] for o in objs)
        flat, shown, pieces, more = {}, {}, 0, 1.0
        if wanted * math.sqrt(count) > LOAD:
            surface = _surface(objs)
            limit = surface / max(1024.0, (float(size) / 128.0) ** 2)          # what gets less than about 64 x 64 texels
            shared, shown_area = surface, 0.0                                  # the surface the texels are shared out to
            for o in objs:
                done = _flatten(o.data, limit)
                if done["corners"] is not None:
                    flat[o.name] = done["corners"]
                    pieces += done["pieces"]
                    count -= done["saved"]
                    shared -= done["area"] * (1.0 - FLAT_DENSITY ** 2)
                if done["shown"] is not None:
                    shown[o.name] = done["shown"]
                    shown_area += done["shown_area"]
            if shown_area > 0.0:
                # what the plain little pieces give up goes first to the little pieces with something on them
                more = math.sqrt(1.0 + min(SHOWN_DENSITY ** 2 - 1.0, SHOWN_SHARE * shared / shown_area))
        gap = min(wanted, max(LOAD / math.sqrt(max(count, 1)), MIN_GAP / float(size)))

        def same_scale():
            try:
                bpy.ops.uv.average_islands_scale()
            except Exception:
                pass

        _edit(objs, same_scale)
        before = {}
        for o in objs:
            uv = _uv(o.data).copy()
            if o.name in flat:
                uv[flat[o.name]] *= FLAT_DENSITY
            if o.name in shown:
                uv[shown[o.name]] *= more
            if o.name in flat or o.name in shown:
                _set_uv(o.data, uv)
            before[o.name] = uv
        best = None                                  # (cover, gap, the layout)
        for _ in range(5):
            _edit(objs, lambda: _pack(gap))
            cover = _uv_cover(objs) if _fits(objs) else 0.0
            if best is None or cover > best[0]:
                best = (cover, gap, None if cover >= POOR_COVER else {o.name: _uv(o.data).copy() for o in objs})
            if cover >= POOR_COVER or gap <= 0.0:
                break
            gap = gap / 2.0 if gap * float(size) > 0.5 else 0.0
            for o in objs:
                _set_uv(o.data, before[o.name])
        cover, gap, layout = best
        if cover < NO_COVER:
            raise RuntimeError(f"no UV layout could be made for the texture maps: the model has {islands:,} islands, "
                               f"and they cover {cover:.2%} of the texture")
        if layout is not None:                       # a poor layout, and not the last one tried: put it back
            for o in objs:
                _set_uv(o.data, layout[o.name])
        seated = _seat(objs, size)
    finally:
        _SEEN.clear()                                # on a large model that is hundreds of megabytes
        if bpy.context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        ts.use_uv_select_sync = sync
    if info is not None:
        info.update(islands=int(islands), apart=int(apart), flat=int(pieces), gap=float(gap), cover=float(cover),
                    seated=int(seated), more=float(more) if shown else 1.0)
    return gap


def _proxy(objs):
    """One joined copy of the model to bake on. A bake pass then runs once instead of once for every object -
    with 60 objects at 8192 px that is ten seconds a pass instead of eight minutes."""
    copies = []
    for o in objs:
        c = o.copy()
        c.data = o.data.copy()
        bpy.context.scene.collection.objects.link(c)
        copies.append(c)
    _select(copies)
    if len(copies) > 1:
        bpy.ops.object.join()
    proxy = bpy.context.view_layer.objects.active
    proxy.name = hh.HARNESS_PREFIX + "bake_proxy"          # the prefix keeps it out of everything that lists the model
    return proxy


# --------------------------------------------------------------------------- materials while baking

def _socket(node, *names):
    for name in names:
        s = node.inputs.get(name)
        if s is not None:
            return s
    return None


class _Rig:
    """The nodes that send one property of a material into the image being baked."""

    def __init__(self, mat):
        self.mat = mat
        try:
            mat.use_nodes = True
        except Exception:
            pass
        self.nt = nt = mat.node_tree
        self.bsdf = hh._principled(mat)
        self.out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None) \
            or next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
        if self.out is None:
            self.out = nt.nodes.new("ShaderNodeOutputMaterial")
        surf = self.out.inputs["Surface"]
        self.shader = surf.links[0].from_socket if surf.is_linked else self.bsdf.outputs[0]
        self.emit = self._new("ShaderNodeEmission", "emit")
        self.emit.inputs["Strength"].default_value = 1.0
        self.orm = self._new("ShaderNodeCombineColor", "orm")
        self.ao = self._new("ShaderNodeTexImage", "ao")
        self.target = self._new("ShaderNodeTexImage", "target")

    def _new(self, kind, label):
        n = self.nt.nodes.new(kind)
        n.name = P + label
        return n

    def _feed(self, sock, into):
        """What goes into a BSDF input now goes into `into`."""
        for link in list(into.links):
            self.nt.links.remove(link)
        if sock is None:
            return
        if sock.is_linked:
            self.nt.links.new(sock.links[0].from_socket, into)
        else:
            value = sock.default_value
            into.default_value = tuple(value) if hasattr(value, "__len__") else float(value)

    def aim(self, image):
        self.target.image = image
        for n in self.nt.nodes:
            n.select = False
        self.target.select = True
        self.nt.nodes.active = self.target

    def colour(self):
        self._feed(self.bsdf.inputs["Base Color"], self.emit.inputs["Color"])
        self.nt.links.new(self.emit.outputs[0], self.out.inputs["Surface"])

    def packed(self, ao_image):
        """Occlusion, roughness and metallic as the red, green and blue of one map."""
        red = self.orm.inputs["Red"]
        for link in list(red.links):
            self.nt.links.remove(link)
        if ao_image is not None:
            self.ao.image = ao_image
            self.nt.links.new(self.ao.outputs["Color"], red)
        else:
            red.default_value = 1.0
        self._feed(self.bsdf.inputs["Roughness"], self.orm.inputs["Green"])
        self._feed(self.bsdf.inputs["Metallic"], self.orm.inputs["Blue"])
        for link in list(self.emit.inputs["Color"].links):
            self.nt.links.remove(link)
        self.nt.links.new(self.orm.outputs[0], self.emit.inputs["Color"])
        self.nt.links.new(self.emit.outputs[0], self.out.inputs["Surface"])

    def shaded(self):
        self.nt.links.new(self.shader, self.out.inputs["Surface"])


def _image(name, size, data, white=False):
    """A new image to bake into: black, or white all over."""
    old = bpy.data.images.get(name)
    if old is not None:
        bpy.data.images.remove(old)
    img = bpy.data.images.new(name, size, size, alpha=False, float_buffer=False, is_data=data)
    if white:
        img.generated_color = (1.0, 1.0, 1.0, 1.0)
    if data:
        try:
            img.colorspace_settings.name = "Non-Color"
        except Exception:
            pass
    return img


def _bake(kind, margin, clear=True, **extra):
    """One bake pass. When the graphics card gives up - too little memory for an 8K map, a driver hiccup - the pass
    is done again on the processor: slower, but it gets done.

    clear: begin with a black image; False keeps what the image holds where no face lies."""
    scene = bpy.context.scene
    options = dict(type=kind, use_clear=bool(clear), margin=int(margin), margin_type="EXTEND",
                   use_selected_to_active=False, target="IMAGE_TEXTURES", **extra)
    try:
        hh_export._call(bpy.ops.object.bake, **options)
    except RuntimeError:
        if scene.cycles.device != "GPU":
            raise
        scene.cycles.device = "CPU"
        hh_export._call(bpy.ops.object.bake, **options)


def _written(img):
    """The share of a baked map that holds anything. A bake fills the texels that faces lie on and the gap around
    them; a map that stayed black there is not a dark model, it is a bake that did nothing."""
    width, height = img.size
    px = np.empty(width * height * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    step = max(1, width // 1024)
    return float((px.reshape(height, width, 4)[::step, ::step, :3].max(axis=2) > 0.5 / 255.0).mean())


def _relief_shows(rigs, scene):
    """Whether the relief of the finishes is strong enough to be seen in the shading: a quick small bake, measured.

    The bumps of smooth materials - plastic, glazed ceramic - are a few hundredths of a millimetre. A normal map of
    them is megabytes of flat blue, takes as long to bake as the other maps, and costs every vertex of the exported
    model a tangent. Without it the model is smaller and looks the same."""
    side = 1024
    probe = _image(P + "probe", side, True)
    try:
        for rig in rigs:
            rig.shaded()
            rig.aim(probe)
        scene.cycles.samples = 1
        _bake("NORMAL", 0, normal_space="TANGENT")
        px = np.empty(side * side * 4, dtype=np.float32)
        probe.pixels.foreach_get(px)
        px = px.reshape(-1, 4)
        covered = px[:, :3].sum(axis=1) > 0.05               # where no face lies the map stays black
        if not covered.any():
            return False
        tilt = np.abs(px[covered, :2] - 0.5).max(axis=1)
        return float((tilt > RELIEF_TILT).mean()) >= RELIEF_SHARE
    except Exception:
        return True                                           # no measurement: bake the map
    finally:
        bpy.data.images.remove(probe)


# --------------------------------------------------------------------------- the baked materials

def _signature(mat):
    """What a baked material must still carry as plain numbers: see-through, glass, glow, the sheen of fibres."""
    bsdf = hh._principled(mat)

    def value(*names, default=0.0):
        s = _socket(bsdf, *names)
        return round(float(s.default_value), 3) if s is not None and not s.is_linked else default

    alpha = value("Alpha", default=1.0)
    glass = value("Transmission Weight", "Transmission")
    strength = value("Emission Strength")
    ec = _socket(bsdf, "Emission Color", "Emission")
    glow = tuple(round(float(c), 3) for c in tuple(ec.default_value)[:3]) if ec is not None and not ec.is_linked else (0, 0, 0)
    if strength <= 0 or max(glow) <= 0.001:
        strength, glow = 0.0, (0.0, 0.0, 0.0)
    sheen = round(value("Sheen Weight", "Sheen"), 1)          # coarse: fur and cloth, not one material per shade
    return alpha, glass, strength, glow, sheen


def _gltf_output():
    group = bpy.data.node_groups.get(GLTF_OUTPUT)
    if group is None:
        group = bpy.data.node_groups.new(GLTF_OUTPUT, "ShaderNodeTree")
        group.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    return group


def _baked_material(index, sig, base, orm, normal, like):
    alpha, glass, strength, glow, sheen = sig
    mat = bpy.data.materials.new("HH_Baked" if index == 0 else f"HH_Baked_{index}")
    bsdf = hh._principled(mat)
    nt = mat.node_tree

    def image(img, x, y):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = img
        n.location = (x, y)
        return n

    nt.links.new(image(base, -700, 300).outputs["Color"], bsdf.inputs["Base Color"])
    packed = image(orm, -900, 0)
    split = nt.nodes.new("ShaderNodeSeparateColor")
    split.location = (-600, 0)
    nt.links.new(packed.outputs["Color"], split.inputs[0])
    nt.links.new(split.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(split.outputs["Blue"], bsdf.inputs["Metallic"])
    occl = nt.nodes.new("ShaderNodeGroup")
    occl.node_tree = _gltf_output()
    occl.location = (-300, -250)
    nt.links.new(split.outputs["Red"], occl.inputs["Occlusion"])
    if normal is not None:
        bump = nt.nodes.new("ShaderNodeNormalMap")
        bump.location = (-300, -450)
        nt.links.new(image(normal, -700, -450).outputs["Color"], bump.inputs["Color"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    hh._set_input(bsdf, ("Alpha",), alpha)
    hh._set_input(bsdf, ("Transmission Weight", "Transmission"), glass)
    if sheen > 0:
        # A glTF file has no weight for the sheen, only its colour - and the exporter writes the tint as that colour
        # whatever the weight is: fur of weight 0.5 came out with all of it, paler in every viewer than in the
        # render. So the weight goes into the tint, which is the same thing here.
        if hh._set_input(bsdf, ("Sheen Tint",), (sheen, sheen, sheen, 1.0)):
            hh._set_input(bsdf, ("Sheen Weight", "Sheen"), 1.0)
        else:
            hh._set_input(bsdf, ("Sheen Weight", "Sheen"), sheen)
        hh._set_input(bsdf, ("Sheen Roughness",), 0.5)
    if strength > 0:
        hh._set_input(bsdf, ("Emission Color", "Emission"), (*glow, 1.0))
        hh._set_input(bsdf, ("Emission Strength",), strength)
    for attr in ("surface_render_method", "blend_method"):
        if hasattr(like, attr):
            try:
                setattr(mat, attr, getattr(like, attr))
            except Exception:
                pass
    return mat


def _assign(objs, variant):
    """Every face gets the baked material that stands for its old one."""
    for o in objs:
        me = o.data
        old = list(me.materials)
        new = list(dict.fromkeys(variant[m] for m in old))
        remap = np.array([new.index(variant[m]) for m in old], dtype=np.int32)
        idx = np.empty(len(me.polygons), dtype=np.int32)
        me.polygons.foreach_get("material_index", idx)
        idx = remap[np.clip(idx, 0, len(old) - 1)]
        me.materials.clear()
        for m in new:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", idx)
        me.update()


def _export(path, objs, quality, tangents):
    _select(objs)
    hh_export._call(
        bpy.ops.export_scene.gltf,
        filepath=path, export_format="GLB", use_selection=True, export_apply=True, export_yup=True,
        export_cameras=False, export_lights=False, export_animations=False, export_extras=False,
        export_materials="EXPORT", export_vertex_color="NONE", export_normals=True, export_texcoords=True,
        export_tangents=bool(tangents), export_image_format="JPEG", export_image_quality=int(quality),
        export_jpeg_quality=int(quality),
    )
    if not os.path.exists(path):
        raise RuntimeError("the exporter produced no file")
    return os.path.getsize(path)


def _label(size):
    """8192 -> '8k'."""
    return f"{size // 1024}k" if size >= 1024 else f"{size}px"


def _save(img, path, quality):
    """Write a baked map to disk as a JPEG - the stored values as they are, with no view transform over them
    (which is what Image.save_render would do: fine for a picture, wrong for a table of colours).

    The image stays tied to that file: the glTF exporter then takes the file's bytes as they are instead of
    compressing the map a second time."""
    img.filepath_raw, img.file_format = path, "JPEG"
    if "quality" in bpy.types.Image.bl_rna.functions["save"].parameters:
        img.save(quality=int(quality))
    else:
        img.save()
    return os.path.getsize(path) if os.path.exists(path) else 0


# --------------------------------------------------------------------------- the whole job

def bake(out_dir, size=2048, viewer_size=2048, by_colour=None, default="", strength=1.0, occlusion=True,
         quality=92, name="model"):
    """Bake the model's look into maps of `size` pixels and export it with them.

    Writes <name>_<n>k.glb with the full maps, <name>_textured.glb with maps of at most `viewer_size` (the one a
    browser can show without waiting), and the maps themselves into textures/.
    """
    started = time.time()
    laps = {}

    def lap(what, since):
        laps[what] = round(time.time() - since, 2)
        return time.time()

    size = min(SIZES, key=lambda s: abs(s - int(size)))
    scene = bpy.context.scene
    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    t = time.time()
    objs = _real_meshes()
    if not objs:
        return {"empty": True}
    bounds = hh._bounds_or_none()
    extent = max(max(bounds.size), 1e-6)
    hh_finish.set_grain(objs)                         # before the transforms go: it reads the parts as they stand
    _apply_transforms(objs)
    layout = {}
    gap = unwrap(objs, size, layout)
    cover, area = _uv_cover(objs), _surface(objs)
    texels_per_metre = size * math.sqrt(max(cover, 1e-9) / max(area, 1e-12))
    finest = max(8.0, extent * texels_per_metre / 3.0)        # three texels for the smallest thing drawn
    t = lap("unwrap", t)

    look = {"finishes": {}, "relief": False}
    if strength > 0:                                  # a style without finishes keeps its flat colours
        look = hh_finish.apply_all(objs, extent, by_colour, default, strength, finest=finest, grain=False)
    generated = hh_texture.for_bake(objs, texels_per_metre)
    if generated["relief"]:
        look["relief"] = True
    proxy = _proxy(objs)
    for o in objs:
        o.hide_render = True                          # the copy lies exactly on them: they would shade it everywhere
    mats = [m for m in dict.fromkeys(proxy.data.materials) if m is not None]
    rigs = [_Rig(m) for m in mats]
    _select([proxy])
    keep_engine = scene.render.engine
    scene.render.engine = "CYCLES"
    device = hh_render._cycles_gpu(scene)
    try:
        scene.cycles.use_denoising = False
    except Exception:
        pass
    margin = max(2, int(round(gap * size)))           # the whole gap: no bare background next to an island, so
    t = lap("set up", t)                              # smaller copies of the map (mipmaps) do not darken the seams

    ao = None
    if occlusion:
        # soft by nature: a small map, many rays, scaled up for free - but not so small that the flat little
        # islands of fur and mail fall between its texels
        # ... and white where no face lies: the smallest islands get no texel of a map this size, and the roughness
        # map reads it there - "nothing in the way" is the answer that leaves no black speck on the model
        ao_size = min(size, 4096 if layout.get("flat") else 2048)
        ao = _image(P + "ao", ao_size, True, white=True)
        world = scene.world or bpy.data.worlds.new(P + "world")
        scene.world = world
        try:
            world.light_settings.distance = extent * 0.25
        except Exception:
            pass
        for rig in rigs:
            rig.shaded()
            rig.aim(ao)
        scene.cycles.samples = 48
        try:
            _bake("AO", max(2, int(round(gap * ao_size))), clear=False)
        except Exception as exc:                      # the model is still worth its other maps
            look["occlusion_error"] = str(exc)
            bpy.data.images.remove(ao)
            ao = None
        t = lap("occlusion", t)

    scene.cycles.samples = 4 if generated["count"] else 1     # an image is finer than a colour: four looks a texel
    base = _image(f"{name}_basecolor", size, False)
    for rig in rigs:
        rig.colour()
        rig.aim(base)
    _bake("EMIT", margin)
    scene.cycles.samples = 1
    t = lap("base colour", t)

    orm = _image(f"{name}_orm", size, True)
    for rig in rigs:
        rig.packed(ao)
        rig.aim(orm)
    _bake("EMIT", margin)
    written = _written(orm)                           # roughness is in it: no surface leaves it black
    if written < WRITTEN * min(cover, 1.0):
        raise RuntimeError(f"the bake left the maps empty: {written:.1%} of the texture holds anything, and faces "
                           f"lie on {cover:.1%} of it")
    t = lap("roughness, metallic", t)

    normal = None
    if look.get("relief") and not _relief_shows(rigs, scene):
        look["relief"] = False                        # too faint to see: no map, no tangents
        t = lap("relief check", t)
    if look.get("relief"):
        normal = _image(f"{name}_normal", size, True)
        for rig in rigs:
            rig.shaded()
            rig.aim(normal)
        scene.cycles.samples = 2
        _bake("NORMAL", margin, normal_space="TANGENT")
        t = lap("normal", t)

    bpy.data.objects.remove(proxy, do_unlink=True)
    for o in objs:
        o.hide_render = False
    scene.render.engine = keep_engine
    variant, made = {}, {}
    for o in objs:
        for m in o.data.materials:
            if m in variant:
                continue
            sig = _signature(m)
            if sig not in made:
                made[sig] = _baked_material(len(made), sig, base, orm, normal, m)
            variant[m] = made[sig]
    _assign(objs, variant)

    files, sizes = {}, {}
    tex_dir = os.path.join(out_dir, "textures")
    os.makedirs(tex_dir, exist_ok=True)
    label = _label(size)
    for key, img in (("basecolor", base), ("normal", normal), ("orm", orm)):
        if img is None:
            continue
        path = os.path.join(tex_dir, f"{name}_{key}_{label}.jpg")
        sizes[key] = _save(img, path, quality)
        files[f"texture_{key}"] = path
    t = lap("save maps", t)

    full = os.path.join(out_dir, f"{name}_{label}.glb")
    sizes["glb"] = _export(full, objs, quality, normal is not None)
    files["glb_full"] = full
    t = lap("export", t)

    small = min(int(viewer_size or size), size)
    while small < size and small < VIEWER_MAX and texels_per_metre * small / size < VIEWER_DETAIL:
        small *= 2                                    # a large model: the usual copy would be a blur
    if small < size:
        # the same model with smaller maps; they are written out under their own names, so that the file does
        # not carry pictures called "..._8k" that are 2048 pixels wide
        scratch = os.path.join(tex_dir, "_small")
        os.makedirs(scratch, exist_ok=True)
        for key, img in (("basecolor", base), ("normal", normal), ("orm", orm)):
            if img is not None:
                img.scale(small, small)
                _save(img, os.path.join(scratch, f"{name}_{key}_{_label(small)}.jpg"), min(int(quality), 90))
        view = os.path.join(out_dir, f"{name}_textured.glb")
        sizes["glb_view"] = _export(view, objs, min(int(quality), 90), normal is not None)
        files["glb_view"] = view
        shutil.rmtree(scratch, ignore_errors=True)
        lap("viewer copy", t)
    else:
        files["glb_view"] = full
    return {"empty": False, "files": files, "bytes": sizes, "size": size, "viewer_size": small,
            "maps": [k for k, v in (("basecolor", base), ("normal", normal), ("orm", orm)) if v is not None],
            "occlusion": ao is not None, "finishes": look.get("finishes", {}), "relief": bool(look.get("relief")),
            "generated": generated["count"],
            "device": device if device == "CPU" or scene.cycles.device == "GPU" else f"CPU (after {device} failed)",
            "objects": len(objs), "materials": len(made), "uv_cover": round(cover, 3),
            "islands": layout.get("islands", 0), "apart": layout.get("apart", 0), "flat": layout.get("flat", 0),
            "gap": round(gap * size, 1),
            "seated": layout.get("seated", 0), "more": round(layout.get("more", 1.0), 2),
            "written": round(written, 3), "surface": round(area, 2),
            "texels_per_metre": round(texels_per_metre, 1), "seconds": laps, "total_seconds": round(time.time() - started, 2),
            **({"occlusion_error": look["occlusion_error"]} if look.get("occlusion_error") else {})}
