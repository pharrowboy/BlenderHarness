"""Every function of the documented `hh` API is called once, the way hh_api.md shows it.

    blender --background --factory-startup --python api_checks.py -- <worker_dir> <out_dir>

A helper that raises for a documented call wastes a step of the model, and the model cannot work around a broken
tool. These are smoke checks: each call must run, and its result must be roughly what the reference promises.
The detailed behaviour of sculpting and colour areas is checked in sculpt_checks.py and patch_checks.py.

Prints one PASS/FAIL line per check and a final line `RESULT {"passed": n, "failed": [...]}`.
tests/test_blender.py runs this file, reads that line, and checks that no documented function is missing here.
"""
import json
import math
import sys
import traceback

argv = sys.argv[sys.argv.index("--") + 1:]
sys.path.insert(0, argv[0])

import bpy

import hh

STYLE = {"name": "stylized", "fuse_res": 64, "segments": 24, "sphere": "uv", "sphere_segments": 24, "ico_subdiv": 3,
         "shade": "auto", "auto_angle": 40.0, "bevel": 0.0, "bevel_segments": 2, "roughness": 0.5,
         "tube_sides": 12, "curve_res": 6, "round_caps": True}

results = []


def check(name, cond, info=""):
    results.append((name, bool(cond), info))
    print(("PASS " if cond else "FAIL ") + name + ("  " + str(info) if info else ""))


def call(label, fn, verify=None):
    """Run one documented call; `verify(value)` says whether the result is what the reference promises."""
    try:
        value = fn()
    except Exception as exc:
        check(label, False, f"{type(exc).__name__}: {exc}"[:300])
        return None
    ok, info = True, ""
    if verify is not None:
        try:
            ok = bool(verify(value))
            if not ok:
                info = "unexpected result"
        except Exception as exc:
            ok, info = False, f"checking it raised {type(exc).__name__}: {exc}"[:300]
    check(label, ok, info)
    return value


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    hh._configure(STYLE)


def size(name):
    return tuple(hh.bounds(name).size)


def near(a, b, tol=0.02):
    return all(abs(x - y) <= tol for x, y in zip(a, b))


def tris(name):
    me = hh.obj(name).data
    me.calc_loop_triangles()
    return len(me.loop_triangles)


def colours(name):
    return {str(m.get("hh_hex", "")).upper() for m in hh.obj(name).data.materials if m is not None}


def _raises(fn):
    """The message of the HHError that fn raises ('' when it raises none)."""
    try:
        fn()
    except hh.HHError as exc:
        return str(exc)
    return ""


try:
    # ------------------------------------------------------------------ CREATE
    reset()
    call("hh.box", lambda: hh.box('box', size=(0.4, 0.2, 0.1), at=(0, 0, 0), anchor='bottom', bevel=0),
         lambda o: near(size('box'), (0.4, 0.2, 0.1)) and abs(hh.bounds('box').bottom) < 1e-4)
    call("hh.box with a bevel and a colour", lambda: hh.box('soft', size=(0.2, 0.2, 0.2), at=(1, 0, 0.1), bevel=0.02, color='#3366CC'),
         lambda o: near(size('soft'), (0.2, 0.2, 0.2)) and '#3366CC' in colours('soft'))
    call("hh.sphere", lambda: hh.sphere('ball', radius=0.1, at=(2, 0, 0.1)), lambda o: near(size('ball'), (0.2, 0.2, 0.2)))
    call("hh.sphere as an ellipsoid", lambda: hh.sphere('egg', size=(0.2, 0.1, 0.3), at=(3, 0, 0.15)),
         lambda o: near(size('egg'), (0.2, 0.1, 0.3)))
    call("hh.cylinder", lambda: hh.cylinder('can', radius=0.1, height=0.3, at=(4, 0, 0.15)),
         lambda o: near(size('can'), (0.2, 0.2, 0.3)))
    call("hh.cylinder, tapered and lying", lambda: hh.cylinder('horn', radius=0.1, height=0.4, at=(5, 0, 0.1), axis='x',
                                                              radius_top=0.02, radius_bottom=0.1),
         lambda o: near(size('horn'), (0.4, 0.2, 0.2)))
    call("hh.cone", lambda: hh.cone('cone', radius=0.1, height=0.3, at=(6, 0, 0.15)), lambda o: near(size('cone'), (0.2, 0.2, 0.3)))
    call("hh.capsule", lambda: hh.capsule('pill', radius=0.05, height=0.3, at=(7, 0, 0.15)),
         lambda o: near(size('pill'), (0.1, 0.1, 0.3)))
    call("hh.torus", lambda: hh.torus('ring', radius=0.2, tube=0.03, at=(8, 0, 0.03)),
         lambda o: near(size('ring'), (0.46, 0.46, 0.06)))
    call("hh.limb", lambda: hh.limb('arm', (0, 2, 0.1), (0, 2, 0.6), 0.05, radius_end=0.03),
         lambda o: abs(hh.bounds('arm').height - 0.5) < 0.12 and hh.bounds('arm').width < 0.12)
    call("hh.beam", lambda: hh.beam('leg', (1, 2, 0), (1, 2, 0.5), 0.06), lambda o: near(size('leg'), (0.06, 0.06, 0.5)))
    call("hh.beam with a depth", lambda: hh.beam('plank', (2, 2, 0.1), (2.6, 2, 0.1), 0.1, depth=0.02),
         lambda o: abs(hh.bounds('plank').width - 0.6) < 0.02)
    call("hh.pipe", lambda: hh.pipe('tail', [(3, 2, 0.05), (3, 2, 0.3), (3.2, 2, 0.5)], 0.02),
         lambda o: 0.4 < hh.bounds('tail').height < 0.56 and hh.bounds('tail').width > 0.18)
    # fingers grow out of a hand, onwards from the arm it hangs on; the hand stays one object with its name and colour
    hh.limb('forearm', (5.0, 2, 0.5), (5.3, 2, 0.5), 0.04)
    hh.sphere('hand', size=(0.13, 0.15, 0.07), at=(5.36, 2, 0.5), color='#FFD9AC', finish='skin')
    was = (hh.bounds('hand').max.x, tris('hand'), hh.bounds('hand').min.x)
    hh._take_notes()
    call("hh.fingers", lambda: hh.fingers('hand', count=3, length=None, radius=None, direction=None, thumb=True, tip=0.85),
         lambda o: o.name == 'hand' and not hh.exists('hand_finger1') and not hh.exists('hand_thumb')
         and 0.03 < hh.bounds('hand').max.x - was[0] < 0.09 and abs(hh.bounds('hand').min.x - was[2]) < 1e-4
         and tris('hand') > was[1] and colours('hand') == {'#FFD9AC'} and len(hh.obj('hand').data.materials) == 1
         and hh.obj('hand').data.materials[0].get('hh_finish') == 'skin')
    call("hh.fingers says what it made", lambda: hh._take_notes(),
         lambda notes: any("3 fingers and a thumb on 'hand', pointing right" in n for n in notes))
    call("the thumb of a hand held out sideways points to the front",
         lambda: hh.bounds('hand'), lambda b: b.min.y < 2 - 0.075 - 0.02 and b.max.y < 2 + 0.075 + 0.04)
    # a pair: toes on feet that stand on the ground point to the front, without being told
    for side, x in (('L', -0.2), ('R', 0.2)):
        hh.limb(f'shin_{side}', (x, 3, 0.4), (x, 3, 0.06), 0.04)
        hh.sphere(f'foot_{side}', size=(0.12, 0.2, 0.08), at=(x, 3, 0.04), color='#8A4B2A')
    front = hh.bounds('foot_L').min.y
    call("hh.fingers as claws on both feet", lambda: hh.fingers(['foot_L', 'foot_R'], 3, thumb=False, tip=0.2),
         lambda made: [o.name for o in made] == ['foot_L', 'foot_R']
         and all(0.03 < front - hh.bounds(n).min.y < 0.11 for n in ('foot_L', 'foot_R'))
         and abs(hh.bounds('foot_L').center.x + hh.bounds('foot_R').center.x) < 1e-3
         and all(hh.bounds(n).height < 0.085 for n in ('foot_L', 'foot_R')))
    # a direction that is given holds for the hand it is given for; its twin on the other side gets the mirrored one
    for side, x in (('L', -0.3), ('R', 0.3)):
        hh.sphere(f'mitt_{side}', size=(0.1, 0.1, 0.1), at=(x, 4, 0.5), color='#FFD9AC')
    call("hh.fingers with a direction, mirrored for the twin",
         lambda: hh.fingers(['mitt_L', 'mitt_R'], 2, direction='left-down', length=0.05, radius=0.015, thumb=False),
         lambda made: hh.bounds('mitt_L').min.x < -0.355 and hh.bounds('mitt_R').max.x > 0.355
         and abs(hh.bounds('mitt_L').min.x + hh.bounds('mitt_R').max.x) < 1e-3
         and hh.bounds('mitt_L').min.z < 0.44 and abs(hh.bounds('mitt_L').max.x + 0.25) < 1e-3)
    call("the fingers of a round hand fan out in the picture, not from front to back",
         lambda: hh.bounds('mitt_L'), lambda b: abs(b.size.y - 0.1) < 5e-3 and abs(b.center.y - 4) < 5e-3)
    # ... unless they point to the front themselves: a hand held out lies flat, palm down
    hh.sphere('reach', size=(0.1, 0.1, 0.1), at=(0, 4.6, 0.5), color='#FFD9AC')
    call("the fingers of a round hand held out to the front lie flat",
         lambda: hh.fingers('reach', 3, direction='front', thumb=False),
         lambda o: abs(hh.bounds('reach').size.z - 0.1) < 5e-3 and hh.bounds('reach').min.y < 4.6 - 0.07)
    call("hh.fingers refuses a count that makes no hand", lambda: _raises(lambda: hh.fingers('mitt_L', 0, thumb=False)),
         lambda message: "count" in message)
    # a hand that was fused into the body is given by its place; the fingers take the colour found there
    hh.sphere('torso', size=(0.4, 0.3, 0.5), at=(0, 6, 0.5), color='#3A78C8')
    for side, x in (('L', -0.32), ('R', 0.32)):
        hh.limb(f'upper_{side}', (x * 0.5, 6, 0.6), (x, 6, 0.6), 0.04, color='#FFD9AC')
        hh.sphere(f'palm_{side}', size=(0.12, 0.12, 0.08), at=(x * 1.15, 6, 0.6), color='#FFD9AC')
    hh._take_notes()
    hh.fuse(['torso', 'upper_L', 'upper_R', 'palm_L', 'palm_R'], 'torso')
    call("hh.fuse says that the parts are one object from now on", lambda: hh._take_notes(),
         lambda notes: any("torso, upper_L, upper_R, palm_L, palm_R are ONE object now ('torso')" in n
                           and "hh.sculpt('torso', 'grab'" in n for n in notes))
    was = hh.bounds('torso')
    call("hh.fingers names the object that a fused hand is part of", lambda: _raises(lambda: hh.fingers('palm_L', 3)),
         lambda message: "part of 'torso'" in message and "at=(x, y, z)" in message)
    call("hh.fingers at a place on a fused body, both sides",
         lambda: hh.fingers('torso', 3, at=(-0.368, 6, 0.6), size=0.12, symmetry='x'),
         lambda o: o.name == 'torso' and 0.02 < was.min.x - hh.bounds('torso').min.x < 0.09
         and abs(hh.bounds('torso').min.x + hh.bounds('torso').max.x) < 2e-3 and abs(hh.bounds('torso').max.z - was.max.z) < 1e-4)
    call("the fingers of a fused hand have the colour of the hand, not of the body", lambda: hh.obj('torso'),
         lambda o: {str(o.data.materials[p.material_index].get('hh_hex', '')).upper() for p in o.data.polygons
                    if (o.matrix_world @ p.center).x < was.min.x - 0.005} == {'#FFD9AC'})
    call("hh.fingers: size and symmetry belong to at", lambda: _raises(lambda: hh.fingers('mitt_L', 2, size=0.1)),
         lambda message: "go with at=" in message)
    call("hh.pipe, closed with radii", lambda: hh.pipe('hoop', [(4, 2, 0.1), (4.2, 2, 0.3), (4, 2, 0.5), (3.8, 2, 0.3)], 0.02,
                                                       smooth=True, closed=True, radii=[0.02, 0.03, 0.02, 0.03]),
         lambda o: hh.bounds('hoop').height > 0.3)
    call("hh.lathe", lambda: hh.lathe('vase', [(0, 0), (0.1, 0), (0.15, 0.2), (0.05, 0.4), (0, 0.4)], at=(5, 2, 0)),
         lambda o: near(size('vase'), (0.3, 0.3, 0.4), 0.03) and abs(hh.bounds('vase').bottom) < 1e-3)
    call("hh.extrude", lambda: hh.extrude('slab', [(-0.1, 0), (0.1, 0), (0.1, 0.3), (-0.1, 0.3)], 0.05, plane='xz', offset=3),
         lambda o: near(size('slab'), (0.2, 0.05, 0.3)) and abs(hh.bounds('slab').center.y - 3) < 0.01)
    call("hh.mesh", lambda: hh.mesh('tetra', [(0, 4, 0), (0.3, 4, 0), (0, 4.3, 0), (0, 4, 0.3)],
                                    [(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)]),
         lambda o: near(size('tetra'), (0.3, 0.3, 0.3)) and len(hh.obj('tetra').data.polygons) == 4)
    call("a creator with rot and an anchor combination", lambda: hh.box('tilted', size=(0.4, 0.1, 0.1), at=(0, 6, 0),
                                                                        anchor='bottom-front', rot=(0, 0, 90), bevel=0),
         lambda o: near(size('tilted'), (0.1, 0.4, 0.1)))
    call("re-using a name replaces the object", lambda: hh.box('box', size=(0.4, 0.2, 0.1), at=(0, 0, 0), anchor='bottom', bevel=0),
         lambda o: hh.objects().count('box') == 1 and all(isinstance(n, str) for n in hh.objects()))

    # ------------------------------------------------------------------ MEASURE
    b = call("hh.bounds of one object", lambda: hh.bounds('box'),
             lambda b: near(b.min, (-0.2, -0.1, 0)) and near(b.max, (0.2, 0.1, 0.1)) and near(b.center, (0, 0, 0.05))
             and near(b.size, (0.4, 0.2, 0.1)) and abs(b.top - 0.1) < 1e-4 and abs(b.bottom) < 1e-4
             and near(b.point('top-front'), (0, -0.1, 0.1)))
    call("hh.bounds of a list and of the whole model", lambda: (hh.bounds(['box', 'soft']), hh.bounds()),
         lambda v: v[0].width > 1.0 and v[1].width > v[0].width)
    call("hh.obj / hh.objects / hh.exists", lambda: (hh.obj('box'), hh.objects(), hh.exists('box'), hh.exists('nothing')),
         lambda v: v[0].name == 'box' and len(v[1]) >= 15 and v[2] is True and v[3] is False)

    def taken_for_objects():
        """hh.objects() gives names. A model that takes them for objects is helped along, not tripped up."""
        names = hh.objects()
        assert all(n.name == n for n in names) and json.loads(json.dumps(names)) == [str(n) for n in names]
        assert [(o.name, hh.bounds(o).size.x > 0) for o in names][0][1] and hh.obj(names[0]).name == names[0]
        assert not hasattr(names[0], "data") and names[0].upper() == str(names[0]).upper()
        try:
            names[0].location
        except AttributeError as exc:
            return str(exc)
        return ""
    call("the names from hh.objects() forgive being taken for objects", taken_for_objects,
         lambda said: "hh.obj(" in said and ".location" in said)

    # ------------------------------------------------------------------ PLACE BY RELATION
    call("hh.place", lambda: hh.place('ball', (2, 0, 1), anchor='bottom'), lambda _: abs(hh.bounds('ball').bottom - 1) < 1e-3)
    call("hh.place_on", lambda: hh.place_on('ball', 'box', side='top'),
         lambda _: abs(hh.bounds('ball').bottom - hh.bounds('box').top) < 2e-3 and near(hh.bounds('ball').center[:2], (0, 0)))
    call("hh.place_on with gap, offset and align='keep'", lambda: hh.place_on('egg', 'box', side='right', gap=0.01, offset=(0, 0, 0.05), align='keep'),
         lambda _: abs(hh.bounds('egg').min.x - hh.bounds('box').max.x - 0.01) < 2e-3)
    call("hh.place_on the ground", lambda: hh.place_on('cone', 'ground'), lambda _: abs(hh.bounds('cone').bottom) < 2e-3)
    call("hh.surface_point", lambda: hh.surface_point('ball', 'top'), lambda p: abs(p.z - hh.bounds('ball').top) < 5e-3)
    call("hh.stick", lambda: hh.stick('pill', 'ball', 'front', embed=0.2),
         lambda _: hh.bounds('pill').center.y < hh.bounds('ball').center.y and hh.bounds('pill').max.y > hh.bounds('ball').min.y - 1e-3)
    call("hh.stick along a vector, aligned", lambda: hh.stick('cone', 'ball', (0.4, -1, 0.3), embed=0.1, align=True),
         lambda _: hh.bounds('cone').center.y < hh.bounds('ball').center.y)
    call("hh.align", lambda: hh.align('can', 'vase', axes='xy', mode='center'),
         lambda _: near(hh.bounds('can').center[:2], hh.bounds('vase').center[:2], 2e-3))
    call("hh.align to the lowest point", lambda: hh.align('can', 'vase', axes='z', mode='min'),
         lambda _: abs(hh.bounds('can').bottom - hh.bounds('vase').bottom) < 2e-3)
    before = tuple(hh.bounds('ring').center)
    call("hh.move", lambda: hh.move('ring', 0.1, 0, 0.2), lambda _: near(hh.bounds('ring').center, (before[0] + 0.1, before[1], before[2] + 0.2), 2e-3))
    call("hh.rotate", lambda: hh.rotate('leg', 0, 90, 0), lambda _: hh.bounds('leg').width > 0.4 and hh.bounds('leg').height < 0.1)
    call("hh.rotate around a pivot", lambda: hh.rotate('plank', 0, 0, 90, pivot=(2, 2, 0.1)),
         lambda _: hh.bounds('plank').depth > 0.5 and abs(hh.bounds('plank').min.y - 2) < 0.06)
    call("hh.scale", lambda: hh.scale('tetra', 2), lambda _: near(size('tetra'), (0.6, 0.6, 0.6)))
    corner = tuple(hh.bounds('tetra').min)
    pivot = (0, 4, 0)
    call("hh.scale about a pivot", lambda: hh.scale('tetra', 0.5, pivot=pivot),
         lambda _: near(size('tetra'), (0.3, 0.3, 0.3))
         and near(hh.bounds('tetra').min, [p + 0.5 * (c - p) for c, p in zip(corner, pivot)], 2e-3))
    call("hh.resize", lambda: hh.resize('can', z=0.5, anchor='bottom'),
         lambda _: abs(hh.bounds('can').height - 0.5) < 2e-3 and abs(hh.bounds('can').bottom - hh.bounds('vase').bottom) < 2e-3)
    call("hh.resize on two axes", lambda: hh.resize('soft', x=0.3, y=0.1), lambda _: near(size('soft'), (0.3, 0.1, 0.2), 3e-3))
    # what the outline comparison asks for: a part that has to reach further down keeps its top
    top, width = hh.bounds('can').top, hh.bounds('can').width
    call("hh.resize with the top kept", lambda: hh.resize('can', z=0.62, anchor='top'),
         lambda _: abs(hh.bounds('can').top - top) < 2e-3 and abs(hh.bounds('can').height - 0.62) < 2e-3
         and abs(hh.bounds('can').width - width) < 2e-3)
    hh.sphere('ear_left', radius=0.05, at=(0.3, 8, 0.5))
    call("hh.mirror", lambda: hh.mirror('ear_left', axis='x'),
         lambda _: hh.exists('ear_right') and near(hh.bounds('ear_right').center, (-0.3, 8, 0.5), 2e-3))
    hh.beam('spoke', (0.3, 10, 0), (0.3, 10, 0.4), 0.04)
    call("hh.radial", lambda: hh.radial('spoke', 4, center=(0, 10, 0), axis='z'),
         lambda made: len(made) == 4 and hh.exists('spoke_4')
         and near(hh.bounds([o.name for o in made]).center[:2], (0, 10), 5e-3))
    call("hh.copy", lambda: hh.copy('vase', 'vase_2', at=(5, 3, 0.2)),
         lambda _: hh.exists('vase_2') and hh.exists('vase') and near(hh.bounds('vase_2').center, (5, 3, 0.2), 3e-3))
    call("hh.delete", lambda: hh.delete('vase_2'), lambda _: not hh.exists('vase_2') and hh.exists('vase'))
    hh.box('half_a', size=(0.1, 0.1, 0.1), at=(0, 12, 0.05), color='#AA0000')
    hh.box('half_b', size=(0.1, 0.1, 0.1), at=(0.1, 12, 0.05), color='#00AA00')
    call("hh.join", lambda: hh.join(['half_a', 'half_b'], 'whole'),
         lambda o: hh.exists('whole') and not hh.exists('half_a') and not hh.exists('half_b')
         and abs(hh.bounds('whole').width - 0.2) < 3e-3 and {'#AA0000', '#00AA00'} <= colours('whole'))
    call("hh.parent", lambda: hh.parent('ear_left', 'whole'),
         lambda _: hh.obj('ear_left').parent == hh.obj('whole') and near(hh.bounds('ear_left').center, (0.3, 8, 0.5), 2e-3))

    # ------------------------------------------------------------------ whole model
    reset()
    hh.box('base', size=(0.4, 0.4, 0.2), at=(1, 1, 0.6), bevel=0)
    hh.sphere('top', radius=0.1, at=(1, 1, 0.8))
    call("hh.ground", lambda: hh.ground(), lambda _: abs(hh.bounds().bottom) < 1e-3)
    call("hh.center", lambda: hh.center(), lambda _: near(hh.bounds().center[:2], (0, 0), 2e-3) and abs(hh.bounds().bottom) < 1e-3)
    call("hh.fit", lambda: hh.fit(height=1.0), lambda _: abs(hh.bounds().height - 1.0) < 3e-3 and abs(hh.bounds().bottom) < 3e-3)

    # ------------------------------------------------------------------ SHAPE
    reset()
    hh.box('block', size=(0.3, 0.3, 0.3), at=(0, 0, 0.15), bevel=0)
    faces = len(hh.obj('block').data.polygons)
    call("hh.bevel", lambda: hh.bevel('block', 0.02), lambda _: len(hh.obj('block').data.polygons) > faces and near(size('block'), (0.3, 0.3, 0.3), 3e-3))
    count = tris('block')
    call("hh.subsurf", lambda: hh.subsurf('block', levels=1), lambda _: tris('block') > count)
    for mode in ('smooth', 'flat', 'auto'):
        call(f"hh.shade '{mode}'", lambda mode=mode: hh.shade('block', mode))
    hh.cylinder('post', radius=0.1, height=0.6, at=(1, 0, 0.3))
    call("hh.taper", lambda: hh.taper('post', top=0.5, bottom=1.0, axis='z'),
         lambda _: abs(hh.bounds('post').width - 0.2) < 5e-3 and abs(hh.bounds('post').height - 0.6) < 3e-3)
    hh.box('bar', size=(0.1, 0.1, 0.8), at=(2, 0, 0.4), bevel=0)
    call("hh.densify", lambda: hh.densify('bar', 3), lambda _: len(hh.obj('bar').data.polygons) > 6 and near(size('bar'), (0.1, 0.1, 0.8), 2e-3))
    call("hh.bend", lambda: hh.bend('bar', 60, axis='z', toward='x'), lambda _: hh.bounds('bar').width > 0.2)
    hh.box('strip', size=(0.3, 0.05, 0.8), at=(3, 0, 0.4), bevel=0)
    hh.densify('strip', 3)
    call("hh.twist", lambda: hh.twist('strip', 90, axis='z'), lambda _: hh.bounds('strip').depth > 0.2)
    hh.sphere('clay', radius=0.2, at=(0, 3, 0.2))                 # on x = 0: the reference's example pinches towards x = 0
    call("hh.deform", lambda: hh.deform('clay', lambda p, t: (p.x * (1 - 0.3 * math.sin(t.z * math.pi)), p.y, p.z), slices=0),
         lambda _: hh.bounds('clay').width < 0.36 and abs(hh.bounds('clay').depth - 0.4) < 0.01)
    call("hh.deform with slices", lambda: hh.deform('post', lambda p, t: (p.x, p.y, p.z + 0.1 * t.z), slices=4),
         lambda _: abs(hh.bounds('post').height - 0.7) < 5e-3)
    hh.box('wall', size=(0.6, 0.1, 0.4), at=(5, 0, 0.2), bevel=0)
    hh.cylinder('hole', radius=0.08, height=0.3, at=(5, 0, 0.2), axis='y')
    wall_faces = len(hh.obj('wall').data.polygons)
    call("hh.boolean difference", lambda: hh.boolean('wall', 'hole', op='difference'),
         lambda _: len(hh.obj('wall').data.polygons) > wall_faces and not hh.exists('hole') and near(size('wall'), (0.6, 0.1, 0.4), 3e-3))
    hh.box('lump', size=(0.2, 0.2, 0.2), at=(5.3, 0, 0.4), bevel=0)
    call("hh.boolean union", lambda: hh.boolean('wall', 'lump', op='union'), lambda _: hh.bounds('wall').top > 0.45)
    hh.box('keep', size=(0.3, 0.3, 0.3), at=(5, 0, 0.2), bevel=0)
    call("hh.boolean intersect", lambda: hh.boolean('wall', 'keep', op='intersect'), lambda _: hh.bounds('wall').width < 0.31)
    hh.mesh('sheet', [(6, 0, 0), (6.4, 0, 0), (6.4, 0.4, 0), (6, 0.4, 0)], [(0, 1, 2, 3)])
    call("hh.solidify", lambda: hh.solidify('sheet', 0.03), lambda _: abs(hh.bounds('sheet').height - 0.03) < 3e-3)
    hh.sphere('dense', radius=0.2, at=(7, 0, 0.2))
    count = tris('dense')
    call("hh.decimate", lambda: hh.decimate('dense', 0.3), lambda _: tris('dense') < 0.6 * count)
    hh.sphere('rock', radius=0.2, at=(8, 0, 0.2))
    call("hh.noise", lambda: hh.noise('rock', 0.02, 0.2), lambda _: 0.3 < hh.bounds('rock').width < 0.5)

    # ------------------------------------------------------------------ SCULPT
    reset()
    hh.sphere('body', radius=0.2, at=(0, 0, 0.3), color='#9B6B4A')
    hh.sphere('head', radius=0.13, at=(0, 0, 0.58), color='#9B6B4A')
    call("hh.fuse", lambda: hh.fuse(['body', 'head'], 'figure', detail=None, smooth=2),
         lambda o: hh.exists('figure') and not hh.exists('body') and not hh.exists('head')
         and 0.55 < hh.bounds('figure').height < 0.65)
    low = hh.bounds('figure').min.y
    call("hh.sculpt 'grab' at a side", lambda: hh.sculpt('figure', 'grab', at='front', radius=0.08, move=(0, -0.05, 0)),
         lambda _: hh.bounds('figure').min.y < low - 0.02)
    call("hh.sculpt 'draw' at a point, mirrored", lambda: hh.sculpt('figure', 'draw', at=(0.06, -0.11, 0.6), radius=0.03,
                                                                   strength=-0.012, symmetry='x'))
    call("hh.sculpt 'inflate' along a stroke", lambda: hh.sculpt('figure', 'inflate', at=[(-0.1, -0.17, 0.3), (0.1, -0.17, 0.3)],
                                                                radius=0.05, strength=0.01))
    for brush, strength in (('smooth', 0.5), ('flatten', 0.5), ('pinch', 0.5), ('crease', 0.005)):
        call(f"hh.sculpt '{brush}'", lambda brush=brush, strength=strength: hh.sculpt('figure', brush, at='top', radius=0.05, strength=strength))

    # ------------------------------------------------------------------ COLOUR
    reset()
    hh.sphere('toy', radius=0.2, at=(0, 0, 0.2))
    hh.box('stand', size=(0.5, 0.5, 0.05), at=(0, 0, -0.025), bevel=0)
    call("hh.material", lambda: hh.material('gold', color='#D4AF37', roughness=0.3, metallic=1.0, emission=None, alpha=1.0,
                                            transmission=0.0), lambda m: m.name == 'gold')
    call("hh.paint with a colour", lambda: hh.paint('toy', '#CC3344', roughness=0.5, metallic=0), lambda _: '#CC3344' in colours('toy'))
    call("hh.paint a list with a named material", lambda: hh.paint(['stand'], material='gold'),
         lambda _: hh.obj('stand').data.materials[0].name == 'gold')
    call("hh.finish", lambda: hh.finish('toy', 'fur'), lambda done: done == ['toy']
         and hh.obj('toy').data.materials[0].get('hh_finish') == 'fur' and '#CC3344' in colours('toy'))
    call("hh.finishes", lambda: hh.finishes(), lambda names: 'fur' in names and 'metal' in names and len(names) >= 10)
    call("hh.finishes of an object lists what is set", lambda: hh.finishes('toy'),
         lambda found: {k: {c.upper(): f for c, f in v.items()} for k, v in found.items()} == {'toy': {'#CC3344': 'fur'}})
    call("a creator with finish=", lambda: hh.box('slab', size=(0.1, 0.1, 0.02), at=(0.5, 0, 0.01), color='#8D8F8A', finish='stone'),
         lambda o: o.data.materials[0].get('hh_finish') == 'stone')
    call("hh.patch", lambda: hh.patch('toy', '#FFFFFF', at='front', size=(0.12, 0.16), symmetry=None),
         lambda _: '#FFFFFF' in colours('toy') and near(size('toy'), (0.4, 0.4, 0.4), 3e-3))
    call("hh.patch, mirrored at a point", lambda: hh.patch('toy', '#111111', at=(0.08, -0.17, 0.3), size=0.04, symmetry='x'),
         lambda _: '#111111' in colours('toy'))
    hh.sphere('nose', size=(0.06, 0.03, 0.05), at=(0, -0.2, 0.2), color='#222222')
    call("hh.inlay", lambda: hh.inlay('nose', 'toy'),
         lambda _: not hh.exists('nose') and '#222222' in colours('toy') and near(size('toy'), (0.4, 0.4, 0.4), 3e-3))
    call("hh.paint_faces by direction", lambda: hh.paint_faces('stand', '#226633', where='top'),
         lambda n: n >= 1 and '#226633' in colours('stand'))
    call("hh.paint_faces by a rule", lambda: hh.paint_faces('toy', '#3355AA', where=lambda center, normal: normal.z > 0.5),
         lambda n: n >= 1 and '#3355AA' in colours('toy'))
    # a finish for an object leaves its colour areas as they are - and says so, with the way to change them too
    hh._take_notes()
    call("hh.finish says that the colour areas keep their own", lambda: (hh.finish('toy', 'rubber'), hh._take_notes())[1],
         lambda notes: any("'toy' is rubber now" in n and "areas=True" in n for n in notes)
         and hh.finishes('toy')['toy'].get('#CC3344') == 'rubber' and hh.finishes('toy')['toy'].get('#FFFFFF') == '')
    call("hh.finish with areas=True sets them all, without the remark",
         lambda: (hh.finish('toy', 'rubber', areas=True), hh._take_notes())[1],
         lambda notes: not notes and set(hh.finishes('toy')['toy'].values()) == {'rubber'})
    hh.sphere('sky', radius=0.1, at=(1, 0, 0.1))
    call("hh.gradient", lambda: hh.gradient('sky', '#000044', '#88CCFF', axis='z'),
         lambda _: hh.obj('sky').data.color_attributes.get("hh_gradient") is not None
         and ">" in str(hh.obj('sky').data.materials[0].get("hh_hex", "")))

    # ------------------------------------------------------------------ TEXTURES
    # (two generated textures lie in <out_dir>/textures: tests/test_blender.py made them)
    import os

    import hh_texture
    hh_texture.configure(os.path.join(argv[1], "textures"))
    call("hh.textures", lambda: hh.textures(), lambda names: names == ['bark', 'frog_skin', 'ribbon'])
    call("hh.texture", lambda: hh.texture('toy', 'frog_skin', size=0.1, relief=0.3, tint='#336633'),
         lambda mat: hh.obj('toy').data.materials[0] == mat and mat.get('hh_texture') == 'frog_skin'
         and abs(mat['hh_tex_size'] - 0.1) < 1e-9 and mat.get('hh_tex_tint') == '#336633')
    call("hh.texture for the whole model", lambda: hh.texture(None, 'frog_skin', size=0.2),
         lambda mat: abs(mat['hh_tex_size'] - 0.2) < 1e-9)
    call("a texture as the colour of a creator", lambda: hh.sphere('pet', radius=0.1, at=(2, 0, 0.1), color='frog_skin'),
         lambda o: o.data.materials[0].get('hh_texture') == 'frog_skin')
    call("hh.paint with a texture", lambda: hh.paint('stand', 'bark'),
         lambda _: hh.obj('stand').data.materials[0].get('hh_texture') == 'bark')
    call("hh.patch with a texture", lambda: hh.patch('pet', 'bark', at='front', size=0.05),
         lambda _: any(m.get('hh_texture') == 'bark' for m in hh.obj('pet').data.materials))
    call("hh.texture with roughness", lambda: hh.texture('pet', 'frog_skin', roughness=0.4),
         lambda mat: abs(hh._principled(mat).inputs['Roughness'].default_value - 0.4) < 1e-6)
except Exception:
    traceback.print_exc()
    results.append(("script ran to the end", False, traceback.format_exc()[-600:]))

failed = [f"{n} {i}" for n, ok, i in results if not ok]
print("RESULT " + json.dumps({"passed": sum(1 for _, ok, _ in results if ok), "failed": failed}))
