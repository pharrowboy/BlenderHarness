`hh` is already imported. Units: metres and degrees. Colours are sRGB: '#RRGGBB'.
Every creator takes the object NAME first (re-using a name REPLACES that object) and returns the object.
Common optional arguments of every creator:
  at=(x, y, z)       where to put it
  anchor='center'    which point of its bounding box lands on `at`: 'center', 'bottom', 'top', 'front', 'back', 'left', 'right' (or combos like 'bottom-front')
  rot=(rx, ry, rz)   rotation in degrees
  color='#RRGGBB'    plus roughness=, metallic=, emission=, alpha=, transmission=
  finish='fur'       what it is made of: plastic, metal, wood, fabric, fur, leather, stone, rubber, ceramic, clay, skin, glass

CREATE
hh.box(name, size=(x, y, z), at, anchor, bevel=None)          # bevel (metres) rounds the edges; 0 = sharp; omitted = style default
hh.sphere(name, radius, at)                                   # or size=(x, y, z) for an ellipsoid
hh.cylinder(name, radius, height, at, axis='z', radius_top=None, radius_bottom=None)   # different radii = tapered
hh.cone(name, radius, height, at, axis='z')
hh.capsule(name, radius, height, at, axis='z')                # pill; height includes the round ends
hh.torus(name, radius, tube, at, axis='z')                    # ring: ring radius, tube radius
hh.limb(name, start, end, radius, radius_end=None)            # round bar between two POINTS: arms, legs, necks, branches, struts
hh.beam(name, start, end, width, depth=None)                  # rectangular bar between two POINTS: furniture legs, frames, planks
hh.pipe(name, [(x, y, z), ...], radius, smooth=True, closed=False, radii=None)   # tube through points: handles, tails, cables, rails
hh.fingers(hand, count=4, length=None, radius=None, direction=None, thumb=True, tip=0.85)
    # fingers on a hand that exists (toes on a foot, claws on a paw: thumb=False, tip=0.2): short round bars that grow
    # out of it, fanned out, and become part of it. direction = where they point ('left', 'front-down', a vector);
    # omitted = onwards from the arm it is attached to (a foot on the ground: to the front). length and radius
    # default to what suits the hand. The fan lies across the thin side of the hand; a round hand shows its open
    # palm to the front. Build one hand and hh.mirror it, or pass both.
    # a hand that was fused into the body: hh.fingers('body', 3, at=(x, y, z) of the hand, size=its width, symmetry='x')
hh.lathe(name, [(radius, z), ...], at=(0, 0, 0), axis='z', smooth=False)
    # revolve a profile around the axis: vases, bottles, bowls, cups, wheels, lamp shades, columns.
    # z values are HEIGHTS above `at` (z = 0 is the ground when at is omitted) - no anchor needed.
    # Start and end at radius 0 to close it. Hollow vessel: run the profile up the outside and back down the inside.
hh.extrude(name, [(u, v), ...], depth, plane='xz', offset=0, smooth=False)
    # turn a 2D outline into a slab; outline points are world coordinates (shifted by at= when given).
    # plane='xz': outline (x, z) as seen from the FRONT, thickness along Y, centred on y = offset.
    # plane='yz': outline (y, z) as seen from the SIDE, thickness along X (vehicle bodies). plane='xy': (x, y) from the TOP, thickness along Z.
hh.mesh(name, verts, faces)                                   # raw geometry in world coordinates

PLACE BY RELATION (prefer these to computing coordinates yourself)
hh.place(obj, at, anchor='center')                            # move so that its anchor point is at `at`
hh.place_on(obj, base, side='top', gap=0, offset=(0, 0, 0), align='center')
    # rest obj against a face of base: side = 'top' | 'bottom' | 'front' | 'back' | 'left' | 'right'. base may be 'ground'.
    # gap < 0 sinks it in. align='center' centres it on base; align='keep' keeps its other two coordinates.
hh.stick(obj, base, direction, embed=0.15, align=False)
    # attach obj onto the SURFACE of base in a direction from base's centre: 'front', 'top-left', or a vector (0.4, -1, 0.3).
    # Use it for eyes, ears, noses, limbs, knobs on curved bodies. embed 0..1 = how far it sinks in.
    # direction='tip' with a limb as the base: hh.stick('hand_L', 'arm_L', 'tip') puts the hand on the free end of
    # the arm, centred on its axis, so that it BEGINS where the arm ends (a foot on a leg, a head on a neck).
hh.surface_point(base, direction)                             # -> the point on base's surface in that direction
hh.align(obj, to, axes='xy', mode='center')                   # mode: 'center' | 'min' | 'max'
hh.move(obj, dx, dy, dz)      hh.rotate(obj, rx, ry, rz, pivot=None)      hh.scale(obj, factor, pivot=None)
hh.resize(obj, x=None, y=None, z=None, anchor='center')       # set exact bounding-box size; anchor stays fixed
hh.mirror(obj, axis='x')                                      # mirrored copy across x=0: 'ear_left' -> 'ear_right', 'leg_L' -> 'leg_R'
hh.radial(obj, count, center=(0, 0, 0), axis='z')             # repeat around an axis: legs, spokes, petals
hh.copy(obj, new_name, at=None)    hh.delete(obj)    hh.join([objs], name)    hh.parent(child, parent)
    # hh.join: a piece without a colour takes the colour of the first piece that has one
hh.ground()    hh.center()    hh.fit(height=h)                # whole model: rest on z=0 / centre on the origin / rescale

MEASURE
b = hh.bounds(obj)            # also a list of objects, or nothing for the whole model
b.min  b.max  b.center  b.size  b.top  b.bottom  b.point('top-front')
hh.obj(name)    hh.exists(name)    hh.objects()                # objects() lists the NAMES: for n in hh.objects(): hh.bounds(n)

SHAPE
hh.bevel(obj, width)    hh.subsurf(obj, levels=1)    hh.shade(obj, 'smooth' | 'flat' | 'auto')
hh.taper(obj, top=0.5, bottom=1.0, axis='z')                  # narrow or flare along an axis
hh.bend(obj, angle, axis='z', toward='x')    hh.twist(obj, angle, axis='z')
hh.deform(obj, lambda p, t: (x, y, z), slices=0)              # p = world position; t = 0..1 position inside its bounding box
hh.boolean(obj, cutter, op='difference')                      # 'difference' cuts a hole; also 'union', 'intersect'
hh.solidify(obj, thickness)    hh.decimate(obj, ratio)    hh.densify(obj, cuts)    hh.noise(obj, strength, scale)

SCULPT (organic forms: creatures, faces, bodies, plants, cloth, rocks)
hh.fuse([objs], name, detail=None, smooth=2)                  # melt overlapping parts into ONE seamless piece of clay; colours are kept
hh.sculpt(obj, brush, at, radius, strength, symmetry=None)    # the brush acts on the surface around `at` and fades out at `radius` (metres)
    # at = a point (x, y, z) | a list of points (a stroke over the surface) | a side of the object: 'front', 'top-left', ...
    # 'draw'    raise a bump or a ridge along the stroke; strength = metres (negative = dent)
    # 'inflate' swell along the surface normals; strength = metres (negative = shrink)
    # 'grab'    drag the region like clay: move=(dx, dy, dz) in metres
    # 'smooth'  relax bumps (strength 0..1)     'flatten' press flat (0..1)     'pinch' tighten towards the stroke (0..1)
    # 'crease'  cut a sharp groove along the stroke; strength = depth in metres
    # symmetry='x' does the same stroke on the other side. Detail is added under the brush automatically.
    # e.g. a snout:     hh.sculpt('head', 'grab', at='front', radius=0.06, move=(0, -0.05, 0))
    # e.g. eye sockets: hh.sculpt('head', 'draw', at=(0.05, -0.11, 1.52), radius=0.03, strength=-0.012, symmetry='x')

COLOUR
hh.material(name, color, roughness, metallic, emission, alpha, transmission, finish)   # a reusable named material
hh.paint(obj, '#RRGGBB', roughness=0.5, metallic=0)           # also a list of objects, or material='name'
hh.finish(obj, 'fur')                                         # what it is made of, keeping its colours; also a list of objects
    # plastic, metal, wood, fabric, fur, leather, stone, rubber, ceramic, clay, skin, glass - or 'plain' for none
    # the fine surface of that material (fibres, weave, grain, pores ...) is drawn in the FINAL render and the final
    # textures, not in your working views; it also sets a fitting roughness (and metallic for 'metal')
    # a colour area (patch) without a finish of its own is the same stuff as the surface it lies on; give it
    # finish= when it is not (a plastic badge on fur). hh.finish(obj, 'skin', areas=True) sets the areas too.
    # the OBJECTS list shows each colour with ITS finish: "#FFD9AC (skin) + #96544F (plastic)" = a skin body with one
    # plastic colour area, not a plastic body. hh.finishes(obj) returns the same; hh.finishes() the kinds there are
hh.patch(obj, color, at, size, symmetry=None, shape='oval')   # a FLUSH colour area on the surface, with a clean outline
    # for colours that belong to a surface: belly / chest patches, paw pads, muzzle and inner-ear colour, spots, stripes, panels, labels
    # at = a point (x, y, z) on or near the surface, or a side of the object: 'front', 'top-left', ...; a list of points = a stripe
    # size = (width, height) of the oval in metres; one number = a round area of that diameter (for a stripe: its width)
    # shape='rect' = a rectangle of that size instead: panels, screens, labels, windows, doors; corner=0..1 rounds its corners (0 = sharp)
    # painting an area again in a later step (other size, moved a little) REPLACES the older one of that colour;
    # to take an area away, paint over it in the object's own colour
hh.inlay(part, onto)                                          # a part that was built as a solid ON another object becomes a flush colour area of it
hh.paint_faces(obj, color, where='top')                       # whole faces by direction, or where=lambda center, normal: normal.z > 0.5
hh.gradient(obj, bottom_color, top_color, axis='z')

TEXTURES (images that were made for you - how to ask for one: see GENERATED TEXTURES)
hh.texture(obj, 'frog_skin', size=None, relief=None, tint=None)   # lay texture 'frog_skin' on object(s); it repeats seamlessly over the surface
    # the name also works wherever a colour does: color='frog_skin' on a creator, hh.paint(obj, 'frog_skin'),
    # hh.patch(obj, 'frog_skin', at, size) for an area of it
    # size = metres that ONE repeat of the image covers (default: a quarter of the model) - smaller = a finer pattern;
    # lines of the pattern that get thinner than about 1/200 of the model cannot be seen in the pictures: they only shimmer
    # relief = 0..1: dark parts of the image lie deeper, light ones stand out (0 = flat, as a print is)
    # tint='#RRGGBB' shifts its colours so that their average becomes that colour
    # a texture has ONE size, relief and tint on the whole model: hh.texture(None, 'frog_skin', size=0.2) changes them
    # wherever it lies. The image stands upright on the sides of the model and lies flat on top.
    # roughness=, metallic= work as on a colour: hh.texture(obj, 'frog_skin', roughness=0.4)
hh.textures()                                                 # the names of the textures of this job
