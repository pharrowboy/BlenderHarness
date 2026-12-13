"""Everything the model is told: the system prompt and the per-turn messages.

The texts are written for local vision models of modest size: short imperative
sentences, one unambiguous coordinate convention, and a fixed reply format.
"""
from __future__ import annotations

import os

from . import finishes
from .styles import Style

_API_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "blender", "worker", "hh_api.md")


def api_reference(textures: bool = True) -> str:
    """The reference of the hh helpers. textures: this job can have generated textures - without them their
    section is left out (a model uses what it is shown)."""
    with open(_API_PATH, "r", encoding="utf-8") as fh:
        text = fh.read().strip()
    if not textures:
        text = "\n\n".join(part for part in text.split("\n\n") if not part.lstrip().startswith("TEXTURES"))
    return text


SPACE = """\
SPACE (one convention, used everywhere)
- Units are metres. +X = right, +Y = back (away from the viewer), +Z = up. The ground is the plane z = 0.
- Build the subject standing on the ground, centred on x = 0 and y = 0, with its FRONT facing -Y.
  In the FRONT view you look along +Y: +X is on the right of the picture, +Z is up.
- left / right / _L / _R mean the picture's left (-X) and right (+X) in the FRONT view - not the subject's own left hand.
  front = -Y side, back = +Y side, top = +Z.
- Camera angles: azimuth 0 = straight at the front. Positive azimuth = the camera moves towards +X: you see the front
  and the +X flank, and the front appears turned towards the LEFT of the picture. Negative azimuth = the mirror case.
  Elevation 0 = eye level; positive = looking down from above.
- A position is where the CENTRE of a part goes, unless you pass anchor=. A part of height h resting on the ground has
  its centre at z = h/2 (or use anchor='bottom' with z = 0)."""

SHEET = """\
 1 REFERENCE - the target.
 2 MATCHED - your model seen from the reference's camera angle. Compare it directly with tile 1.
   A magenta line, when present, is the reference's outline scaled onto your model: where your model does not fill it
   or sticks out of it, the proportions are off.
 3 REAR 3/4 - the far side, to catch problems you cannot see from the front.
 4 FRONT, 5 RIGHT SIDE, 6 TOP - orthographic views on a metre grid with rulers. The brown line is the ground (z = 0);
   dashed blue lines are the centre planes x = 0 / y = 0. Read sizes and positions off the rulers.
 Numbered dots are the object ids of the report's OBJECTS list. Corner arrows show the axes (X red, Y green, Z blue)."""


MORE_STEPS = "MORE STEPS: n"
UNLIMITED = float("inf")       # a step limit that is none: the job ends when the model says DONE
TEXTURE_LINE = "TEXTURE name: what the surface looks like and its colours"

_STYLE_TEXTURE_HINT = {
    "realistic": "A realistic model gains most from them: skin, bark, fabric, weathered paint, stone.",
    "cartoon": "Keep them as simple and clean as a cartoon is: bold spots, stripes, checks, scales.",
    "lowpoly": "A low-poly model lives from flat colours: use a texture only for a pattern the reference clearly shows.",
    "stylized": "Hand-painted looking surfaces suit this style.",
}


def _texture_rules(style: Style, textures: int) -> str:
    """The section of the system prompt about generated textures. textures: how many the job may have."""
    one_colour = ("a plain colour with a finish - a finish is the fine grain of a material in ONE colour, a texture is a\n"
                  "  pattern of several colours, and a textured part needs no finish" if has_finishes(style) else
                  "a plain colour")
    hint = _STYLE_TEXTURE_HINT.get(style.key, "")
    return f"""\
GENERATED TEXTURES
- The harness can have an image generator paint a surface for you: spotted or scaly skin, striped fur, wood grain,
  woven or printed cloth, brick, rust, leaves. Ask for one on a line of its own ABOVE the ```python block:
      TEXTURE frog_skin: bumpy green frog skin with small darker warts, olive and moss green
  Before the colon: a short snake_case name of your choice. After it, in one line: what the surface looks like and
  its colours - the bare surface seen straight on, filling the whole image. Not an object, no shading, no text.
- The image is made before your code runs (it takes about half a minute), so the same reply can already use it.
  Its name works wherever a colour does: color='frog_skin' on a creator, hh.paint(obj, 'frog_skin'),
  hh.patch(obj, 'frog_skin', at, size); hh.texture(obj, 'frog_skin', size=0.1) also sets how large the pattern is.
  The next feedback shows you the image, and your working views show it on the model.
- A texture stays under its name for the whole job: ask for it ONCE, then just use the name. Asking for a name again
  with another description replaces that image wherever it is used.
- Use a texture where the reference shows a PATTERN or a varied surface. A part of one even colour stays
  {one_colour}.{(chr(10) + '  ' + hint) if hint else ''}
  This job can have {textures} generated texture{'s' if textures != 1 else ''}.
- Sizes and positions come first: build the forms with plain colours and bring textures in with the colours and the
  details. In the blueprint, colours are always '#RRGGBB'.

"""


def system_prompt(style: Style, blender_version: str = "", blueprint: bool = True, auto_steps: bool = False,
                  textures: int = 0) -> str:
    """textures: how many generated textures the job may ask for (0 = there are none: plain colours only)."""
    plan = ("- First you will be asked for a SPATIAL BLUEPRINT: a JSON plan of the subject's parts in 3D. "
            "That request explains its format.\n" if blueprint else "")
    pace = (f"- YOU decide how many steps the model takes. The number you plan is not a limit: when your planned steps are\n"
            f"  used up and the model is not finished, keep working and write {MORE_STEPS} (how many more you need) on a\n"
            f"  line of its own above the code block. Never rush or leave parts out to fit the plan.\n" if auto_steps else "")
    patterns = ("- Plain markings are painted: hh.patch, hh.paint_faces, hh.gradient. A surface with a PATTERN that plain\n"
                "  colours cannot give gets a generated texture - see GENERATED TEXTURES. There are no other images."
                if textures > 0 else
                "- There are no textures or images: express surface patterns with hh.patch, hh.paint_faces or hh.gradient.")
    return f"""\
You are a 3D modeling agent. You turn a reference image into a 3D model by writing Python that runs inside Blender{(' ' + blender_version) if blender_version else ''}.
You never see Blender's interface. After every step the harness measures your model and renders it from several sides,
and you improve it until it matches the reference in the requested style.

HOW YOU WORK
{plan}- Build phase: each reply is a few sentences of spatial reasoning (what is missing or wrong, which numbers you will use)
  followed by exactly ONE ```python block. It is executed immediately.
- The scene persists between steps. Python variables do NOT: fetch existing objects by name, e.g. hh.obj('seat').
- If a step raises an error the whole step is undone; send a corrected step.
- Work coarse to fine: (1) the big masses at the right size and place, (2) secondary parts, (3) shape refinement,
  (4) colours and materials, (5) characteristic details. Build a meaningful chunk per step - several parts, about
  10-40 lines - not a single primitive, and not the whole model at once.
{pace}- When the model matches the reference and the report shows no issues, reply with the single word DONE and no code.
  You then get a DETAIL PASS with close-up comparisons to finish the surfaces, joins and small details.

{SPACE}

WHAT YOU GET BACK after each successful step
- A SPATIAL REPORT of measured facts: every object's centre, size, triangle count, colour and what it touches;
  ISSUES such as FLOATING (touches nothing), HIDDEN (buried inside another part), ATTACHMENT (a part lies over the
  end of a limb instead of going on from it), GROUND, DUPLICATE; progress against your blueprint; the style's
  triangle budget. Treat every ISSUE as a bug to fix in your next step unless it is intended.
- SILHOUETTE lines (when the subject could be told from its background): how much of the reference's outline your
  model covers from the same camera (overlap in %), and at which heights the two differ. A line with two widths
  ("WIDER ... 0.60 vs 0.50 of the height") = the parts at that height are too wide or too narrow by that ratio, or
  (NARROWER) a part is missing there. A line that says how far something "reaches too far UP / DOWN" or "has to
  reach further" = one END of a wide part is in the wrong place by the metres given: make that part longer or
  shorter at that end - hh.resize(part, z=new_height, anchor='top') keeps its top where it is, anchor='bottom' its
  bottom - or move it; its width is fine. HIGHER / LOWER = what is wide there has to move down / up as a whole.
  The parts at that height are named. Sizes and positions come before detail: fix these while the parts are still
  simple, and take a step back when the harness says that it made the outline WORSE.
- One IMAGE with six numbered tiles:
{SHEET}
  Judge likeness with tiles 1 and 2; measure what to change with tiles 4-6.

RULES
- Use the hh helpers: they work in world space, respect the style and never need Blender's UI. Raw bpy / bmesh is
  allowed for what hh cannot do, but avoid bpy.ops - most operators need UI context and fail here.
- Give every part a meaningful name and use your blueprint's part names. Creating a part with an existing name
  REPLACES it - that is how you redo a part.
- Place parts by relation (hh.place_on, hh.stick, hh.limb between two points, hh.bounds(x).top) instead of adding
  numbers in your head.
- Parts that belong together must touch or overlap slightly (sink joints in a little). Nothing may float.
- A part that continues a limb - a hand on an arm, a foot on a leg, a head on a neck - BEGINS where the limb ends:
  hh.stick(part, limb, 'tip') puts it there. Centred on the limb's end point it swallows that end, or the limb's
  round end sticks out of it - unless it is a ball or a shoe that is thicker than the limb.
- Symmetric subjects: build one side, then hh.mirror it.
- Hard-surface subjects (furniture, vehicles, machines, buildings): keep the parts as separate objects so that you
  can still adjust them; do not join everything.
- Organic subjects (animals, people, plants, soft toys, rocks, cloth): block the body out with overlapping spheres,
  capsules and limbs; once the proportions are right, melt them into one piece of clay with hh.fuse and shape it with
  hh.sculpt (snout, brow, cheeks, belly, muscles, folds). Eyes, clothes and accessories stay separate objects.
- A colour that belongs to a surface is NOT a separate solid - a belly patch, paw pad, muzzle or inner-ear colour,
  spot, stripe, painted panel or label built as its own ellipsoid or disc sticks out and looks glued on.
  Paint it flush: hh.patch(obj, color, at, size). A marking that already exists as a solid: hh.inlay(part, onto).
  Only things that really stand out from the surface (noses, eyes, buttons, handles) are solids.
{patterns}
{_finish_rule(style)}- print() output is returned to you - use it to query sizes when unsure.
- Never read or write files, import os / sys / subprocess, render, export or save. The harness does all of that.

{_texture_rules(style, textures) if textures > 0 else ''}THE hh API
{api_reference(textures > 0)}

STYLE: {style.label.upper()}
{style.guide}

Reply format in the build phase, every turn: short reasoning, then ONE ```python block - or the single word DONE."""


def has_finishes(style: Style) -> bool:
    """Does this style draw what a part is made of? (A faceted low-poly model stays flat colour.)"""
    return float(style.params.get("finish", 0) or 0) > 0


def _finish_rule(style: Style) -> str:
    if not has_finishes(style):
        return ""
    return (f"- Say what every part is MADE OF with finish=: hh.sphere('body', ..., color='#9B6B4A', finish='fur'), or later\n"
            f"  hh.finish('body', 'fur'). Finishes: {finishes.listing()}.\n"
            "  The harness then draws the fine surface of that material - fibres, weave, grain, pores, brushed metal - in the\n"
            "  final render and bakes it into the final textures. Your working views stay plain, so never model such\n"
            "  fine texture yourself; a finish also sets a fitting roughness (and metallic for 'metal').\n")


def _task_line(style: Style, notes: str) -> str:
    text = f"TASK: model the main subject of the reference image as a 3D object in the {style.label.upper()} style."
    if notes.strip():
        text += f"\nNotes from the user: {notes.strip()}"
    return text


_IMAGES_NOTE = ("You are given two images: (1) the reference, (2) the same reference with a measurement grid - both "
                "axes run from 0 to 100 starting at the top-left corner (x to the right, y downwards).")

_STYLE_SIZE_HINT = {
    "realistic": "Use the subject's true real-world size and its true proportions.",
    "cartoon": "Use a plausible size, and already apply cartoon proportions here: exaggerate the characteristic "
               "features, thicken thin parts, make the forms squatter and rounder.",
    "lowpoly": "Use a plausible size. Keep the true overall proportions but plan few, simple, chunky parts.",
    "stylized": "Use a plausible size, and already push the proportions here: a little chunkier, characteristic "
                "features slightly exaggerated.",
}


def blueprint_request(style: Style, notes: str = "", bbox_hint: list[float] | None = None, colours: str = "",
                      auto_steps: bool = False) -> str:
    """colours = vision.palette_text(...): the colours measured in the reference, for the parts' "color" fields.
    auto_steps: the model also plans how many build steps the subject takes."""
    steps_field = '\n  "steps": 12,' if auto_steps else ""
    made_of = has_finishes(style)
    material_field = ' "material": "plastic",' if made_of else ""
    material_rule = (f'\n- "material": what THIS part is made of, chosen part by part - one of {finishes.listing()}.\n'
                     '  A soft toy has a "fur" body, a "fabric" ribbon and "plastic" eyes; a chair has a "wood" frame, "metal" legs and\n'
                     '  a "fabric" cushion. It gives the part the fine surface texture of that material in the final render and the\n'
                     '  final textures.' if made_of else "")
    steps_rule = ('\n- "steps": how many build steps YOU plan for this subject, the detail pass not counted - about 6 for a '
                  'simple object,\n  10-16 for a character or a machine with many parts, more for a complex scene. '
                  'It is your plan, not a limit: you can\n  take more later if the model is not finished.'
                  if auto_steps else "")
    hint = ""
    if bbox_hint:
        hint = (f"\n   (A quick automatic measurement puts the subject at about x {bbox_hint[0]:.0f}-{bbox_hint[2]:.0f}, "
                f"y {bbox_hint[1]:.0f}-{bbox_hint[3]:.0f} on the grid. Correct it if it is wrong.)")
    measured = ("\n 5. Choose the colour of every part from these measurements.\n    "
                + colours.strip().replace("\n", "\n    ")) if colours.strip() else ""
    return f"""\
{_task_line(style, notes)}
{_IMAGES_NOTE}

STEP 0 - SPATIAL BLUEPRINT
Plan the subject in 3D before modeling anything. Reason through these points first:
 1. What is the subject, and which way is it facing? Estimate the camera: azimuth (0 = straight at its front;
    45 = three-quarter view with the subject's front turned towards the LEFT of the picture; -45 = front turned towards
    the RIGHT; 90 / -90 = pure side views; 180 = from behind) and elevation (0 = eye level, 30 = looking down a
    little, 90 = straight down).
 2. Read the subject's bounding box off the grid, then the grid positions of its main parts, and turn them into
    proportions (for example "the seat is at 45% of the total height").{hint}
 3. Choose the size in metres. {_STYLE_SIZE_HINT.get(style.key, '')}
    Width and height come from the image; infer depth from the visible sides and from what you know about such objects.
 4. Split the subject into 4-25 simple parts: box, sphere (also ellipsoids), cylinder, cone, capsule or torus.
    A colour area that is part of another part's surface - a belly patch, paw pad, muzzle or inner-ear colour, spot,
    stripe, painted panel, label - is not a solid: give it the shape "patch" and say which part it is painted "on".{measured}

Then answer with ONE ```json block in exactly this structure:
{{
  "subject": "what it is",
  "summary": "one sentence: the overall form and how you adapt it to the style",
  "view": {{"azimuth": 0, "elevation": 0}},
  "subject_bbox": [x0, y0, x1, y1],
  "symmetry": "x",
  "dimensions": [width_x, depth_y, height_z],{steps_field}
  "palette": ["#RRGGBB"],
  "parts": [
    {{"name": "snake_case_name", "shape": "box", "size": [x, y, z], "center": [x, y, z], "color": "#RRGGBB",{material_field}
     "mirror_x": false, "note": "the real shape, e.g. tapered with a rounded top"}},
    {{"name": "belly_patch", "shape": "patch", "on": "body", "size": [width, height], "center": [x, y, z], "color": "#RRGGBB"}}
  ],
  "details": ["small things to add at the very end, e.g. fingers of the open hands, toe lines, stitched seam, buttons"]
}}
Field rules:
- All lengths are metres in the world frame: +X right, +Y back, +Z up; the subject stands on z = 0, centred on
  x = 0 and y = 0, front facing -Y.
- "size" is the part's full extent along X, Y and Z. "center" is the middle of that extent. A part of height h that
  stands on the ground has center z = h/2. Parts that are attached to each other must touch or overlap.
- "subject_bbox" is the subject's box in the grid units of image 2.
- "symmetry": "x" when the subject is left/right symmetric, otherwise "none".
- "mirror_x": true adds a mirrored twin at -x. Give only the +X part; use it for pairs (legs, arms, ears, eyes, wheels).
- Optional per part: "rot": [rx, ry, rz] in degrees for clearly tilted parts (size is then measured before rotating);
  "axis": "x" | "y" | "z" = the length axis of a cylinder, cone or capsule (default: its longest side).
- A straight bar that is tilted - an arm, a leg, a tail, a strut - is easier to give by its two end points, in place
  of "size", "center" and "rot": {{"name": "arm", "shape": "capsule", "start": [x, y, z], "end": [x, y, z],
  "radius": r, "color": "#RRGGBB", "mirror_x": true}}. A capsule has its round ends centred on the two points.
- A "patch" has no thickness: "center" is a point on the surface of the part it is painted on, "size" is the
  [width, height] of the coloured area as you see it when looking straight at it. It is painted flush onto that part.
  It is an oval; add "outline": "rect" for a rectangle (a panel, a screen, a label, a window).
- Take the colours from the image.{material_rule}{steps_rule}
- "details": the small forms and markings that the reference shows and the simple parts leave out. Look at the hands,
  feet and face before you write the list: fingers and toes that can be seen (an open hand has fingers; only a mitten
  or a fist has none), claws, teeth, lashes, whiskers - then seams, buttons, rivets, lettering.
Your blueprint will be built as a rough blockout and shown next to the reference so that you can correct it before modeling."""


def blueprint_invalid(problems: list[str]) -> str:
    return ("The blueprint could not be used:\n" + "\n".join(f"- {p}" for p in problems[:8])
            + "\nSend the complete corrected blueprint as ONE ```json block.")


def blockout_feedback(view: dict, notes: list[str], report_issues: list[str], silhouette: str, last_round: bool) -> str:
    lines = ["Your blueprint was built as a rough BLOCKOUT: plain solids only. Ignore missing detail and exact shapes."]
    if notes:
        lines.append("Adjustments made while reading the blueprint:")
        lines += [f"- {n}" for n in notes[:8]]
    lines.append(
        f"The image has six tiles: 1 = REFERENCE, 2 = the blockout from your estimated camera (azimuth "
        f"{view['azimuth']:.0f}, elevation {view['elevation']:.0f}), 3 = rear three-quarter view, 4 = FRONT, "
        "5 = RIGHT SIDE, 6 = TOP (orthographic, with metre rulers; numbered dots are the solid parts in blueprint "
        "order; colour patches are painted onto their part and have no number).")
    if silhouette:
        lines.append(silhouette)
        if "Where the outline differs" in silhouette:
            # the same lines as during the build, but here they are answered with numbers in a plan
            lines.append(
                "In the blueprint: two widths = change the \"size\" of the parts at that height by that ratio. An END "
                "in the wrong place = change that part's height by the distance and move its \"center\" z by half of "
                "it, so that its other end stays where it is (has to reach 0.10 m further DOWN: 0.10 more height, "
                "center z 0.05 lower; reaches 0.10 m too far UP: 0.10 less height, center z 0.05 lower). "
                "HIGHER / LOWER = lower / raise \"center\" z by that distance.")
    if report_issues:
        lines.append("Measured problems:")
        lines += [f"- {t}" for t in report_issues[:8]]
    lines.append(
        "Check ONLY the camera angle, proportions and placement:\n"
        "- Does tile 2 show the same sides of the subject as tile 1, turned the same way? If not, fix view.azimuth / "
        "view.elevation.\n"
        "- Is the overall width : depth : height right? Is every part the right size, in the right place, and "
        "touching what it is attached to?")
    if last_round:
        lines.append("If it is close enough, reply with exactly: OK\n"
                     "Otherwise reply with the complete corrected blueprint as ONE ```json block (this is the last correction).")
    else:
        lines.append("If it is close enough, reply with exactly: OK\n"
                     "Otherwise reply with the complete corrected blueprint as ONE ```json block.")
    return "\n".join(lines)


def step_plan(max_steps: int, limit: float | None, own: bool = False) -> str:
    """The sentence about the step budget. limit: the job's ceiling when the model may extend its steps
    (UNLIMITED when the job has none), else None."""
    if limit is None:
        return f"You have at most {max_steps} steps."
    whose = "You planned" if own else "The plan is"
    ceiling = ("This job has no step limit: it ends when you reply DONE." if limit == UNLIMITED else
               f"This job can take {limit} steps at most.")
    return (f"{whose} {max_steps} step{'s' if max_steps != 1 else ''} for the main build. That is a plan, not a limit: "
            f"reply DONE as soon as the model matches, and if it is not finished when the steps are used up, keep going - "
            f"write {MORE_STEPS} (how many more you need) on a line of its own above your ```python block. "
            f"{ceiling}")


def build_start(style: Style, notes: str, blueprint_brief: str | None, max_steps: int, colours: str = "",
                limit: float | None = None, own_plan: bool = False) -> str:
    """colours = vision.palette_text(...). This message stays in view for the whole build, so the measured colours
    remain available when parts are painted. limit / own_plan: see step_plan()."""
    if blueprint_brief:
        plan = f"""\
YOUR ACCEPTED BLUEPRINT (metres):
{blueprint_brief}

The blockout was only a check - the scene is EMPTY now. Build the real model step by step:
- follow the blueprint's part names, positions and sizes, but give each part its true shape (tapered, rounded,
  curved, hollow ...) with the right hh creator instead of a plain block;
- deviate from the blueprint wherever the rendered views show that it is wrong."""
    else:
        plan = """\
The scene is EMPTY. In your first reply state briefly: what the subject is, its real-world size in metres, and the
list of parts you will build. Then write step 1."""
    measured = f"\n\n{colours.strip()}" if colours.strip() else ""
    return f"""\
{_task_line(style, notes)}
{_IMAGES_NOTE}

{plan}{measured}

{step_plan(max_steps, limit, own_plan)} Begin with step 1: the main masses."""


def _clip(text: str, limit: int) -> str:
    text = text.rstrip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + f"\n... [{len(text) - limit} more characters not shown]"


def next_hint(report: dict, steps_used: int, max_steps: int, detail: bool = False, limit: float | None = None,
              outline: bool = False) -> str:
    """limit: the job's ceiling when the model may extend its own steps (UNLIMITED when the job has none), else None
    (max_steps is then final).
    outline: the SILHOUETTE lines of this feedback name places where the outline differs from the reference."""
    left = max_steps - steps_used
    room = (limit - steps_used) if limit is not None else 0
    how_many = "how many more you need" if room == UNLIMITED else f"how many more you need, up to {room}"
    blocking = report.get("blocking") or []
    missing = report.get("missing") or []
    if left <= 0 and room > 0:
        what = "the detail pass" if detail else "the main build"
        todo = ("There are ISSUES left to fix. " if blocking else
                "Planned parts are still missing. " if missing and not detail else "")
        return (f"Those were the steps planned for {what}. {todo}If the model is finished, reply with the single word DONE. "
                f"If it is not, keep going: write {MORE_STEPS} ({how_many}) on a line of its "
                "own, then short reasoning and ONE ```python block.")
    if left <= 0:
        return "That was the last step."
    if detail:
        first = ("sizes and positions that the SILHOUETTE lines still show as off (before anything is fused), "
                 if outline else "")
        head = ("Fix the ISSUES first. " if blocking else "") + (
            f"DETAIL PASS, {left} step{'s' if left != 1 else ''} left: compare the close-up pairs and take the next point "
            f"of the list - {first}flush colour areas (hh.inlay / hh.patch), seamless joins (hh.fuse), secondary forms and "
            "face details (hh.sculpt), small details, smooth surfaces. Reply DONE when the close-ups match.")
        return f"{head}\nReply with short reasoning and ONE ```python block, or the single word DONE."
    if left <= 2 and room > left:
        head = (f"{left} planned step{'s' if left != 1 else ''} left. " + ("Fix the ISSUES first. " if blocking else "")
                + f"If that will not be enough to finish the model properly, add the line {MORE_STEPS} to your reply.")
    elif left <= 2:
        head = f"Only {left} step{'s' if left != 1 else ''} left: fix the ISSUES and finish colours now."
    elif blocking:
        head = "Fix the ISSUES first, then continue."
    elif missing:
        head = "Continue with the planned parts that are not built yet."
    elif outline:
        head = ("All planned parts exist, but the SILHOUETTE lines show where the outline still differs from the "
                "reference. Fix those sizes and positions next - they matter more than any detail - then refine "
                "shapes, colours and characteristic details, or reply DONE if tile 2 already matches tile 1.")
    else:
        head = ("All planned parts exist. Compare tile 2 with tile 1 and refine what differs most - shapes, proportions, "
                "colours, characteristic details - or reply DONE if it already matches.")
    return f"{head}\nReply with short reasoning and ONE ```python block, or the single word DONE."


def step_feedback(step: int, max_steps: int, result: dict, report: dict, silhouette: str = "",
                  user_notes: list[str] | None = None, image: bool = True, problems: list[str] | None = None,
                  detail: bool = False, closeups: bool = False, limit: float | None = None,
                  outline: bool = False, textures: list[str] | None = None, texture_names: list[str] | None = None,
                  textures_left: int = 0) -> str:
    """textures: what became of the reply's TEXTURE lines (texture_news). texture_names / textures_left: the
    generated textures the job has, and how many more it can have - said in every feedback once there is one,
    because the message that announced a texture is compacted away long before the job ends."""
    lines = [f"STEP {step} RESULT: ok ({result.get('seconds', 0):.2f} s)"]
    lines += list(textures or [])
    out = (result.get("stdout") or "").strip()
    if out:
        lines.append("OUTPUT:\n" + _clip(out, 1800))
    for note in (result.get("notes") or [])[:8]:
        lines.append(f"NOTE: {note}")
    for p in problems or []:
        lines.append(f"HARNESS: {p}")
    lines.append(report["text"])
    if texture_names:
        more = (f"{textures_left} more can be made" if textures_left > 0 else "no more can be made in this job")
        lines.append(f"GENERATED TEXTURES of this job: {', '.join(texture_names)} - use them by name; {more}.")
    if silhouette:
        lines.append(silhouette)
    for n in user_notes or []:
        lines.append(f"MESSAGE FROM THE USER (follow it): {n}")
    if image:
        lines.append("The image shows the current scene (tiles 1-6 as described)."
                     + (f" {CLOSEUPS}" if closeups else ""))
    lines.append(f"Steps used: {step} of {max_steps}. " + next_hint(report, step, max_steps, detail, limit, outline))
    return "\n".join(lines)


def texture_news(news: dict) -> list[str]:
    """What became of the TEXTURE lines of a reply, for the message that answers it. `news` (see Agent._textures):
    ready [{name, mean, again}], failed [(name, why)], same [names], invalid [names as written], over [names],
    off (why the job has no generated textures, when it was asked for one), have [names], limit, image (the
    message carries a picture of the new ones). How many more can be made is said with the result of the step."""
    lines = []
    for t in news.get("ready") or []:
        name = t["name"]
        if t.get("again"):
            lines.append(f"TEXTURE '{name}' was made anew (average colour {t['mean']}): every part that wears it shows "
                         "the new image.")
        else:
            lines.append(f"TEXTURE '{name}' is ready (average colour {t['mean']}). Use it by name wherever a colour goes: "
                         f"color='{name}', hh.paint(obj, '{name}'), hh.patch(obj, '{name}', at, size); "
                         f"hh.texture(obj, '{name}', size=metres) also sets how large the pattern is.")
    for name, why in news.get("failed") or []:
        lines.append(f"TEXTURE '{name}' could NOT be made: {why} Ask for it again in other words, or work with plain "
                     "colours.")
    for name in news.get("same") or []:
        lines.append(f"TEXTURE '{name}' exists already and was not made again - just use the name. (Only a different "
                     "description after the colon makes a new image.)")
    for name in news.get("invalid") or []:
        lines.append(f"TEXTURE line not understood: {name!r} cannot be the name of a texture. Write it like this, with "
                     "a short snake_case name:  TEXTURE frog_skin: what the surface looks like and its colours")
    have = news.get("have") or []
    limit = int(news.get("limit") or 0)
    for name in news.get("over") or []:
        lines.append(f"TEXTURE '{name}' was not made: this job can have {limit} generated texture{'s' if limit != 1 else ''} "
                     "and has had them. " + (f"Use the ones there are ({', '.join(have)}) or plain colours." if have else
                                             "Use plain colours."))
    if news.get("off"):
        lines.append(f"TEXTURE lines are not acted on: {news['off']} Use plain colours, hh.patch and hh.gradient.")
    if news.get("image"):
        lines.append("The last image shows the new texture" + ("s, each" if len(news.get("ready") or []) != 1 else ",")
                     + " repeated 2 x 2 as it lies on a surface: check that it is what you asked for.")
    return lines


def steps_granted(asked: int, granted: int, total: int, limit: float) -> str:
    """The line that answers a request for more steps. A job without a limit always gets what it asks for."""
    if granted <= 0:
        return (f"No more steps can be added: this job is at its limit of {limit} steps. Finish with what you have - "
                "the most visible problems first.")
    if asked > granted:
        return (f"You asked for {asked} more steps; {granted} could be added - the limit of this job is {limit} steps. "
                f"You now have {total} steps in all. Use them for what is most visible.")
    return f"{granted} more step{'s' if granted != 1 else ''} added as you asked: you now have {total} in all."


def more_steps_ack(note: str) -> str:
    """The model asked for more steps but sent no code with the request."""
    return f"{note}\nSend the next step as short reasoning and ONE ```python block."


CLOSEUPS = ("The second image shows CLOSE-UPS of the same regions: top row = the reference (A, B, C ...), bottom row = "
            "your model from the same camera. The regions match only roughly - compare shapes, joins, colours and "
            "small details pair by pair.")


def detail_pass(style: Style, report: dict, blueprint: dict | None, steps: int, closeups: bool,
                forced: bool = False, extend: bool = False, proportions: list[str] | None = None,
                textures_left: int = 0, texture_names: list[str] | None = None) -> str:
    """The message that opens the detail pass, once the main forms are accepted.
    extend: the model may take more steps than `steps` by asking for them.
    textures_left / texture_names: how many generated textures the job can still have, and the ones it has.
    proportions: what the measurements still say against the sizes and positions (see Agent._proportions). With
    any of it the list begins there: detail on wrong proportions is wasted, and once parts are fused they can no
    longer be put right one by one."""
    off = [p for p in proportions or [] if p]
    opening = ("The steps for the main build are used up." if forced else
               "The parts are all there, but their sizes and positions are not right yet." if off else
               "The main forms stand.")
    lines = [f"DETAIL PASS. {opening} Now turn this assembly of simple shapes into a finished "
             f"{style.label.upper()} model."]
    if closeups:
        lines.append(CLOSEUPS)
    lines.append("Work through this list IN THIS ORDER - one or two points per step:" if off else
                 "Work through this list - one or two points per step, the most visible first:")
    points = []
    if off:
        points.append("PROPORTIONS FIRST: measured against the reference, the outline of your model is still off:\n"
                      + "\n".join(f"      - {p}" for p in off[:5])
                      + "\n    Put these sizes and positions right before anything else, and before any hh.fuse - parts "
                        "that are fused can no longer be moved or resized one by one. Use hh.resize / hh.place on the "
                        "parts named and look at tile 2 against tile 1. Go on with the rest of the list when the "
                        "SILHOUETTE lines are gone - or after two steps that did not bring the outline closer.")
    planned = [i["text"] for i in report.get("issues") or [] if i.get("code") == "patch_solid"]
    stuck = [e for e in report.get("stuck_on") or []]
    flush = ("FLUSH COLOUR AREAS: a colour that belongs to a surface must lie IN that surface. Built as a solid of "
             "its own it sticks out and looks glued on.")
    if stuck:
        flush += (" Shallow parts that lie on a bigger part right now: "
                  + ", ".join(f"'{e['part']}' on '{e['host']}' (sticks out {e['out'] * 1000:.0f} mm)" for e in stuck[:8])
                  + ". For each of them that is a colour area in the reference (belly, paw pad, patch, spot, panel, "
                    "label): hh.inlay(part, onto). Leave real bumps (nose, eyes, buttons, knobs) alone.")
    else:
        flush += " Paint such areas with hh.patch(obj, color, at, size); hh.inlay(part, onto) converts an existing solid."
    if planned:
        flush += " Planned as patches but still solids: " + "; ".join(t.split(":", 1)[1].split(".")[0].strip() for t in planned[:6]) + "."
    points.append(flush)
    points += list(style.detail)
    if has_finishes(style):
        points.append("MATERIALS: every part should say what it is made of - hh.finish(obj, 'fur'), also for a list of "
                      f"objects ({finishes.listing()}). The OBJECTS list shows the finish behind its colour; a colour "
                      "area without one is the same stuff as the surface it lies on, and parts without one get the "
                      "material of your blueprint. The fine surface itself is drawn by the harness in the final render "
                      "and the textures - do not model fibres, weave or grain.")
    if textures_left > 0:
        have = (f" The job has: {', '.join(texture_names)}." if texture_names else "")
        points.append("PATTERNS: where the reference shows a pattern or a varied surface and your model shows one even "
                      "colour - spots, stripes, scales, grain, weave, a print - ask for a generated texture with a line "
                      f"above the code block (TEXTURE name: what the surface looks like and its colours) and lay it on "
                      f"with hh.paint(obj, 'name') or hh.texture(obj, 'name', size=metres). {textures_left} more can "
                      f"be made in this job.{have} Parts of one even colour stay plain.")
    todo = (blueprint or {}).get("details") or []
    if todo:
        points.append("YOUR OWN LIST of small details from the blueprint: " + "; ".join(todo[:10])
                      + ". Add those that are visible in the reference and still missing.")
    lines += [f" {n}. {p}" for n, p in enumerate(points, 1)]
    budget = (f"{steps} steps are planned for this; if the list needs more, write {MORE_STEPS} on a line of its own."
              if extend else f"You have {steps} steps for this.")
    keep = "Do not redo what is already right." if off else "Do not redo what is already right, and keep the proportions."
    lines.append(f"{keep} {budget} "
                 "Reply with short reasoning and ONE ```python block. When nothing visible is left to improve, reply DONE.")
    return "\n".join(lines)


def flush_reminder(issues: list[dict]) -> str:
    """DONE in the detail pass while colour patches from the blueprint are still solids of their own."""
    names = [o for i in issues for o in i.get("objects") or []]
    lines = ["Before finishing: your blueprint planned these as FLUSH colour patches, but they are still separate "
             "solids that stick out of the surface:"]
    lines += [f"  - {i['text'].split('FLUSH: ', 1)[-1]}" for i in issues[:8]]
    lines.append("Reply with ONE ```python block that calls hh.inlay(part, onto) for each of them"
                 + (f" ({', '.join(names[:8])})" if names else "")
                 + ". Only if one of them really is a raised part in the reference, leave it - then reply DONE.")
    return "\n".join(lines)


def wants_joins(style: Style) -> bool:
    """Whether the detail list of the style asks for seamless joins (a low-poly model keeps its parts apart)."""
    return any(str(p).startswith("SEAMLESS JOINS") for p in style.detail)


def joins_reminder(joins: list[dict]) -> str:
    """DONE in the detail pass while round parts of one colour still enter each other as separate solids
    (spatial.open_joins): asked once, as a question with both answers - only the model knows what is one skin,
    and a model that is shown a call tends to make it."""
    def call(j: dict) -> str:
        parts = j["parts"]
        return ("hh.fuse([" + ", ".join(f"'{n}'" for n in parts[:12]) + (", ..." if len(parts) > 12 else "")
                + f"], '{j['name']}')")

    lines = ["Before finishing, one question about SEAMLESS JOINS from the list. Round parts of one colour still "
             "enter each other as separate solids, and a crease shows where they meet:"]
    lines += [f"  - {', '.join(j['parts'][:12])}{' ...' if len(j['parts']) > 12 else ''}" for j in joins[:4]]
    lines.append("What is the subject?")
    lines.append("A) Something alive or soft - a creature, a person, a cartoon character, a plush or vinyl toy of one, "
                 "a plant, a cloud: its head, body and limbs are ONE skin without creases. Melt them: "
                 + "; ".join(call(j) for j in joins[:4])
                 + " - and put parts in another colour that belong to the same skin (a shirt, trousers) into the "
                   "same call; colours, colour areas and finishes are kept. Things of their own stay out: eyes, "
                   "nose, a hat, shoes, tools. Reply with ONE ```python block.")
    lines.append("B) Something hard that is made of separate pieces - a machine, a robot, furniture, a vehicle, a "
                 "tool, a building: its seams belong to it. Leave it as it is and reply DONE.")
    return "\n".join(lines)


def detail_summary() -> str:
    """Stands in for the detail-pass message once it is compacted out of the context."""
    return ("[The DETAIL PASS began here. Its list: flush colour areas (hh.inlay / hh.patch); seamless joins "
            "(hh.fuse); secondary forms and face details (hh.sculpt); small details; smooth surfaces. "
            "The close-up image was removed to save space.]")


_ERROR_HINTS = (
    ("context is incorrect", "bpy.ops operators need UI context and fail in this headless session. Use hh helpers, "
                             "bpy.data or bmesh instead."),
    ("poll() failed", "bpy.ops operators need UI context and fail in this headless session. Use hh helpers, "
                      "bpy.data or bmesh instead."),
    ("is not defined", "Variables do not survive between steps - fetch objects again with hh.obj('name')."),
    ("has been removed", "That object no longer exists (it was replaced or joined). Fetch it again by name."),
    ("use_auto_smooth", "use_auto_smooth no longer exists - use hh.shade(obj, 'auto')."),
    ("BLENDER_EEVEE", "Do not touch render settings - the harness renders for you."),
)


def error_feedback(attempt: int, error: dict, last_ok_step: int, stdout: str = "", notes: list[str] | None = None,
                   errors_in_row: int = 1, textures: list[str] | None = None) -> str:
    """textures: what became of the reply's TEXTURE lines - a texture that was made stays, whatever the step did."""
    where = f" at line {error['line']}" if error.get("line") else ""
    src = f": `{error['source']}`" if error.get("source") else ""
    state = (f"the scene is exactly as it was after step {last_ok_step}" if last_ok_step
             else "the scene is still empty")
    lines = [f"STEP {attempt} FAILED - nothing was changed ({state}).",
             f"{error.get('type', 'Error')}{where}{src}",
             "  " + _clip(str(error.get("message", "")), 1500).replace("\n", "\n  ")]
    lines += list(textures or [])
    msg = str(error.get("message", ""))
    for key, hint in _ERROR_HINTS:
        if key in msg:
            lines.append("HINT: " + hint)
            break
    if stdout.strip():
        lines.append("OUTPUT before the error:\n" + _clip(stdout.strip(), 800))
    for note in (notes or [])[:5]:
        lines.append(f"NOTE: {note}")
    if errors_in_row >= 3:
        lines.append("Several attempts have failed in a row. Take a simpler route: fewer parts in this step, plain hh "
                     "helpers only, no bpy.ops.")
    lines.append("Send the corrected step as ONE ```python block.")
    return "\n".join(lines)


def guard_feedback(violations: list[str], textures: list[str] | None = None) -> str:
    """textures: what became of the reply's TEXTURE lines - a texture that was made stays, whatever the step did."""
    return ("STEP REJECTED before running - nothing was changed. It uses things that are not available here:\n"
            + "\n".join(f"- {v}" for v in violations[:8])
            + "\nOnly modeling code is allowed (hh, bpy.data, bmesh, mathutils, math, numpy). The harness saves, renders "
              "and exports by itself.\n" + "".join(f"{line}\n" for line in textures or [])
            + "Send the step again as ONE ```python block without those calls.")


def truncated_feedback() -> str:
    return ("Your reply was cut off before the code block ended, so nothing was run. Send a shorter step: less "
            "reasoning, fewer parts - ONE complete ```python block.")


def no_action_feedback() -> str:
    return ("I found neither a ```python block nor DONE in your reply, so nothing happened. Reply with ONE ```python "
            "block containing the next modeling step, or with the single word DONE if the model is finished.")


def no_blueprint_feedback(error: str = "") -> str:
    extra = f" ({error})" if error else ""
    return (f"I could not read a JSON blueprint from your reply{extra}. Reply with ONE ```json block in the structure "
            "given above - valid JSON, numbers only in the numeric fields.")


def done_rejected(blocking: list[str]) -> str:
    return ("Not finished yet - the measurements still show problems:\n" + "\n".join(f"- {b}" for b in blocking[:6])
            + "\nFix them in ONE ```python block. If they are intentional, reply DONE again.")


def nothing_built() -> str:
    return "Nothing has been built yet. Send step 1 as ONE ```python block."


def final_check(style: Style, steps_left: int, extend: bool = False) -> str:
    left = (f"{steps_left} step{'s' if steps_left != 1 else ''} left"
            + (f"; write {MORE_STEPS} if you need more" if extend else ""))
    return f"""\
FINAL CHECK before the model is delivered. Look at the last feedback image once more and compare tile 2 (your model)
with tile 1 (the reference), part by part:
- silhouette and proportions (is anything too thin, too short, too small, misplaced?)
- parts that exist in the reference but are missing in your model
- colours and materials
- does it read as a {style.label.upper()} model?
Name the most visible remaining differences. If any of them is worth fixing, fix the most important ones now with ONE
```python block ({left}). If the model is a faithful {style.label} version
of the reference, reply DONE."""


def followup_request(text: str, extra_steps: int, extend: bool = False) -> str:
    budget = (f"{extra_steps} steps are planned for it; if it takes more, write {MORE_STEPS} on a line of its own"
              if extend else f"you have up to {extra_steps} more steps")
    return f"""\
REQUEST FROM THE USER for the finished model: {text.strip()}
The image and report below show the model as it is now. Apply the request - {budget} -
then reply DONE. Reply with short reasoning and ONE ```python block."""


def summarise_feedback(step: int, report: dict) -> str:
    """One line that stands in for an old feedback message once it is compacted out of the context."""
    s = report.get("summary") or {}
    issues = [i["code"] for i in report.get("issues") or [] if i.get("level") != "info"]
    tail = ("issues: " + ", ".join(sorted(set(issues)))) if issues else "no issues"
    return (f"[step {step} ran ok: {s.get('objects', 0)} objects, {s.get('tris', 0):,} triangles; {tail}. "
            "Older report and image removed to save space.]")
