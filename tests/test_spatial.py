import copy
import math

import pytest

from harness import spatial
from harness.styles import get_style


def obj(name, center, size, tris=100, color="#AA3322", **extra):
    half = [s / 2 for s in size]
    o = {"name": name, "type": "MESH", "verts": tris // 2, "faces": tris // 2, "tris": tris, "shading": "smooth",
         "parent": None, "modifiers": [], "center": list(center), "size": list(size),
         "min": [c - h for c, h in zip(center, half)], "max": [c + h for c, h in zip(center, half)],
         "materials": [{"name": "m", "hex": color, "roughness": 0.5, "metallic": 0.0, "alpha": 1.0,
                        "gradient": False, "textured": False, "emissive": False}] if color else []}
    o.update(extra)
    return o


def scene(objects, pairs=()):
    for i, o in enumerate(objects, 1):
        o["id"] = i
    mn = [min(o["min"][k] for o in objects) for k in range(3)]
    mx = [max(o["max"][k] for o in objects) for k in range(3)]
    size = [mx[k] - mn[k] for k in range(3)]
    return {"empty": False, "objects": objects, "pairs": [dict(p) for p in pairs],
            "bounds": {"min": mn, "max": mx, "size": size, "center": [(mn[k] + mx[k]) / 2 for k in range(3)]},
            "tolerance": 0.004, "counts": {"objects": len(objects), "tris": sum(o["tris"] for o in objects),
                                           "verts": 0, "materials": 1}}


def codes(report):
    return [i["code"] for i in report["issues"]]


TABLE = [obj("top", (0, 0, 0.72), (1.2, 0.7, 0.04)), obj("leg_L", (-0.5, 0, 0.35), (0.05, 0.05, 0.7)),
         obj("leg_R", (0.5, 0, 0.35), (0.05, 0.05, 0.7))]
TOUCHING = [{"a": "top", "b": "leg_L", "kind": "touching", "gap": 0.0, "precise": True},
            {"a": "top", "b": "leg_R", "kind": "touching", "gap": 0.0, "precise": True}]


def test_empty_scene():
    report = spatial.analyze({"empty": True, "objects": [], "pairs": []})
    assert report["empty"] and report["blocking"] and "empty" in report["text"].lower()


def test_clean_scene_has_no_issues():
    report = spatial.analyze(scene(copy.deepcopy(TABLE), TOUCHING))
    assert not report["blocking"], report["blocking"]
    assert "ISSUES: none" in report["text"]
    assert report["touches"]["top"] == ["leg_L", "leg_R"]
    assert report["summary"]["objects"] == 3 and report["summary"]["tris"] == 300


def test_floating_part_is_reported_with_its_gap_and_a_fix():
    objects = copy.deepcopy(TABLE) + [obj("vase", (0, 0, 1.0), (0.1, 0.1, 0.2))]
    pairs = TOUCHING + [{"a": "vase", "b": "top", "kind": "near", "gap": 0.16, "precise": True}]
    report = spatial.analyze(scene(objects, pairs))
    assert "floating" in codes(report)
    text = next(i["text"] for i in report["issues"] if i["code"] == "floating")
    assert "'vase'" in text and "0.16" in text and "hh." in text
    assert report["blocking"]


def test_model_below_or_above_the_ground():
    sunk = copy.deepcopy(TABLE)
    for o in sunk:
        for key in ("center", "min", "max"):
            o[key][2] -= 0.2
    assert "ground" in codes(spatial.analyze(scene(sunk, TOUCHING)))


def test_hidden_and_duplicate_parts():
    objects = copy.deepcopy(TABLE) + [obj("pearl", (0, 0, 0.72), (0.02, 0.02, 0.02)),
                                      obj("leg_copy", (0.5, 0, 0.35), (0.05, 0.05, 0.7))]
    pairs = TOUCHING + [{"a": "pearl", "b": "top", "kind": "a_inside_b", "gap": 0.0, "precise": True},
                        {"a": "leg_copy", "b": "leg_R", "kind": "intersects", "gap": 0.0, "precise": True},
                        {"a": "leg_copy", "b": "top", "kind": "touching", "gap": 0.0, "precise": True}]
    found = codes(spatial.analyze(scene(objects, pairs)))
    assert "hidden" in found and "duplicate" in found


ARM = [obj("body", (0, 0, 0.14), (0.38, 0.34, 0.28)), obj("arm_R", (0.23, -0.05, 0.2), (0.23, 0.14, 0.15)),
       obj("hand_R", (0.31, -0.09, 0.21), (0.147, 0.129, 0.04))]
HELD = [{"a": "body", "b": "arm_R", "kind": "intersects", "gap": 0.0, "precise": True},
        {"a": "arm_R", "b": "hand_R", "kind": "intersects", "gap": 0.0, "precise": True}]
# what Blender measures (hh_spatial._bar_ends) for a flat hand that is centred on the end point of its arm
END = {"bar": "arm_R", "part": "hand_R", "depth": 0.12, "radius": 0.045, "length": 0.25, "wide": 0.09, "shows": 0.9,
       "dir": [0.87, -0.31, -0.37], "tip": True}


def arm_scene(change=None, objects=None, pairs=None):
    raw = scene(copy.deepcopy(objects or ARM), pairs or HELD)
    raw["ends"] = [dict(END, **(change or {}))]
    return raw


def test_a_part_that_lies_over_the_end_of_a_limb_is_an_issue_with_its_fix():
    """A hand belongs at the tip of its arm. One that lies over the arm's end touches it, floats nowhere and is
    hidden nowhere - and still looks wrong, so it is measured and said."""
    report = spatial.analyze(arm_scene())
    assert codes(report) == ["attachment"]
    text = report["blocking"][0]
    assert text.startswith("ATTACHMENT: 'hand_R' lies over the end of 'arm_R' instead of going on from it: it covers "
                           "the last 0.12 m of 'arm_R', whose round end sticks out of it.")
    assert text.endswith(" Fix e.g. hh.stick('hand_R', 'arm_R', 'tip')")
    assert " ! ATTACHMENT: 'hand_R'" in report["text"] and "ISSUES: none" not in report["text"]
    assert report["summary"]["warnings"] == 1


@pytest.mark.parametrize("change, why", [
    ({"depth": 0.06}, "it begins at the end of the limb, sunk in a little"),
    ({"shows": 0.1}, "the end of the limb is hidden in it: a ball of a hand, a shoe"),
    ({"tip": False}, "that end of the limb is the one in the body"),
    ({"wide": 0.045}, "it is no wider than the limb: a paw, a toe cap, a thinner limb, a dot on the end"),
    ({"length": 0.08}, "it is far bigger than the limb: the limb is attached to it"),
])
def test_what_is_made_that_way_is_no_attachment_issue(change, why):
    report = spatial.analyze(arm_scene(change))
    assert "attachment" not in codes(report) and not report["blocking"], why


def test_a_limb_that_leans_on_a_part_is_no_attachment_issue():
    """An arm that rests on a thigh: the thigh hangs on the body, it does not go on from the arm."""
    objects = ARM[:2] + [obj("leg_R", (0.31, -0.09, 0.12), (0.17, 0.26, 0.18))]
    pairs = [HELD[0], {"a": "arm_R", "b": "leg_R", "kind": "intersects", "gap": 0.0, "precise": True},
             {"a": "body", "b": "leg_R", "kind": "intersects", "gap": 0.0, "precise": True}]
    assert "attachment" not in codes(spatial.analyze(arm_scene({"part": "leg_R"}, objects, pairs)))
    # what the part carries itself does not make it another part's
    objects = ARM + [obj("ring", (0.33, -0.09, 0.23), (0.02, 0.02, 0.02))]
    pairs = HELD + [{"a": "hand_R", "b": "ring", "kind": "touching", "gap": 0.0, "precise": True}]
    assert "attachment" in codes(spatial.analyze(arm_scene(None, objects, pairs)))


def test_the_twin_of_an_attachment_issue_is_said_briefly():
    objects = ARM + [obj("arm_L", (-0.23, -0.05, 0.2), (0.23, 0.14, 0.15)), obj("hand_L", (-0.31, -0.09, 0.21), (0.147, 0.129, 0.04))]
    pairs = HELD + [{"a": "body", "b": "arm_L", "kind": "intersects", "gap": 0.0, "precise": True},
                    {"a": "arm_L", "b": "hand_L", "kind": "intersects", "gap": 0.0, "precise": True}]
    raw = scene(copy.deepcopy(objects), pairs)
    raw["ends"] = [END, dict(END, bar="arm_L", part="hand_L", shows=0.8), dict(END, bar="arm_L", part="hand_L")]
    report = spatial.analyze(raw)
    assert [i["objects"] for i in report["issues"]] == [["hand_R", "arm_R"], ["hand_L", "arm_L"]], "one per part"
    assert report["blocking"][1] == ("ATTACHMENT: the same holds for 'hand_L' at the end of 'arm_L'. "
                                     "Fix e.g. hh.stick('hand_L', 'arm_L', 'tip')")


def test_a_report_without_end_measurements_is_as_before():
    raw = arm_scene()
    del raw["ends"]
    assert codes(spatial.analyze(raw)) == []


CUB = [obj("body", (0, 0, 0.25), (0.3, 0.26, 0.34), color="#8B5A2B"), obj("head", (0, 0, 0.5), (0.26, 0.26, 0.26), color="#8B5A2B"),
        obj("arm_R", (0.18, 0, 0.26), (0.24, 0.08, 0.2), color="#8B5A2B"), obj("arm_L", (-0.18, 0, 0.26), (0.24, 0.08, 0.2), color="#8B5A2B"),
        obj("nose", (0, -0.13, 0.5), (0.05, 0.05, 0.05), color="#222222")]
INTO = [{"a": a, "b": b, "kind": "intersects", "gap": 0.0, "precise": True}
        for a, b in (("body", "head"), ("body", "arm_R"), ("body", "arm_L"), ("head", "nose"))]


def test_round_parts_of_one_colour_that_enter_each_other_are_joins_that_still_show():
    """What hh.fuse is for: the head, body and limbs of a creature built from balls and capsules. The list goes
    to the model when it wants to finish the detail pass without having melted them."""
    report = spatial.analyze(scene(copy.deepcopy(CUB), INTO))
    assert report["joins"] == [{"parts": ["body", "head", "arm_R", "arm_L"], "name": "body"}], "the nose is another colour"
    assert codes(report) == ["ground"], "the joins are no issue of their own - they are a point of the detail list"
    # without a part called body: the part the others grow out of comes first and gives the name
    renamed = [dict(o, name="chest") if o["name"] == "body" else o for o in copy.deepcopy(CUB)]
    pairs = [dict(p, a="chest") if p["a"] == "body" else p for p in INTO]
    assert spatial.open_joins(renamed, pairs) == [{"parts": ["chest", "head", "arm_R", "arm_L"], "name": "chest"}]


@pytest.mark.parametrize("change, left", [
    ({"fused": True}, []),                                                  # melted already: not a second time
    ({"shading": "auto"}, []),                                              # sharp edges
    ({"planes": [0.14, 0.14, 0.09, 0.09, 0.07, 0.07, 0.004]}, []),          # a box, also a rounded one
    ({"planes": [0.39, 0.39, 0.03, 0.03, 0.03, 0.03, 0.002]}, []),          # a slab or a disc
    ({"planes": [0.07, 0.07, 0.05, 0.05, 0.05, 0.05, 0.05]}, ["body", "head", "arm_R", "arm_L"]),   # a coarse cylinder
    ({"materials": []}, []),                                                # no colour yet
    ({"materials": [{"hex": "#8B5A2B", "finish": "metal"}]}, []),           # said to be of metal: it does not flow
    ({"materials": [{"hex": "#8B5A2B", "finish": "fur"}]}, ["body", "head", "arm_R", "arm_L"]),
])
def test_what_is_hard_or_melted_already_has_no_joins_to_melt(change, left):
    objects = [dict(o, **change) if o["name"] == "body" else o for o in copy.deepcopy(CUB)]
    found = spatial.open_joins(objects, INTO)
    assert [n for j in found for n in j["parts"]] == left


def test_parts_that_only_touch_or_differ_in_colour_are_no_joins():
    touching = [dict(p, kind="touching") for p in INTO]
    assert spatial.open_joins(copy.deepcopy(CUB), touching) == []
    dressed = [dict(o, materials=[dict(o["materials"][0], hex="#2E5AAC")]) if o["name"] == "body" else o
               for o in copy.deepcopy(CUB)]
    assert spatial.open_joins(dressed, INTO) == [], "a shirt and the arms that come out of it are two things"
    near = [dict(o, materials=[dict(o["materials"][0], hex="#8B5E2F")]) if o["name"] == "head" else o
            for o in copy.deepcopy(CUB)]
    assert len(spatial.open_joins(near, INTO)) == 1, "nearly the same colour is the same skin"
    speck = copy.deepcopy(CUB) + [obj("mole", (0, -0.13, 0.3), (0.01, 0.01, 0.01), color="#8B5A2B")]
    pairs = INTO + [{"a": "body", "b": "mole", "kind": "intersects", "gap": 0.0, "precise": True}]
    assert "mole" not in spatial.open_joins(speck, pairs)[0]["parts"]


def test_unpainted_parts_are_listed():
    objects = copy.deepcopy(TABLE)
    objects[1]["materials"] = []
    report = spatial.analyze(scene(objects, TOUCHING))
    assert "NO COLOUR" in report["text"] and "leg_L" in report["text"]


def test_changes_between_steps():
    before = scene(copy.deepcopy(TABLE), TOUCHING)
    after_objects = copy.deepcopy(TABLE)[:2] + [obj("drawer", (0, 0, 0.6), (0.4, 0.5, 0.1))]
    after_objects[0]["size"][0] = 1.5
    after = scene(after_objects, TOUCHING[:1] + [{"a": "drawer", "b": "top", "kind": "touching", "gap": 0, "precise": True}])
    report = spatial.analyze(after, prev=before)
    line = next(l for l in report["text"].splitlines() if l.startswith("CHANGES"))
    assert "+ drawer" in line and "leg_R" in line


BLUEPRINT = {"subject": "table", "symmetry": "x", "view": {"azimuth": 30, "elevation": 15}, "dimensions": [1.2, 0.7, 0.74],
             "parts": [{"name": "top", "shape": "box", "size": [1.2, 0.7, 0.04], "center": [0, 0, 0.72]},
                       {"name": "leg", "shape": "box", "size": [0.05, 0.05, 0.7], "center": [0.5, 0, 0.35], "mirror_x": True},
                       {"name": "drawer", "shape": "box", "size": [0.4, 0.5, 0.1], "center": [0, 0, 0.65]}]}


def test_blueprint_is_normalised_and_mirrored_parts_expand():
    bp, notes = spatial.normalize_blueprint(copy.deepcopy(BLUEPRINT))
    names = [p["name"] for p in bp["parts"]]
    assert "top" in names and "drawer" in names and len([n for n in names if n.startswith("leg")]) == 2
    assert bp["view"]["azimuth"] == 30 and isinstance(notes, list)
    brief = spatial.blueprint_brief(bp)
    assert "table" in brief and "drawer" in brief


def test_blueprint_problems_are_explained():
    with pytest.raises(spatial.BlueprintError) as err:
        spatial.normalize_blueprint({"subject": "x", "parts": []})
    assert err.value.problems
    with pytest.raises(spatial.BlueprintError):
        spatial.normalize_blueprint(["not", "an", "object"])


def test_blueprint_progress_and_deviation():
    bp, _ = spatial.normalize_blueprint(copy.deepcopy(BLUEPRINT))
    objects = copy.deepcopy(TABLE)
    objects[0] = obj("top", (0, 0, 0.72), (2.4, 0.7, 0.04))          # twice as wide as planned
    report = spatial.analyze(scene(objects, TOUCHING), blueprint=bp)
    text = report["text"]
    assert "BLUEPRINT: 3/4 planned parts built" in text and "drawer" in text
    assert "differs from plan" in text and "top" in text
    assert report["missing"] == ["drawer"]


def test_parts_melted_into_another_object_count_as_built():
    bp, _ = spatial.normalize_blueprint(copy.deepcopy(BLUEPRINT))
    fused = obj("table", (0, 0, 0.37), (1.2, 0.7, 0.74), merged=["top", "leg_L", "leg_R"])
    report = spatial.analyze(scene([fused]), blueprint=bp)
    assert "BLUEPRINT: 3/4 planned parts built" in report["text"]
    assert "melted into 'table': top" in report["text"]
    assert report["missing"] == ["drawer"]


# The way a local model wrote its arms and straps in a real job: like hh.limb, by two end points and a radius.
LIMBS = {"subject": "toy", "symmetry": "x", "parts": [
    {"name": "body", "shape": "sphere", "size": [0.4, 0.3, 0.5], "center": [0, 0, 0.25], "color": "#FFFFFF"},
    {"name": "strap_L", "shape": "limb", "start": [-0.15, -0.10, 0.42], "end": [-0.15, 0.12, 0.40], "radius": 0.03,
     "color": "#FFE438", "mirror_x": True, "note": "yellow shoulder strap"},
    {"name": "arm_L", "shape": "limb", "start": [-0.18, 0, 0.38], "end": [-0.60, -0.05, 0.30], "radius": 0.07,
     "color": "#FFD9AC", "mirror_x": True, "note": "short thick outstretched arm"}]}


def axis_of(part):
    """World direction of the part's length axis."""
    m = spatial._rot_matrix(part["rot"])
    k = "xyz".index(part["axis"])
    return [m[i][k] for i in range(3)]


def test_a_bar_may_be_given_by_its_two_end_points():
    bp, notes = spatial.normalize_blueprint(copy.deepcopy(LIMBS))
    assert not notes, notes                               # nothing skipped, nothing guessed
    parts = {p["name"]: p for p in bp["parts"]}
    assert set(parts) == {"body", "strap_L", "strap_R", "arm_L", "arm_R"}
    arm = parts["arm_L"]
    length = math.dist([-0.18, 0, 0.38], [-0.60, -0.05, 0.30])
    assert arm["shape"] == "capsule" and arm["axis"] == "z" and arm["pair"]
    assert arm["center"] == pytest.approx([-0.39, -0.025, 0.34])
    assert arm["size"] == pytest.approx([0.14, 0.14, length + 0.14], abs=1e-4)     # round ends beyond the points
    start, end, radius = spatial.bar_ends(arm)
    assert start == pytest.approx([-0.18, 0, 0.38], abs=2e-4) and end == pytest.approx([-0.60, -0.05, 0.30], abs=2e-4)
    assert radius == pytest.approx(0.07)
    start, end, _ = spatial.bar_ends(parts["arm_R"])                              # the twin is the mirror image
    assert start == pytest.approx([0.18, 0, 0.38], abs=2e-4) and end == pytest.approx([0.60, -0.05, 0.30], abs=2e-4)
    lo, hi = spatial.part_extent(arm)
    assert lo[0] < -0.6 and hi[0] > -0.18 and hi[2] - lo[2] < 0.3, "the extent follows the tilt"
    brief = spatial.blueprint_brief(bp)
    assert "arm_L: capsule, c(-0.39, -0.025, 0.34), from (-0.18, 0, 0.38) to (-0.6, -0.05, 0.3) radius 0.07, #FFD9AC" in brief
    assert "strap_R: capsule, c(0.15, 0.01, 0.41), from (0.15, -0.1, 0.42) to (0.15, 0.12, 0.4) radius 0.03" in brief
    assert "body: sphere, c(0, 0, 0.25), s(0.4, 0.3, 0.5), #FFFFFF" in brief


@pytest.mark.parametrize("direction", [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
                                       (1, 1, 1), (-0.3, 0.2, -0.9), (0.02, 0.01, 1), (0.5, -0.8, 0.1)])
def test_a_bar_points_from_its_start_to_its_end(direction):
    start = [0.1, 0.2, 0.5]
    end = [start[i] + 0.3 * direction[i] for i in range(3)]
    bp, _ = spatial.normalize_blueprint({"parts": [
        {"name": "floor", "shape": "box", "size": [3, 3, 0.02], "center": [0, 0, -0.5]},
        {"name": "bar", "shape": "cylinder", "from": start, "to": end, "diameter": 0.04}]})
    bar = bp["parts"][1]
    length = math.dist(start, end)
    assert axis_of(bar) == pytest.approx([0.3 * c / length for c in direction], abs=1e-4)
    assert bar["size"] == pytest.approx([0.04, 0.04, length], abs=1e-4)            # a cylinder ends at the points
    assert bar["rot"][2] == 0, "no turn about the vertical: an upright bar keeps its cross-section square"
    assert "-0.0" not in str(bar["rot"])


def test_a_part_with_size_and_centre_is_not_mistaken_for_a_bar():
    seat = {"name": "seat", "shape": "box", "size": [0.4, 0.4, 0.05], "center": [0, 0, 0.45],
            "top": [0, 0, 0.475], "bottom": [0, 0, 0.425]}
    bp, _ = spatial.normalize_blueprint({"parts": [seat]})
    assert bp["parts"][0]["size"] == [0.4, 0.4, 0.05] and bp["parts"][0]["rot"] == [0, 0, 0]
    # "start"/"end" can mean nothing else: they give a part without "rot" its direction ...
    leaning = {"name": "pole", "shape": "cylinder", "size": [0.04, 0.04, 0.5], "center": [0.1, 0, 0.2],
               "start": [0, 0, 0], "end": [0.3, 0, 0.4]}
    bp, _ = spatial.normalize_blueprint({"parts": [leaning]})
    assert axis_of(bp["parts"][0]) == pytest.approx([0.6, 0, 0.8], abs=1e-4)
    assert bp["parts"][0]["size"] == pytest.approx([0.04, 0.04, 0.5])
    # ... but a part that is described completely the usual way stays as it is
    bp, _ = spatial.normalize_blueprint({"parts": [dict(leaning, rot=[0, 20, 0])]})
    assert bp["parts"][0]["rot"] == [0, 20, 0] and bp["parts"][0]["size"] == [0.04, 0.04, 0.5]
    assert bp["parts"][0]["center"][:2] == [0.1, 0], "the given centre, not the middle of the two points"
    # a leg given by "bottom" and "top" alone is a bar
    bp, _ = spatial.normalize_blueprint({"parts": [{"name": "leg", "shape": "cylinder", "bottom": [0.2, 0, 0],
                                                    "top": [0.2, 0, 0.5], "radius": 0.03, "mirror_x": True}]})
    assert [p["name"] for p in bp["parts"]] == ["leg_R", "leg_L"]
    assert bp["parts"][1]["center"] == [-0.2, 0, 0.25] and bp["parts"][1]["size"] == [0.06, 0.06, 0.5]
    assert spatial.bar_ends(bp["parts"][0]) is None, "an upright bar is clear from its centre and size"


def test_the_thickness_of_a_bar():
    def bar(**fields):
        bp, notes = spatial.normalize_blueprint({"parts": [dict({"name": "bar", "shape": "box", "start": [0, 0, 0],
                                                                 "end": [0, 0, 0.5]}, **fields)]})
        return bp["parts"][0]["size"], notes

    assert bar(radius=0.02, radius_end=0.05)[0] == [0.1, 0.1, 0.5]                 # a tapered bar: its thick end
    assert bar(width=0.08, depth=0.03)[0] == [0.08, 0.03, 0.5]
    assert bar(thickness=0.06)[0] == [0.06, 0.06, 0.5]
    assert bar(size=0.05)[0] == [0.05, 0.05, 0.5]
    assert bar(size=[0.05, 0.02])[0] == [0.05, 0.02, 0.5]
    assert bar(size=[0.05, 0.9, 0.02])[0] == [0.05, 0.02, 0.5], "the longest side is the length; the points give that"
    size, notes = bar()
    assert size == [0.12, 0.12, 0.5] and "no radius given" in notes[0] and "0.06 m" in notes[0]


def test_a_bar_without_length_is_skipped_with_its_reason():
    bp, notes = spatial.normalize_blueprint({"parts": [
        {"name": "body", "shape": "sphere", "size": [0.2, 0.2, 0.2], "center": [0, 0, 0.1]},
        {"name": "arm", "shape": "limb", "start": [0.1, 0, 0.1], "end": [0.1, 0, 0.1], "radius": 0.02},
        {"name": "tail", "shape": "limb", "start": [0, 0.1, 0.1], "end": "behind", "radius": 0.02}]})
    assert [p["name"] for p in bp["parts"]] == ["body"]
    assert any("arm: start and end are the same point" in n for n in notes), notes
    assert any("tail.center must be [x, y, z]" in n for n in notes), notes
    assert len(notes) == 2, "nothing is said about a guess for a part that is not used"


def test_a_painted_line_may_be_given_by_its_two_end_points():
    bp, notes = spatial.normalize_blueprint({"parts": [
        {"name": "head", "shape": "sphere", "size": [0.4, 0.4, 0.4], "center": [0, 0, 0.2]},
        {"name": "mouth", "shape": "patch", "on": "head", "start": [-0.06, -0.19, 0.12], "end": [0.06, -0.19, 0.12],
         "width": 0.012, "color": "#B0503C"}]})
    assert not notes, notes
    mouth = bp["parts"][1]
    assert mouth["shape"] == "patch" and mouth["on"] == "head" and mouth["flat"] == [0.12, 0.012]
    assert mouth["center"] == [0, -0.19, 0.12] and mouth["rot"] == [0, 0, 0]
    assert "mouth: FLUSH colour patch on 'head', c(0, -0.19, 0.12), 0.12 x 0.012, #B0503C" in spatial.blueprint_brief(bp)


# What a local model wrote for a toy robot in a real run: round parts the way the modeling helpers take them.
ROUND = {"subject": "toy robot", "symmetry": "x", "parts": [
    {"name": "body", "shape": "box", "size": [0.36, 0.26, 0.37], "center": [0, 0, 0.415], "color": "#60BDDA"},
    {"name": "eye", "shape": "sphere", "radius": 0.045, "center": [0.07, -0.12, 0.72], "color": "#1E1E1E", "mirror_x": True},
    {"name": "neck", "shape": "cylinder", "radius": 0.03, "height": 0.06, "center": [0, 0, 0.60], "color": "#736F6C"},
    {"name": "leg", "shape": "cylinder", "radius": 0.035, "height": 0.16, "center": [0.06, 0, 0.08], "mirror_x": True},
    {"name": "antenna_ball", "shape": "sphere", "radius": 0.035, "center": [0, 0, 0.955], "color": "#FF7558"}]}


def test_round_parts_may_give_a_radius_and_a_height():
    bp, notes = spatial.normalize_blueprint(copy.deepcopy(ROUND))
    assert not notes, notes
    sizes = {p["name"]: p["size"] for p in bp["parts"]}
    assert sizes["eye_R"] == sizes["eye_L"] == [0.09, 0.09, 0.09]
    assert sizes["neck"] == [0.06, 0.06, 0.06] and sizes["leg_L"] == [0.07, 0.07, 0.16]
    assert sizes["antenna_ball"] == [0.07, 0.07, 0.07] and len(bp["parts"]) == 7


def test_other_ways_to_give_a_size():
    def one(**fields):
        part = dict({"name": "p", "center": [0, 0, 1]}, **fields)
        bp, notes = spatial.normalize_blueprint({"parts": [{"name": "floor", "shape": "box", "size": [2, 2, 0.1],
                                                            "center": [0, 0, 0.05]}, part]})
        return bp["parts"][-1], notes

    axle, _ = one(shape="cylinder", radius=0.02, height=0.5, axis="x")
    assert axle["size"] == [0.5, 0.04, 0.04] and axle["axis"] == "x"
    wheel, _ = one(shape="cylinder", radius=0.12, length=0.05, axis="x")
    assert wheel["size"] == [0.05, 0.24, 0.24] and wheel["axis"] == "x", "the axis given is kept, not guessed"
    pill, _ = one(shape="capsule", radius=0.05, height=0.06)
    assert pill["size"] == [0.1, 0.1, 0.1], "a capsule cannot be shorter than its two round ends"
    cone, notes = one(shape="cone", radius=0.1)
    assert cone["size"] == [0.2, 0.2, 0.2] and "no height given for the cone" in notes[0]
    egg, _ = one(shape="sphere", radii=[0.1, 0.05, 0.2])
    assert egg["size"] == [0.2, 0.1, 0.4]
    tall, _ = one(shape="sphere", radius=0.1, height=0.3)
    assert tall["size"] == [0.2, 0.2, 0.3]
    ring, _ = one(shape="torus", radius=0.2, tube=0.03)
    assert ring["size"] == pytest.approx([0.46, 0.46, 0.06]) and ring["axis"] == "z"
    crate, _ = one(shape="box", width=0.4, depth=0.3, height=0.2)
    assert crate["size"] == [0.4, 0.3, 0.2]
    spot, _ = one(shape="patch", on="floor", radius=0.05, center=[0, 0, 0.1])
    assert spot["flat"] == [0.1, 0.1]
    with pytest.raises(spatial.BlueprintError) as err:           # nothing to go by at all: still an error
        spatial.normalize_blueprint({"parts": [{"name": "blob", "shape": "sphere", "center": [0, 0, 1]}]})
    assert "blob.size must be [x, y, z]" in err.value.problems[0]


def test_a_patch_can_be_a_rectangle():
    def outline(name, **fields):
        bp, _ = spatial.normalize_blueprint({"parts": [
            {"name": "body", "shape": "box", "size": [0.4, 0.3, 0.4], "center": [0, 0, 0.2]},
            dict({"name": name, "shape": "patch", "on": "body", "size": [0.16, 0.1], "center": [0, -0.15, 0.2]}, **fields)]})
        return bp["parts"][1]["outline"], spatial.blueprint_brief(bp)

    assert outline("belly")[0] == "oval"                              # the default
    said, brief = outline("badge", outline="rect")
    assert said == "rect" and "badge: FLUSH rectangular colour patch on 'body'" in brief
    assert outline("chest_panel", note="flat yellow rectangle painted on the chest")[0] == "rect"   # plain from the words
    assert outline("screen")[0] == "rect" and outline("round_label")[0] == "oval"
    assert outline("window", outline="oval")[0] == "oval", "what the plan says outright counts"
    bp, _ = spatial.normalize_blueprint({"parts": [{"name": "body", "shape": "box", "size": [1, 1, 1], "center": [0, 0, 0.5]}]})
    assert bp["parts"][0]["outline"] is None, "only a patch has an outline"


def test_style_budget_and_low_poly_lint():
    heavy = copy.deepcopy(TABLE)
    heavy[0]["tris"] = 9000
    report = spatial.analyze(scene(heavy, TOUCHING), style=get_style("lowpoly"))
    assert "STYLE (Low Poly)" in report["text"] and "5,000" in report["text"]
    assert any(c in codes(report) for c in ("budget", "tri_budget", "style")), codes(report)


def test_number_formatting():
    assert spatial.fnum(20, 0) == "20" and spatial.fnum(0.5, 3) == "0.5" and spatial.fnum(1.250, 3) == "1.25"


BEAR = {"subject": "bear", "symmetry": "x", "dimensions": [0.2, 0.2, 0.3], "details": ["smile", {"name": "toe lines"}],
        "parts": [{"name": "belly", "shape": "patch", "on": "body", "size": [0.1, 0.02, 0.12], "center": [0, -0.07, 0.14],
                   "color": "#F5DEB3"},
                  {"name": "body", "shape": "sphere", "size": [0.17, 0.15, 0.19], "center": [0, 0, 0.145], "color": "#9B6B4A"},
                  {"name": "leg", "shape": "capsule", "size": [0.07, 0.16, 0.07], "center": [0.05, -0.07, 0.035], "mirror_x": True},
                  {"name": "pad", "shape": "marking", "on": "leg", "size": [0.04, 0.01, 0.04], "center": [0.05, -0.15, 0.035],
                   "mirror_x": True},
                  {"name": "spot", "shape": "patch", "size": [0.03, 0.03, 0.01], "center": [0.0, 0.0, 0.24]},
                  {"name": "tag", "shape": "patch", "on": "nowhere", "size": [0.02, 0.01, 0.02], "center": [0.06, -0.15, 0.05]}]}


def test_colour_patches_are_surface_areas_not_solids():
    bp, notes = spatial.normalize_blueprint(copy.deepcopy(BEAR))
    shapes = [p["shape"] for p in bp["parts"]]
    assert shapes == ["sphere", "capsule", "capsule", "patch", "patch", "patch", "patch", "patch"], "solids come first"
    on = {p["name"]: p["on"] for p in bp["parts"] if p["shape"] == "patch"}
    assert on["belly"] == "body" and on["pad_R"] == "leg_R" and on["pad_L"] == "leg_L"
    assert on["spot"] == "body", "without a name the part whose surface is nearest is used"
    assert on["tag"] == "leg_R" and any("nowhere" in n for n in notes), notes
    assert bp["dimensions"] == pytest.approx([0.17, 0.225, 0.24], abs=0.001), "patches do not add to the size of the model"
    assert bp["details"] == ["smile", "toe lines"]
    brief = spatial.blueprint_brief(bp)
    assert "belly: FLUSH colour patch on 'body'" in brief and "0.12 x 0.1," in brief, brief
    assert "small details for the end: smile; toe lines" in brief


def test_a_blueprint_of_patches_only_falls_back_to_solids():
    bp, notes = spatial.normalize_blueprint({"parts": [{"name": "a", "shape": "patch", "size": [0.1, 0.1, 0.1], "center": [0, 0, 0.05]}]})
    assert bp["parts"][0]["shape"] == "sphere" and any("solid" in n for n in notes)


def bear_scene(belly=None, **body_extra):
    body = obj("body", (0, 0, 0.145), (0.17, 0.15, 0.19), color="#9B6B4A", **body_extra)
    legs = [obj("leg_L", (-0.05, -0.07, 0.035), (0.07, 0.16, 0.07), color="#9B6B4A"),
            obj("leg_R", (0.05, -0.07, 0.035), (0.07, 0.16, 0.07), color="#9B6B4A")]
    pairs = [{"a": "body", "b": "leg_L", "kind": "intersects", "gap": 0.0, "precise": True},
             {"a": "body", "b": "leg_R", "kind": "intersects", "gap": 0.0, "precise": True}]
    objects = [body] + legs
    if belly:
        objects.append(belly)
        pairs.append({"a": "body", "b": "belly", "kind": "intersects", "gap": 0.0, "precise": True,
                      "small": "belly", "out": 0.021, "held": 0.4})
    return scene(objects, pairs)


AREA = {"hex": "#F5DEB3", "center": [0.0, -0.068, 0.142], "size": [0.098, 0.02, 0.118], "faces": 150, "share": 0.07, "area": 0.009}


def test_a_painted_patch_counts_as_built_by_name_or_by_position():
    bp, _ = spatial.normalize_blueprint(copy.deepcopy(BEAR))
    nothing = spatial.analyze(bear_scene(), blueprint=bp)
    assert "belly" in nothing["missing"]
    named = spatial.analyze(bear_scene(merged=["belly"], areas=[AREA]), blueprint=bp)
    assert "belly" not in named["missing"] and "flush colour patches on 'body': belly" in named["text"]
    assert "flush colour areas: #F5DEB3 at (0, -0.068, 0.142) 0.118 x 0.098" in named["text"], named["text"]
    unnamed = spatial.analyze(bear_scene(areas=[AREA]), blueprint=bp)
    assert "belly" not in unnamed["missing"], "an area at the planned place is the patch"
    assert "pad_L" in unnamed["missing"], "an area somewhere else is not"
    assert named["areas"] == 1 and nothing["areas"] == 0


def test_a_patch_that_is_still_a_solid_is_pointed_out():
    bp, _ = spatial.normalize_blueprint(copy.deepcopy(BEAR))
    belly = obj("belly", (0, -0.065, 0.14), (0.10, 0.05, 0.12), color="#F5DEB3")
    report = spatial.analyze(bear_scene(belly), blueprint=bp)
    issue = next(i for i in report["issues"] if i["code"] == "patch_solid")
    assert issue["level"] == "info" and issue["objects"] == ["belly"]
    assert "sticks out 0.021 m" in issue["text"] and "hh.inlay('belly', 'body')" in issue["text"]
    assert "belly" not in report["missing"] and not report["blocking"]
    assert [e["part"] for e in report["stuck_on"]] == ["belly"]
    assert report["stuck_on"][0]["host"] == "body"


def test_only_shallow_parts_in_another_colour_are_flush_candidates():
    def stuck(name, size, out, color="#F5DEB3"):
        part = obj(name, (0, -0.07, 0.14), size, color=color)
        body = obj("body", (0, 0, 0.145), (0.17, 0.15, 0.19), color="#9B6B4A")
        pair = {"a": "body", "b": name, "kind": "intersects", "gap": 0.0, "precise": True, "small": name, "out": out, "held": 0.3}
        return [e["part"] for e in spatial.analyze(scene([body, part], [pair]))["stuck_on"]]
    assert stuck("chest_patch", (0.10, 0.05, 0.12), 0.02) == ["chest_patch"]
    assert stuck("bump", (0.05, 0.05, 0.05), 0.04) == [], "a part that stands out far is a real form"
    assert stuck("fur", (0.10, 0.05, 0.12), 0.02, color="#9B6B4A") == [], "the same colour is not a marking"
    assert stuck("nose", (0.03, 0.02, 0.03), 0.008) == [], "noses, eyes and buttons are raised on purpose"


def test_a_patch_may_give_its_size_as_width_and_height():
    """What a real model wrote on its first try: two numbers for a patch - a marking has no thickness."""
    bp, notes = spatial.normalize_blueprint({"subject": "bear", "parts": [
        {"name": "body", "shape": "sphere", "size": [0.2, 0.18, 0.24], "center": [0, 0, 0.12], "color": "#7D5A3C"},
        {"name": "belly_patch", "shape": "patch", "on": "body", "size": [0.11, 0.13], "center": [0, -0.09, 0.12], "color": "#E8D5B0"},
        {"name": "spot", "shape": "patch", "on": "body", "size": 0.03, "center": [0, 0, 0.24]},
        {"name": "foot_pad_L", "shape": "patch", "on": "body", "size": [0.06, 0.05], "center": [-0.05, -0.08, 0.03], "mirror_x": True},
        {"name": "old_style", "shape": "patch", "on": "body", "size": [0.04, 0.01, 0.05], "center": [0.05, -0.08, 0.15]}]})
    assert not [n for n in notes if "Skipped" in n], notes
    parts = {p["name"]: p for p in bp["parts"]}
    assert parts["belly_patch"]["flat"] == [0.11, 0.13] and parts["spot"]["flat"] == [0.03, 0.03]
    assert parts["foot_pad_L"]["flat"] == [0.06, 0.05] and parts["foot_pad_R"]["center"][0] == 0.05
    assert parts["old_style"]["flat"] is None and parts["body"]["flat"] is None
    assert spatial.patch_extent(parts["belly_patch"]) == (0.13, 0.11)
    assert "belly_patch: FLUSH colour patch on 'body', c(0, -0.09, 0.12), 0.13 x 0.11" in spatial.blueprint_brief(bp)
    with pytest.raises(spatial.BlueprintError):
        spatial.normalize_blueprint({"parts": [{"name": "body", "shape": "sphere", "size": [0.2, 0.2], "center": [0, 0, 0.1]}]})


# --------------------------------------------------------------------------- planned patches vs painted areas

SITTING = {"subject": "sitting bear", "symmetry": "x", "dimensions": [0.5, 0.33, 0.55],
           "parts": [{"name": "body", "shape": "sphere", "size": [0.3, 0.28, 0.32], "center": [0, 0, 0.2], "color": "#7D5A3C"},
                     {"name": "leg", "shape": "capsule", "size": [0.1, 0.24, 0.1], "center": [0.12, -0.1, 0.06], "mirror_x": True},
                     {"name": "belly_patch", "shape": "patch", "on": "body", "size": [0.12, 0.14], "center": [0, -0.08, 0.17],
                      "color": "#F0D8A8"},
                     {"name": "muzzle_patch", "shape": "patch", "on": "body", "size": [0.09, 0.07], "center": [0, -0.09, 0.39],
                      "color": "#F0D8A8"},
                     {"name": "foot_pad", "shape": "patch", "on": "leg", "size": [0.07, 0.06], "center": [0.12, -0.17, 0.06],
                      "color": "#F0D8A8", "mirror_x": True}]}


def cream(center, size=(0.08, 0.03, 0.06), hex_="#F0D8A8"):
    return {"hex": hex_, "center": list(center), "size": list(size), "faces": 200, "share": 0.01, "area": 0.004}


def fused_bear(areas):
    parts = ["body", "leg_L", "leg_R"]
    return scene([obj("bear", (0, -0.03, 0.275), (0.5, 0.33, 0.55), tris=60000, color="#7D5A3C", merged=parts, areas=areas)])


BELLY, MUZZLE = cream((0, -0.07, 0.2), (0.14, 0.05, 0.17)), cream((0, -0.1, 0.41), (0.1, 0.02, 0.08))
SOLE_L, SOLE_R = cream((-0.2, -0.2, 0.05)), cream((0.2, -0.2, 0.05))     # the legs ended up wider apart than planned


def test_a_patch_is_recognised_where_the_model_moved_its_part():
    """From a real run: the soles were painted, but on legs that stood 8 cm further out than in the plan -
    and the report said a foot pad was 'not built yet'."""
    bp, _ = spatial.normalize_blueprint(copy.deepcopy(SITTING))
    pads = sorted(p["name"] for p in bp["parts"] if p["name"].startswith("foot_pad"))
    assert len(pads) == 2
    report = spatial.analyze(fused_bear([BELLY, MUZZLE, SOLE_L, SOLE_R]), blueprint=bp)
    assert report["missing"] == [], report["missing"]
    assert "flush colour patches on 'bear': " in report["text"]
    for name in ("belly_patch", "muzzle_patch", *pads):
        assert name in report["text"].split("flush colour patches on 'bear': ")[1].splitlines()[0]


def test_one_painted_area_counts_for_one_planned_patch():
    bp, _ = spatial.normalize_blueprint(copy.deepcopy(SITTING))
    left, right = [p["name"] for p in bp["parts"] if p["name"].startswith("foot_pad") and p["center"][0] < 0][0], \
                  [p["name"] for p in bp["parts"] if p["name"].startswith("foot_pad") and p["center"][0] > 0][0]
    only_left = spatial.analyze(fused_bear([BELLY, MUZZLE, SOLE_L]), blueprint=bp)
    assert only_left["missing"] == [right], "the sole on the other side is not this pad"
    only_belly = spatial.analyze(fused_bear([BELLY]), blueprint=bp)
    assert sorted(only_belly["missing"]) == sorted([left, right, "muzzle_patch"]), "the belly area is the belly patch only"
    # two areas near one planned patch: the nearer one is it, the other one is nobody's
    two = spatial.analyze(fused_bear([BELLY, cream((0.02, -0.07, 0.24), (0.03, 0.02, 0.03))]), blueprint=bp)
    assert "belly_patch" not in two["missing"] and "muzzle_patch" in two["missing"]


def test_an_area_of_another_colour_is_not_the_planned_patch():
    bp, _ = spatial.normalize_blueprint(copy.deepcopy(SITTING))
    nose = cream((0, -0.1, 0.4), (0.03, 0.02, 0.02), "#1A1A1A")
    report = spatial.analyze(fused_bear([BELLY, nose]), blueprint=bp)
    assert "muzzle_patch" in report["missing"], "a black nose where the cream muzzle should be"
    paler = spatial.analyze(fused_bear([BELLY, cream((0, -0.1, 0.4), hex_="#FFF2D6")]), blueprint=bp)
    assert "muzzle_patch" not in paler["missing"], "a slightly different cream is still the muzzle"


def test_a_patch_known_by_name_keeps_its_area():
    """'belly_patch' was inlaid (its name is known). Its area must not be handed to another planned patch."""
    bp, _ = spatial.normalize_blueprint(copy.deepcopy(SITTING))
    bear = fused_bear([BELLY])
    bear["objects"][0]["merged"] += ["belly_patch"]
    report = spatial.analyze(bear, blueprint=bp)
    assert "belly_patch" not in report["missing"] and "muzzle_patch" in report["missing"]
    assert spatial.match_patches([], [], [], 1.0) == {}


def _plan(*parts):
    return spatial.normalize_blueprint({"parts": [dict({"shape": "box", "size": [0.2, 0.2, 0.2], "center": [0, 0, 0.1]}, **p)
                                                  for p in parts]})


def test_a_part_can_say_what_it_is_made_of():
    bp, notes = _plan({"name": "body", "color": "#9B6B4A", "material": "fur"},
                      {"name": "frame", "color": "#B9BCC2", "material": "Brushed Steel"},          # a word for metal
                      {"name": "seat", "color": "#9C6B3F", "finish": "wood"},                      # another spelling of the field
                      {"name": "blob", "color": "#22AA44"},
                      {"name": "odd", "color": "#334455", "material": "unobtainium"},
                      {"name": "flat", "color": "#445566", "material": "plain"},
                      {"name": "ear", "color": "#9B6B4A", "material": "plush", "center": [0.1, 0, 0.3], "mirror_x": True})
    made = {p["name"]: p["finish"] for p in bp["parts"]}
    assert made == {"body": "fur", "frame": "metal", "seat": "wood", "blob": None, "odd": None, "flat": None,
                    "ear_R": "fur", "ear_L": "fur"} or made == {"body": "fur", "frame": "metal", "seat": "wood", "blob": None,
                                                                "odd": None, "flat": None, "ear_L": "fur", "ear_R": "fur"}, made
    assert any("unobtainium" in n and "leather" in n for n in notes), notes
    assert not any("plain" in n for n in notes)


def test_the_brief_names_the_material_next_to_the_colour():
    bp, _ = _plan({"name": "body", "color": "#9B6B4A", "material": "fur"}, {"name": "eye", "color": "#111111"},
                  {"name": "belly", "shape": "patch", "on": "body", "size": [0.08, 0.1], "center": [0, -0.1, 0.1],
                   "color": "#F5DEB3", "material": "fabric"})
    brief = spatial.blueprint_brief(bp)
    assert "colour and what it is made of" in brief
    assert "#9B6B4A fur" in brief and "#F5DEB3 fabric" in brief and "#111111\n" in brief + "\n"
    plain, _ = _plan({"name": "body", "color": "#9B6B4A"})
    assert "made of" not in spatial.blueprint_brief(plain)


def test_the_report_names_the_finish_of_an_object():
    body = obj("body", (0, 0, 0.1), (0.2, 0.2, 0.2), color="#9B6B4A")
    body["materials"][0]["finish"] = "fur"
    eye = obj("eye", (0, -0.1, 0.12), (0.04, 0.04, 0.04), color="#111111")
    eye["materials"][0]["finish"] = ""
    text = spatial.analyze(scene([body, eye]), None, get_style("cartoon"), None)["text"]
    assert "#9B6B4A fur" in text and "#111111 fur" not in text and "#111111" in text


def test_each_colour_of_an_object_is_listed_with_its_own_finish():
    """From a real job: '#FFD9AC skin+#FFB78B+#96544F plastic' read as 'the body is plastic', and six steps went
    into making it skin again and again. Now every colour carries its own finish."""
    body = obj("body", (0, 0, 0.1), (0.2, 0.2, 0.2), color="#FFD9AC")
    body["materials"][0]["finish"] = "skin"
    body["materials"] += [dict(body["materials"][0], hex="#FFB78B", finish=""),
                          dict(body["materials"][0], hex="#96544F", finish="plastic")]
    plain = obj("stand", (0.5, 0, 0.1), (0.2, 0.2, 0.2), color="#333333")
    bare = obj("blank", (1.0, 0, 0.1), (0.2, 0.2, 0.2), color=None)
    text = spatial.analyze(scene([body, plain, bare]), None, get_style("cartoon"), None)["text"]
    assert "#FFD9AC (skin) + #FFB78B + #96544F (plastic)" in text
    assert "skin+" not in text and "#96544F plastic" not in text
    line = next(l for l in text.splitlines() if "stand" in l and "#333333" in l)
    assert "(" not in line.split("#333333", 1)[1][:3], "one colour without a finish stays a bare colour"
    assert spatial._colours([]) == "unpainted" and spatial._colours([{"hex": "#111111", "finish": "rubber"}]) == "#111111 rubber"


def test_the_report_says_which_parts_a_step_placed_or_sized():
    """Painting a colour area re-cuts the faces of a part and gives it a colour more, but leaves it where it is:
    such a step did not work on the part's size or position."""
    before = scene(copy.deepcopy(TABLE), TOUCHING)
    objects = copy.deepcopy(TABLE) + [obj("drawer", (0, 0, 0.6), (0.4, 0.5, 0.1))]
    objects[0]["tris"] += 40                                                 # 'top' got a painted patch
    objects[0]["materials"].append(dict(objects[0]["materials"][0], hex="#FFFFFF"))
    objects[1]["center"][0] -= 0.05                                          # 'leg_L' was moved
    objects[1]["min"][0] -= 0.05
    objects[1]["max"][0] -= 0.05
    objects[2]["size"][2] = 0.6                                              # 'leg_R' was made shorter
    diff = spatial.analyze(scene(objects, TOUCHING), prev=before)["diff"]
    assert sorted(diff["touched"]) == ["drawer", "leg_L", "leg_R"]
    assert any(c.startswith("top (") for c in diff["changed"]) and "top" not in diff["touched"]
    assert spatial.analyze(before, prev=before)["diff"]["touched"] == []
