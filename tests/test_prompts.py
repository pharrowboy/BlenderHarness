"""What the model is told: the rules about flush colour areas and the detail pass."""
import pytest

from harness import prompts
from harness.styles import STYLES, get_style


@pytest.mark.parametrize("key", sorted(STYLES))
def test_every_style_explains_flush_colour_areas_and_has_a_detail_checklist(key):
    style = get_style(key)
    system = prompts.system_prompt(style, "5.1")
    assert "hh.patch(obj, color, at, size" in system and "hh.inlay(part, onto)" in system
    assert "NOT a separate solid" in system and "DETAIL PASS" in system
    assert len(style.detail) >= 3 and all(len(point) > 40 for point in style.detail)
    text = prompts.detail_pass(style, {"issues": [], "stuck_on": []}, None, 5, closeups=True)
    assert text.startswith("DETAIL PASS. The main forms stand.") and style.label.upper() in text
    assert "CLOSE-UPS" in text and "FLUSH COLOUR AREAS" in text and "You have 5 steps" in text
    for point in style.detail:
        assert point in text


@pytest.mark.parametrize("key", sorted(STYLES))
def test_every_style_is_told_where_a_part_that_continues_a_limb_begins(key):
    """From a real job: asked three times to put the hand on the tip of the arm, the model centred it on the arm's
    end point each time. The rule, the issue and the helper say what 'on the tip' means."""
    system = " ".join(prompts.system_prompt(get_style(key), "5.1").split())
    assert "ATTACHMENT (a part lies over the end of a limb instead of going on from it)" in system
    assert "BEGINS where the limb ends: hh.stick(part, limb, 'tip') puts it there." in system
    assert "direction='tip' with a limb as the base: hh.stick('hand_L', 'arm_L', 'tip') puts the hand on the free end" in system
    assert "hh.join: a piece without a colour takes the colour of the first piece that has one" in system


def test_the_blueprint_request_offers_the_patch_shape():
    text = prompts.blueprint_request(get_style("cartoon"), "", [10, 10, 90, 90])
    assert '"shape": "patch", "on": "body", "size": [width, height]' in text and '"details"' in text
    assert "is not a solid" in text and "no thickness" in text


def test_smooth_styles_are_finer_than_before_and_low_poly_stays_low():
    assert get_style("cartoon").params["segments"] >= 48 and get_style("realistic").params["segments"] >= 64
    assert get_style("stylized").params["segments"] >= 32 and get_style("lowpoly").params["segments"] <= 8
    assert get_style("lowpoly").tri_budget == 5000 and get_style("cartoon").tri_budget >= 100_000
    assert get_style("realistic").params["fuse_res"] > get_style("cartoon").params["fuse_res"] > get_style("lowpoly").params["fuse_res"]


def test_the_detail_pass_names_the_parts_that_stick_out_and_the_planned_details():
    report = {"issues": [{"code": "patch_solid", "level": "info", "objects": ["belly"],
                          "text": "FLUSH: 'belly' is a colour patch in your blueprint, but it is a separate solid and sticks "
                                  "out 0.021 m. hh.inlay('belly', 'body') turns it into a flush colour area of that surface."}],
              "stuck_on": [{"part": "belly", "host": "body", "out": 0.021, "held": 0.4, "ratio": 0.19},
                           {"part": "paw_L", "host": "leg_L", "out": 0.012, "held": 0.3, "ratio": 0.3}]}
    text = prompts.detail_pass(get_style("cartoon"), report, {"details": ["stitched smile", "toe lines"]}, 4, closeups=False)
    assert "'belly' on 'body' (sticks out 21 mm)" in text and "'paw_L' on 'leg_L' (sticks out 12 mm)" in text
    assert "Leave real bumps" in text and "stitched smile; toe lines" in text
    assert "CLOSE-UPS" not in text, "no close-up image, no mention of it"
    forced = prompts.detail_pass(get_style("cartoon"), {}, None, 3, closeups=True, forced=True)
    assert forced.startswith("DETAIL PASS. The steps for the main build are used up.")

    reminder = prompts.flush_reminder(report["issues"])
    assert reminder.startswith("Before finishing") and "hh.inlay('belly', 'body')" in reminder and "(belly)" in reminder


def test_the_reminder_for_joins_gives_the_call_for_every_group_and_leaves_the_choice():
    joins = [{"parts": ["chest", "head", "arm_R", "arm_L", "hand_R", "hand_L"], "name": "chest"},
             {"parts": ["pants", "leg_L", "leg_R"], "name": "pants"}]
    text = prompts.joins_reminder(joins)
    assert text.startswith("Before finishing, one question about SEAMLESS JOINS from the list.")
    assert "\n  - chest, head, arm_R, arm_L, hand_R, hand_L\n  - pants, leg_L, leg_R\nWhat is the subject?\n" in text
    assert ("Melt them: hh.fuse(['chest', 'head', 'arm_R', 'arm_L', 'hand_R', 'hand_L'], 'chest'); "
            "hh.fuse(['pants', 'leg_L', 'leg_R'], 'pants') - and put parts in another colour") in text
    # both answers are spelled out: a model that is only shown a call makes it, also for a machine
    assert "\nA) Something alive or soft" in text and "Reply with ONE ```python block.\nB) Something hard" in text
    assert "a machine, a robot, furniture, a vehicle" in text and text.endswith("Leave it as it is and reply DONE.")
    many = prompts.joins_reminder([{"parts": [f"p{i}" for i in range(20)], "name": "p0"}] * 6)
    assert many.count("hh.fuse(") == 4 and "'p11', ...], 'p0')" in many and "'p12'" not in many


@pytest.mark.parametrize("key, wanted", [("cartoon", True), ("stylized", True), ("realistic", True), ("lowpoly", False)])
def test_styles_that_ask_for_seamless_joins_are_reminded_of_them(key, wanted):
    assert prompts.wants_joins(get_style(key)) is wanted


def test_feedback_in_the_detail_pass_points_at_the_closeups():
    report = {"text": "SPATIAL REPORT", "blocking": [], "missing": []}
    normal = prompts.step_feedback(3, 14, {"seconds": 0.2}, report)
    detail = prompts.step_feedback(9, 12, {"seconds": 0.2}, report, detail=True, closeups=True)
    assert "CLOSE-UPS" not in normal and "DETAIL PASS" not in normal
    assert "The second image shows CLOSE-UPS" in detail and "DETAIL PASS, 3 steps left" in detail
    assert "DONE" in detail
    last = prompts.step_feedback(12, 12, {"seconds": 0.2}, report, detail=True, closeups=True)
    assert "That was the last step." in last


def test_the_api_reference_documents_the_new_helpers():
    api = prompts.api_reference()
    assert "hh.patch(obj, color, at, size" in api and "hh.inlay(part, onto)" in api


def test_measured_colours_go_into_the_plan_request_and_stay_for_the_build():
    colours = ("COLOURS MEASURED IN THE IMAGE (hex - share of the picture - where):\n"
               "   #B0794E - 12% - subject, all over\n   Take the colours of the parts from this list.")
    request = prompts.blueprint_request(get_style("cartoon"), "", [10, 10, 90, 90], colours)
    assert " 5. Choose the colour of every part from these measurements.\n    COLOURS MEASURED IN THE IMAGE" in request
    assert "#B0794E - 12% - subject, all over" in request
    assert request.index(" 5. Choose the colour") < request.index("Then answer with ONE ```json block")
    assert " 5. " not in prompts.blueprint_request(get_style("cartoon"), "", [10, 10, 90, 90])
    start = prompts.build_start(get_style("cartoon"), "", "  body: sphere ...", 12, colours)
    assert "#B0794E - 12%" in start and start.index("YOUR ACCEPTED BLUEPRINT") < start.index("COLOURS MEASURED")
    assert start.rstrip().endswith("Begin with step 1: the main masses.")
    assert "COLOURS MEASURED" not in prompts.build_start(get_style("cartoon"), "", None, 12)


def test_the_model_is_told_about_finishes_where_the_style_draws_them():
    from harness import finishes
    for key, style in STYLES.items():
        system = prompts.system_prompt(style, "5.1")
        request = prompts.blueprint_request(style, "", [10, 10, 90, 90])
        if style.params["finish"] > 0:
            assert prompts.has_finishes(style)
            assert "MADE OF" in system and "hh.finish('body', 'fur')" in system and finishes.listing() in system, key
            assert "never model such" in system                      # fibres and pores are the harness's job
            assert '"color": "#RRGGBB", "material": "plastic",' in request and '- "material": what THIS part is made of' in request, key
            assert finishes.listing() in request
        else:
            assert not prompts.has_finishes(style)
            assert "MADE OF" not in system and '"material"' not in request, key


def test_the_api_reference_documents_finishes():
    api = prompts.api_reference()
    assert "finish='fur'" in api and "hh.finish(obj, 'fur')" in api and "hh.finishes()" in api
    for name in ("plastic", "metal", "wood", "fabric", "fur", "leather", "stone", "rubber", "ceramic", "clay", "skin", "glass"):
        assert name in api, name


# --------------------------------------------------------------------------- generated textures

@pytest.mark.parametrize("key", sorted(STYLES))
def test_the_model_learns_about_generated_textures_only_when_the_job_has_them(key):
    style = get_style(key)
    without = prompts.system_prompt(style, "5.1")
    assert "There are no textures or images" in without and "GENERATED TEXTURES" not in without
    assert "hh.texture(" not in without and "TEXTURE " not in without, "a model uses what it is shown"
    with_them = prompts.system_prompt(style, "5.1", textures=8)
    assert "There are no textures or images" not in with_them
    assert "TEXTURE frog_skin: bumpy green frog skin" in with_them and "ABOVE the ```python block" in with_them
    assert "This job can have 8 generated textures." in with_them and "ask for it ONCE" in with_them
    assert "hh.texture(obj, 'frog_skin', size=None, relief=None, tint=None)" in with_them and "hh.textures()" in with_them
    assert "In the blueprint, colours are always '#RRGGBB'" in with_them
    assert with_them.index("GENERATED TEXTURES\n") < with_them.index("THE hh API")
    assert ("a textured part needs no finish" in with_them) == prompts.has_finishes(style)
    assert "This job can have 1 generated texture." in prompts.system_prompt(style, "5.1", textures=1)


def test_the_api_reference_can_leave_the_textures_out():
    full, bare = prompts.api_reference(), prompts.api_reference(textures=False)
    assert "TEXTURES (images that were made for you" in full and "hh.textures()" in full
    assert "TEXTURES" not in bare and "hh.texture" not in bare
    assert bare == full[:full.index("\n\nTEXTURES (")], "nothing else is lost"


def test_the_model_is_told_what_became_of_its_texture_lines():
    lines = prompts.texture_news({
        "ready": [{"name": "frog_skin", "mean": "#3A7F2B", "again": False}, {"name": "bark", "mean": "#70502A", "again": True}],
        "failed": [("scales", "The image service is overloaded.")], "same": ["wood"], "invalid": ["2 fast!"],
        "over": ["cloth"], "have": ["frog_skin", "bark", "wood"], "limit": 3, "image": True})
    text = "\n".join(lines)
    assert "TEXTURE 'frog_skin' is ready (average colour #3A7F2B)" in text and "color='frog_skin'" in text
    assert "hh.texture(obj, 'frog_skin', size=metres)" in text
    assert "TEXTURE 'bark' was made anew (average colour #70502A): every part that wears it shows the new image." in text
    assert ("TEXTURE 'scales' could NOT be made: The image service is overloaded. Ask for it again in other words, "
            "or work with plain colours.") in text
    assert "TEXTURE 'wood' exists already and was not made again - just use the name." in text
    assert "'2 fast!' cannot be the name of a texture" in text and "TEXTURE frog_skin: what the surface looks like" in text
    assert "TEXTURE 'cloth' was not made: this job can have 3 generated textures and has had them. " \
           "Use the ones there are (frog_skin, bark, wood) or plain colours." in text
    assert lines[-1].startswith("The last image shows the new textures, each repeated 2 x 2")
    one = prompts.texture_news({"ready": [{"name": "skin", "mean": "#112233", "again": False}], "image": True})
    assert one[-1].startswith("The last image shows the new texture, repeated")
    off = prompts.texture_news({"off": "the plan's allowance for generated images is used up."})
    assert off == ["TEXTURE lines are not acted on: the plan's allowance for generated images is used up. "
                   "Use plain colours, hh.patch and hh.gradient."]
    assert prompts.texture_news({}) == []


def test_every_answer_to_a_step_carries_the_news_about_its_textures():
    news = ["TEXTURE 'skin' is ready (average colour #112233)."]
    report = {"text": "SPATIAL REPORT", "blocking": [], "missing": []}
    ok = prompts.step_feedback(3, 8, {"seconds": 0.2}, report, textures=news, texture_names=["skin", "bark"], textures_left=6)
    assert ok.index("STEP 3 RESULT: ok") < ok.index(news[0]) < ok.index("SPATIAL REPORT")
    assert "GENERATED TEXTURES of this job: skin, bark - use them by name; 6 more can be made." in ok
    spent = prompts.step_feedback(3, 8, {"seconds": 0.2}, report, texture_names=["skin"], textures_left=0)
    assert "GENERATED TEXTURES of this job: skin - use them by name; no more can be made in this job." in spent
    assert "GENERATED TEXTURES" not in prompts.step_feedback(3, 8, {"seconds": 0.2}, report)
    failed = prompts.error_feedback(3, {"type": "HHError", "message": "boom"}, 2, textures=news)
    assert news[0] in failed and failed.rstrip().endswith("Send the corrected step as ONE ```python block.")
    rejected = prompts.guard_feedback(["import os"], news)
    assert news[0] in rejected and rejected.rstrip().endswith("without those calls.")
    assert "TEXTURE" not in prompts.guard_feedback(["import os"])


def test_the_detail_pass_asks_for_patterns_while_textures_can_still_be_made():
    style = get_style("cartoon")
    report = {"issues": [], "stuck_on": []}
    plain = prompts.detail_pass(style, report, None, 5, closeups=False)
    assert "PATTERNS" not in plain
    text = prompts.detail_pass(style, report, None, 5, closeups=False, textures_left=3, texture_names=["skin"])
    assert "PATTERNS: where the reference shows a pattern" in text and "3 more can be made in this job. The job has: skin." in text
    assert "(TEXTURE name: what the surface looks like and its colours)" in text
