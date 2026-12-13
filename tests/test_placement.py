"""Sizes and positions come first: what the harness does when the model's outline drifts away from the reference.

From a real job: a step lifted and flattened the biggest part of a figure, the overlap with the reference fell
from 85% to 80%, nothing was said, the one hint about it was withdrawn as 'not comparable' although the model had
never worked on it, and the detail pass then told the model to keep its proportions. Everything here runs against
a scripted model and scripted measurements, so no Blender is needed."""
from __future__ import annotations

import json

from PIL import Image

from harness import prompts, vision
from harness.agent import Agent, EXTRA_BLOCKOUT_ROUNDS, Observation
from harness.config import Settings
from harness.llm import LLMResult
from harness.styles import get_style

CODE = "```python\nhh.box('part')\n```"
REPORT = {"text": "SPATIAL REPORT", "blocking": [], "missing": [], "issues": [], "summary": {}}
NARROW = {"key": "upper-middle:narrower", "kind": "width", "way": "narrower", "top": 0.30, "bottom": 0.48, "gap": 0.19,
          "objects": ["cap", "head"],
          "text": "30-48% from the top (about z 0.63 to 0.85): your model is NARROWER than the reference there "
                  "(0.31 vs 0.50 of the height). Parts at that height: cap (z 0.71-1.21), head (z 0.43-0.73)"}


def boxes(cap_z=0.92, cap_h=0.58):
    def box(name, cz, w, h):
        return {"name": name, "min": [-w / 2, -0.15, cz - h / 2], "max": [w / 2, 0.15, cz + h / 2],
                "center": [0.0, 0.0, cz], "size": [w, 0.3, h]}
    return [box("body", 0.35, 0.5, 0.7), box("cap", cap_z, 1.0, cap_h)]


class Scene:
    last_checkpoint = None
    blueprint = None

    def __init__(self):
        self.cleared = []

    async def run_step(self, code, number, step_dir, timeout, unsafe):
        return {"ok": True, "stdout": "", "notes": [], "seconds": 0.01, "created": [], "removed": []}

    async def call(self, *args, **kwargs):
        return {}

    async def clear(self, blueprint=None):
        self.cleared.append(blueprint)

    async def close(self):
        pass


def agent_with(tmp_path, replies, seen, **settings):
    """An agent whose model sends `replies` and whose measurements after step n are seen[n - 1]:
    {"iou": .., "objects": [..], "findings": [..]} (the last one again and again)."""
    events, said = [], []
    s = Settings().updated(dict({"final_check": False, "detail_pass": False, "auto_steps": False}, **settings))
    agent = Agent(tmp_path, s, get_style("cartoon"), "blender", lambda type, **data: events.append((type, data)))
    agent.scene = Scene()
    agent.ref = vision.Reference(Image.new("RGB", (64, 64), (240, 240, 235)), None, None, None, {})
    queue = list(replies)

    async def turn(purpose):
        text = queue.pop(0) if len(queue) > 1 else queue[0]
        return LLMResult(text, "", "stop", {}, 0.0, None, None, "scripted"), text

    def observation(number, o):
        found = [dict(f) for f in o.get("findings", [])]
        metrics = {"iou": o["iou"], "ref_aspect": 0.8, "model_aspect": 0.8, "bands": []}
        return Observation(step=number, raw={"objects": o["objects"]}, report=dict(REPORT, **o.get("report", {})),
                           sheet="sheet.jpg",
                           metrics=metrics, findings=found,
                           silhouette=vision.silhouette_text(metrics, findings=found))

    async def observe(number, step_dir, *args, **kwargs):
        return observation(number, seen[min(number, len(seen)) - 1])

    async def closeups(*args, **kwargs):
        return None

    real_say = agent._say

    def say(text, images=None, **meta):
        said.append(text)
        real_say(text, images, **meta)

    agent._turn, agent._observe, agent._closeups, agent._say = turn, observe, closeups, say
    agent.observation = observation
    agent.conv.add("system", "system")
    return agent, events, said


# --------------------------------------------------------------------------- the build loop

def test_the_model_is_told_in_the_same_step_that_it_made_the_outline_worse(tmp_path, run):
    seen = [{"iou": 0.84, "objects": boxes()}, {"iou": 0.85, "objects": boxes()},
            {"iou": 0.80, "objects": boxes(cap_z=0.95, cap_h=0.52), "findings": [NARROW]},
            {"iou": 0.80, "objects": boxes(cap_z=0.95, cap_h=0.52), "findings": [NARROW]}]
    agent, events, said = agent_with(tmp_path, [CODE, CODE, CODE, CODE, "DONE"], seen, max_steps=6)
    agent.plan_steps()
    run(agent.build_phase(final_check=False))
    feedback = [t for t in said if t.startswith("STEP ")]
    assert "WORSE" not in feedback[0] and "WORSE" not in feedback[1]
    assert "HARNESS: This step made the outline fit the reference WORSE: overlap 85% -> 80%." in feedback[2]
    assert "It changed 'cap' (height 0.58 -> 0.52, centre z 0.92 -> 0.95)." in feedback[2]
    assert "WORSE" not in feedback[3], "said once, when it happened"
    problems = [d["problems"] for t, d in events if t == "scene" and d["kind"] == "step"]
    assert problems[2] and "WORSE" in problems[2][0] and not problems[1], "the viewer shows the notice as well"
    assert agent.tracker.best() == {"overlap": 0.85, "step": 2}


def test_an_outline_that_differs_comes_before_refining(tmp_path, run):
    seen = [{"iou": 0.80, "objects": boxes(), "findings": [NARROW]}, {"iou": 0.86, "objects": boxes()}]
    agent, _events, said = agent_with(tmp_path, [CODE, CODE, "DONE"], seen, max_steps=8)
    agent.plan_steps()
    run(agent.build_phase(final_check=False))
    feedback = [t for t in said if t.startswith("STEP ")]
    assert "your model is NARROWER than the reference there (0.31 vs 0.50 of the height)" in feedback[0]
    assert "the SILHOUETTE lines show where the outline still differs" in feedback[0]
    assert "Fix those sizes and positions next - they matter more than any detail" in feedback[0]
    assert "SILHOUETTE lines show" not in feedback[1] and "All planned parts exist. Compare tile 2 with tile 1" in feedback[1]


# --------------------------------------------------------------------------- the detail pass

def test_the_detail_pass_begins_with_the_proportions_when_they_are_off(tmp_path, run):
    seen = [{"iou": 0.85, "objects": boxes()},
            {"iou": 0.80, "objects": boxes(cap_z=0.95, cap_h=0.52), "findings": [NARROW]}]
    agent, _events, said = agent_with(tmp_path, [CODE, CODE, "DONE", "DONE"], seen, max_steps=6, detail_pass=True,
                                      detail_steps=3)
    agent.plan_steps()
    run(agent.build_phase(final_check=False, detail=True))
    opening = next(t for t in said if t.startswith("DETAIL PASS."))
    assert opening.startswith("DETAIL PASS. The parts are all there, but their sizes and positions are not right yet.")
    assert "Work through this list IN THIS ORDER" in opening
    first = opening.split(" 1. ", 1)[1].split("\n 2. ", 1)[0]
    assert first.startswith("PROPORTIONS FIRST")
    assert "- 30-48% from the top (about z 0.63 to 0.85): your model is NARROWER" in first
    assert "- the outline fitted the reference better after step 1 (85% overlap) than it does now (80%)" in first
    assert "before any hh.fuse" in first and "can no longer be moved or resized one by one" in first
    assert "keep the proportions" not in opening and "Do not redo what is already right." in opening


def test_the_detail_pass_keeps_proportions_that_fit(tmp_path, run):
    seen = [{"iou": 0.85, "objects": boxes()}, {"iou": 0.86, "objects": boxes()}]
    agent, _events, said = agent_with(tmp_path, [CODE, CODE, "DONE", "DONE"], seen, max_steps=6, detail_pass=True,
                                      detail_steps=3)
    agent.plan_steps()
    run(agent.build_phase(final_check=False, detail=True))
    opening = next(t for t in said if t.startswith("DETAIL PASS."))
    assert opening.startswith("DETAIL PASS. The main forms stand.") and "PROPORTIONS FIRST" not in opening
    assert "Do not redo what is already right, and keep the proportions." in opening


def test_a_full_drive_is_said_plainly_and_a_job_does_not_start_without_space(tmp_path, run, monkeypatch):
    """From a real run: thirty minutes of modeling, then the final export failed with a Blender traceback whose
    last line was 'No space left on device'."""
    import collections
    import errno
    from harness import agent as agent_module
    from harness.blender.session import BlenderError

    agent, events, _said = agent_with(tmp_path, ["DONE"], [{"iou": 0.8, "objects": boxes()}])
    agent.step = 18

    async def export_fails():
        raise BlenderError("RuntimeError: Error: Python: Traceback ...\nOSError: [Errno 28] No space left on device")

    assert run(agent._guarded(export_fails)) == "failed"
    assert agent.outcome.startswith("The disk is full: no space is left on the drive of the job folder (")
    assert "The model built so far is saved: free some space, then send this job a message" in agent.outcome
    assert [d["message"] for t, d in events if t == "error"] == [agent.outcome]

    async def host_cannot_write():
        raise OSError(errno.ENOSPC, "No space left on device")

    agent, events, _said = agent_with(tmp_path, ["DONE"], [{"iou": 0.8, "objects": boxes()}])
    assert run(agent._guarded(host_cannot_write)) == "failed"
    assert agent.outcome.endswith("Free some space and start the job again.") and "Internal error" not in agent.outcome
    assert not agent_module.disk_full(OSError(errno.ENOENT, "No such file")) and not agent_module.disk_full(ValueError("x"))

    usage = collections.namedtuple("usage", "total used free")
    monkeypatch.setattr(agent_module.shutil, "disk_usage", lambda path: usage(10**12, 10**12 - 2 * 10**9, 2 * 10**9))
    agent, events, _said = agent_with(tmp_path, ["DONE"], [{"iou": 0.8, "objects": boxes()}])
    agent._check_disk()
    warned = [d["text"] for t, d in events if t == "log" and d.get("level") == "warn"]
    assert len(warned) == 1 and warned[0].startswith("only 2.0 GB are free on the drive of the job folder")
    monkeypatch.setattr(agent_module.shutil, "disk_usage", lambda path: usage(10**12, 10**12 - 10**8, 10**8))
    try:
        agent._check_disk()
    except agent_module.JobFailed as exc:
        assert str(exc).startswith("Only 0.10 GB are free on the drive of the job folder")
    else:
        raise AssertionError("a job must not start on a full drive")
    monkeypatch.setattr(agent_module.shutil, "disk_usage", lambda path: usage(10**12, 10**11, 9 * 10**11))
    agent, events, _said = agent_with(tmp_path, ["DONE"], [{"iou": 0.8, "objects": boxes()}])
    agent._check_disk()
    assert not [d for t, d in events if t == "log" and d.get("level") == "warn"]


JOINS = {"joins": [{"parts": ["chest", "head", "arm_R", "arm_L"], "name": "chest"}]}


def test_a_model_that_finishes_the_detail_pass_without_melting_the_joins_is_asked_once(tmp_path, run):
    """From a real job: the list of the detail pass asked for seamless joins, the model worked on the face for
    thirteen steps and finished - and the user had to ask for the parts to be blended."""
    seen = [{"iou": 0.85, "objects": boxes(), "report": JOINS}]
    agent, _events, said = agent_with(tmp_path, [CODE, "DONE", "DONE", CODE, "DONE"], seen, max_steps=6,
                                      detail_pass=True, detail_steps=3)
    agent.plan_steps()
    reason = run(agent.build_phase(final_check=False, detail=True))
    asked = [t for t in said if t.startswith("Before finishing, one question about SEAMLESS JOINS")]
    assert len(asked) == 1, "once: the model may know that these parts are no skin"
    assert "hh.fuse(['chest', 'head', 'arm_R', 'arm_L'], 'chest')" in asked[0]
    assert said.index(asked[0]) > said.index(next(t for t in said if t.startswith("DETAIL PASS."))), "in the detail pass"
    assert reason == "the model declared the work done" and agent.step == 2


def test_joins_are_no_matter_outside_the_detail_pass_and_in_a_faceted_style(tmp_path, run):
    seen = [{"iou": 0.85, "objects": boxes(), "report": JOINS}]
    agent, _events, said = agent_with(tmp_path, [CODE, "DONE"], seen, max_steps=6)
    agent.plan_steps()
    assert run(agent.build_phase(final_check=False)) == "the model declared the work done"
    assert not [t for t in said if "SEAMLESS JOINS" in t]

    agent, _events, said = agent_with(tmp_path, [CODE, "DONE", "DONE"], seen, max_steps=6, detail_pass=True, detail_steps=3)
    agent.style = get_style("lowpoly")
    agent.plan_steps()
    assert run(agent.build_phase(final_check=False, detail=True)) == "the model declared the work done"
    assert not [t for t in said if t.startswith("Before finishing")]


def test_a_model_that_drifted_from_its_own_blockout_is_told_so(tmp_path):
    agent, _events, _said = agent_with(tmp_path, ["DONE"], [{"iou": 0.78, "objects": boxes()}])
    assert agent._proportions() == []
    agent.last_obs = agent.observation(4, {"iou": 0.78, "objects": boxes()})
    assert agent._proportions() == []
    agent.blockout_overlap = 0.83
    lines = agent._proportions()
    assert lines == ["the blockout of your blueprint fitted the reference's outline better (83% overlap) than the "
                     "model does now (78%): parts have drifted from the plan"]
    agent.blockout_overlap = 0.80
    assert agent._proportions() == [], "two percent is within what the details change"


def test_the_fit_of_the_blockout_survives_a_restart(tmp_path):
    agent, _events, _said = agent_with(tmp_path, ["DONE"], [{"iou": 0.8, "objects": boxes()}])
    agent.blockout_overlap = 0.83
    agent.tracker.worse(3, 0.85, boxes(), boxes())
    agent.save_state()
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert state["blockout_overlap"] == 0.83 and state["progress"]["best"]["step"] == 3


# --------------------------------------------------------------------------- the blueprint

def plan(name):
    return "```json\n" + json.dumps({
        "subject": name, "symmetry": "x", "view": {"azimuth": 20, "elevation": 10}, "dimensions": [1.0, 0.3, 1.2],
        "parts": [{"name": "body", "shape": "box", "size": [0.5, 0.3, 0.7], "center": [0, 0, 0.35]},
                  {"name": "cap", "shape": "sphere", "size": [1.0, 0.3, 0.5], "center": [0, 0, 0.95]}]}) + "\n```"


def planning(tmp_path, replies, blockouts, **settings):
    """The blueprint phase with scripted blockouts: [{"iou": .., "findings": [..]}] in the order they are built."""
    agent, events, said = agent_with(tmp_path, replies, [], blueprint_rounds=1, **settings)
    built = []

    async def blockout(bp, round_no):
        built.append(bp["subject"])
        o = blockouts[len(built) - 1]
        return agent.observation(0, {"iou": o["iou"], "objects": boxes(), "findings": o.get("findings", [])}), {}

    agent._blockout = blockout
    return agent, events, said, built


def test_the_plan_is_corrected_again_while_that_brings_its_outline_closer(tmp_path, run):
    """One correction is the setting. While the blockout still differs from the reference and the last correction
    helped, the model gets another one - twice at most."""
    assert EXTRA_BLOCKOUT_ROUNDS == 2
    agent, events, said, built = planning(
        tmp_path, [plan("v1"), plan("v2"), plan("v3"), plan("v4"), plan("v5")],
        [{"iou": 0.70, "findings": [NARROW]}, {"iou": 0.76, "findings": [NARROW]}, {"iou": 0.80, "findings": [NARROW]},
         {"iou": 0.83, "findings": [NARROW]}])
    run(agent.blueprint_phase())
    assert built == ["v1", "v2", "v3", "v4"] and agent.blueprint["subject"] == "v4"
    assert agent.blockout_overlap == 0.83
    feedback = [t for t in said if t.startswith("Your blueprint was built as a rough BLOCKOUT")]
    assert len(feedback) == 3 and all("NARROWER" in t for t in feedback)
    assert "(this is the last correction)" in feedback[2] and "last correction" not in feedback[0] + feedback[1]
    assert [d["label"] for t, d in events if t == "scene"] == ["Blockout 1", "Blockout 2", "Blockout 3", "Blockout 4"]
    assert json.loads((tmp_path / "blueprint.json").read_text(encoding="utf-8"))["subject"] == "v4"


def test_a_blockout_that_fits_needs_no_further_correction(tmp_path, run):
    agent, _events, said, built = planning(tmp_path, [plan("v1"), plan("v2"), plan("v3")],
                                           [{"iou": 0.70, "findings": [NARROW]}, {"iou": 0.84}])
    run(agent.blueprint_phase())
    assert built == ["v1", "v2"] and agent.blueprint["subject"] == "v2" and agent.blockout_overlap == 0.84
    feedback = [t for t in said if t.startswith("Your blueprint was built as a rough BLOCKOUT")]
    assert len(feedback) == 1 and "last correction" not in feedback[0], "it may turn out not to be the last one"


def test_a_correction_that_did_not_help_ends_the_corrections(tmp_path, run):
    agent, _events, _said, built = planning(tmp_path, [plan("v1"), plan("v2"), plan("v3")],
                                            [{"iou": 0.70, "findings": [NARROW]}, {"iou": 0.705, "findings": [NARROW]}])
    run(agent.blueprint_phase())
    assert built == ["v1", "v2"] and agent.blueprint["subject"] == "v2"


def test_a_further_correction_that_makes_the_plan_worse_is_not_used(tmp_path, run):
    agent, events, _said, built = planning(
        tmp_path, [plan("v1"), plan("v2"), plan("v3"), plan("v4")],
        [{"iou": 0.70, "findings": [NARROW]}, {"iou": 0.78, "findings": [NARROW]}, {"iou": 0.71, "findings": [NARROW]}])
    run(agent.blueprint_phase())
    assert built == ["v1", "v2", "v3"] and agent.blueprint["subject"] == "v2", "the plan before it stands"
    assert agent.blockout_overlap == 0.78
    assert json.loads((tmp_path / "blueprint.json").read_text(encoding="utf-8"))["subject"] == "v2"
    labels = [d["label"] for t, d in events if t == "scene"]
    assert labels == ["Blockout 1", "Blockout 2", "Blockout 3 (not used)"]
    shown = [(d["round"], d["blueprint"]["subject"]) for t, d in events if t == "blueprint"]
    assert shown[-1] == (2, "v2"), "the viewer ends on the blueprint that is used"
    assert any(t == "log" and d["level"] == "warn" and "fits the reference's outline worse (71% after 78%)" in d["text"]
               for t, d in events)
    assert agent.scene.cleared[-1]["subject"] == "v2", "and the build starts from it"


def test_a_further_correction_may_cost_a_point_of_overlap_but_not_more(tmp_path, run):
    """It was granted for the outline alone. What it measures has some play; beyond that the better plan stands."""
    for after, used in ((0.775, "v3"), (0.765, "v2")):
        where = tmp_path / used
        where.mkdir()
        agent, _events, _said, built = planning(
            where, [plan("v1"), plan("v2"), plan("v3"), plan("v4")],
            [{"iou": 0.70, "findings": [NARROW]}, {"iou": 0.78, "findings": [NARROW]}, {"iou": after, "findings": [NARROW]}])
        run(agent.blueprint_phase())
        assert built == ["v1", "v2", "v3"] and agent.blueprint["subject"] == used, after


def test_the_model_can_still_accept_its_plan_at_any_point(tmp_path, run):
    agent, _events, _said, built = planning(tmp_path, [plan("v1"), plan("v2"), "OK"],
                                            [{"iou": 0.70, "findings": [NARROW]}, {"iou": 0.76, "findings": [NARROW]}])
    run(agent.blueprint_phase())
    assert built == ["v1", "v2"] and agent.blueprint["subject"] == "v2"


def test_with_corrections_switched_off_there_are_none(tmp_path, run):
    agent, _events, said, built = planning(tmp_path, [plan("v1"), plan("v2")], [{"iou": 0.60, "findings": [NARROW]}])
    agent.settings = agent.settings.updated({"blueprint_rounds": 0})
    run(agent.blueprint_phase())
    assert built == ["v1"] and not [t for t in said if t.startswith("Your blueprint was built")]


# --------------------------------------------------------------------------- what the model is told beforehand

def test_the_prompts_put_sizes_and_positions_first():
    system = prompts.system_prompt(get_style("cartoon"))
    assert "SILHOUETTE lines" in system and "NARROWER" in system and "HIGHER" in system
    assert "WORSE" in system, "what the harness says when a step went the wrong way is announced"
    hint = prompts.next_hint(dict(REPORT), 3, 10, outline=True)
    assert hint.startswith("All planned parts exist, but the SILHOUETTE lines show")
    detail = prompts.next_hint(dict(REPORT), 3, 10, detail=True, outline=True)
    assert "take the next point of the list - sizes and positions that the SILHOUETTE lines still show as off (before " \
           "anything is fused), flush colour areas" in detail
    assert "SILHOUETTE" not in prompts.next_hint(dict(REPORT), 3, 10, detail=True)
    blocked = prompts.next_hint(dict(REPORT, blocking=["x"]), 3, 10, outline=True)
    assert blocked.startswith("Fix the ISSUES first"), "an error in the scene still comes before the outline"


def test_the_two_kinds_of_outline_lines_are_explained_with_their_remedy():
    """Widths are a ratio to scale by; the end of a part in the wrong place is a distance, and the width is fine."""
    system = prompts.system_prompt(get_style("cartoon"))
    assert 'A line with two widths\n  ("WIDER ... 0.60 vs 0.50 of the height")' in system
    assert "one END of a wide part is in the wrong place by the metres given" in system
    assert "hh.resize(part, z=new_height, anchor='top') keeps its top where it is" in system and "its width is fine" in system
    # in a plan the same lines are answered with numbers
    lines = "SILHOUETTE vs reference: overlap 72%.\n  Where the outline differs (0% = the top ...):\n  - 30-48% ..."
    said = prompts.blockout_feedback({"azimuth": 0, "elevation": 5}, [], [], lines, False)
    assert "has to reach 0.10 m further DOWN: 0.10 more height, center z 0.05 lower" in said
    assert "reaches 0.10 m too far UP: 0.10 less height, center z 0.05 lower" in said
    assert 'HIGHER / LOWER = lower / raise "center" z by that distance' in said
    fits = prompts.blockout_feedback({"azimuth": 0, "elevation": 5}, [], [], "SILHOUETTE vs reference: overlap 91%.", False)
    assert "In the blueprint" not in fits, "nothing to explain when no line is there"


def test_the_blueprint_asks_for_fingers_and_toes_where_the_reference_shows_them():
    request = prompts.blueprint_request(get_style("cartoon"))
    assert "fingers of the open hands" in request
    assert "an open hand has fingers; only a mitten" in request and "fingers and toes that can be seen" in request
    assert "hh.fingers(hand, count=4" in prompts.api_reference()
    for key in ("cartoon", "stylized", "realistic", "lowpoly"):
        assert any("hh.fingers(" in point for point in get_style(key).detail), key
