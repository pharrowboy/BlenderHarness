"""The step budget: the model plans how many steps it needs and takes more when it is not finished.

The build loop runs here against a scripted model and a scene that accepts every step, so no Blender is needed."""
from __future__ import annotations

import pytest

from harness import prompts, spatial
from harness.agent import Agent, Observation
from harness.config import Settings
from harness.llm import LLMResult
from harness.parsing import parse_action
from harness.styles import get_style

CODE = "```python\nhh.box('part')\n```"
REPORT = {"text": "SPATIAL REPORT", "blocking": [], "missing": [], "issues": [], "summary": {}}


class Scene:
    """Stands in for Blender: every step succeeds."""
    last_checkpoint = None
    blueprint = None

    def __init__(self):
        self.ran = []

    async def run_step(self, code, number, step_dir, timeout, unsafe):
        self.ran.append(number)
        return {"ok": True, "stdout": "", "notes": [], "seconds": 0.01, "created": [], "removed": []}

    async def call(self, *args, **kwargs):
        return {}

    async def close(self):
        pass


def agent_for(tmp_path, replies, steps=None, **settings):
    """An agent whose model sends `replies` one after the other (the last one again and again)."""
    events = []
    s = Settings().updated(dict({"final_check": False, "detail_pass": False}, **settings))
    agent = Agent(tmp_path, s, get_style("cartoon"), "blender", lambda type, **data: events.append((type, data)))
    agent.scene = Scene()
    agent.blueprint = {"subject": "thing", "steps": steps, "view": {"azimuth": 20, "elevation": 10}} if steps else None
    said = []
    queue = list(replies)

    async def turn(purpose):
        text = queue.pop(0) if len(queue) > 1 else queue[0]
        return LLMResult(text, "", "stop", {}, 0.0, None, None, "scripted"), text

    async def observe(number, step_dir, *args, **kwargs):
        return Observation(step=number, raw={"objects": []}, report=dict(REPORT))

    async def closeups(*args, **kwargs):
        return None

    real_say = agent._say

    def say(text, images=None, **meta):
        said.append(text)
        real_say(text, images, **meta)

    agent._turn, agent._observe, agent._closeups, agent._say = turn, observe, closeups, say
    agent.conv.add("system", "system")
    return agent, events, said


def extended(events):
    return [(d["by"], d["total"]) for t, d in events if t == "steps.extended"]


def test_the_plan_in_the_blueprint_becomes_the_budget():
    bp, _ = spatial.normalize_blueprint({"steps": 9, "parts": [{"name": "body", "shape": "box", "size": [1, 1, 1],
                                                                 "center": [0, 0, 0.5]}]})
    assert bp["steps"] == 9
    for given, want in (("11", 11), (7.6, 8), (None, None), (0, None), ("many", None), (True, None), (9999, None)):
        got, _ = spatial.normalize_blueprint({"steps": given, "parts": [{"name": "b", "shape": "box", "size": [1, 1, 1],
                                                                          "center": [0, 0, 0.5]}]})
        assert got["steps"] == want, given
    alias, _ = spatial.normalize_blueprint({"build_steps": 6, "parts": [{"name": "b", "shape": "box", "size": [1, 1, 1],
                                                                          "center": [0, 0, 0.5]}]})
    assert alias["steps"] == 6


@pytest.mark.parametrize("text, kind, more", [
    ("The arms are still missing.\nMORE STEPS: 4\n" + CODE, "code", 4),
    ("**MORE STEPS: 2**\n\n" + CODE, "code", 2),
    ("more steps: 3", "none", 3),
    ("EXTEND: 5\n" + CODE, "code", 5),
    ("MORE_STEPS = 6\n" + CODE, "code", 6),
    ("I need 3 more steps to finish the legs.\n" + CODE, "code", 3),
    ("DONE", "done", 0),
    ("Not finished.\nMORE STEPS: 2\nDONE", "none", 2),                 # asking for more means: not done
    ("This takes more steps than planned.\n" + CODE, "code", 0),       # talk about steps is not a request
    ("Step 3: add 2 more steps to the stairs\n" + CODE, "code", 0),
])
def test_a_reply_can_ask_for_more_steps(text, kind, more):
    action = parse_action(text)
    assert (action.kind, action.more_steps) == (kind, more)


def test_the_model_is_told_that_the_steps_are_its_own(tmp_path):
    style = get_style("cartoon")
    assert "YOU decide how many steps" in prompts.system_prompt(style, "5.1", auto_steps=True)
    assert "MORE STEPS" not in prompts.system_prompt(style, "5.1")
    request = prompts.blueprint_request(style, "", [10, 10, 90, 90], auto_steps=True)
    assert '"steps": 12,' in request and "It is your plan, not a limit" in request
    assert '"steps"' not in prompts.blueprint_request(style, "", [10, 10, 90, 90])
    own = prompts.build_start(style, "", "  body: sphere ...", 9, limit=35, own_plan=True)
    assert "You planned 9 steps for the main build. That is a plan, not a limit" in own
    assert "MORE STEPS: n" in own and "This job can take 35 steps at most." in own
    assert "The plan is 14 steps" in prompts.build_start(style, "", None, 14, limit=35)
    assert "You have at most 14 steps." in prompts.build_start(style, "", None, 14)


def test_feedback_says_what_to_do_when_the_planned_steps_are_used_up():
    last = prompts.step_feedback(9, 9, {"seconds": 0.1}, dict(REPORT), limit=35)
    assert "Steps used: 9 of 9. Those were the steps planned for the main build." in last
    assert "reply with the single word DONE" in last and "MORE STEPS: n (how many more you need, up to 26)" in last
    missing = prompts.step_feedback(9, 9, {"seconds": 0.1}, dict(REPORT, missing=["tail"]), limit=35)
    assert "Planned parts are still missing." in missing
    near = prompts.step_feedback(8, 9, {"seconds": 0.1}, dict(REPORT), limit=35)
    assert "1 planned step left." in near and "add the line MORE STEPS: n" in near and "Only 1 step left" not in near
    detail = prompts.step_feedback(14, 14, {"seconds": 0.1}, dict(REPORT), detail=True, limit=35)
    assert "Those were the steps planned for the detail pass." in detail
    # at the ceiling of the job, and with a fixed budget, nothing can be added
    assert "That was the last step." in prompts.step_feedback(35, 35, {"seconds": 0.1}, dict(REPORT), limit=35)
    assert "That was the last step." in prompts.step_feedback(9, 9, {"seconds": 0.1}, dict(REPORT))
    assert "Only 1 step left: fix the ISSUES" in prompts.step_feedback(8, 9, {"seconds": 0.1}, dict(REPORT))


def test_the_model_takes_more_steps_than_it_planned(tmp_path, run):
    replies = [CODE, CODE, CODE,                                     # the three planned steps
               CODE,                                                 # not done: it simply goes on
               "The legs need work.\nMORE STEPS: 3\n" + CODE,        # and asks for three more
               "DONE"]
    agent, events, said = agent_for(tmp_path, replies, steps=3, step_limit=12)
    agent.plan_steps()
    assert (agent.max_steps, agent.hard_limit, agent.own_plan) == (3, 12, True)
    assert ("steps.planned", {"steps": 3, "own": True, "limit": 12, "asked": 3}) in events
    reason = run(agent.build_phase(final_check=False))
    assert reason == "the model declared the work done"
    assert agent.scene.ran == [1, 2, 3, 4, 5] and agent.step == 5
    assert extended(events) == [(1, 4), (3, 7)] and agent.max_steps == 7
    feedback = [t for t in said if t.startswith("STEP ")]
    assert "Steps used: 3 of 3. Those were the steps planned for the main build." in feedback[2]
    assert "Steps used: 4 of 4. Those were the steps planned" in feedback[3]
    assert "HARNESS: 3 more steps added as you asked: you now have 7 in all." in feedback[4]
    assert "Steps used: 5 of 7." in feedback[4]


def test_no_job_goes_past_its_step_limit(tmp_path, run):
    agent, events, said = agent_for(tmp_path, ["MORE STEPS: 30\n" + CODE, CODE], steps=2, step_limit=6)
    agent.plan_steps()
    reason = run(agent.build_phase(final_check=False))
    assert reason == "the step limit of the job was reached" and agent.step == 6 == agent.max_steps
    assert extended(events) == [(4, 6)]
    first = next(t for t in said if t.startswith("STEP 1 "))
    assert "You asked for 30 more steps; 4 could be added - the limit of this job is 6 steps." in first
    assert "That was the last step." in [t for t in said if t.startswith("STEP 6 ")][0]
    assert prompts.steps_granted(3, 0, 6, 6).startswith("No more steps can be added: this job is at its limit of 6")


def test_a_plan_beyond_the_limit_is_cut_and_a_missing_plan_uses_the_setting(tmp_path):
    agent, events, _ = agent_for(tmp_path, ["DONE"], steps=90, step_limit=20)
    agent.plan_steps()
    assert (agent.max_steps, agent.hard_limit, agent.own_plan) == (20, 20, True)
    agent, events, _ = agent_for(tmp_path, ["DONE"], steps=None, max_steps=11, step_limit=30)
    agent.plan_steps()
    assert (agent.max_steps, agent.hard_limit, agent.own_plan) == (11, 30, False)
    assert events[0] == ("steps.planned", {"steps": 11, "own": False, "limit": 30, "asked": None})


def test_asking_without_a_step_is_answered_and_the_step_follows(tmp_path, run):
    agent, events, said = agent_for(tmp_path, [CODE, "MORE STEPS: 2", CODE, "DONE"], steps=1, step_limit=10)
    agent.plan_steps()
    assert run(agent.build_phase(final_check=False)) == "the model declared the work done"
    assert agent.step == 2 and agent.max_steps == 3 and extended(events) == [(2, 3)]
    answer = next(t for t in said if t.startswith("2 more steps added"))
    assert answer.endswith("Send the next step as short reasoning and ONE ```python block.")


def test_the_detail_pass_has_its_own_plan_and_can_be_extended_too(tmp_path, run):
    replies = [CODE, CODE, "DONE",                    # main build: two steps, as planned
               CODE, CODE, CODE,                      # detail pass: the three planned steps
               "MORE STEPS: 1\n" + CODE, "DONE"]      # one more
    agent, events, said = agent_for(tmp_path, replies, steps=2, step_limit=10, detail_pass=True, detail_steps=3)
    agent.plan_steps()
    assert (agent.max_steps, agent.hard_limit) == (2, 8), "the detail pass keeps two of the ten steps for itself"
    assert run(agent.build_phase(final_check=False, detail=True)) == "the model declared the work done"
    assert agent.detail_from == 2 and agent.step == 6 and (agent.max_steps, agent.hard_limit) == (6, 10)
    start = next(d for t, d in events if t == "detail.start")
    assert (start["steps"], start["total"], start["limit"]) == (3, 5, 10)
    opening = next(t for t in said if t.startswith("DETAIL PASS."))
    assert "3 steps are planned for this; if the list needs more, write MORE STEPS: n" in opening
    assert "Those were the steps planned for the detail pass." in next(t for t in said if t.startswith("STEP 5 "))


def test_when_the_main_build_uses_every_step_the_detail_pass_still_gets_its_share(tmp_path, run):
    agent, events, said = agent_for(tmp_path, [CODE], steps=3, step_limit=10, detail_pass=True, detail_steps=5)
    agent.plan_steps()
    assert run(agent.build_phase(final_check=False, detail=True)) == "the step limit of the job was reached"
    assert agent.detail_from == 8 and agent.step == 10
    assert next(t for t in said if t.startswith("DETAIL PASS.")).startswith(
        "DETAIL PASS. The steps for the main build are used up.")


def test_with_a_fixed_budget_nothing_changes(tmp_path, run):
    agent, events, said = agent_for(tmp_path, ["MORE STEPS: 5\n" + CODE], steps=9, auto_steps=False, max_steps=3)
    agent.plan_steps()
    assert (agent.max_steps, agent.hard_limit, agent.own_plan) == (3, 3, False)
    assert run(agent.build_phase(final_check=False)) == "step budget used up"
    assert agent.step == 3 and not extended(events)
    assert all("MORE STEPS" not in t and "HARNESS" not in t for t in said)
    assert "Steps used: 3 of 3. That was the last step." in said[-1]


def test_a_change_request_can_grow_as_well(tmp_path):
    text = prompts.followup_request("make it blue", 6, extend=True)
    assert "6 steps are planned for it; if it takes more, write MORE STEPS: n" in text
    assert "you have up to 6 more steps" in prompts.followup_request("make it blue", 6)


# --------------------------------------------------------------------------- no step limit

def test_without_a_step_limit_the_job_goes_on_until_the_model_is_done(tmp_path, run):
    replies = [CODE] * 3 + ["MORE STEPS: 4\n" + CODE] + [CODE] * 56 + ["DONE"]
    agent, events, said = agent_for(tmp_path, replies, steps=3)             # step_limit: the default - none
    assert agent.settings.step_limit == 0
    agent.plan_steps()
    assert agent.max_steps == 3 and agent.hard_limit == float("inf") and agent.own_plan
    assert ("steps.planned", {"steps": 3, "own": True, "limit": None, "asked": 3}) in events
    reason = run(agent.build_phase(final_check=False))
    assert reason == "the model declared the work done" and agent.step == 60 == agent.max_steps
    assert extended(events)[:2] == [(4, 7), (1, 8)]
    assert all(d["limit"] is None for t, d in events if t == "steps.extended")
    third = next(t for t in said if t.startswith("STEP 3 "))
    assert "Those were the steps planned for the main build." in third
    assert "MORE STEPS: n (how many more you need) on a line of its own" in third and "up to" not in third
    assert "HARNESS: 4 more steps added as you asked: you now have 7 in all." in next(t for t in said if t.startswith("STEP 4 "))
    assert "That was the last step." not in "\n".join(said)
    saved = (tmp_path / "state.json").read_text(encoding="utf-8")
    assert '"hard_limit": null' in saved and "Infinity" not in saved, "the saved state stays plain JSON"
    assert agent.load_state() and agent.hard_limit == float("inf")


def test_the_model_is_told_that_there_is_no_limit(tmp_path):
    style = get_style("cartoon")
    start = prompts.build_start(style, "", None, 9, limit=prompts.UNLIMITED, own_plan=True)
    assert "You planned 9 steps for the main build. That is a plan, not a limit" in start
    assert "This job has no step limit: it ends when you reply DONE." in start and "at most" not in start
    near = prompts.step_feedback(8, 9, {"seconds": 0.1}, dict(REPORT), limit=prompts.UNLIMITED)
    assert "1 planned step left." in near and "add the line MORE STEPS: n" in near
    assert prompts.steps_granted(500, 500, 512, prompts.UNLIMITED) == "500 more steps added as you asked: you now have 512 in all."


def test_the_detail_pass_and_a_change_request_have_no_limit_either(tmp_path, run):
    replies = [CODE, CODE, "DONE"] + [CODE] * 9 + ["DONE"]
    agent, events, said = agent_for(tmp_path, replies, steps=2, detail_pass=True, detail_steps=3)
    agent.plan_steps()
    assert run(agent.build_phase(final_check=False, detail=True)) == "the model declared the work done"
    assert agent.detail_from == 2 and agent.step == 11
    start = next(d for t, d in events if t == "detail.start")
    assert (start["steps"], start["total"], start["limit"]) == (3, 5, None)
    assert "3 steps are planned for this; if the list needs more, write MORE STEPS: n" in next(
        t for t in said if t.startswith("DETAIL PASS."))
    # a change request: six steps planned; without a limit it can take as many as it needs
    assert agent._plan_followup() == 6 and (agent.max_steps, agent.hard_limit) == (17, float("inf"))
    limited, _, _ = agent_for(tmp_path, ["DONE"], step_limit=40)
    limited.step = 9
    assert limited._plan_followup() == 6 and (limited.max_steps, limited.hard_limit) == (15, 27)
    fixed, _, _ = agent_for(tmp_path, ["DONE"], auto_steps=False)
    fixed.step = 9
    assert fixed._plan_followup() == 6 and (fixed.max_steps, fixed.hard_limit) == (15, 15)


def test_a_job_without_a_limit_ends_before_the_drive_is_full(tmp_path, run, monkeypatch):
    from harness import agent as agent_module

    agent, events, said = agent_for(tmp_path, [CODE], steps=3)
    free = {"gb": 9.0}
    monkeypatch.setattr(agent_module, "free_gb", lambda path: free["gb"])

    async def run_step(code, number, step_dir, timeout, unsafe):      # every step leaves a checkpoint, as Blender does
        (step_dir / "checkpoint.blend").write_bytes(b"x" * 1000)
        agent.scene.last_checkpoint = str(step_dir / "checkpoint.blend")
        agent.scene.ran.append(number)
        if number == 6:
            free["gb"] = 2.0          # space is getting low
        if number == 9:
            free["gb"] = 0.4          # ... and now there is only room left for the export
        return {"ok": True, "stdout": "", "notes": [], "seconds": 0.01, "created": [], "removed": []}

    agent.scene.run_step = run_step
    agent.plan_steps()
    reason = run(agent.build_phase(final_check=False))
    assert reason == "the drive of the job folder is nearly full (0.40 GB free)" and agent.step == 9
    kept = sorted(p.parent.name for p in (tmp_path / "steps").glob("*/checkpoint.blend"))
    assert kept == ["008", "009"], "when space is low only the newest checkpoints stay"
    assert (tmp_path / "steps" / "003" / "code.py").exists(), "everything else of a step stays"
    warnings = [d["text"] for t, d in events if t == "log" and d.get("level") == "warn"]
    assert any("the checkpoints of earlier steps are removed from now on" in w for w in warnings)
    assert any("no further step is taken" in w for w in warnings)
