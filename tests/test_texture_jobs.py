"""Generated textures in a run: the model asks with a TEXTURE line, Codex's image skill paints, the step runs.

The model's replies and the measurements are scripted, Blender is a stand-in, and Codex is played by
tests/fake_codex.py - so no picture is ever made on anybody's plan."""
from __future__ import annotations

import asyncio
import json

import pytest
from PIL import Image

import fake_codex
from harness import vision
from harness.agent import Agent, JobStopped, Observation
from harness.codex import CodexClient
from harness.config import Settings
from harness.llm import LLMClient, LLMResult
from harness.styles import get_style

REPORT = {"text": "SPATIAL REPORT", "blocking": [], "missing": [], "issues": [], "summary": {}}
SKIN = "TEXTURE frog_skin: bumpy green frog skin, #3A7F2B and #2E6B22"


def step(*lines, code="hh.sphere('body', 0.2, color='frog_skin')"):
    return "\n".join([*lines, f"```python\n{code}\n```"])


class Scene:
    """Stands in for Blender: every step works; what it was given is kept."""
    last_checkpoint = None
    blueprint = None
    textures = None

    def __init__(self):
        self.steps = []

    async def run_step(self, code, number, step_dir, timeout, unsafe, **more):
        self.steps.append({"code": code, **more})
        return {"ok": True, "stdout": "", "notes": [], "seconds": 0.01, "created": [], "removed": []}

    async def call(self, *args, **kwargs):
        return {}

    async def close(self):
        pass


def agent_with(tmp_path, replies, **settings):
    """An agent whose model sends `replies` (the last one again and again). Returns (agent, events, said):
    said = [(text, images), ...] of what the model was told."""
    events, said = [], []
    s = Settings().updated(dict({"final_check": False, "detail_pass": False, "auto_steps": False, "max_steps": 6},
                                **settings))
    agent = Agent(tmp_path, s, get_style("cartoon"), "blender", lambda type, ephemeral=False, **data: events.append((type, data)))
    agent.scene = Scene()
    agent.ref = vision.Reference(Image.new("RGB", (64, 64), (240, 240, 235)), None, None, None, {})
    queue = list(replies)

    async def turn(purpose):
        agent.turn += 1
        text = queue.pop(0) if len(queue) > 1 else queue[0]
        return LLMResult(text, "", "stop", {}, 0.0, None, None, "scripted"), text

    async def observe(number, step_dir, *args, **kwargs):
        return Observation(step=number, raw={"objects": []}, report=dict(REPORT), sheet="sheet.jpg")

    real_say = agent._say

    def say(text, images=None, **meta):
        said.append((text, list(images or [])))
        real_say(text, images, **meta)

    agent._turn, agent._observe, agent._say = turn, observe, say
    agent.conv.add("system", "system")
    return agent, events, said


def build(agent, run):
    """Find out about textures as a job does when it begins, then run the build loop. Returns why it ended."""
    async def go():
        try:
            await agent._prepare_textures()
            return await agent.build_phase(final_check=False)
        finally:
            for client in {agent.client, agent.painter} - {None}:
                await client.close()
    return run(go())


def kinds(events, prefix=("texture.", "step.")):
    return [kind for kind, _ in events if kind.startswith(prefix)]


def logs(events, level=None):
    return [data["text"] for kind, data in events if kind == "log" and (level is None or data["level"] == level)]


# --------------------------------------------------------------------------- whether a run has them

def test_a_run_on_codex_has_generated_textures(tmp_path, codex_script, run):
    codex_script()
    agent, events, _ = agent_with(tmp_path, ["DONE"])
    assert build(agent, run) == "turn limit reached", "a model that only ever says DONE builds nothing"
    assert agent.painter is agent.client and agent.texture_limit == 8 and agent._textures_left() == 8
    assert agent.scene.textures == str(tmp_path / "textures")
    system = agent._system()
    assert "GENERATED TEXTURES" in system and "This job can have 8 generated textures." in system
    assert not logs(events, "warn")


def test_a_run_without_them_tells_the_model_nothing_about_textures(tmp_path, codex_script, run):
    sent = codex_script()
    agent, events, _ = agent_with(tmp_path, ["DONE"], image_textures=False)
    build(agent, run)
    assert agent.painter is None and agent.texture_limit == 0 and agent.scene.textures is None
    assert "There are no textures or images" in agent._system() and "GENERATED" not in agent._system()
    assert not sent("skills/list") and not sent("modelProvider/capabilities/read"), "Codex is not even asked"
    few, _, _ = agent_with(tmp_path, ["DONE"], max_textures=0)
    build(few, run)
    assert few.texture_limit == 0


def test_an_account_that_cannot_make_pictures_works_with_plain_colours(tmp_path, codex_script, run):
    codex_script(image_generation=False)
    agent, events, _ = agent_with(tmp_path, ["DONE"])
    build(agent, run)
    assert agent.texture_limit == 0 and agent.painter is None
    assert logs(events, "warn") == ["no generated textures in this job - the model works with plain colours: "
                                    "this Codex account has no image generation"]


def test_a_model_server_gets_its_textures_from_codex(tmp_path, codex_script, run):
    sent = codex_script()
    agent, events, said = agent_with(tmp_path, [step(SKIN), "DONE"], provider="openai", base_url="http://127.0.0.1:9/v1")
    assert isinstance(agent.client, LLMClient)
    assert build(agent, run) == "the model declared the work done"
    assert isinstance(agent.painter, CodexClient) and agent.painter is not agent.client and agent.texture_limit == 8
    assert ("generated textures: Codex's image skill makes them (Codex 99.1.0, ChatGPT plan pro; "
            "used so far: 12% of the weekly limit)") in logs(events)
    assert (tmp_path / "textures" / "frog_skin.jpg").is_file() and "texture.ready" in kinds(events)
    assert len(sent("turn/start")) == 1, "Codex made the picture and nothing else"
    assert fake_codex.EMAIL not in json.dumps(events) + json.dumps(said)


def test_without_codex_a_model_server_job_goes_on_in_plain_colours(tmp_path, codex_script, run):
    codex_script(signed_in=False)
    agent, events, said = agent_with(tmp_path, [step(code="hh.box('a')"), "DONE"], provider="openai",
                                     base_url="http://127.0.0.1:9/v1")
    assert build(agent, run) == "the model declared the work done"
    assert agent.painter is None and agent.texture_limit == 0 and agent.step == 1
    warned = logs(events, "warn")
    assert len(warned) == 1 and warned[0].startswith("no generated textures in this job") and "codex login" in warned[0]


def test_textures_of_an_earlier_run_are_shown_even_when_no_more_can_be_made(tmp_path, codex_script, run):
    codex_script()
    first, _, _ = agent_with(tmp_path, [step(SKIN), "DONE"])
    build(first, run)
    later, _, _ = agent_with(tmp_path, ["DONE"], image_textures=False)
    build(later, run)
    assert later.texture_limit == 0 and later.scene.textures == str(tmp_path / "textures")
    assert later._texture_names() == ["frog_skin"]
    assert 'hh_texture.configure(r"' + str(tmp_path / "textures") + '")' in later._build_script()
    assert "hh_texture" not in agent_with(tmp_path / "other", ["DONE"])[0]._build_script()


# --------------------------------------------------------------------------- a step that asks for one

def test_a_texture_is_made_before_the_step_that_asks_for_it_runs(tmp_path, codex_script, run):
    sent = codex_script()
    agent, events, said = agent_with(tmp_path, [step("The skin is spotted.", SKIN), "DONE"])
    assert build(agent, run) == "the model declared the work done"
    assert kinds(events) == ["texture.start", "texture.ready", "step.start", "step.result"]
    ready = next(data for kind, data in events if kind == "texture.ready")
    assert ready["name"] == "frog_skin" and ready["file"] == "textures/frog_skin.jpg" and ready["view"] == "textures/frog_skin.view.jpg"
    assert ready["description"] == "bumpy green frog skin, #3A7F2B and #2E6B22" and (ready["made"], ready["limit"]) == (1, 8)
    assert ready["again"] is False and ready["step"] == 1 and ready["size"] == 128
    with Image.open(tmp_path / "textures" / "frog_skin.jpg") as im:
        r, g, b = im.convert("RGB").resize((1, 1), Image.BOX).getpixel((0, 0))
    assert im.size == (128, 128) and g > r and g > b, "the picture Codex made, as the texture of the job"
    note = json.loads((tmp_path / "textures" / "frog_skin.json").read_text(encoding="utf-8"))
    assert note["step"] == 1 and note["model"] == "gpt-6.3-astra" and note["revised"].startswith("Use case:")
    assert "Surface: bumpy green frog skin, #3A7F2B and #2E6B22" in note["prompt"] and "seamless" in note["prompt"]
    # what Codex was asked: its image skill, the prompt, and nothing of the conversation
    turn = sent("turn/start")[0][1]
    assert turn["input"][0]["name"] == "imagegen" and turn["input"][1]["text"] == note["prompt"]
    assert not list((tmp_path / "codex_home" / "generated_images").iterdir()), "nothing is left in Codex's folder"
    # what the model was told with the result of the step
    text, images = said[0]
    assert "STEP 1 RESULT: ok" in text and "TEXTURE 'frog_skin' is ready (average colour " + ready["mean"] in text
    assert "The last image shows the new texture, repeated 2 x 2" in text
    assert "GENERATED TEXTURES of this job: frog_skin - use them by name; 7 more can be made." in text
    assert images == ["sheet.jpg", "textures/_sheets/turn_001.jpg"] and (tmp_path / images[1]).is_file()
    assert agent.scene.steps == [{"code": "hh.sphere('body', 0.2, color='frog_skin')"}], "nothing was left unmade"
    assert agent.stats["textures"] == 1 and agent.stats["prompt_tokens"] > 9000 and agent._textures_left() == 7
    assert any(t.startswith("texture 'frog_skin' made in ") and "128 px" in t for t in logs(events))


def test_a_line_that_is_repeated_costs_nothing_and_another_description_makes_it_anew(tmp_path, codex_script, run):
    sent = codex_script()
    again = "TEXTURE frog_skin: the same skin with large yellow spots, #C8B030"
    agent, events, said = agent_with(tmp_path, [step(SKIN), step(SKIN.replace("bumpy", "Bumpy  ")), step(again), "DONE"])
    assert build(agent, run) == "the model declared the work done"
    assert len(sent("turn/start")) == 2, "two pictures for three lines"
    assert "TEXTURE 'frog_skin' exists already and was not made again - just use the name." in said[1][0]
    assert said[1][1] == ["sheet.jpg"], "no picture of a texture that is not new"
    assert "TEXTURE 'frog_skin' was made anew" in said[2][0] and "every part that wears it shows the new image" in said[2][0]
    ready = [data for kind, data in events if kind == "texture.ready"]
    assert [r["again"] for r in ready] == [False, True] and ready[0]["mean"] != ready[1]["mean"]
    assert agent._texture_names() == ["frog_skin"] and agent._textures_left() == 6


def test_a_run_makes_no_more_textures_than_it_may(tmp_path, codex_script, run):
    sent = codex_script()
    two = step(SKIN, "TEXTURE bark: rough brown oak bark, #70502A", code="hh.box('a', color='bark')")
    agent, events, said = agent_with(tmp_path, [two, "DONE"], max_textures=1)
    assert build(agent, run) == "the model declared the work done"
    assert len(sent("turn/start")) == 1 and agent._texture_names() == ["frog_skin"]
    assert ("TEXTURE 'bark' was not made: this job can have 1 generated texture and has had them. "
            "Use the ones there are (frog_skin) or plain colours.") in said[0][0]
    assert "GENERATED TEXTURES of this job: frog_skin - use them by name; no more can be made in this job." in said[0][0]
    assert agent.scene.steps[0]["unmade"] == {"bark": "this job has had all the generated textures it can have"}
    assert agent.step == 1, "the step ran all the same"


def test_a_name_that_cannot_be_one_is_said_so(tmp_path, codex_script, run):
    sent = codex_script()
    agent, events, said = agent_with(tmp_path, [step("TEXTURE 2nd skin: green skin", code="hh.box('a')"), "DONE"])
    build(agent, run)
    assert not sent("turn/start") and "'2nd skin' cannot be the name of a texture" in said[0][0]
    assert "unmade" not in agent.scene.steps[0]


# --------------------------------------------------------------------------- when no picture comes

def test_a_texture_that_cannot_be_made_does_not_cost_the_step(tmp_path, codex_script, run):
    sent = codex_script(images={"0": {"refuse": "I cannot make that picture."}})
    agent, events, said = agent_with(tmp_path, [step(SKIN), step(SKIN), "DONE"])
    assert build(agent, run) == "the model declared the work done"
    assert kinds(events)[:4] == ["texture.start", "texture.failed", "step.start", "step.result"]
    failed = next(data for kind, data in events if kind == "texture.failed")
    assert failed["name"] == "frog_skin" and failed["message"] == "Codex made no picture: I cannot make that picture."
    assert ("TEXTURE 'frog_skin' could NOT be made: Codex made no picture: I cannot make that picture. "
            "Ask for it again in other words, or work with plain colours.") in said[0][0]
    assert said[0][1] == ["sheet.jpg"] and "GENERATED TEXTURES of this job" not in said[0][0]
    assert agent.scene.steps[0]["unmade"] == {"frog_skin": "the image generator failed"}
    # asked again, it is made
    assert "TEXTURE 'frog_skin' is ready" in said[1][0] and "unmade" not in agent.scene.steps[1]
    assert len(sent("turn/start")) == 2 and agent.stats["textures"] == 1 and agent.stats["errors"] == 1
    assert agent._texture_failures == 0 and not agent._texture_off


def test_when_the_plan_has_no_more_pictures_the_run_stops_asking(tmp_path, codex_script, run):
    sent = codex_script(images={"0": {"limit": True}})
    agent, events, said = agent_with(tmp_path, [step(SKIN), step(SKIN), "DONE"])
    assert build(agent, run) == "the model declared the work done"
    assert len(sent("turn/start")) == 1, "the second line is not sent to Codex at all"
    why = "The plan's allowance for generated images is used up until 2030-01-01T00:00:00Z."
    assert f"TEXTURE 'frog_skin' could NOT be made: {why}" in said[0][0]
    assert f"TEXTURE lines are not acted on: {why} Use plain colours, hh.patch and hh.gradient." in said[1][0]
    assert agent.scene.steps[1]["unmade"] == {"frog_skin": "generated textures are not available"}
    assert agent._textures_left() == 0 and "no more textures are asked for in this run" in logs(events, "warn")
    assert agent.step == 2


def test_after_three_failures_in_a_row_the_run_stops_asking(tmp_path, codex_script, run):
    sent = codex_script(images={str(i): {"refuse": "No."} for i in range(9)})
    lines = [step(f"TEXTURE skin{i}: green skin number {i}", code="hh.box('a')") for i in range(5)]
    agent, events, said = agent_with(tmp_path, [*lines, "DONE"])
    build(agent, run)
    assert len(sent("turn/start")) == 3
    assert agent._texture_off == "the image generator failed 3 times in a row."
    assert "TEXTURE lines are not acted on: the image generator failed 3 times in a row." in said[3][0]


# --------------------------------------------------------------------------- other ways to ask, and stopping

def test_textures_can_be_asked_for_without_a_step(tmp_path, codex_script, run):
    codex_script()
    agent, events, said = agent_with(tmp_path, [SKIN, step(), "DONE"])
    assert build(agent, run) == "the model declared the work done"
    text, images = said[0]
    assert "TEXTURE 'frog_skin' is ready" in text and text.rstrip().endswith("Send the next step as short reasoning and ONE ```python block.")
    assert images == ["textures/_sheets/turn_001.jpg"]
    assert kinds(events) == ["texture.start", "texture.ready", "step.start", "step.result"] and agent.step == 1


def test_a_texture_line_inside_the_code_block_is_acted_on(tmp_path, codex_script, run):
    sent = codex_script()
    inside = "```python\n# colours\n" + SKIN + "\nhh.sphere('body', 0.2, color='frog_skin')\n```"
    agent, events, said = agent_with(tmp_path, [inside, "DONE"])
    assert build(agent, run) == "the model declared the work done"
    assert kinds(events) == ["texture.start", "texture.ready", "step.start", "step.result"]
    assert agent.scene.steps == [{"code": "# colours\nhh.sphere('body', 0.2, color='frog_skin')"}]
    assert len(sent("turn/start")) == 1 and "TEXTURE 'frog_skin' is ready" in said[0][0]


def test_a_rejected_step_keeps_its_texture(tmp_path, codex_script, run):
    sent = codex_script()
    agent, events, said = agent_with(tmp_path, [step(SKIN, code="import os\nos.remove('x')"), step(SKIN), "DONE"])
    assert build(agent, run) == "the model declared the work done"
    assert "STEP REJECTED before running" in said[0][0] and "TEXTURE 'frog_skin' is ready" in said[0][0]
    assert said[0][1] == ["textures/_sheets/turn_001.jpg"]
    assert "exists already and was not made again" in said[1][0] and len(sent("turn/start")) == 1


def test_stopping_the_job_while_a_picture_is_made(tmp_path, codex_script, run):
    sent = codex_script(images={"0": {"hang": True}})
    agent, events, _ = agent_with(tmp_path, [step(SKIN), "DONE"])

    async def go():
        try:
            await agent._prepare_textures()
            building = asyncio.ensure_future(agent.build_phase(final_check=False))
            for _ in range(200):
                if sent("turn/start"):
                    break
                await asyncio.sleep(0.05)
            agent.request_stop()
            with pytest.raises(JobStopped):
                await building
        finally:
            await agent.client.close()

    run(go())
    assert len(sent("turn/interrupt")) == 1 and kinds(events) == ["texture.start"]
    assert agent.step == 0 and not (tmp_path / "textures" / "frog_skin.jpg").exists()
