"""The model through Codex: finding Codex, signing in, threads, replies, failures.

Codex itself is played by tests/fake_codex.py - no test starts the real one (see conftest.py)."""
from __future__ import annotations

import asyncio
import io
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

import fake_codex
from harness import codex
from harness.codex import PREAMBLE, CodexClient, CodexConfig, describe_limits, find_installs, resolve
from harness.llm import LLMError

FAKE = str(Path(fake_codex.__file__).resolve())


def picture(folder, name, colour=(200, 40, 40)) -> str:
    path = folder / name
    Image.new("RGB", (32, 24), colour).save(path, "JPEG")
    return str(path)


def user(text, *pictures) -> dict:
    if not pictures:
        return {"role": "user", "content": text}
    return {"role": "user", "content": [{"type": "text", "text": text}, *({"type": "image_file", "path": p} for p in pictures)]}


def ask(client, *texts, **kwargs):
    """One reply to a conversation that holds `texts` as the user's messages (with made-up answers between them)."""
    messages = [{"role": "system", "content": "SYSTEM"}]
    for i, text in enumerate(texts):
        if i:
            messages.append({"role": "assistant", "content": f"answer {i}"})
        messages.append(user(text))
    return client.chat(messages, **kwargs)


def quick(client) -> list:
    """Waits between tries take no time in a test. Returns the list the waits are written to."""
    naps: list = []

    async def nap(seconds):
        naps.append(seconds)

    client._sleep = nap
    return naps


# --------------------------------------------------------------------------- finding Codex

def install(home, version):
    release = home / ".codex" / "packages" / "app-server-daemon" / "releases" / f"{version}-x86_64"
    (release / "bin").mkdir(parents=True)
    (release / "bin" / codex.EXE).write_bytes(b"")
    (release / "codex-package.json").write_text(json.dumps({"version": version, "entrypoint": f"bin/{codex.EXE}"}))
    return release / "bin" / codex.EXE


def test_the_newest_codex_on_the_machine_is_used(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.delenv("HH_CODEX")
    monkeypatch.setenv("CODEX_HOME", str(home / ".codex"))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    newest = install(home, "0.177.3")
    install(home, "0.177.1")
    # the `codex` command that npm installs: a launcher script, and the program itself deep inside the package
    npm = tmp_path / "npm"
    package = npm / "node_modules" / "@openai" / "codex"
    native = package / "node_modules" / "@openai" / "codex-win32-x64" / "vendor" / "x86_64-pc-windows-msvc" / "bin"
    native.mkdir(parents=True)
    (native / codex.EXE).write_bytes(b"")
    (package / "package.json").write_text(json.dumps({"version": "0.172.0"}))
    (npm / "codex.cmd").write_text("@echo off")
    monkeypatch.setattr(codex.shutil, "which", lambda name: str(npm / "codex.cmd"))
    found = find_installs()
    assert [i.version for i in found] == [(0, 177, 3), (0, 177, 1), (0, 172, 0)]
    assert [i.source for i in found] == ["Codex's own package", "Codex's own package", "the codex command"]
    assert found[2].path == str(native / codex.EXE), "the program behind the launcher, not the launcher"
    chosen = resolve()
    assert chosen.path == str(newest) and chosen.label == "Codex 0.177.3"
    assert chosen.to_dict()["version"] == [0, 177, 3]


def test_without_codex_the_message_says_what_to_do(tmp_path, monkeypatch):
    monkeypatch.delenv("HH_CODEX")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "nothing"))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(codex.shutil, "which", lambda name: None)
    assert find_installs() == []
    with pytest.raises(FileNotFoundError, match="codex login"):
        resolve()
    with pytest.raises(FileNotFoundError, match="was not found at"):
        resolve(str(tmp_path / "missing.exe"))

    async def go():
        client = CodexClient(CodexConfig())
        try:
            await client.connect()
        finally:
            await client.close()

    with pytest.raises(LLMError) as caught:
        asyncio.run(go())
    assert caught.value.kind == "connection" and "Codex was not found" in str(caught.value)


def test_a_codex_named_by_hand_wins(monkeypatch):
    monkeypatch.setenv("HH_CODEX", FAKE)
    chosen = resolve()
    assert list(chosen.command) == [sys.executable, FAKE] and chosen.version == (99, 1, 0)
    assert chosen.source == "HH_CODEX" and chosen.label == "Codex 99.1.0"


def test_usage_is_told_in_words():
    assert describe_limits({"primary": {"used_percent": 7, "window_minutes": 10080},
                            "secondary": {"used_percent": 12.5, "window_minutes": 300}}) \
        == "7% of the weekly limit, 12.5% of the 5-hour limit"
    assert describe_limits({"primary": {"used_percent": 40, "window_minutes": None}}) == "40% of the plan limit"
    assert describe_limits({}) == "" and describe_limits(None) == ""


# --------------------------------------------------------------------------- the account and its models

def test_connect_says_what_answers_and_never_who(codex_script, run):
    async def go():
        client = CodexClient(CodexConfig())
        try:
            return client, await client.connect(), await client.status()
        finally:
            await client.close()

    client, info, status = run(go())
    assert (info["model"], info["effort"]) == ("gpt-6.3-astra", "persistent")
    assert info["version"] == "Codex 99.1.0" and info["where"] == "Codex 99.1.0, ChatGPT plan pro"
    assert [m["id"] for m in info["models"]] == ["gpt-6.3-astra", "gpt-6.2-sol", "text-only"], "hidden models stay out"
    first = info["models"][0]
    assert first["label"] == "GPT-6.3-Astra" and first["default"] and first["vision"] is True
    assert first["efforts"][-1] == "persistent" and first["effort_notes"]["persistent"] == "persistent effort"
    assert first["embedding"] is False, "the shape of the model list of an OpenAI-compatible server"
    assert describe_limits(info["limits"]) == "12% of the weekly limit" and info["warnings"] == []
    assert status["account"] == {"type": "chatgpt", "plan": "pro"} and status["install"]["label"] == "Codex 99.1.0"
    everything = json.dumps([info, status, client.account, client.where()])
    assert fake_codex.EMAIL not in everything and "example.com" not in everything


@pytest.mark.parametrize("config, scenario, kind, words", [
    (CodexConfig(), {"signed_in": False}, "auth", "codex login"),
    (CodexConfig(model="gpt-9"), {}, "model", "does not offer the model 'gpt-9' to this account - it offers: gpt-6.3-astra"),
    (CodexConfig(model="gpt-6.2-sol"), {}, "model", "has no reasoning effort 'persistent' - it has: low, medium, high, xhigh"),
])
def test_a_job_cannot_start_on_what_codex_does_not_have(codex_script, run, config, scenario, kind, words):
    codex_script(**scenario)

    async def go():
        client = CodexClient(config)
        try:
            await client.connect()
        finally:
            await client.close()

    with pytest.raises(LLMError) as caught:
        run(go())
    assert caught.value.kind == kind and words in str(caught.value)


def test_codex_own_choice_of_model_and_a_blind_model(codex_script, run):
    async def go(config):
        client = CodexClient(config)
        try:
            return await client.connect()
        finally:
            await client.close()

    own = run(go(CodexConfig(model="", effort="")))
    assert (own["model"], own["effort"]) == ("", ""), "empty stays empty: Codex decides, nothing is guessed"
    blind = run(go(CodexConfig(model="text-only", effort="low")))
    assert blind["warnings"] == ["model 'text-only' does not take images - it will not see the reference"]


# --------------------------------------------------------------------------- threads and replies

def test_one_thread_serves_a_conversation_that_only_grows(tmp_path, codex_script, run):
    sent = codex_script(replies=["first answer", "  second answer\n", "third answer"], commentary=True)
    home = tmp_path / "codex_home"
    home.mkdir()
    (home / "config.toml").write_text('model = "x"\n[mcp_servers.meshy]\ncommand = "npx"\n'
                                      '[mcp_servers."my server"]\nurl = "http://127.0.0.1:1/mcp"\n', encoding="utf-8")
    a, b = picture(tmp_path, "a.jpg"), picture(tmp_path, "b.jpg", (40, 40, 200))
    deltas = []

    async def go():
        client = CodexClient(CodexConfig())
        messages = [{"role": "system", "content": "SYSTEM PROMPT"}, user("look at this", a)]
        one = await client.chat(messages, on_delta=lambda kind, text: deltas.append((kind, text)))
        messages += [{"role": "assistant", "content": one.content}, user("and this", b)]
        two = await client.chat(messages)
        # the harness compacts its history: what Codex holds is no longer what the harness holds
        messages[1] = user("look at this\n[the images of this message were removed to save space]")
        messages += [{"role": "assistant", "content": two.content}, user("go on")]
        three = await client.chat(messages)
        await client.close()
        return one, two, three

    one, two, three = run(go())
    assert (one.content, two.content, three.content) == ("first answer", "second answer", "third answer")
    assert one.model == "gpt-6.3-astra" and one.finish_reason == "stop" and one.seconds >= 0

    starts = sent("thread/start")
    assert len(starts) == 2, "one thread for the growing conversation, a new one after the rewrite"
    first = starts[0][1]
    assert first["baseInstructions"] == PREAMBLE + "SYSTEM PROMPT"
    assert (first["model"], first["sandbox"], first["approvalPolicy"], first["ephemeral"]) == \
        ("gpt-6.3-astra", "read-only", "never", True)
    config = first["config"]
    assert config["features.shell_tool"] is False and config["web_search"] == "disabled"
    assert config["mcp_servers.meshy.enabled"] is False and config['mcp_servers."my server".enabled'] is False
    assert Path(first["cwd"]).is_dir() and not list(Path(first["cwd"]).iterdir()), "an empty folder of its own"

    turns = [params for _, params in sent("turn/start")]
    assert len(turns) == 3 and turns[0]["threadId"] == turns[1]["threadId"] != turns[2]["threadId"]
    assert turns[0]["effort"] == "persistent" and turns[0]["summary"] == "detailed"
    assert turns[0]["input"] == [{"type": "text", "text": "look at this", "text_elements": []},
                                 {"type": "localImage", "path": a, "detail": "original"}]
    assert turns[1]["input"] == [{"type": "text", "text": "and this", "text_elements": []},
                                 {"type": "localImage", "path": b, "detail": "original"}], "only the new message"
    assert turns[2]["input"] == [{"type": "text", "text": "go on", "text_elements": []}]

    injected = sent("thread/inject_items")
    assert len(injected) == 1 and injected[0][1]["threadId"] == turns[2]["threadId"]
    items = injected[0][1]["items"]
    assert [i["role"] for i in items] == ["user", "assistant", "user", "assistant"]
    assert items[0]["content"] == [{"type": "input_text",
                                    "text": "look at this\n[the images of this message were removed to save space]"}]
    assert items[1]["content"] == [{"type": "output_text", "text": "first answer"}]
    seen = items[2]["content"][1]
    assert seen["type"] == "input_image" and seen["image_url"].startswith("data:image/jpeg;base64,")
    assert seen["detail"] == "original"

    assert "".join(text for kind, text in deltas if kind == "content") == "first answer"
    # the headlines of the model's reasoning, one per line and without their markdown; its remark after them
    thinking = "".join(text for kind, text in deltas if kind == "reasoning")
    assert thinking == ("Looking at the picture\nDeciding\nChecking the plan\n\nThe plan holds.\n\n"
                        "Weighing it\nSettling\nI am working on it.")
    assert one.reasoning == thinking, "it stays with the reply, for the page to show it afterwards"
    assert one.usage["prompt_tokens"] > 0 and one.usage["cached_tokens"] == 0
    assert two.usage["cached_tokens"] == one.usage["prompt_tokens"], "the same thread: the prefix comes from the cache"
    assert three.usage["cached_tokens"] == 0, "a new thread reads everything again"
    assert sent("thread/unsubscribe")[0][1]["threadId"] == turns[0]["threadId"]


def test_a_picture_can_also_be_a_data_url(codex_script, run):
    sent = codex_script(replies=["a red square"])
    url = "data:image/png;base64,AAAA"

    async def go():
        client = CodexClient(CodexConfig(effort="low"))
        try:
            return await client.chat([{"role": "user", "content": [
                {"type": "text", "text": "what is this?"}, {"type": "image_url", "image_url": {"url": url}}]}])
        finally:
            await client.close()

    assert run(go()).content == "a red square"
    turn = sent("turn/start")[0][1]
    assert turn["effort"] == "low" and turn["input"][1] == {"type": "image", "url": url, "detail": "original"}
    assert sent("thread/start")[0][1]["baseInstructions"] == PREAMBLE, "no system prompt: the preamble alone"


def test_a_conversation_must_end_with_a_question(codex_script, run):
    async def go():
        client = CodexClient(CodexConfig())
        try:
            await client.chat([{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}])
        finally:
            await client.close()

    with pytest.raises(LLMError, match="does not end with a message for the model"):
        run(go())


@pytest.mark.parametrize("reject, attempts", [("features", 2), ("config", 3)])
def test_a_codex_that_does_not_know_the_switches_still_gets_a_thread(tmp_path, codex_script, run, reject, attempts):
    sent = codex_script(replies=["fine"], reject=reject)
    home = tmp_path / "codex_home"
    home.mkdir()
    (home / "config.toml").write_text('[mcp_servers.meshy]\ncommand = "npx"\n', encoding="utf-8")

    async def go():
        client = CodexClient(CodexConfig())
        try:
            return await ask(client, "hello")
        finally:
            await client.close()

    assert run(go()).content == "fine"
    starts = [params for _, params in sent("thread/start")]
    assert len(starts) == attempts
    assert "features.shell_tool" in starts[0]["config"]
    assert starts[1]["config"] == {"mcp_servers.meshy.enabled": False}, "then with the MCP servers off only"
    assert "config" not in starts[-1] or reject == "features"


# --------------------------------------------------------------------------- failures

@pytest.mark.parametrize("failure, status", [
    ("serverOverloaded", None),
    ({"httpConnectionFailed": {"httpStatusCode": 502}}, 502),
    ({"responseStreamDisconnected": {"httpStatusCode": None}}, None),
])
def test_a_failure_on_openais_side_is_tried_again(codex_script, run, failure, status):
    sent = codex_script(replies=["never", "fine"], turns={"0": {"error": failure, "message": "upstream trouble"}})
    waits = []

    async def go():
        client = CodexClient(CodexConfig())
        naps = quick(client)
        try:
            return await ask(client, "hello", on_wait=lambda exc, pause, waited: waits.append((exc, pause))), naps
        finally:
            await client.close()

    result, naps = run(go())
    assert result.content == "fine" and naps == [10.0]
    exc, pause = waits[0]
    assert exc.kind == "connection" and exc.status == status and "upstream trouble" in str(exc) and pause == 10.0
    assert len(sent("turn/start")) == 2 and len(sent("thread/start")) == 2, "the second try gets a fresh thread"


def test_it_does_not_try_forever(codex_script, run):
    sent = codex_script(turns={str(i): {"error": "serverOverloaded"} for i in range(9)})

    async def go():
        client = CodexClient(CodexConfig(retries=2))
        quick(client)
        try:
            await ask(client, "hello")
        finally:
            await client.close()

    with pytest.raises(LLMError) as caught:
        run(go())
    assert caught.value.kind == "connection" and len(sent("turn/start")) == 3


@pytest.mark.parametrize("failure, kind, words", [
    ("usageLimitExceeded", "limit", "The usage limit of the Codex plan is reached: You have hit your limit."),
    ("contextWindowExceeded", "context", "no longer fits the model's context window"),
    ("unauthorized", "auth", "codex login"),
    ("modelNotFound", "model", "does not offer this model"),
    ("badRequest", "http", "Codex reported an error: You have hit your limit."),
    ({"cyberPolicy": {}}, "http", "Codex reported an error"),
])
def test_other_failures_end_the_reply_at_once(codex_script, run, failure, kind, words):
    sent = codex_script(turns={"0": {"error": failure, "message": "You have hit your limit."}})

    async def go():
        client = CodexClient(CodexConfig())
        quick(client)
        try:
            await ask(client, "hello")
        finally:
            await client.close()

    with pytest.raises(LLMError) as caught:
        run(go())
    assert caught.value.kind == kind and words in str(caught.value)
    assert len(sent("turn/start")) == 1, "asking again would not help"


def test_codex_dying_in_the_middle_is_survived(codex_script, run):
    sent = codex_script(replies=["a long answer " * 12, "whole again"], turns={"0": {"exit": True}})
    waits, deltas = [], []

    async def go():
        client = CodexClient(CodexConfig())
        quick(client)
        try:
            return await ask(client, "hello", on_delta=lambda kind, text: deltas.append(text),
                             on_wait=lambda exc, pause, waited: waits.append(exc))
        finally:
            await client.close()

    result = run(go())
    assert result.content == "whole again"
    assert waits[0].kind == "connection" and waits[0].partial, "what had been streamed is void"
    assert "Codex ended unexpectedly in the middle of a reply" in str(waits[0])
    assert len(sent("initialize")) == 2, "a new Codex was started for the second try"


def test_an_error_that_codex_retries_itself_only_voids_what_was_streamed(codex_script, run):
    codex_script(replies=["the whole answer"], turns={"0": {"will_retry": "responseStreamDisconnected"}})
    waits, deltas = [], []

    async def go():
        client = CodexClient(CodexConfig())
        try:
            return await ask(client, "hello", on_delta=lambda kind, text: deltas.append(text),
                             on_wait=lambda exc, pause, waited: waits.append((exc.partial, pause)))
        finally:
            await client.close()

    assert run(go()).content == "the whole answer"
    assert waits == [(True, 0.0)] and deltas[0] == "half an ans"


def test_a_turn_without_an_answer_is_asked_again(codex_script, run):
    sent = codex_script(replies=["never", "here it is"], turns={"0": {"empty": True}})

    async def go():
        client = CodexClient(CodexConfig())
        quick(client)
        try:
            return await ask(client, "hello")
        finally:
            await client.close()

    assert run(go()).content == "here it is" and len(sent("turn/start")) == 2


def test_nothing_is_ever_approved(codex_script, run):
    sent = codex_script(replies=["done without it"], turns={"0": {"approval": True}})

    async def go():
        client = CodexClient(CodexConfig())
        try:
            return await ask(client, "hello")
        finally:
            await client.close()

    assert run(go()).content == "done without it"
    answers = [params for _, params in sent("(answer)")]
    assert answers == [{"id": "ask-1", "result": {"decision": "decline"}}]


def test_stopping_a_reply_tells_codex(codex_script, run):
    sent = codex_script(replies=["never", "after the stop"], turns={"0": {"hang": True}})

    async def go():
        client = CodexClient(CodexConfig())
        try:
            waiting = asyncio.ensure_future(ask(client, "hello"))
            for _ in range(200):
                if sent("turn/start"):
                    break
                await asyncio.sleep(0.05)
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
            return await ask(client, "hello again")
        finally:
            await client.close()

    assert run(go()).content == "after the stop"
    turns = [params for _, params in sent("turn/start")]
    stopped = sent("turn/interrupt")
    assert len(stopped) == 1 and stopped[0][1]["threadId"] == turns[0]["threadId"]
    assert turns[1]["threadId"] != turns[0]["threadId"], "the stopped thread is not used again"


def test_a_codex_that_falls_silent_is_given_up(codex_script, run):
    sent = codex_script(turns={"0": {"hang": True}})

    async def go():
        client = CodexClient(CodexConfig(silence=0.6))
        try:
            await ask(client, "hello")
        finally:
            await client.close()

    with pytest.raises(LLMError) as caught:
        run(go())
    assert caught.value.kind == "timeout" and "no sign of life" in str(caught.value)
    assert len(sent("turn/interrupt")) == 1 and len(sent("turn/start")) == 1


# --------------------------------------------------------------------------- pictures

def paint(prompt="A seamless texture: bumpy frog skin, #3A7F2B and #2E6B22", **config):
    async def go():
        client = CodexClient(CodexConfig(**config))
        quick(client)
        try:
            return await client.image(prompt)
        finally:
            await client.close()
    return go()


def test_a_picture_is_made_by_codex_image_skill(tmp_path, codex_script, run):
    sent = codex_script()
    store = tmp_path / "codex_home" / "generated_images"

    async def go():
        client = CodexClient(CodexConfig())
        try:
            able = await client.can_paint()
            one = await client.image("A seamless texture: bumpy frog skin, #3A7F2B and #2E6B22")
            kept = [p for p in store.rglob("*") if p.is_file()] + [p for p in store.iterdir()]
            two = await client.image("A seamless texture: oak planks")
            return able, one, two, kept, client.limits
        finally:
            await client.close()

    able, one, two, kept, limits = run(go())
    assert able == ""
    im = Image.open(io.BytesIO(one.data))
    r, g, b = im.convert("RGB").resize((1, 1), Image.BOX).getpixel((0, 0))
    assert im.size == (128, 128) and abs(r - 0x3A) < 12 and abs(g - 0x7F) < 12 and abs(b - 0x2B) < 12
    assert one.revised.startswith("Use case:") and "frog skin" in one.revised and one.answer == "READY"
    assert one.model == "gpt-6.3-astra" and one.usage["prompt_tokens"] > 9000 and one.seconds >= 0
    assert two.data != one.data
    # what Codex saved of them is gone again - the file and the folder made for it, nothing else
    assert kept == [], "the picture was taken out of Codex's folder as soon as it was read"
    assert store.is_dir() and list(store.iterdir()) == []
    assert len(sent("skills/list")) == 1, "where the skill lies is asked once"
    starts = [params for _, params in sent("thread/start")]
    assert len(starts) == 2 and all(s["config"]["features.image_generation"] is True for s in starts)
    assert all(s["ephemeral"] and s["sandbox"] == "read-only" and s["approvalPolicy"] == "never" for s in starts)
    assert starts[0]["baseInstructions"] == codex.PAINTER and starts[0]["model"] == "gpt-6.3-astra"
    assert starts[0]["config"]["features.apps"] is False, "everything else stays off, as for an answer"
    turns = [params for _, params in sent("turn/start")]
    skill, text = turns[0]["input"]
    assert skill["type"] == "skill" and skill["name"] == "imagegen" and skill["path"].endswith("SKILL.md")
    assert text == {"type": "text", "text": "A seamless texture: bumpy frog skin, #3A7F2B and #2E6B22", "text_elements": []}
    assert turns[0]["effort"] == "low", "a picture does not need the thinking an answer gets"
    assert [p["threadId"] for _, p in sent("thread/unsubscribe")] == [t["threadId"] for t in turns]
    assert fake_codex.EMAIL not in json.dumps([one.revised, one.answer, one.usage, limits])


def test_a_picture_that_only_came_as_a_file_is_read_from_it(tmp_path, codex_script, run):
    codex_script(images={"0": {"file_only": True, "colour": "#804020"}})
    made = run(paint("some bark"))
    assert Image.open(io.BytesIO(made.data)).size == (128, 128)
    assert list((tmp_path / "codex_home" / "generated_images").iterdir()) == []


def test_a_file_outside_codex_pictures_is_never_removed(tmp_path):
    mine = tmp_path / "mine.png"
    mine.write_bytes(fake_codex.png((10, 20, 30)))
    data = CodexClient._take_picture({"result": "", "savedPath": str(mine)})
    assert data == mine.read_bytes() and mine.exists()


def test_a_codex_without_the_skill_or_the_effort_still_paints(codex_script, run):
    sent = codex_script(image_skill=False)
    made = run(paint("some bark", model="gpt-6.2-sol", effort="high"))
    assert made.data[:4] == b"\x89PNG"
    turn = sent("turn/start")[0][1]
    assert [item["type"] for item in turn["input"]] == ["text"] and turn["effort"] == "low"
    codex_script(models=[dict(fake_codex.MODELS[0], supportedReasoningEfforts=[
        {"reasoningEffort": "persistent", "description": "all it has"}])])
    assert run(paint("some bark")).data[:4] == b"\x89PNG"
    assert "effort" not in sent("turn/start")[-1][1], "the model's own default, when it has none of the light ones"


@pytest.mark.parametrize("reject, attempts", [("features", 3), ("config", 3)])
def test_a_codex_that_cannot_switch_pictures_on_says_so(codex_script, run, reject, attempts):
    sent = codex_script(reject=reject)
    with pytest.raises(LLMError) as caught:
        run(paint())
    assert caught.value.kind == "protocol" and len(sent("thread/start")) == attempts and not sent("turn/start")


@pytest.mark.parametrize("what, kind, words", [
    ({"limit": True}, "limit", "allowance for generated images is used up until 2030-01-01"),
    ({"refuse": "I cannot make  that\npicture."}, "image", "Codex made no picture: I cannot make that picture."),
    ({"error": "usageLimitExceeded", "message": "come back on Monday"}, "limit", "come back on Monday"),
    ({"error": {"sandboxError": {}}, "message": "odd"}, "http", "odd"),
])
def test_no_picture_says_why(codex_script, run, what, kind, words):
    sent = codex_script(images={"0": what})
    with pytest.raises(LLMError) as caught:
        run(paint())
    assert caught.value.kind == kind and words in str(caught.value)
    assert len(sent("turn/start")) == 1 and len(sent("thread/unsubscribe")) == 1


def test_a_failure_on_openais_side_is_tried_once_more_for_a_picture(codex_script, run):
    sent = codex_script(images={"0": {"error": "serverOverloaded"}})
    assert run(paint()).data[:4] == b"\x89PNG"
    assert len(sent("turn/start")) == 2 and len(sent("thread/unsubscribe")) == 2
    sent = codex_script(images={str(i): {"error": "serverOverloaded"} for i in range(5)})
    with pytest.raises(LLMError) as caught:
        run(paint())
    assert caught.value.kind == "connection" and len(sent("turn/start")) == 4, "two more: once, and once again"


def test_stopping_a_picture_tells_codex_and_answers_go_on(codex_script, run):
    sent = codex_script(replies=["first", "second"], images={"0": {"hang": True}})

    async def go():
        client = CodexClient(CodexConfig())
        messages = [{"role": "system", "content": "SYSTEM"}, user("hello")]
        try:
            one = await client.chat(messages)
            waiting = asyncio.ensure_future(client.image("some bark"))
            for _ in range(200):
                if len(sent("turn/start")) == 2:
                    break
                await asyncio.sleep(0.05)
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
            made = await client.image("some bark")
            two = await client.chat(messages + [{"role": "assistant", "content": one.content}, user("and now?")])
            return one, made, two
        finally:
            await client.close()

    one, made, two = run(go())
    assert (one.content, two.content) == ("first", "second") and made.data[:4] == b"\x89PNG"
    turns = [params for _, params in sent("turn/start")]
    stopped = sent("turn/interrupt")
    assert len(stopped) == 1 and stopped[0][1]["threadId"] == turns[1]["threadId"]
    assert turns[3]["threadId"] == turns[0]["threadId"], "the conversation kept its thread while pictures were made"
    assert len(sent("thread/start")) == 3 and turns[3]["input"][-1]["text"].endswith("and now?")
    assert len(turns[3]["input"]) == 1, "only the new message is sent: the thread still holds the rest"


def test_an_account_without_pictures_says_so(codex_script, run):
    codex_script(image_generation=False)

    async def go():
        client = CodexClient(CodexConfig())
        try:
            return await client.can_paint()
        finally:
            await client.close()

    assert run(go()) == "this Codex account has no image generation"


def test_a_codex_that_falls_silent_over_a_picture_is_given_up(codex_script, run):
    sent = codex_script(images={"0": {"hang": True}})
    with pytest.raises(LLMError) as caught:
        run(paint(silence=0.6))
    assert caught.value.kind == "timeout" and "the picture was given up" in str(caught.value)
    assert len(sent("turn/interrupt")) == 1 and len(sent("turn/start")) == 1


# --------------------------------------------------------------------------- the agent on Codex

class Scene:
    """Stands in for Blender."""
    last_checkpoint = None
    blueprint = None

    async def start(self):
        return {"blender": "5.1.0", "pid": 1, "python": "3.11"}

    async def close(self):
        pass


def agent_with(tmp_path, **settings):
    from PIL import ImageDraw

    from harness.agent import Agent
    from harness.config import Settings
    from harness.styles import get_style

    img = Image.new("RGB", (240, 240), (236, 236, 232))
    ImageDraw.Draw(img).rectangle([70, 40, 170, 200], fill=(156, 107, 63))
    img.save(tmp_path / "reference.png")
    events = []
    agent = Agent(tmp_path, Settings().updated(dict({"colour_check": False}, **settings)), get_style("cartoon"),
                  "blender", lambda type, ephemeral=False, **data: events.append((type, data)))
    agent.scene = Scene()
    return agent, events


def logs(events) -> list[str]:
    return [data["text"] for kind, data in events if kind == "log"]


def test_an_agent_talks_to_codex_unless_a_server_is_chosen(tmp_path):
    from harness.llm import LLMClient

    agent, _ = agent_with(tmp_path)
    assert isinstance(agent.client, CodexClient) and agent.client.takes_files
    assert (agent.client.config.model, agent.client.config.effort) == ("gpt-6.3-astra", "persistent")
    assert (agent.conv.budget, agent.conv.keep_recent, agent.conv.max_images) == (160000, 6, 24)
    server, _ = agent_with(tmp_path, provider="openai")
    assert isinstance(server.client, LLMClient) and not server.client.takes_files
    assert (server.conv.budget, server.conv.keep_recent, server.conv.max_images) == (32000, 3, 4)


def test_a_job_runs_on_codex_and_says_what_it_used(tmp_path, codex_script, run):
    sent = codex_script(replies=["```python\nhh.box('a')\n```", "DONE"])
    agent, events = agent_with(tmp_path)

    async def body():
        await agent.prepare()
        agent.conv.add("system", "SYSTEM")
        agent._say("first message", images=["reference.jpg"], kind="pinned")
        first, _ = await agent._turn("build")
        agent.conv.add("assistant", first.content, kind="reply")
        agent._say("second message", kind="feedback")
        second, _ = await agent._turn("build")
        assert (first.content, second.content) == ("```python\nhh.box('a')\n```", "DONE")
        return "done"

    assert run(agent._guarded(body)) == "done"
    said = logs(events)
    assert ("model: gpt-6.3-astra, reasoning effort persistent - Codex 99.1.0, ChatGPT plan pro; "
            "used so far: 12% of the weekly limit") in said
    assert "Codex plan after this run: 14% of the weekly limit (before: 12% of the weekly limit)" in said
    turns = [params for _, params in sent("turn/start")]
    assert len(sent("thread/start")) == 1 and turns[0]["threadId"] == turns[1]["threadId"]
    assert turns[0]["input"][1] == {"type": "localImage", "path": str(tmp_path / "reference.jpg"), "detail": "original"}
    assert turns[1]["input"] == [{"type": "text", "text": "second message", "text_elements": []}]
    assert agent.stats["turns"] == 2 and agent.stats["cached_tokens"] > 0
    assert next(data for kind, data in events if kind == "llm.start")["model"] == "gpt-6.3-astra"
    assert agent.client._proc is None, "Codex is ended with the job"
    assert fake_codex.EMAIL not in json.dumps(events)


def test_a_job_fails_plainly_when_codex_lacks_the_model_or_the_plan_is_used_up(tmp_path, codex_script, run):
    from harness.agent import JobFailed

    agent, events = agent_with(tmp_path, codex_model="gpt-9")
    with pytest.raises(JobFailed, match="does not offer the model 'gpt-9'"):
        run(agent.prepare())
    run(agent.client.close())

    codex_script(turns={"0": {"error": "usageLimitExceeded", "message": "Try again at 9 pm."}})
    agent, events = agent_with(tmp_path)

    async def body():
        await agent.prepare()
        agent.conv.add("system", "SYSTEM")
        agent._say("first message", kind="pinned")
        await agent._turn("build")

    assert run(agent._guarded(body)) == "failed"
    assert agent.outcome == "The usage limit of the Codex plan is reached: Try again at 9 pm."
    assert ("llm.error", {"turn": 1, "kind": "limit", "message": agent.outcome}) in events
