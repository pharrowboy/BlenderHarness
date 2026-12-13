import json

from harness.context import Conversation


def build(tmp_path, steps=6, **kw):
    conv = Conversation(str(tmp_path), **kw)
    conv.add("system", "SYSTEM " * 200)
    conv.add("user", "TASK", images=["reference.jpg"], kind="pinned")
    for n in range(1, steps + 1):
        conv.add("assistant", f"reasoning {n}\n```python\n" + "hh.box('a', size=(1, 1, 1))\n" * 30 + "```",
                 kind="reply", step=n, summary=f"(step {n}: code omitted)")
        conv.add("user", f"STEP {n} RESULT: ok\n" + "report line\n" * 120, images=[f"steps/{n:03d}/sheet.jpg"],
                 kind="feedback", step=n, summary=f"(step {n}: ok)")
    return conv


def test_same_role_messages_are_folded(tmp_path):
    conv = Conversation(str(tmp_path))
    conv.add("user", "one")
    conv.add("user", "two", images=["a.jpg"])
    assert len(conv.messages) == 1 and conv.messages[0].text == "one\n\ntwo" and conv.messages[0].images == ["a.jpg"]
    conv.add("assistant", "x")
    conv.add("user", "three")
    assert [m.role for m in conv.messages] == ["user", "assistant", "user"]


def test_no_compaction_below_the_limits(tmp_path):
    conv = build(tmp_path, steps=2, budget_tokens=64000, max_images=8)
    assert conv.compact() is False


def test_image_cap_drops_old_images_but_keeps_recent_exchanges(tmp_path):
    conv = build(tmp_path, steps=6, budget_tokens=64000, keep_recent=3, max_images=4)
    assert conv.image_count() == 6
    assert conv.compact() is True
    feedback = [m for m in conv.messages if m.kind == "feedback"]
    assert [bool(m.images) for m in feedback] == [False, False, False, True, True, True]
    assert feedback[0].text == "(step 1: ok)" and feedback[-1].text.startswith("STEP 6 RESULT")
    assert conv.messages[1].images == ["reference.jpg"], "the pinned reference must never be dropped"
    assert conv.image_count() == 3


def test_token_budget_summarises_old_code_too(tmp_path):
    conv = build(tmp_path, steps=8, budget_tokens=6000, keep_recent=2, max_images=4)
    assert conv.compact() is True
    replies = [m for m in conv.messages if m.kind == "reply"]
    assert replies[0].text == "(step 1: code omitted)"
    assert "hh.box" in replies[-1].text
    roles = [m.role for m in conv.messages]
    assert all(a != b for a, b in zip(roles[1:], roles[2:])), "user/assistant must keep alternating"


def test_failed_attempts_are_dropped_on_compaction(tmp_path):
    conv = build(tmp_path, steps=1, budget_tokens=64000, max_images=1)
    conv.add("assistant", "```python\nboom()\n```", kind="reply", failed=True)
    conv.add("user", "STEP 2 FAILED: NameError", kind="error")
    for n in (2, 3):
        conv.add("assistant", f"fixed {n}", kind="reply", step=n, summary="s")
        conv.add("user", f"STEP {n} RESULT: ok", images=[f"{n}.jpg"], kind="feedback", step=n, summary="ok")
    conv.keep_recent = 1
    assert conv.compact() is True
    assert not any("boom()" in m.text or "NameError" in m.text for m in conv.messages)


def test_calibration_follows_the_server_count(tmp_path):
    conv = build(tmp_path, steps=2)
    est = conv.tokens()
    conv.calibrate(est * 2, est)
    assert abs(conv.tokens() - 2 * est) <= 2
    conv.calibrate(None, est)
    assert abs(conv.tokens() - 2 * est) <= 2


def test_payload_and_persistence(tmp_path):
    (tmp_path / "reference.jpg").write_bytes(b"\xff\xd8\xff\xe0fakejpeg")
    conv = Conversation(str(tmp_path))
    conv.add("system", "sys")
    conv.add("user", "look", images=["reference.jpg", "missing.jpg"], kind="pinned")
    conv.add("assistant", "ok")
    payload = conv.payload()
    assert payload[0] == {"role": "system", "content": "sys"}
    parts = payload[1]["content"]
    assert parts[0] == {"type": "text", "text": "look"} and len(parts) == 2
    assert parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    path = str(tmp_path / "messages.json")
    conv.save(path)
    again = Conversation(str(tmp_path))
    assert again.load(path) and [m.text for m in again.messages] == ["sys", "look", "ok"]
    assert again.messages[1].kind == "pinned"
    assert json.load(open(path, encoding="utf-8"))["messages"][2] == {"role": "assistant", "text": "ok"}


def test_the_image_limit_is_strict_when_messages_carry_two_images(tmp_path):
    """Detail-pass feedback has the sheet and the close-ups: older ones lose their pictures, never the newest."""
    conv = Conversation(str(tmp_path), budget_tokens=200000, keep_recent=3, max_images=4)
    conv.add("system", "SYSTEM")
    conv.add("user", "TASK", images=["reference.jpg", "reference_grid.jpg"], kind="pinned")
    for n in range(1, 5):
        conv.add("assistant", f"code {n}", kind="reply", step=n, summary=f"(step {n})")
        conv.add("user", f"STEP {n} RESULT: ok", images=[f"steps/{n:03d}/sheet.jpg", f"steps/{n:03d}/closeups.jpg"],
                 kind="feedback", step=n, summary=f"(step {n}: ok)")
    assert conv.image_count() == 8 and conv.compact() is True
    feedback = [m for m in conv.messages if m.kind == "feedback"]
    assert [len(m.images) for m in feedback] == [0, 0, 2, 2] and conv.image_count() == 4
    assert feedback[0].text == "(step 1: ok)", "outside the recent window the summary replaces the text"
    assert feedback[1].text.startswith("STEP 2 RESULT: ok") and "removed to save space" in feedback[1].text
    assert conv.messages[1].images == ["reference.jpg", "reference_grid.jpg"]
    assert conv.compact() is False, "nothing left to do"

    one = Conversation(str(tmp_path), budget_tokens=200000, keep_recent=3, max_images=1)
    one.add("user", "TASK", images=["reference.jpg"], kind="pinned")
    one.add("assistant", "code", kind="reply")
    one.add("user", "STEP 1 RESULT: ok", images=["a.jpg", "b.jpg"], kind="feedback", step=1)
    one.compact()
    assert one.messages[-1].images == ["a.jpg", "b.jpg"], "the newest feedback keeps its pictures even above the limit"
