import asyncio
import json

from harness.events import EventLog, Hub, dumps, finite


def test_durable_events_get_sequence_numbers_and_survive_a_reload(tmp_path):
    path = tmp_path / "events.jsonl"
    log = EventLog("job1", path).load()
    a = log.emit("phase", phase="prepare", label="Preparing")
    b = log.emit("log", level="info", text="hello")
    assert (a["seq"], b["seq"]) == (1, 2) and a["job"] == "job1" and a["t"] > 0
    log.close()
    again = EventLog("job1", path).load()
    assert [e["type"] for e in again.since(0)] == ["phase", "log"]
    assert [e["seq"] for e in again.since(1)] == [2]
    assert again.emit("log", level="info", text="more")["seq"] == 3
    again.close()
    assert len([json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]) == 3


def test_stream_deltas_are_not_stored_but_kept_as_a_partial(tmp_path):
    log = EventLog("job1", tmp_path / "events.jsonl").load()
    log.emit("llm.start", turn=1, purpose="build")
    log.emit("llm.delta", True, turn=1, kind="reasoning", text="thinking ")
    log.emit("llm.delta", True, turn=1, kind="content", text="hello")
    log.emit("llm.delta", True, turn=1, kind="content", text=" world")
    assert log.partial["reasoning"] == "thinking " and log.partial["content"] == "hello world"
    assert [e["type"] for e in log.since(0)] == ["llm.start"]
    log.emit("llm.message", turn=1, content="hello world")
    assert log.partial is None
    log.close()


def test_hub_fans_out_and_flags_slow_listeners():
    async def scenario():
        hub = Hub(queue_size=3)
        fast, slow = hub.subscribe(), hub.subscribe()
        for i in range(6):
            hub.publish({"type": "x", "i": i})
            fast.get_nowait()
        got = []
        while not slow.empty():
            got.append(slow.get_nowait()["type"])
        hub.unsubscribe(fast)
        hub.unsubscribe(slow)
        hub.publish({"type": "after"})
        return got, fast.empty()

    got, fast_empty = asyncio.run(scenario())
    assert "_overflow" in got and fast_empty


def strict(text):
    """Read JSON the way a browser does: `NaN` and `Infinity` are no JSON."""
    def refuse(name):
        raise ValueError(f"{name} is not JSON")
    return json.loads(text, parse_constant=refuse)


def test_numbers_that_are_none_never_reach_the_history(tmp_path):
    """A step's own arithmetic left NaN in a mesh and the measurements of the scene carried it into an event. Python
    writes that as `NaN`; a browser refuses the message - and with it the whole history of the job."""
    path = tmp_path / "events.jsonl"
    log = EventLog("job1", path).load()
    ev = log.emit("scene", step=40, summary={"size": [float("nan"), 1.5, float("inf")], "bounds": {"min": (float("-inf"), 0.0)}})
    assert ev["summary"] == {"size": [None, 1.5, None], "bounds": {"min": [None, 0.0]}}
    assert log.emit("log", level="info", text="fine")["seq"] == 2
    log.close()
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [strict(line)["type"] for line in lines] == ["scene", "log"]
    assert strict(lines[0])["summary"]["size"] == [None, 1.5, None]


def test_a_history_that_holds_them_is_read_without_them(tmp_path):
    """Histories written before that: what is no number there is read as "not known", the rest as it is."""
    path = tmp_path / "events.jsonl"
    path.write_text('{"job": "job1", "type": "scene", "t": 1.0, "seq": 1, "summary": {"size": [NaN, Infinity, -Infinity, 2.0]}}\n'
                    '{"job": "job1", "type": "log", "t": 2.0, "seq": 2, "text": "size W nan x D nan - NaN in a text is a word"}\n',
                    encoding="utf-8")
    log = EventLog("job1", path).load()
    scene, said = log.since(0)
    assert scene["summary"]["size"] == [None, None, None, 2.0]
    assert said["text"] == "size W nan x D nan - NaN in a text is a word"
    assert strict(dumps({"events": log.since(0), "partial": log.partial}))["events"][0]["summary"]["size"][3] == 2.0
    assert log.emit("log", level="info", text="more")["seq"] == 3
    log.close()


def test_what_is_sent_is_json_that_every_reader_accepts():
    assert finite({"a": (1.0, float("nan")), "b": [{"c": float("-inf")}], "d": "nan", "e": 3, "f": None, "g": True}) \
        == {"a": [1.0, None], "b": [{"c": None}], "d": "nan", "e": 3, "f": None, "g": True}
    assert dumps({"x": float("nan"), "y": "\u00e9"}) == '{"x": null, "y": "\u00e9"}'
    assert dumps({"x": 0.5, "when": {1, 2} and "set"}) == '{"x": 0.5, "when": "set"}'
    whole = {"n": 1.25, "list": [1, 2, {"deep": "text"}]}
    assert dumps(whole) == json.dumps(whole, ensure_ascii=False), "what holds only numbers is written as ever"

