"""The web API on stored jobs - no model and no Blender are needed for these."""
from __future__ import annotations

import json

from fastapi.testclient import TestClient

from harness.server import create_app

JOB = "20261212-150822-73d2"


def strict(text):
    """Read JSON the way a browser does: `NaN` and `Infinity` are no JSON."""
    def refuse(name):
        raise ValueError(f"{name} is not JSON")
    return json.loads(text, parse_constant=refuse)


def stored_job(root, events, **meta):
    folder = root / "jobs" / JOB
    folder.mkdir(parents=True)
    job = {"id": JOB, "created": 1.0, "updated": 2.0, "status": "done", "style": "realistic", "title": "an orc",
           "step": 208, "files": {"glb": "final/model.glb"}}
    job.update(meta)
    (folder / "job.json").write_text(json.dumps(job), encoding="utf-8")
    (folder / "events.jsonl").write_text("".join(line + "\n" for line in events), encoding="utf-8")
    return folder


def test_a_job_whose_history_holds_numbers_that_are_none_opens(tmp_path):
    """Steps 40 and 94 of a 208-step job left NaN in a mesh for a moment. The measurements of those two scenes are in
    the history with `NaN` in them - and after a reload of the page the job did not open any more: the answer to the
    request for its history was an error, and the live channel sent a message that no browser reads."""
    stored_job(tmp_path, [
        '{"job": "%s", "type": "phase", "t": 1.0, "seq": 1, "phase": "build"}' % JOB,
        '{"job": "%s", "type": "scene", "t": 2.0, "seq": 2, "step": 40, "glb": "steps/040/scene.glb", '
        '"summary": {"objects": 125, "size": [NaN, NaN, NaN], "bounds": {"min": [NaN, -Infinity, 0.0], "max": [Infinity, 1.0, 2.3]}}, '
        '"objects": [{"name": "upper_arm_R", "center": [NaN, NaN, NaN], "size": [NaN, NaN, NaN], "tris": 131824}], '
        '"report": "MODEL: 125 objects | size W nan x D nan x H nan"}' % JOB,
        '{"job": "%s", "type": "final", "t": 3.0, "seq": 3, "files": {"glb": "final/model.glb"}, "steps": 208}' % JOB,
    ])
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1") as client:
        resp = client.get(f"/api/jobs/{JOB}/events?since=0")
        assert resp.status_code == 200, resp.text
        events = strict(resp.text)["events"]
        assert [e["type"] for e in events] == ["phase", "scene", "final"]
        scene = events[1]
        assert scene["summary"]["size"] == [None, None, None] and scene["summary"]["objects"] == 125
        assert scene["summary"]["bounds"] == {"min": [None, None, 0.0], "max": [None, 1.0, 2.3]}
        assert scene["objects"][0]["center"] == [None, None, None] and scene["objects"][0]["tris"] == 131824
        assert scene["report"].endswith("size W nan x D nan x H nan"), "a text is not touched"
        assert [e["seq"] for e in strict(client.get(f"/api/jobs/{JOB}/events?since=2").text)["events"]] == [3]
        with client.websocket_connect("ws://127.0.0.1/ws", headers={"Origin": "http://127.0.0.1"}) as ws:
            ws.send_json({"op": "watch", "job": JOB, "since": 0})
            replay = strict(ws.receive_text())
            assert replay["op"] == "replay" and [e["seq"] for e in replay["events"]] == [1, 2, 3]
            assert replay["events"][1]["summary"]["size"] == [None, None, None]


def test_the_job_list_does_not_break_over_one_number(tmp_path):
    """job.json is written by Python too: a NaN in it must not take the list of all jobs down."""
    folder = stored_job(tmp_path, [])
    text = (folder / "job.json").read_text(encoding="utf-8")
    (folder / "job.json").write_text(text.replace('"step": 208', '"step": 208, "stats": {"llm_seconds": NaN}'), encoding="utf-8")
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1") as client:
        resp = client.get("/api/jobs")
        assert resp.status_code == 200, resp.text
        jobs = strict(resp.text)["jobs"]
        assert [j["id"] for j in jobs] == [JOB] and jobs[0]["stats"] == {"llm_seconds": None}
        assert strict(client.get(f"/api/jobs/{JOB}").text)["job"]["title"] == "an orc"
