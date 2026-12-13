"""The whole pipeline against a scripted model: web API -> job queue -> agent -> Blender -> files."""
from __future__ import annotations

import io
import json
import socket
import struct
import threading
import time
import zipfile

import pytest
import uvicorn
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

import mock_llm
from harness.server import create_app

pytestmark = pytest.mark.blender


def reference_png() -> bytes:
    img = Image.new("RGB", (480, 480), (236, 236, 232))
    d = ImageDraw.Draw(img)
    d.rectangle([150, 70, 330, 250], fill=(156, 107, 63))
    d.rectangle([140, 250, 340, 280], fill=(156, 107, 63))
    for x in (150, 310):
        d.rectangle([x, 280, x + 22, 430], fill=(123, 74, 34))
    out = io.BytesIO()
    img.save(out, "PNG")
    return out.getvalue()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ModelServer:
    """A scripted OpenAI-compatible server on a free local port."""

    def __init__(self, port: int | None = None):
        port = port or free_port()
        self.app = mock_llm.create_app(delay=0.0)
        self.url = f"http://127.0.0.1:{port}/v1"
        self.server = uvicorn.Server(uvicorn.Config(self.app, host="127.0.0.1", port=port, log_level="error"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        deadline = time.time() + 15
        while not self.server.started and time.time() < deadline:
            time.sleep(0.05)
        assert self.server.started, "the scripted model server did not start"

    def stop(self):
        self.server.should_exit = True
        self.thread.join(5)


@pytest.fixture(scope="module")
def model_server():
    server = ModelServer()
    yield server
    server.stop()


@pytest.fixture(scope="module")
def llm_url(model_server):
    return model_server.url


@pytest.fixture(scope="module")
def client(tmp_path_factory, llm_url, blender_path):
    app = create_app(tmp_path_factory.mktemp("data"))
    with TestClient(app, base_url="http://127.0.0.1") as c:
        c.headers["X-HH-Client"] = "test"
        # no texture bake here: these tests look at the model as it was built; the bake has its own test below
        saved = c.put("/api/settings", json={"provider": "openai", "base_url": llm_url, "model": "", "max_steps": 8,
                                             "final_render_size": 256, "texture_size": 0})
        assert saved.status_code == 200, saved.text
        yield c


def wait_for(client, job_id, timeout=180.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        meta = client.get(f"/api/jobs/{job_id}").json()["job"]
        if meta["status"] not in ("queued", "running"):
            return meta
        time.sleep(0.25)
    raise AssertionError(f"job {job_id} did not finish: {meta}")


def new_job(client, style="stylized", **options):
    resp = client.post("/api/jobs", files={"image": ("chair.png", reference_png(), "image/png")},
                       data={"style": style, "notes": "", "options": json.dumps(options)})
    assert resp.status_code == 201, resp.text
    return resp.json()["job"]


def events(client, job_id):
    return client.get(f"/api/jobs/{job_id}/events").json()["events"]


def glb_json(data: bytes) -> dict:
    assert data[:4] == b"glTF"
    return json.loads(data[20:20 + struct.unpack("<I", data[12:16])[0]])


SECRET = "sk-job-secret-456"


@pytest.fixture(scope="module")
def finished(client):
    client.put("/api/settings", json={"api_key": SECRET})
    job = new_job(client)
    return wait_for(client, job["id"])


def test_state_lists_styles_models_and_blender(client):
    state = client.get("/api/state").json()
    assert [s["key"] for s in state["styles"]] == ["realistic", "cartoon", "lowpoly", "stylized"]
    assert state["blender"]["installs"] and state["settings"]["api_key"] == ""
    models = client.get("/api/models").json()
    assert models["models"] == [{"id": "mock-vlm", "vision": True, "context": 65536, "embedding": False}]
    probe = client.post("/api/models", json={"base_url": "http://127.0.0.1:9"})
    assert probe.status_code == 502 and probe.json()["kind"] == "connection"


def test_the_api_key_stays_on_the_server_it_was_saved_for(client, model_server):
    other = ModelServer()
    try:
        saved = client.put("/api/settings", json={"api_key": "sk-secret-123"}).json()["settings"]
        assert saved["api_key"] == "" and saved["has_api_key"] is True, "the key is never sent back to the browser"
        assert "sk-secret-123" not in client.get("/api/state").text
        client.get("/api/models")
        assert model_server.app.state.auth[-1] == "Bearer sk-secret-123"
        # trying out another address must not leak the stored key to it ...
        assert client.post("/api/models", json={"base_url": other.url}).status_code == 200
        assert other.app.state.auth[-1] is None
        # ... and a GET cannot be pointed at another address at all
        client.get("/api/models", params={"base_url": other.url})
        assert len(other.app.state.auth) == 1
        client.post("/api/models", json={"base_url": other.url, "api_key": "typed-key"})
        assert other.app.state.auth[-1] == "Bearer typed-key"
        moved = client.put("/api/settings", json={"base_url": other.url}).json()["settings"]
        assert moved["has_api_key"] is False, "changing the server address drops the key that was stored for the old one"
        client.put("/api/settings", json={"base_url": model_server.url, "api_key": "sk-secret-123"})
        cleared = client.put("/api/settings", json={"clear_api_key": True}).json()["settings"]
        assert cleared["has_api_key"] is False
    finally:
        other.stop()


def test_requests_from_other_sites_are_refused(client):
    bare = TestClient(client.app, base_url="http://127.0.0.1")
    assert bare.post("/api/jobs/x/stop").status_code == 403, "state-changing requests need the X-HH-Client header"
    assert client.put("/api/settings", json={}, headers={"Origin": "http://evil.example"}).status_code == 403
    assert client.get("/api/state", headers={"Host": "evil.example"}).status_code == 403
    assert client.get("/api/jobs/20260101-000000-abcd").status_code == 404
    assert client.put("/api/settings", json={"blender_path": "C:/Windows/System32/calc.exe"}).status_code == 400
    assert client.put("/api/settings", json={"allow_unsafe": True}).json()["settings"].get("allow_unsafe") in (None, False)
    bad = client.post("/api/jobs", files={"image": ("x.png", b"not an image", "image/png")}, data={"style": "stylized"})
    assert bad.status_code == 400 and "image" in bad.json()["error"].lower()


def test_a_job_runs_from_image_to_model(client, finished, model_server):
    assert finished["status"] == "done", finished
    assert model_server.app.state.auth[-1] == f"Bearer {SECRET}", "the model requests carry the stored key"
    assert finished["step"] == 6 and finished["title"] == "wooden chair" and finished["has_model"]
    log = events(client, finished["id"])
    kinds = [e["type"] for e in log]
    for expected in ("job.created", "reference", "blueprint", "scene", "step.start", "step.result", "final", "job.status"):
        assert expected in kinds, expected
    assert [e["seq"] for e in log] == list(range(1, len(log) + 1))
    results = [e for e in log if e["type"] == "step.result"]
    assert [r["ok"] for r in results] == [True, True, False, True, True, True, True], \
        "one scripted typo is repaired by the model"
    assert "cushon" in results[2]["error"]["message"] and "cushion" in results[2]["error"]["message"]
    scenes = [e for e in log if e["type"] == "scene"]
    assert scenes[0]["kind"] == "blockout" and [s["step"] for s in scenes[1:]] == [1, 2, 3, 4, 5, 6]
    assert any(i["code"] == "floating" for i in scenes[2]["issues"]), "the floating cushion is caught after step 2"
    assert not [i for i in scenes[4]["issues"] if i["level"] != "info"]
    assert scenes[4]["objects"] and {"name", "center", "size", "tris", "colors", "touches"} <= set(scenes[4]["objects"][0])
    assert "done" in [e["status"] for e in log if e["type"] == "job.status"]


def test_the_reference_colours_are_measured_and_given_to_the_model(client, finished):
    log = events(client, finished["id"])
    palette = next(e for e in log if e["type"] == "reference")["palette"]
    roles = [c["role"] for c in palette]
    assert roles[0] == "background" and "subject" in roles, palette
    assert all(len(c["hex"]) == 7 and c["hex"].startswith("#") and 0 < c["share"] <= 1 for c in palette)
    said = [e.get("text") or "" for e in log if e["type"] == "harness.message"]
    assert sum("COLOURS MEASURED IN THE IMAGE" in text for text in said) >= 2, "with the plan request and for the build"
    subject = next(c["hex"] for c in palette if c["role"] == "subject")
    assert any(subject in text for text in said)
    # the scripted model colours its parts like the reference, so the colour check has nothing to say
    assert not any("COLOURS vs reference" in (e.get("silhouette") or "") for e in log if e["type"] == "scene")


def test_the_detail_pass_makes_colour_patches_flush(client, finished):
    """After the model's first DONE: close-ups, a detail step, a reminder about the patch it built as a solid."""
    job_id = finished["id"]
    log = events(client, job_id)
    blueprint = next(e for e in log if e["type"] == "blueprint")["blueprint"]
    label = next(p for p in blueprint["parts"] if p["name"] == "back_label")
    assert label["shape"] == "patch" and label["on"] == "backrest" and blueprint["details"]
    scenes = [e for e in log if e["type"] == "scene"]
    blockout = scenes[0]
    assert "back_label" not in [o["name"] for o in blockout["objects"]], "the blockout paints patches, it does not build them"

    phases = [e["phase"] for e in log if e["type"] == "phase"]
    assert phases.index("build") < phases.index("detail") < phases.index("finalize") and "check" not in phases
    start = next(e for e in log if e["type"] == "detail.start")
    assert start["step"] == 4 and start["closeups"] == "steps/004/closeups.jpg" and not start["forced"]
    assert "back_label" in start["candidates"]
    opening = next(e for e in log if e["type"] == "harness.message" and e["text"].startswith("DETAIL PASS."))
    assert opening["images"] == ["steps/004/closeups.jpg"] and "hh.inlay" in opening["text"]
    assert "'back_label' on 'backrest'" in opening["text"] and "a button in the middle of the cushion" in opening["text"]
    sheet = client.get(f"/api/jobs/{job_id}/files/steps/004/closeups.jpg")
    assert sheet.status_code == 200 and sheet.headers["content-type"] == "image/jpeg" and len(sheet.content) > 20000

    by_step = {s["step"]: s for s in scenes[1:]}
    assert not by_step[4]["detail"] and by_step[5]["detail"] and by_step[6]["detail"]
    assert by_step[5]["closeups"] == "steps/005/closeups.jpg" and not by_step[3].get("closeups")
    flagged = lambda s: [o for i in s["issues"] if i["code"] == "patch_solid" for o in i["objects"]]
    assert flagged(by_step[2]) == ["back_label"] and flagged(by_step[5]) == ["back_label"] and not flagged(by_step[6])
    feedback = next(e for e in log if e["type"] == "harness.message" and e["step"] == 5 and e["kind"] == "feedback")
    assert feedback["images"] == ["steps/005/sheet.jpg", "steps/005/closeups.jpg"] and "CLOSE-UPS" in feedback["text"]
    reminder = next(e for e in log if e["type"] == "harness.message" and e["text"].startswith("Before finishing"))
    assert "hh.inlay('back_label', 'backrest')" in reminder["text"]

    names = lambda s: {o["name"] for o in s["objects"]}
    assert "back_label" in names(by_step[5]) and "back_label" not in names(by_step[6])
    assert "flush colour patches on 'backrest': back_label" in by_step[6]["report"]
    assert "flush colour areas: #F6C445" in by_step[5]["report"], "the button painted on the cushion is measured"
    doc = glb_json(client.get(f"/api/jobs/{job_id}/files/{finished['files']['glb']}").content)
    assert "back_label" not in {m["name"] for m in doc["meshes"]}
    backrest = next(m for m in doc["meshes"] if m["name"] == "backrest")
    used = {doc["materials"][p["material"]]["name"] for p in backrest["primitives"]}
    assert any("F2E3B3" in n for n in used) and len(used) == 2, used


def test_the_model_plans_its_steps_and_asks_for_more(client, finished):
    log = events(client, finished["id"])
    planned = next(e for e in log if e["type"] == "steps.planned")
    assert planned["own"] and planned["steps"] == 6 and planned["asked"] == 6
    assert planned["limit"] is None, "no step limit unless one is set"
    assert not [e for e in log if e["type"] == "steps.extended"], "four build steps fit a plan of six"
    request = next(e for e in log if e["type"] == "harness.message" and "SPATIAL BLUEPRINT" in e["text"])
    assert '"steps": 12,' in request["text"] and '"material": "plastic",' in request["text"]

    # a plan of two steps for a chair that takes four: the model asks for more and gets them
    resp = client.post("/api/jobs", files={"image": ("chair.png", reference_png(), "image/png")},
                       data={"style": "stylized", "notes": "plan-short", "options": json.dumps({"detail_pass": False, "final_check": False})})
    meta = wait_for(client, resp.json()["job"]["id"])
    assert meta["status"] == "done" and meta["step"] == 4, meta
    log = events(client, meta["id"])
    assert next(e for e in log if e["type"] == "steps.planned")["steps"] == 2
    grown = [(e["asked"], e["by"], e["total"]) for e in log if e["type"] == "steps.extended"]
    assert grown and grown[0] == (2, 2, 4) and all(asked == 2 for asked, _, _ in grown), grown
    assert meta["max_steps"] == grown[-1][2], "the job list shows the plan as it stands"
    granted = [e for e in log if e["type"] == "harness.message" and "2 more steps added as you asked" in e["text"]]
    assert granted and "you now have 4 in all" in granted[0]["text"], "the model is told that it got them"
    assert client.delete(f"/api/jobs/{meta['id']}").status_code == 200

    # with a fixed budget nobody is asked and nothing is extended
    meta = wait_for(client, new_job(client, auto_steps=False, max_steps=3, detail_pass=False, final_check=False)["id"])
    assert meta["step"] == 3 and meta["status"] in ("done", "partial"), meta
    log = events(client, meta["id"])
    assert not [e for e in log if e["type"] in ("steps.planned", "steps.extended")]
    request = next(e for e in log if e["type"] == "harness.message" and "SPATIAL BLUEPRINT" in e["text"])
    assert '"steps"' not in request["text"]
    assert client.delete(f"/api/jobs/{meta['id']}").status_code == 200


def test_textures_finishes_and_finer_meshes_end_to_end(client, finished):
    from PIL import Image as PILImage
    meta = wait_for(client, new_job(client, style="realistic", texture_size=4096, mesh_detail=2, detail_pass=False,
                                    final_check=False)["id"], timeout=420)
    assert meta["status"] == "done", meta
    job_id, files = meta["id"], meta["files"]
    log = events(client, job_id)
    final = next(e for e in log if e["type"] == "final")
    maps = final["textures"]
    assert maps and maps["size"] == 4096 and maps["viewer_size"] == 2048 and maps["maps"] == ["basecolor", "normal", "orm"], maps
    assert {"wood", "fabric"} <= set(maps["finishes"]), "the materials planned in the blueprint reach the bake"
    assert final["mesh_detail"] == 2.0
    assert "textures" in [e["phase"] for e in log if e["type"] == "phase"]
    assert files["glb"] == "final/model.glb" and files["glb_full"] == "final/model_4k.glb" and files["textures"] == "final/textures_4k.zip"

    def pictures(rel):
        data = client.get(f"/api/jobs/{job_id}/files/{rel}").content
        n = struct.unpack("<I", data[12:16])[0]
        doc = json.loads(data[20:20 + n])
        found = []
        for img in doc["images"]:
            view = doc["bufferViews"][img["bufferView"]]
            at = 20 + n + 8 + view.get("byteOffset", 0)
            found.append(PILImage.open(io.BytesIO(data[at:at + view["byteLength"]])).size)
        return doc, found

    doc, sizes = pictures(files["glb"])
    assert sizes == [(2048, 2048)] * 3, sizes
    assert all("baseColorTexture" in m["pbrMetallicRoughness"] and "normalTexture" in m and "occlusionTexture" in m
               for m in doc["materials"]), doc["materials"]
    assert {m["name"] for m in doc["meshes"]} >= {"seat", "backrest", "cushion"}, "the parts keep their names"
    full, sizes = pictures(files["glb_full"])
    assert sizes == [(4096, 4096)] * 3, sizes
    names = zipfile.ZipFile(io.BytesIO(client.get(f"/api/jobs/{job_id}/files/{files['textures']}").content)).namelist()
    assert sorted(names) == ["model_basecolor_4k.jpg", "model_normal_4k.jpg", "model_orm_4k.jpg"]
    assert client.get(f"/api/jobs/{job_id}/files/final/model.blend").status_code == 200

    # twice the mesh detail: the cushion (a sphere) has about four times the faces of the standard realistic one
    scenes = [e for e in log if e["type"] == "scene" and e.get("kind") != "blockout"]
    cushion = next(o for o in scenes[-1]["objects"] if o["name"] == "cushion")
    assert cushion["tris"] > 12000, cushion["tris"]
    # the plain job from the fixture has no maps at all
    plain = glb_json(client.get(f"/api/jobs/{finished['id']}/files/{finished['files']['glb']}").content)
    assert not plain.get("images") and "glb_full" not in finished["files"]
    assert client.delete(f"/api/jobs/{job_id}").status_code == 200


def test_without_the_detail_pass_the_model_gets_one_final_check(client):
    meta = wait_for(client, new_job(client, detail_pass=False)["id"])
    assert meta["status"] == "done" and meta["step"] == 4, meta
    log = events(client, meta["id"])
    phases = [e["phase"] for e in log if e["type"] == "phase"]
    assert "check" in phases and "detail" not in phases and "detail.start" not in [e["type"] for e in log]
    doc = glb_json(client.get(f"/api/jobs/{meta['id']}/files/{meta['files']['glb']}").content)
    assert "back_label" in {m["name"] for m in doc["meshes"]}, "nothing is made flush behind the model's back"
    assert client.delete(f"/api/jobs/{meta['id']}").status_code == 200


def test_result_files_are_served(client, finished):
    job_id, files = finished["id"], finished["files"]
    glb = client.get(f"/api/jobs/{job_id}/files/{files['glb']}")
    assert glb.status_code == 200 and glb.headers["content-type"] == "model/gltf-binary"
    doc = glb_json(glb.content)
    assert {m["name"] for m in doc["meshes"]} >= {"seat", "backrest", "cushion", "leg_front_L", "leg_front_R"}
    assert not any("_HH_" in n["name"] or "Backdrop" in n["name"] for n in doc["nodes"])
    render = client.get(f"/api/jobs/{job_id}/files/{files['render']}")
    assert render.content[:8] == b"\x89PNG\r\n\x1a\n"
    script = client.get(f"/api/jobs/{job_id}/files/{files['script']}?download=1")
    assert "hh.box('seat'" in script.text and "attachment" in script.headers["content-disposition"]
    assert "cushon" not in script.text, "failed attempts are not part of the build script"
    assert client.get(f"/api/jobs/{job_id}/files/thumb.jpg").status_code == 200
    assert client.get(f"/api/jobs/{job_id}/files/steps/004/sheet.jpg").headers["content-type"] == "image/jpeg"
    for bad in ("../settings.json", "..%2f..%2fsettings.json", "steps/../../../settings.json", "..\\..\\settings.json",
                "C:/Windows/win.ini", "/etc/passwd", "steps", "nothing.txt"):
        assert client.get(f"/api/jobs/{job_id}/files/{bad}").status_code in (400, 403, 404), bad
    assert client.get("/api/jobs/..%2f..%2fsettings.json/files/x").status_code in (400, 403, 404)


def test_the_api_key_is_not_stored_with_a_job(client, finished):
    job_id = finished["id"]
    assert SECRET not in client.get(f"/api/jobs/{job_id}").text
    for name in ("settings.json", "job.json", "events.jsonl", "messages.json", "state.json", "blender.log"):
        resp = client.get(f"/api/jobs/{job_id}/files/{name}")
        assert resp.status_code == 200 and SECRET not in resp.text, name


def test_live_channel_refuses_other_sites(client):
    from starlette.websockets import WebSocketDisconnect
    for url, headers in (("ws://evil.example/ws", {}), ("ws://127.0.0.1/ws", {"Origin": "http://evil.example"})):
        with pytest.raises(WebSocketDisconnect) as closed:
            with client.websocket_connect(url, headers=headers):
                pass
        assert closed.value.code == 4403


def test_live_channel_replays_and_follows(client, finished):
    with client.websocket_connect("ws://127.0.0.1/ws", headers={"Origin": "http://127.0.0.1"}) as ws:
        ws.send_json({"op": "watch", "job": finished["id"], "since": 0})
        replay = ws.receive_json()
        assert replay["op"] == "replay" and replay["job"] == finished["id"] and len(replay["events"]) > 20
        last = replay["events"][-1]["seq"]
        ws.send_json({"op": "watch", "job": finished["id"], "since": last})
        assert ws.receive_json()["events"] == []
        ws.send_json({"op": "watch", "job": "20260101-000000-abcd", "since": 0})
        assert ws.receive_json().get("missing") is True
        ws.send_json({"op": "ping"})
        assert ws.receive_json() == {"op": "pong"}


def test_a_follow_up_request_continues_from_the_result(client, finished):
    resp = client.post(f"/api/jobs/{finished['id']}/message", json={"text": "make the cushion blue and thicker"})
    assert resp.json() == {"result": "followup"}
    meta = wait_for(client, finished["id"])
    assert meta["status"] == "done" and meta["step"] == 7 and meta["runs"] == 2
    assert [e["phase"] for e in events(client, finished["id"]) if e["type"] == "phase"].count("detail") == 1, \
        "a change request does not start another detail pass"
    log = events(client, finished["id"])
    assert any(e["type"] == "user.request" and "blue" in e["text"] for e in log)
    doc = glb_json(client.get(f"/api/jobs/{finished['id']}/files/{meta['files']['glb']}").content)
    assert any("2E6FD9" in m["name"] for m in doc["materials"]), [m["name"] for m in doc["materials"]]


def test_export_to_other_formats(client, finished):
    job_id = finished["id"]
    stl = client.post(f"/api/jobs/{job_id}/export", json={"format": "stl"})
    assert stl.status_code == 200, stl.text
    data = client.get(f"/api/jobs/{job_id}/files/{stl.json()['file']}?download=1").content
    assert len(data) > 2000
    obj = client.post(f"/api/jobs/{job_id}/export", json={"format": "obj"}).json()["file"]
    names = zipfile.ZipFile(io.BytesIO(client.get(f"/api/jobs/{job_id}/files/{obj}").content)).namelist()
    assert any(n.endswith(".obj") for n in names) and any(n.endswith(".mtl") for n in names)
    usd = client.post(f"/api/jobs/{job_id}/export", json={"format": "usd"})
    assert usd.status_code == 200 and usd.json()["file"] == "final/exports/model.usdc", "plain colours: one file"
    assert len(client.get(f"/api/jobs/{job_id}/files/{usd.json()['file']}").content) > 2000
    assert client.post(f"/api/jobs/{job_id}/export", json={"format": "exe"}).status_code == 400


def test_stopping_keeps_what_was_built_and_dequeues_the_rest(client):
    first = new_job(client, style="lowpoly")
    second = new_job(client, style="cartoon")
    assert client.post(f"/api/jobs/{second['id']}/stop").json() == {"result": "dequeued"}
    deadline = time.time() + 90
    while time.time() < deadline:                       # let it build something before stopping it
        if client.get(f"/api/jobs/{first['id']}").json()["job"]["step"] >= 1:
            break
        time.sleep(0.1)
    assert client.post(f"/api/jobs/{first['id']}/stop").json()["result"] in ("stopping", "idle")
    meta = wait_for(client, first["id"])
    assert meta["status"] in ("stopped", "done")
    if meta["status"] == "stopped":
        assert meta["files"].get("glb"), "a stopped job still delivers the model built so far"
    assert client.get(f"/api/jobs/{second['id']}").json()["job"]["status"] == "stopped"


def test_a_job_waits_for_a_model_server_that_starts_late(tmp_path, blender_path):
    """Pressing Generate before the model server is up must not cost the job."""
    port = free_port()
    late = None
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1") as c:
        c.headers["X-HH-Client"] = "test"
        assert c.put("/api/settings", json={"provider": "openai", "base_url": f"http://127.0.0.1:{port}/v1",
                                            "model": ""}).status_code == 200
        assert c.get("/api/models").status_code == 502, "the status check itself does not wait"
        job = new_job(c)

        def logs():
            return [e.get("text", "") for e in events(c, job["id"]) if e["type"] == "log"]

        try:
            deadline = time.time() + 30
            while time.time() < deadline and not any("not ready" in t for t in logs()):
                time.sleep(0.1)
            assert any(t.startswith("the model server is not ready - waiting for it") for t in logs()), logs()
            assert c.get(f"/api/jobs/{job['id']}").json()["job"]["status"] == "running"
            late = ModelServer(port)                         # ... and now somebody starts it
            deadline = time.time() + 60
            while time.time() < deadline and not any(t.startswith("model: mock-vlm") for t in logs()):
                time.sleep(0.1)
            assert any(t.startswith("model: mock-vlm") for t in logs()), logs()
            c.post(f"/api/jobs/{job['id']}/stop")
            assert wait_for(c, job["id"])["status"] == "stopped"
        finally:
            if late is not None:
                late.stop()


def test_a_reply_that_breaks_off_is_asked_for_again(tmp_path, blender_path):
    """The model server loses the connection in the middle of its first reply: the job goes on with a whole one."""
    server = ModelServer()
    server.app.state.break_replies = 1
    try:
        with TestClient(create_app(tmp_path), base_url="http://127.0.0.1") as c:
            c.headers["X-HH-Client"] = "test"
            assert c.put("/api/settings", json={"provider": "openai", "base_url": server.url,
                                                "model": ""}).status_code == 200
            job = new_job(c)
            seen: list[dict] = []
            deadline = time.time() + 90
            while time.time() < deadline and not any(e["type"] == "blueprint" for e in seen):
                time.sleep(0.2)
                seen = events(c, job["id"])
            c.post(f"/api/jobs/{job['id']}/stop")
            wait_for(c, job["id"])
        logs = [e.get("text", "") for e in seen if e["type"] == "log"]
        assert any("broke off" in t and "asked for again" in t for t in logs), logs
        assert server.app.state.break_replies == 0
        replies = [e for e in seen if e["type"] == "llm.message"]
        assert replies and replies[0]["content"].startswith("```json") and replies[0]["content"].endswith("```"), \
            "the reply the job works with is the whole second one"
        assert any(e["type"] == "blueprint" for e in seen) and not any(e["type"] in ("error", "llm.error") for e in seen)
    finally:
        server.stop()


def test_deleting_a_job_removes_its_files(client, finished):
    job_id = finished["id"]
    assert client.delete(f"/api/jobs/{job_id}").status_code == 200
    assert client.get(f"/api/jobs/{job_id}").status_code == 404
    assert job_id not in [j["id"] for j in client.get("/api/jobs").json()["jobs"]]
