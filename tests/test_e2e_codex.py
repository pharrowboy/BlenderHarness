"""Whole jobs with Codex as the model: web API -> job queue -> agent -> Codex -> Blender -> files.

Codex is played by tests/fake_codex.py, which runs the scripted modeling session of mock_llm.py."""
from __future__ import annotations

import io
import json
import os
import zipfile

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import fake_codex
from harness import codex
from harness.server import create_app
from test_e2e import events, glb_json, reference_png, wait_for

pytestmark = pytest.mark.blender


@pytest.fixture(scope="module")
def codex_log(tmp_path_factory):
    """Scripts Codex for this module. Returns a reader of what was sent to it: sent(method) -> [params, ...]."""
    root = tmp_path_factory.mktemp("codex")
    scenario, log = root / "scenario.json", root / "log.jsonl"
    scenario.write_text(json.dumps({"log": str(log), "commentary": True}), encoding="utf-8")
    before = {name: os.environ.get(name) for name in ("FAKE_CODEX", "CODEX_HOME")}
    os.environ["FAKE_CODEX"], os.environ["CODEX_HOME"] = str(scenario), str(root / "home")

    def sent(method: str) -> list:
        rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
        return [row["params"] for row in rows if row["method"] == method]

    yield sent
    for name, value in before.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


@pytest.fixture(scope="module")
def client(tmp_path_factory, codex_log, blender_path):
    app = create_app(tmp_path_factory.mktemp("data"))
    with TestClient(app, base_url="http://127.0.0.1") as c:
        c.headers["X-HH-Client"] = "test"
        saved = c.put("/api/settings", json={"max_steps": 8, "final_render_size": 256, "texture_size": 0})
        assert saved.status_code == 200, saved.text
        yield c


@pytest.fixture(scope="module")
def finished(client):
    resp = client.post("/api/jobs", files={"image": ("chair.png", reference_png(), "image/png")},
                       data={"style": "stylized", "notes": "plan-short"})
    assert resp.status_code == 201, resp.text
    return wait_for(client, resp.json()["job"]["id"])


def test_a_new_installation_uses_codex_without_a_step_limit(client):
    settings = client.get("/api/state").json()["settings"]
    assert (settings["provider"], settings["codex_model"], settings["codex_effort"]) == \
        ("codex", "gpt-6.3-astra", "persistent")
    assert settings["step_limit"] == 0


def test_the_page_learns_what_codex_offers_but_not_whose_it_is(client):
    answer = client.get("/api/models")
    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert body["provider"] == "codex" and [m["id"] for m in body["models"]] == ["gpt-6.3-astra", "gpt-6.2-sol", "text-only"]
    assert body["models"][0]["efforts"][-1] == "persistent"
    assert body["codex"]["version"] == "Codex 99.1.0" and body["codex"]["plan"] == "pro"
    assert body["codex"]["usage"] == "12% of the weekly limit"
    probe = client.post("/api/models", json={"provider": "codex"})
    assert probe.status_code == 200 and probe.json()["provider"] == "codex"
    assert client.post("/api/models", json={"provider": "elsewhere"}).status_code == 400
    assert fake_codex.EMAIL not in answer.text + probe.text and "example.com" not in answer.text + probe.text
    # an OpenAI-compatible server can still be tried from the dialog while Codex is the saved choice
    other = client.post("/api/models", json={"provider": "openai", "base_url": "http://127.0.0.1:9"})
    assert other.status_code == 502 and other.json()["provider"] == "openai"


def test_a_job_runs_on_codex_from_image_to_model(client, finished, codex_log):
    assert finished["status"] == "done", finished
    assert finished["model"] == "gpt-6.3-astra" and finished["step"] >= 5 and finished["files"].get("glb")
    log = events(client, finished["id"])
    said = [e["text"] for e in log if e["type"] == "log"]
    assert any(t.startswith("model: gpt-6.3-astra, reasoning effort persistent - Codex 99.1.0, ChatGPT plan pro") for t in said)
    assert any(t.startswith("Codex plan after this run: ") for t in said)
    planned = next(e for e in log if e["type"] == "steps.planned")
    assert planned["limit"] is None and planned["steps"] == 2, "the model's own plan, and no ceiling above it"
    assert [e for e in log if e["type"] == "steps.extended"], "it took more steps than it planned"
    assert all(e["limit"] is None for e in log if e["type"] in ("steps.extended", "detail.start"))
    replies = [e for e in log if e["type"] == "llm.message"]
    assert all(e["finish_reason"] == "stop" and e["content"] for e in replies)
    assert any((e["usage"].get("cached_tokens") or 0) > 0 for e in replies), "one thread: the history is cached"
    assert fake_codex.EMAIL not in json.dumps(log)
    glb = client.get(f"/api/jobs/{finished['id']}/files/{finished['files']['glb']}")
    assert glb.status_code == 200 and glb.content[:4] == b"glTF"


def test_codex_gets_a_bare_thread_per_conversation_and_the_pictures_as_files(client, finished, codex_log):
    starts = codex_log("thread/start")
    assert len(starts) == 2, "the blueprint and the build are two conversations; neither was rewritten"
    for start in starts:
        assert start["model"] == "gpt-6.3-astra" and start["sandbox"] == "read-only" and start["ephemeral"] is True
        assert start["baseInstructions"].startswith("HOW THIS SESSION WORKS") and "hh." in start["baseInstructions"]
        assert start["config"]["features.shell_tool"] is False
    turns = codex_log("turn/start")
    assert all(t["effort"] == "persistent" for t in turns)
    first = turns[0]["input"]
    assert [i["type"] for i in first] == ["text", "localImage", "localImage"]
    assert first[1]["path"].replace("\\", "/").endswith(f"{finished['id']}/reference.jpg")
    assert not codex_log("thread/inject_items"), "nothing had to be handed over a second time"


def test_a_finished_job_is_continued_with_its_history(client, finished, codex_log):
    job_id = finished["id"]
    before = len(codex_log("turn/start"))
    resp = client.post(f"/api/jobs/{job_id}/message", json={"text": "make the cushion blue"})
    assert resp.status_code == 200 and resp.json()["result"] == "followup"
    meta = wait_for(client, job_id)
    assert meta["status"] == "done" and meta["step"] == finished["step"] + 1
    injected = codex_log("thread/inject_items")
    assert len(injected) == 1, "a new Codex: the earlier conversation is put into its thread once"
    items = injected[0]["items"]
    assert items[0]["role"] == "user" and items[-1]["role"] == "assistant"
    pictures = [part for item in items for part in item["content"] if part["type"] == "input_image"]
    assert pictures and all(p["image_url"].startswith("data:image/jpeg;base64,") for p in pictures)
    later = codex_log("turn/start")[before:]
    assert "REQUEST FROM THE USER" in later[0]["input"][0]["text"] and "make the cushion blue" in later[0]["input"][0]["text"]
    assert client.delete(f"/api/jobs/{job_id}").status_code == 200


# --------------------------------------------------------------------------- a generated texture, end to end

@pytest.fixture(scope="module")
def textured(client):
    """A job whose model asks for one generated texture in its colour pass (mock_llm.TEXTURED), with baked maps."""
    resp = client.post("/api/jobs", files={"image": ("chair.png", reference_png(), "image/png")},
                       data={"style": "stylized", "notes": "plan-short with-texture",
                             "options": json.dumps({"texture_size": 1024})})
    assert resp.status_code == 201, resp.text
    return wait_for(client, resp.json()["job"]["id"], timeout=300.0)


def test_the_model_asks_for_a_texture_and_codex_image_skill_paints_it(client, textured, codex_log):
    assert textured["status"] == "done", textured
    job_id = textured["id"]
    log = events(client, job_id)
    kinds = [e["type"] for e in log]
    ready = next(e for e in log if e["type"] == "texture.ready")
    assert ready["name"] == "cushion_cloth" and ready["step"] == 4 and (ready["made"], ready["limit"]) == (1, 8)
    assert kinds.index("texture.start") < kinds.index("texture.ready") < max(i for i, k in enumerate(kinds) if k == "step.start")
    assert not [e for e in log if e["type"] == "texture.failed"]
    # the texture is a file of the job, and the page can show it
    for name in (ready["file"], ready["view"]):
        got = client.get(f"/api/jobs/{job_id}/files/{name}")
        assert got.status_code == 200 and got.headers["content-type"] == "image/jpeg"
        assert Image.open(io.BytesIO(got.content)).size[0] >= 64
    # Codex: one thread that can do nothing but make a picture, with the image skill and the surface asked for
    painters = [s for s in codex_log("thread/start") if (s.get("config") or {}).get("features.image_generation") is True]
    assert len(painters) == 1 and painters[0]["baseInstructions"] == codex.PAINTER and painters[0]["ephemeral"] is True
    asked = next(t for t in codex_log("turn/start") if t["input"][0].get("type") == "skill")
    assert asked["input"][0]["name"] == "imagegen" and asked["effort"] == "low"
    assert "Surface: red and cream checked cotton cloth, #C0392B and #F2E3B3" in asked["input"][1]["text"]
    kept = os.path.join(os.environ["CODEX_HOME"], "generated_images")
    assert not os.path.isdir(kept) or not os.listdir(kept), "the picture was taken out of Codex's folder"
    # the model knew how to ask, and was told what came of it with the result of that step
    builds = [s for s in codex_log("thread/start") if "GENERATED TEXTURES" in (s.get("baseInstructions") or "")]
    assert builds and all("This job can have 8 generated textures." in s["baseInstructions"] for s in builds)
    told = next(e for e in log if e["type"] == "harness.message" and "TEXTURE 'cushion_cloth' is ready" in e["text"])
    assert told["step"] == 4 and "STEP 4 RESULT: ok" in told["text"]
    assert told["images"][-1].startswith("textures/_sheets/turn_") and len(told["images"]) == 2
    assert client.get(f"/api/jobs/{job_id}/files/{told['images'][-1]}").status_code == 200
    assert "GENERATED TEXTURES of this job: cushion_cloth - use them by name; 7 more can be made." in told["text"]
    assert "texture 'cushion_cloth' (average #" in told["text"], "the report names the texture of the cushion"
    assert fake_codex.EMAIL not in json.dumps(log)


def test_the_texture_shows_in_the_preview_and_is_baked_into_the_final_model(client, textured):
    job_id = textured["id"]
    log = events(client, job_id)
    raw = client.get(f"/api/jobs/{job_id}/files/steps/004/raw.json").json()
    cushion = next(o for o in raw["objects"] if o["name"] == "cushion")
    assert cushion["materials"][0]["texture"] == "cushion_cloth"
    preview = glb_json(client.get(f"/api/jobs/{job_id}/files/steps/004/scene.glb").content)
    assert preview.get("images") and any("baseColorTexture" in m.get("pbrMetallicRoughness", {}) for m in preview["materials"])
    final = next(e for e in log if e["type"] == "final")
    assert final["stats"]["textures"] == 1 and final["stats"]["texture_seconds"] >= 0
    assert final["textures"]["size"] == 1024 and "basecolor" in final["textures"]["maps"]
    model = glb_json(client.get(f"/api/jobs/{job_id}/files/{textured['files']['glb']}").content)
    assert len(model["materials"]) == 1 and len(model["images"]) >= 2, "one baked material carries everything"
    script = client.get(f"/api/jobs/{job_id}/files/{textured['files']['script']}").text
    assert "hh_texture.configure(" in script and "hh.paint('cushion', 'cushion_cloth'" in script
    said = [e["text"] for e in log if e["type"] == "log"]
    assert any(t.startswith("texture 'cushion_cloth' made in ") for t in said)
    assert "generated textures: 1 in " in "\n".join(said)


def test_an_obj_export_brings_the_images_of_its_textures(client, textured):
    job_id = textured["id"]
    made = client.post(f"/api/jobs/{job_id}/export", json={"format": "obj"})
    assert made.status_code == 200, made.text
    archive = zipfile.ZipFile(io.BytesIO(client.get(f"/api/jobs/{job_id}/files/{made.json()['file']}").content))
    names = archive.namelist()
    assert "model.obj" in names and "model.mtl" in names
    pictures = [n for n in names if n.lower().endswith((".jpg", ".png"))]
    assert pictures and all(p in archive.read("model.mtl").decode("utf-8") for p in pictures)
    assert made.json()["file"] == "final/exports/model_obj.zip"
    again = client.post(f"/api/jobs/{job_id}/export", json={"format": "obj"})
    assert again.json()["file"] == made.json()["file"], "an export that is there is not made twice"
    fbx = client.post(f"/api/jobs/{job_id}/export", json={"format": "fbx"})
    assert fbx.status_code == 200 and fbx.json()["file"] == "final/exports/model.fbx", fbx.text


def test_a_usd_export_comes_with_the_folder_of_images_it_refers_to(client, textured):
    job_id = textured["id"]
    made = client.post(f"/api/jobs/{job_id}/export", json={"format": "usd"})
    assert made.status_code == 200 and made.json()["file"] == "final/exports/model_usd.zip", made.text
    archive = zipfile.ZipFile(io.BytesIO(client.get(f"/api/jobs/{job_id}/files/{made.json()['file']}").content))
    names = archive.namelist()
    assert "model.usdc" in names and [n for n in names if n.startswith("textures/") and n.lower().endswith(".jpg")], names
    assert client.get(f"/api/jobs/{job_id}/files/final/exports/model.usdc").status_code == 404, "one answer, not two"
    assert client.get(f"/api/jobs/{job_id}/files/final/exports/_usd/model.usdc").status_code == 404, "no work files stay"
    assert client.delete(f"/api/jobs/{job_id}").status_code == 200
