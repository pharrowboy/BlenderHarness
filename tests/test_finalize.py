"""What the agent does with the finished model: finishes from the plan, the texture bake, the files it hands over.

Blender is stood in for by a scene that writes the files the worker would write."""
from __future__ import annotations

import asyncio
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from harness.agent import Agent, JobFailed, VIEWER_TEXTURE
from harness.blender.session import BlenderError
from harness.config import Settings
from harness.styles import get_style


class Scene:
    """Writes what the worker's `finalize` and `bake` commands write."""
    last_checkpoint = None
    blueprint = None

    def __init__(self, bake_fails: bool = False, bake_empty: bool = False, bake_fits: int = 0):
        self.calls = []
        self.bake_fails, self.bake_empty = bake_fails, bake_empty
        self.bake_fits = bake_fits                # the largest size there is memory for (0: any)

    async def call(self, cmd, timeout=None, **args):
        self.calls.append((cmd, args))
        out = Path(args.get("out_dir", "."))
        if cmd == "finalize":
            (out / "model.glb").write_bytes(b"plain model")
            (out / "model.blend").write_bytes(b"blend")
            Image.new("RGB", (64, 64), "#336699").save(out / "render.png")
            return {"files": {"glb": str(out / "model.glb"), "blend": str(out / "model.blend"), "render": str(out / "render.png")},
                    "render_engine": "BLENDER_EEVEE", "finishes": {"mat_9B6B4A": "fur"}, "empty": False}
        if cmd == "bake":
            if self.bake_fails or (self.bake_fits and args["size"] > self.bake_fits):
                (out / "_bake.blend").write_bytes(b"left behind")
                (out / "textures").mkdir(exist_ok=True)
                (out / "textures" / "model_basecolor_8k.jpg").write_bytes(b"half a map")
                raise BlenderError("out of memory")
            if self.bake_empty:
                return {"empty": True}
            size, small = args["size"], min(args["viewer_size"], args["size"])
            label = f"{size // 1024}k"
            tex = out / "textures"
            tex.mkdir(exist_ok=True)
            files = {}
            for key in ("basecolor", "normal", "orm"):
                (tex / f"model_{key}_{label}.jpg").write_bytes(f"{key} map".encode())
                files[f"texture_{key}"] = str(tex / f"model_{key}_{label}.jpg")
            (out / f"model_{label}.glb").write_bytes(b"model with full maps")
            files["glb_full"] = str(out / f"model_{label}.glb")
            if small < size:
                (out / "model_textured.glb").write_bytes(b"model with small maps")
                files["glb_view"] = str(out / "model_textured.glb")
            else:
                files["glb_view"] = files["glb_full"]
            return {"empty": False, "files": files, "size": size, "viewer_size": small, "maps": ["basecolor", "normal", "orm"],
                    "device": "OPTIX", "total_seconds": 34.4, "finishes": {"mat_9B6B4A": "fur", "mat_333333": "plastic"},
                    "occlusion": True, "relief": True}
        return {}

    async def close(self):
        pass


def agent_for(tmp_path, scene=None, style="cartoon", **settings):
    events = []
    tmp_path.mkdir(parents=True, exist_ok=True)
    agent = Agent(tmp_path, Settings().updated(settings), get_style(style), "blender",
                  lambda type, **data: events.append((type, data)))
    agent.scene = scene or Scene()
    agent.step = 3
    agent.codes = [(1, "hh.box('a')")]
    return agent, events


def final(events):
    return next(d for t, d in events if t == "final")


def logs(events, level=None):
    return [d.get("text", "") for t, d in events if t == "log" and (level is None or d.get("level") == level)]


def test_without_textures_the_plain_model_is_the_result(tmp_path):
    agent, events = agent_for(tmp_path, texture_size=0)
    files = asyncio.run(agent.finalize("done"))
    assert [c for c, _ in agent.scene.calls] == ["finalize"]
    assert files == {"glb": "final/model.glb", "blend": "final/model.blend", "render": "final/render.png",
                     "script": "final/build_script.py"}
    assert (tmp_path / "final" / "model.glb").read_bytes() == b"plain model"
    assert final(events)["textures"] is None and (tmp_path / "thumb.jpg").exists()


def test_textures_are_baked_into_the_final_model(tmp_path):
    agent, events = agent_for(tmp_path, texture_size=8192)
    files = asyncio.run(agent.finalize("done"))
    assert [c for c, _ in agent.scene.calls] == ["finalize", "bake"]
    bake = agent.scene.calls[1][1]
    assert bake["size"] == 8192 and bake["viewer_size"] == VIEWER_TEXTURE
    out = tmp_path / "final"
    # what the browser loads is the model with small maps; the full maps are a download of their own
    assert (out / "model.glb").read_bytes() == b"model with small maps"
    assert files["glb"] == "final/model.glb" and files["glb_full"] == "final/model_8k.glb"
    assert (out / "model_8k.glb").read_bytes() == b"model with full maps"
    assert files["textures"] == "final/textures_8k.zip"
    with zipfile.ZipFile(out / "textures_8k.zip") as zf:
        assert sorted(zf.namelist()) == ["model_basecolor_8k.jpg", "model_normal_8k.jpg", "model_orm_8k.jpg"]
        assert zf.read("model_orm_8k.jpg") == b"orm map"
    assert not (out / "textures").exists() and not (out / "model_textured.glb").exists()
    info = final(events)["textures"]
    assert info["size"] == 8192 and info["viewer_size"] == 2048 and info["maps"] == ["basecolor", "normal", "orm"]
    assert info["finishes"] == ["fur", "plastic"] and info["device"] == "OPTIX"
    assert any("8K textures baked" in m for m in logs(events))
    assert ("phase", {"phase": "textures", "label": "Baking 8K textures"}) in events


def test_maps_no_larger_than_the_viewer_can_show_make_one_file(tmp_path):
    agent, events = agent_for(tmp_path, texture_size=2048)
    files = asyncio.run(agent.finalize("done"))
    out = tmp_path / "final"
    assert agent.scene.calls[1][1]["viewer_size"] == 2048
    assert "glb_full" not in files and (out / "model.glb").read_bytes() == b"model with full maps"
    assert not (out / "model_2k.glb").exists() and files["textures"] == "final/textures_2k.zip"


@pytest.mark.parametrize("scene", [Scene(bake_fails=True), Scene(bake_empty=True)])
def test_a_bake_that_fails_leaves_the_plain_model(tmp_path, scene):
    agent, events = agent_for(tmp_path, scene, texture_size=8192)
    files = asyncio.run(agent.finalize("done"))
    out = tmp_path / "final"
    assert (out / "model.glb").read_bytes() == b"plain model"
    assert "glb_full" not in files and "textures" not in files and final(events)["textures"] is None
    assert sorted(p.name for p in out.iterdir()) == ["build_script.py", "model.blend", "model.glb", "render.png"]
    if scene.bake_fails:
        assert any("out of memory" in m and "plain colours" in m for m in logs(events, "warn"))
        # every smaller size was tried before giving up
        assert [a["size"] for c, a in scene.calls if c == "bake"] == [8192, 4096, 2048, 1024]


def test_a_bake_that_does_not_fit_is_done_one_size_smaller(tmp_path):
    agent, events = agent_for(tmp_path, Scene(bake_fits=4096), texture_size=8192)
    files = asyncio.run(agent.finalize("done"))
    out = tmp_path / "final"
    assert [(a["size"], a["viewer_size"]) for c, a in agent.scene.calls if c == "bake"] == [(8192, 2048), (4096, 2048)]
    assert files["glb_full"] == "final/model_4k.glb" and files["textures"] == "final/textures_4k.zip"
    assert (out / "model.glb").read_bytes() == b"model with small maps"
    assert sorted(p.name for p in out.iterdir()) == ["build_script.py", "model.blend", "model.glb", "model_4k.glb",
                                                     "render.png", "textures_4k.zip"]
    with zipfile.ZipFile(out / "textures_4k.zip") as zf:
        assert sorted(zf.namelist()) == ["model_basecolor_4k.jpg", "model_normal_4k.jpg", "model_orm_4k.jpg"]
    info = final(events)["textures"]
    assert info["size"] == 4096 and info["asked"] == 8192
    assert any("8K textures failed" in m and "again at 4K" in m for m in logs(events, "warn"))
    assert any("4K textures baked" in m for m in logs(events))
    phases = [d["label"] for t, d in events if t == "phase"]
    assert phases[-2:] == ["Baking 8K textures", "Baking 4K textures"]


def test_a_bake_at_the_size_asked_for_says_nothing_about_another(tmp_path):
    agent, events = agent_for(tmp_path, texture_size=4096)
    asyncio.run(agent.finalize("done"))
    assert "asked" not in final(events)["textures"]


def test_a_second_finalize_does_not_keep_the_files_of_the_first(tmp_path):
    agent, _ = agent_for(tmp_path, texture_size=8192)
    asyncio.run(agent.finalize("done"))
    agent.settings = agent.settings.updated({"texture_size": 0})
    files = asyncio.run(agent.finalize("done"))
    assert sorted(p.name for p in (tmp_path / "final").iterdir()) == ["build_script.py", "model.blend", "model.glb", "render.png"]
    assert "glb_full" not in files


def test_the_plan_says_what_each_colour_is_made_of(tmp_path):
    agent, _ = agent_for(tmp_path, texture_size=1024)
    agent.blueprint = {"view": {"azimuth": 20, "elevation": 10}, "parts": [
        {"name": "body", "color": "#9B6B4A", "finish": "fur"}, {"name": "head", "color": "#9b6b4a", "finish": "fur"},
        {"name": "collar", "color": "#9B6B4A", "finish": "leather"},            # outvoted
        {"name": "bell", "color": "#D4AF37", "finish": "metal"}, {"name": "eye", "color": "#111111", "finish": None},
        {"name": "nose", "color": None, "finish": "rubber"}]}
    assert agent._planned_finishes() == {"#9B6B4A": "fur", "#D4AF37": "metal"}
    asyncio.run(agent.finalize("done"))
    for cmd, args in agent.scene.calls:
        assert args["finishes"] == {"by_colour": {"#9B6B4A": "fur", "#D4AF37": "metal"}}, cmd


def test_mesh_detail_makes_the_style_finer(tmp_path):
    plain, _ = agent_for(tmp_path / "a")
    fine, events = agent_for(tmp_path / "b", mesh_detail=2)
    assert plain.style.params["segments"] == 48 and "mesh_detail" not in plain.style.params
    assert fine.style.params["segments"] == 96 and fine.style.params["fuse_res"] == 220
    assert fine.style.tri_budget == plain.style.tri_budget * 4
    asyncio.run(fine.finalize("done"))
    assert final(events)["mesh_detail"] == 2.0
    low, _ = agent_for(tmp_path / "c", style="lowpoly", mesh_detail=4)
    assert low.style.params["segments"] == 8 and low.style.tri_budget == 5000


def test_nothing_built_is_still_a_failure(tmp_path):
    agent, _ = agent_for(tmp_path, texture_size=8192)
    agent.step = 0
    with pytest.raises(JobFailed):
        asyncio.run(agent.finalize("stopped"))
