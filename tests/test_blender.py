"""The Blender worker and the `hh` helper API, driven the same way the agent drives them."""
from __future__ import annotations

import asyncio
import io
import json
import math
import os
import struct

import pytest

from harness import prompts, spatial, vision
from harness.blender.session import BlenderSession
from harness.styles import get_style

pytestmark = pytest.mark.blender


class Scene:
    """A synchronous handle on one headless Blender worker."""

    def __init__(self, blender_path: str, folder):
        self.folder = str(folder)
        self.loop = asyncio.new_event_loop()
        self.session = BlenderSession(blender_path, log_path=os.path.join(self.folder, "blender.log"))
        self.loop.run_until_complete(self.session.start())

    def call(self, cmd, **args):
        return self.loop.run_until_complete(self.session.call(cmd, **args))

    def reset(self, style="stylized", blueprint=None):
        return self.call("reset", style=get_style(style).params, blueprint=blueprint)

    def run(self, code, **kw):
        return self.call("exec", code=code, step=1, **kw)

    def ok(self, code):
        result = self.run(code)
        assert result["ok"], result.get("error")
        return result

    def close(self):
        try:
            self.loop.run_until_complete(self.session.stop())
        finally:
            self.loop.close()


@pytest.fixture(scope="module")
def scene(blender_path, tmp_path_factory):
    s = Scene(blender_path, tmp_path_factory.mktemp("blender"))
    yield s
    s.close()


def glb_json(path):
    data = open(path, "rb").read()
    assert data[:4] == b"glTF"
    return json.loads(data[20:20 + struct.unpack("<I", data[12:16])[0]])


def test_worker_reports_its_version(scene):
    assert scene.call("ping")["pong"] is True
    info = scene.session.info
    assert info["blender"] and info["python"], info


def test_primitives_land_where_they_are_asked_to(scene):
    scene.reset()
    out = scene.ok("""
hh.box('crate', size=(1, 2, 0.5), at=(0, 0, 0), anchor='bottom', color='#9C6B3F')
hh.sphere('ball', radius=0.25, at=(2, 0, 0.25), color='red')
hh.cylinder('post', radius=0.1, height=1.0, at=(-2, 0, 0), anchor='bottom', color='#444444')
hh.limb('bar', (0, 0, 1), (0, 0, 2), radius=0.05, color='#222222')
hh.lathe('vase', [(0, 0), (0.1, 0), (0.15, 0.3), (0.05, 0.5), (0, 0.5)], at=(0, 3, 0), color='#3A7CA5')
for name in ('crate', 'ball', 'post', 'bar', 'vase'):
    b = hh.bounds(name)
    print(name, [round(v, 3) for v in (*b.min, *b.max)])
""")
    got = {line.split(" ", 1)[0]: json.loads(line.split(" ", 1)[1]) for line in out["stdout"].strip().splitlines()}
    assert got["crate"] == [-0.5, -1.0, 0.0, 0.5, 1.0, 0.5]
    assert got["ball"] == [1.75, -0.25, 0.0, 2.25, 0.25, 0.5]
    assert got["post"][2] == 0.0 and got["post"][5] == 1.0
    assert abs(got["bar"][2] - 0.95) < 0.02 and abs(got["bar"][5] - 2.05) < 0.02, "round caps extend past the end points"
    assert got["vase"][2] == 0.0 and got["vase"][5] == 0.5, "lathe heights are measured from `at`"
    assert set(out["created"]) == {"crate", "ball", "post", "bar", "vase"}


def test_relational_placement(scene):
    scene.reset()
    out = scene.ok("""
table = hh.box('table', size=(1.0, 0.6, 0.05), at=(0, 0, 0.7), anchor='bottom', bevel=0)
cup = hh.cylinder('cup', radius=0.04, height=0.1)
hh.place_on(cup, table, 'top')
head = hh.sphere('head', radius=0.2, at=(3, 0, 1))
nose = hh.sphere('nose', radius=0.03)
hh.stick(nose, head, 'front', embed=0.5)
hh.limb('arm_L', (-0.3, 0, 1), (-0.6, 0, 0.6), radius=0.04)
hh.mirror('arm_L')
print(round(hh.bounds('cup').bottom, 4), round(hh.bounds('nose').center.y, 3), hh.exists('arm_R'),
      round(hh.bounds('arm_R').center.x, 3))
""")
    bottom, nose_y, mirrored, arm_x = out["stdout"].split()
    assert float(bottom) == 0.75 and abs(float(nose_y) + 0.2) < 0.01 and mirrored == "True" and float(arm_x) > 0.3


FIGURE = """
hh.sphere('body', size=(0.38, 0.34, 0.28), at=(0, 0, 0.14), color='#E9F2FA')
hh.limb('arm_R', (0.12, -0.02, 0.22), (0.30, -0.06, 0.13), 0.045, color='#FFD9AC')
"""


def test_a_hand_that_lies_over_the_end_of_its_arm_is_reported_and_put_on_its_tip(scene):
    """A flat hand centred on the END POINT of its arm: it touches the arm, floats nowhere - and the arm's round
    end sticks out of it. The report says so, and hh.stick(hand, arm, 'tip') puts the hand where the arm ends."""
    scene.reset()
    scene.ok(FIGURE + """
hh.sphere('hand_R', size=(0.12, 0.13, 0.04), at=(0.30, -0.06, 0.13), color='#FFD9AC')
hh.mirror('arm_R'); hh.mirror('hand_R')
""")
    raw = scene.call("analyze")
    report = spatial.analyze(raw)
    found = sorted(i["objects"] for i in report["issues"] if i["code"] == "attachment")
    assert found == [["hand_L", "arm_L"], ["hand_R", "arm_R"]], (report["text"], raw["ends"])
    assert len(report["blocking"]) == 2 and "'tip')" in report["blocking"][0], report["blocking"]

    out = scene.ok("""
hh.stick('hand_R', 'arm_R', 'tip')
hh.mirror('hand_R')
import numpy as np
tip = np.array((0.30, -0.06, 0.13)); axis = np.array((0.18, -0.04, -0.09)); axis /= np.linalg.norm(axis)
c = np.array(hh.bounds('hand_R').center) - (tip + 0.045 * axis)          # from the very end of the arm
print(round(float(c @ axis), 4), round(float(np.linalg.norm(c - axis * (c @ axis))), 4))
""")
    beyond, off = (float(v) for v in out["stdout"].split())
    assert 0.02 < beyond < 0.06 and off < 0.002, "on the arm's axis, and beginning at its end"
    assert any(n.startswith("stick: hand_R begins at the tip of 'arm_R' now") for n in out["notes"]), out["notes"]
    report = spatial.analyze(scene.call("analyze"))
    assert not report["blocking"] and "attachment" not in [i["code"] for i in report["issues"]], report["text"]
    assert report["touches"]["hand_R"] == ["arm_R"] and report["touches"]["hand_L"] == ["arm_L"], "sunk in, not floating"


def test_parts_that_hide_the_end_of_a_limb_or_come_out_of_it_are_fine(scene):
    scene.reset()
    scene.ok(FIGURE + """
hh.sphere('hand_R', radius=0.07, at=(0.30, -0.06, 0.13), color='#FFD9AC')          # a ball: the end is inside it
hh.limb('leg_R', (0.08, 0, 0.1), (0.1, -0.2, 0.06), 0.05, color='#E9F2FA')
hh.sphere('paw_R', size=(0.07, 0.06, 0.07), at=(0.1, -0.22, 0.06), color='#96544F')  # smaller than the leg's end
hh.limb('tail', (0, 0.15, 0.1), (0, 0.3, 0.2), 0.04, color='#E9F2FA')
hh.limb('tail_tip', (0, 0.3, 0.2), (0, 0.38, 0.32), 0.025, color='#96544F')         # a thinner bar goes on: a joint
""")
    raw = scene.call("analyze")
    report = spatial.analyze(raw)
    assert "attachment" not in [i["code"] for i in report["issues"]], (report["text"], raw["ends"])
    out = scene.run("hh.stick('hand_R', 'body', 'tip')")
    assert not out["ok"] and "has no tip" in out["error"]["message"], out


def test_round_parts_that_enter_each_other_are_listed_until_they_are_fused(scene):
    """The measurement behind the question at the end of the detail pass: balls and capsules in one colour are
    a skin that hh.fuse can melt; a box in that colour is a thing of its own, and so is whatever is fused."""
    scene.reset("cartoon")
    scene.ok("""
hh.sphere('body', size=(0.3, 0.26, 0.34), at=(0, 0, 0.19), color='#8B5A2B')
hh.sphere('head', radius=0.13, at=(0, 0, 0.44), color='#8B5A2B')
hh.limb('arm_R', (0.1, 0, 0.26), (0.26, 0, 0.14), 0.04, color='#8B5A2B')
hh.mirror('arm_R')
hh.cylinder('leg_R', radius=0.045, height=0.2, at=(0.08, 0, 0.1), color='#8B5A2B')
hh.mirror('leg_R')
hh.sphere('nose', radius=0.025, at=(0, -0.13, 0.44), color='#222222')
hh.box('crate', size=(0.2, 0.2, 0.2), at=(0, 0.2, 0.1), color='#8B5A2B')
hh.cylinder('plate', radius=0.2, height=0.02, at=(0, 0, 0.01), color='#8B5A2B')
""")
    raw = scene.call("analyze")
    by_name = {o["name"]: o for o in raw["objects"]}
    assert all(len(o["planes"]) == 7 for o in raw["objects"])
    assert spatial.boxy(by_name["crate"]) and spatial.boxy(by_name["plate"]), (by_name["crate"]["planes"], by_name["plate"]["planes"])
    for name in ("body", "head", "arm_R", "leg_R", "nose"):
        assert not spatial.boxy(by_name[name]), (name, by_name[name]["planes"])
    joins = spatial.analyze(raw)["joins"]
    assert len(joins) == 1 and joins[0]["name"] == "body" and joins[0]["parts"][:2] == ["body", "head"], joins
    assert sorted(joins[0]["parts"][2:]) == ["arm_L", "arm_R", "leg_L", "leg_R"], "a lidded cylinder is a limb too"

    out = scene.ok("hh.fuse(['body', 'head', 'arm_R', 'arm_L', 'leg_R', 'leg_L'], 'body')")
    assert any(n.startswith("fuse: body, head, arm_R, arm_L, leg_R, leg_L are ONE object now") for n in out["notes"])
    raw = scene.call("analyze")
    assert next(o for o in raw["objects"] if o["name"] == "body")["fused"] is True
    assert spatial.analyze(raw)["joins"] == []
    scene.ok("hh.sphere('tail', radius=0.04, at=(0, 0.13, 0.12), color='#8B5A2B')\nhh.join(['tail', 'body'], 'body')")
    assert next(o for o in scene.call("analyze")["objects"] if o["name"] == "body")["fused"] is True, "joined to it, it stays fused"


def test_a_piece_without_a_colour_takes_the_colour_of_what_it_is_joined_to(scene):
    """From a real job: fingers built with hh.limb and no colour, joined to a skin-coloured palm, came out grey -
    and nothing said so, because the hand as a whole had a colour."""
    scene.reset("cartoon")
    out = scene.ok("""
hh.sphere('hand', size=(0.1, 0.1, 0.04), at=(0, 0, 0.3), color='#FFD9AC')
hh.limb('f1', (0.03, 0, 0.3), (0.1, 0.02, 0.3), 0.012)
hh.limb('f2', (0.03, 0, 0.3), (0.1, -0.02, 0.3), 0.012)
hh.join(['hand', 'f1', 'f2'], 'hand')
print(sorted(hh.finishes('hand')['hand']))
""")
    assert out["stdout"].strip() == "['#FFD9AC']", out["stdout"]
    assert "join: f1, f2 had no colour and took #FFD9AC of 'hand'" in out["notes"], out["notes"]
    out = scene.ok("""
hh.limb('stalk', (0, 0, 0.5), (0, 0, 0.6), 0.01)
hh.sphere('bud', radius=0.03, at=(0, 0, 0.62), color='#CC3344')
hh.join(['stalk', 'bud'], 'flower')
hh.sphere('a', radius=0.03, at=(0.3, 0, 0.5)); hh.sphere('b', radius=0.03, at=(0.34, 0, 0.5)); hh.join(['a', 'b'], 'ab')
print(sorted(hh.finishes('flower')['flower']), sorted(hh.finishes('ab')['ab']))
""")
    assert out["stdout"].strip() == "['#CC3344'] []", "the first piece that has a colour gives it; without any, none"
    assert [n for n in out["notes"] if n.startswith("join:")] == ["join: stalk had no colour and took #CC3344 of 'bud'"]


def test_errors_roll_the_step_back_and_explain_themselves(scene):
    scene.reset()
    scene.ok("hh.box('keep', size=(1, 1, 1))")
    path = os.path.join(scene.folder, "roll.blend")
    scene.call("checkpoint", path=path)
    bad = scene.run("hh.sphere('extra', radius=1)\nhh.place_on('extra', 'kep', 'top')")
    assert not bad["ok"] and "kep" in bad["error"]["message"] and "keep" in bad["error"]["message"]
    assert bad["error"]["line"] == 2
    scene.call("restore", path=path)
    assert scene.ok("print(hh.objects())")["stdout"].strip() == "['keep']"


def test_a_step_that_leaves_coordinates_that_are_no_numbers_is_undone(scene):
    """0/0 in a step's own arithmetic, written back into a mesh: the part has no shape any more, every measurement
    of the scene carries the NaN on, and rendering it took Blender down (steps 40 and 94 of a 208-step job)."""
    scene.reset()
    scene.ok("hh.box('plate', size=(1, 1, 0.2), at=(0, 0, 0.1))")
    path = os.path.join(scene.folder, "nan.blend")
    scene.call("checkpoint", path=path)
    bad = scene.run("import numpy as np\n"
                    "me = hh.obj('plate').data\n"
                    "P = np.empty(len(me.vertices) * 3, np.float32)\n"
                    "me.vertices.foreach_get('co', P)\n"
                    "taper = (P.reshape(-1, 3)[:, 0] - 0.2) ** 0.5\n"
                    "P.reshape(-1, 3)[:, 2] *= taper\n"
                    "me.vertices.foreach_set('co', P)\n"
                    "me.update()")
    assert not bad["ok"] and bad["error"]["type"] == "InvalidCoordinates", bad
    said = bad["error"]["message"]
    assert "'plate' (" in said and "not numbers" in said and "the step was undone" in said
    assert bad["error"]["line"] == 5 and bad["error"]["source"].startswith("taper ="), bad["error"]
    assert "numpy warned on that line: invalid value encountered in" in said and "np.clip(x, 0, None) ** p" in said
    scene.call("restore", path=path)
    raw = scene.call("analyze")
    plate = next(o for o in raw["objects"] if o["name"] == "plate")
    assert all(math.isfinite(v) for v in plate["size"] + plate["center"]), plate
    text = prompts.error_feedback(41, bad["error"], 40, bad["stdout"])
    assert text.startswith("STEP 41 FAILED - nothing was changed (the scene is exactly as it was after step 40).")
    assert "InvalidCoordinates at line 5: `taper = " in text and "assert np.isfinite(P).all()" in text


def test_unknown_helpers_suggest_the_right_one(scene):
    scene.reset()
    forwarded = scene.ok("hh.cube('a', size=(1, 1, 1))\nprint(hh.exists('a'))")
    assert forwarded["stdout"].strip() == "True" and any("hh.box" in n for n in forwarded["notes"])
    missing = scene.run("hh.inflate('a')")
    assert not missing["ok"] and "hh.sculpt" in missing["error"]["message"]


def test_small_slips_do_not_cost_a_whole_step(scene):
    """Two things a local model wrote in a real job. Each failed its step, and a step is a minute of its time."""
    scene.reset()
    out = scene.ok("""
hh.box('vest', size=(0.4, 0.3, 0.3), at=(0, 0, 0.15))
hh.box('cutter', size=(0.2, 0.5, 0.2), at=(0, 0, 0.3))
hh.boolean('vest', 'cutter')
hh.delete('cutter')                          # already used up by hh.boolean
hh.sphere('hand_L', radius=0.1, at=(-0.4, 0, 0.3))
hh.resize('hand_L', 0.17, 0.15, 0.09)        # the three sizes in a row, without size=(...)
hh.delete(['hand', 'vest'])
print(hh.objects(), [round(v, 3) for v in hh.bounds('hand_L').size])
""")
    assert out["stdout"].strip() == "['hand_L'] [0.17, 0.15, 0.09]"
    assert any("no object 'cutter'" in n and "hh.boolean" in n for n in out["notes"]), out["notes"]
    assert any("no object 'hand'" in n and "did you mean 'hand_L'" in n for n in out["notes"]), out["notes"]
    alone = scene.run("hh.resize('hand_L', 0.2)")
    assert not alone["ok"] and "hh.fit" in alone["error"]["message"], "one bare number stays ambiguous"


def test_model_code_cannot_reach_the_file_system(scene):
    scene.reset()
    # second line of defence, behind the code guard: no file access, no process or network modules
    for code in ("open('x.txt', 'w')", "import subprocess\nsubprocess.run(['x'])", "import socket", "import ctypes",
                 "__import__('os').getcwd()", "eval('1 + 1')"):
        result = scene.run(code)
        assert not result["ok"], code
    # modules that models import out of habit are empty stand-ins, so the import alone does not fail the step
    assert scene.run("import os, sys\nprint(hasattr(os, 'remove'), hasattr(sys, 'modules'))")["stdout"].split() == ["False", "False"]


def test_sculpting_fused_clay(scene):
    scene.reset("cartoon")
    out = scene.ok("""
hh.sphere('body', radius=0.2, at=(0, 0, 0.2), color='#D62828')
hh.sphere('head', radius=0.13, at=(0, 0, 0.47), color='#1D4ED8')
c = hh.fuse(['body', 'head'], 'creature')
def face_front():       # the front-most point of the head
    c = hh.obj('creature')
    return min((c.matrix_world @ v.co).y for v in c.data.vertices if (c.matrix_world @ v.co).z > 0.4)
before, top = face_front(), hh.bounds(c).top
hh.sculpt(c, 'grab', at=(0, -0.13, 0.47), radius=0.05, move=(0, -0.05, 0))
hh.sculpt(c, 'draw', at=(0.05, -0.11, 0.51), radius=0.025, strength=-0.01, symmetry='x')
hh.sculpt(c, 'inflate', at='top', radius=0.08, strength=0.02)
print(round(before - face_front(), 3), round(hh.bounds('creature').top - top, 3), len(hh.obj('creature').data.materials))
""")
    forward, up, materials = out["stdout"].split()
    assert abs(float(forward) - 0.05) < 0.01 and abs(float(up) - 0.02) < 0.005 and materials == "2"
    assert sum(n.startswith("sculpt") for n in out["notes"]) == 3, out["notes"]
    assert any(n.startswith("fuse: body, head are ONE object now ('creature')") for n in out["notes"])
    raw = scene.call("analyze")
    creature = next(o for o in raw["objects"] if o["name"] == "creature")
    assert creature["merged"] == ["body", "head"] and len(creature["materials"]) == 2


def run_checks(blender_path, tmp_path, script):
    """Run one of tests/blender_scripts/*.py inside Blender and return its RESULT line."""
    import subprocess
    from pathlib import Path
    here = Path(__file__).resolve().parent
    worker = here.parent / "harness" / "blender" / "worker"
    proc = subprocess.run([blender_path, "--background", "--factory-startup", "--python",
                           str(here / "blender_scripts" / script), "--", str(worker), str(tmp_path)],
                          capture_output=True, text=True, timeout=600, encoding="utf-8", errors="replace")
    line = next((l for l in proc.stdout.splitlines() if l.startswith("RESULT ")), None)
    assert line, proc.stdout[-3000:] + proc.stderr[-2000:]
    return json.loads(line[7:])


def make_textures(folder):
    """Generated textures as the harness keeps them: 'frog_skin' (green with dark dots: a print), 'bark' (brown
    stripes with a rough grain: regular, no print) and 'ribbon' (red, cream and blue bands that repeat every 300 of
    512 pixels - so its repeat is not square)."""
    import io

    import numpy as np
    from PIL import Image

    from harness import textures
    rng = np.random.default_rng(7)
    skin = np.empty((512, 512, 3), dtype=np.float64)
    skin[:] = (58, 132, 52)
    for _ in range(260):
        x, y, r = rng.integers(0, 512), rng.integers(0, 512), rng.integers(6, 16)
        yy, xx = np.ogrid[:512, :512]
        skin[(xx - x) ** 2 + (yy - y) ** 2 < r * r] = (24, 70, 30)
    bark = np.empty((512, 512, 3), dtype=np.float64)
    bark[:] = (120, 78, 44)
    bark[:, (np.arange(512) // 16) % 2 == 0] = (70, 44, 26)
    ribbon = np.empty((512, 512, 3), dtype=np.float64)
    for n, colour in enumerate(((196, 52, 44), (243, 229, 190), (40, 70, 140))):
        ribbon[(np.arange(512) % 300) // 100 == n] = colour
    for name, pixels, grain in (("frog_skin", skin, 4), ("bark", bark, 10), ("ribbon", ribbon, 4)):
        data = io.BytesIO()
        Image.fromarray((pixels + rng.normal(0, grain, pixels.shape)).clip(0, 255).astype("uint8")).save(data, "PNG")
        textures.process(data.getvalue(), folder, name, f"a test texture: {name}")


def test_sculpt_brushes_in_detail(blender_path, tmp_path):
    """The brush maths, symmetry, local refinement and colour transfer: tests/blender_scripts/sculpt_checks.py."""
    result = run_checks(blender_path, tmp_path, "sculpt_checks.py")
    assert not result["failed"], result["failed"]
    assert result["passed"] >= 26


def test_generated_textures_in_blender(blender_path, tmp_path):
    """A texture as a material, used like a colour; previews, exports, checkpoints and the bake:
    tests/blender_scripts/texture_checks.py."""
    make_textures(tmp_path / "textures")
    result = run_checks(blender_path, tmp_path, "texture_checks.py")
    assert not result["failed"], result["failed"]
    assert result["passed"] >= 40


def test_the_uv_layout_of_fur_and_steps_that_leave_no_numbers(blender_path, tmp_path):
    """A model of thousands of small pieces has more islands than a texture has room for - its maps came out black:
    tests/blender_scripts/layout_checks.py."""
    result = run_checks(blender_path, tmp_path, "layout_checks.py")
    assert not result["failed"], result["failed"]
    assert result["passed"] >= 78


def test_every_documented_helper_runs(blender_path, tmp_path):
    """Each function of hh_api.md is called once as documented: tests/blender_scripts/api_checks.py."""
    import re
    from pathlib import Path
    here = Path(__file__).resolve().parent
    documented = set(re.findall(r"\bhh\.([a-z_]+)\(", (here.parent / "harness/blender/worker/hh_api.md").read_text(encoding="utf-8")))
    called = set(re.findall(r"\bhh\.([a-z_]+)\(", (here / "blender_scripts/api_checks.py").read_text(encoding="utf-8")))
    assert len(documented) > 40 and not documented - called, f"add a check for: {sorted(documented - called)}"
    make_textures(tmp_path / "textures")
    result = run_checks(blender_path, tmp_path, "api_checks.py")
    assert not result["failed"], result["failed"]
    assert result["passed"] >= 80


def test_flush_colour_areas_in_detail(blender_path, tmp_path):
    """hh.patch, hh.inlay, exact outlines, the colour-area measurements: tests/blender_scripts/patch_checks.py."""
    result = run_checks(blender_path, tmp_path, "patch_checks.py")
    assert not result["failed"], result["failed"]
    assert result["passed"] >= 106


def test_finishes_textures_and_mesh_detail(blender_path, tmp_path):
    """Surface finishes, the texture bake and finer meshes: tests/blender_scripts/finish_checks.py."""
    from PIL import Image
    result = run_checks(blender_path, tmp_path, "finish_checks.py")
    assert not result["failed"], result["failed"]
    assert result["passed"] >= 95          # 96 where the lights have shadow jitter (Blender 4.2+ with EEVEE Next)

    def images(path):
        """The pictures packed into a GLB, opened."""
        data = path.read_bytes()
        n = struct.unpack("<I", data[12:16])[0]
        doc = json.loads(data[20:20 + n])
        start = 20 + n + 8                                   # the binary chunk follows the JSON chunk and its header
        found = {}
        for img in doc["images"]:
            view = doc["bufferViews"][img["bufferView"]]
            at = start + view.get("byteOffset", 0)
            found[img["name"]] = Image.open(io.BytesIO(data[at:at + view["byteLength"]]))
        return found

    final = tmp_path / "final"
    full, view = images(final / "model_1k.glb"), images(final / "model_textured.glb")
    assert {i.size for i in full.values()} == {(1024, 1024)} and len(full) == 3, {k: i.size for k, i in full.items()}
    assert {i.size for i in view.values()} == {(512, 512)} and len(view) == 3, {k: i.size for k, i in view.items()}
    assert all(name.endswith("_1k") for name in full) and all(name.endswith("_512px") for name in view), (list(full), list(view))
    assert sorted(p.name for p in (final / "textures").iterdir()) == ["model_basecolor_1k.jpg", "model_normal_1k.jpg", "model_orm_1k.jpg"]
    assert (final / "model_textured.glb").stat().st_size < (final / "model_1k.glb").stat().st_size
    # the maps on disk are the ones in the file, byte for byte: the exporter did not compress them a second time
    on_disk = Image.open(final / "textures" / "model_basecolor_1k.jpg")
    packed = next(i for name, i in full.items() if "basecolor" in name)
    assert on_disk.tobytes() == packed.tobytes()
    render = Image.open(final / "render.png")
    assert render.size == (512, 512)


BEAR = {"subject": "teddy bear", "symmetry": "x", "view": {"azimuth": 20, "elevation": 10}, "dimensions": [0.2, 0.2, 0.4],
        "details": ["stitched smile", "toe lines"],
        "parts": [
            {"name": "body", "shape": "sphere", "size": [0.17, 0.15, 0.19], "center": [0, 0.02, 0.145], "color": "#9B6B4A"},
            {"name": "belly", "shape": "patch", "on": "body", "size": [0.10, 0.12], "center": [0, -0.055, 0.14],
             "color": "#F5DEB3"},
            {"name": "head", "shape": "sphere", "size": [0.18, 0.17, 0.17], "center": [0, -0.01, 0.305], "color": "#9B6B4A"},
            {"name": "crown_spot", "shape": "patch", "on": "head", "size": [0.06, 0.03], "center": [0, -0.01, 0.39],
             "color": "#5B3A22"},
            {"name": "leg", "shape": "capsule", "size": [0.07, 0.17, 0.07], "center": [0.05, -0.07, 0.04],
             "color": "#9B6B4A", "mirror_x": True},
            {"name": "paw_pad", "shape": "decal", "on": "leg", "size": [0.04, 0.01, 0.04], "center": [0.05, -0.155, 0.04],
             "color": "#F5DEB3", "mirror_x": True}]}


def test_blockout_paints_colour_patches_instead_of_building_them(scene):
    bp, notes = spatial.normalize_blueprint(json.loads(json.dumps(BEAR)))
    assert not [n for n in notes if "Skipped" in n], notes
    assert [p["name"] for p in bp["parts"] if p["shape"] == "patch"] == ["belly", "crown_spot", "paw_pad_R", "paw_pad_L"]
    assert {p["name"]: p["on"] for p in bp["parts"] if p["shape"] == "patch"} == {
        "belly": "body", "crown_spot": "head", "paw_pad_R": "leg_R", "paw_pad_L": "leg_L"}
    scene.reset("cartoon", bp)
    built = scene.call("blockout", parts=bp["parts"])
    assert not built.get("problems"), built
    raw = scene.call("analyze")
    objects = {o["name"]: o for o in raw["objects"]}
    assert set(objects) == {"body", "head", "leg_L", "leg_R"}, "patches must not become objects"
    assert objects["body"]["merged"] == ["belly"] and objects["leg_R"]["merged"] == ["paw_pad_R"]
    belly = objects["body"]["areas"][0]
    assert belly["hex"] == "#F5DEB3" and abs(belly["center"][0]) < 0.005 and belly["center"][1] < -0.04
    assert abs(belly["size"][0] - 0.10) < 0.015 and abs(belly["size"][2] - 0.12) < 0.015, belly
    assert objects["leg_L"]["areas"][0]["center"][0] < 0 < objects["leg_R"]["areas"][0]["center"][0]
    spot = objects["head"]["areas"][0]            # [width, height] on top of the head: width along X, height along Y
    assert abs(spot["size"][0] - 0.06) < 0.01 and abs(spot["size"][1] - 0.03) < 0.01 and spot["center"][2] > 0.38, spot
    assert abs(objects["body"]["size"][1] - 0.15) < 0.002, "a patch must not change the shape it lies on"
    report = spatial.analyze(raw, bp, get_style("cartoon"))
    assert "BLUEPRINT: 8/8 planned parts built" in report["text"], report["text"]
    assert "flush colour patches on 'body': belly" in report["text"]
    assert "flush colour areas: #F5DEB3" in report["text"]


def test_a_patch_built_as_a_solid_is_flagged_and_can_be_inlaid(scene):
    bp, _ = spatial.normalize_blueprint(json.loads(json.dumps(BEAR)))
    scene.reset("cartoon", bp)
    scene.ok("""
hh.sphere('body', size=(0.17, 0.15, 0.19), at=(0, 0.02, 0.145), color='#9B6B4A')
hh.sphere('head', size=(0.18, 0.17, 0.17), at=(0, -0.01, 0.305), color='#9B6B4A')
hh.sphere('belly', size=(0.10, 0.04, 0.12), at=(0, -0.05, 0.14), color='#F5DEB3')
hh.sphere('nose', radius=0.012, at=(0, -0.095, 0.3), color='#2B1B12')
hh.limb('leg_R', (0.045, 0.0, 0.05), (0.05, -0.13, 0.035), 0.035, color='#9B6B4A')
hh.sphere('paw_pad_R', size=(0.04, 0.02, 0.04), at=(0.05, -0.16, 0.035), color='#F5DEB3')
hh.mirror('leg_R'); hh.mirror('paw_pad_R')
""")
    report = spatial.analyze(scene.call("analyze"), bp, get_style("cartoon"))
    flagged = sorted(o for i in report["issues"] if i["code"] == "patch_solid" for o in i["objects"])
    assert flagged == ["belly", "paw_pad_L", "paw_pad_R"], report["text"]
    assert report["missing"] == ["crown_spot"]
    assert "hh.inlay('belly', 'body')" in report["text"]
    stuck = {e["part"]: e for e in report["stuck_on"]}
    assert {"belly", "paw_pad_L", "paw_pad_R"} <= set(stuck) and "nose" not in stuck, report["stuck_on"]
    assert stuck["belly"]["host"] == "body" and 0.005 < stuck["belly"]["out"] < 0.03
    assert not report["blocking"], "a patch that sticks out is not an error, only unfinished"

    out = scene.ok("hh.inlay('belly', 'body')\nhh.inlay(['paw_pad_L', 'paw_pad_R'])")
    assert sum("flush colour area" in n for n in out["notes"]) == 3, out["notes"]
    raw = scene.call("analyze")
    assert {o["name"] for o in raw["objects"]} == {"body", "head", "nose", "leg_L", "leg_R"}
    report = spatial.analyze(raw, bp, get_style("cartoon"))
    assert "patch_solid" not in [i["code"] for i in report["issues"]]
    assert "BLUEPRINT: 7/8 planned parts built" in report["text"], report["text"]
    assert not report["stuck_on"]


def test_closeups_pair_the_reference_with_the_model(scene, tmp_path):
    from PIL import Image, ImageDraw
    scene.reset("cartoon")
    scene.ok("""
hh.sphere('body', size=(0.17, 0.15, 0.19), at=(0, 0, 0.095), color='#9B6B4A')
hh.sphere('head', size=(0.16, 0.15, 0.15), at=(0, 0, 0.25), color='#9B6B4A')
hh.patch('body', '#F5DEB3', at='front', size=(0.09, 0.11))
""")
    zoom = scene.call("render_views", views=vision.view_plan(20, 10)[:1], out_dir=str(tmp_path / "views"), size=640,
                      engine="auto", prefix="zoom")
    assert os.path.basename(zoom["views"][0]["file"]).startswith("zoom")
    picture = Image.new("RGB", (500, 700), (250, 250, 246))
    d = ImageDraw.Draw(picture)
    d.ellipse([150, 320, 350, 640], fill=(150, 100, 70))
    d.ellipse([160, 120, 340, 330], fill=(150, 100, 70))
    picture.save(tmp_path / "ref.png")
    ref = vision.load_reference(str(tmp_path / "ref.png"))
    sheet = vision.compose_closeups(ref, zoom["views"][0]["file"], tile=448, title="CLOSE-UPS")
    assert sheet is not None and sheet.size[0] <= 3 * 448 + 16 and sheet.size[1] <= 2 * 448 + 90, sheet.size
    sheet.save(tmp_path / "closeups.jpg", quality=88)
    import numpy as np
    pixels = np.asarray(sheet).reshape(-1, 3).astype(int)
    cream = (np.abs(pixels - np.array([245, 222, 179])).sum(axis=1) < 60).sum()
    assert cream > 2000, "the model's belly patch must be visible in the close-ups"


def test_measure_render_and_export(scene, tmp_path):
    bp, _ = spatial.normalize_blueprint({
        "subject": "stool", "symmetry": "x", "view": {"azimuth": 30, "elevation": 15}, "dimensions": [0.4, 0.4, 0.5],
        "parts": [{"name": "seat", "shape": "cylinder", "size": [0.4, 0.4, 0.05], "center": [0, 0, 0.475]},
                  {"name": "leg", "shape": "box", "size": [0.04, 0.04, 0.45], "center": [0.12, 0.12, 0.225], "mirror_x": True}]})
    scene.reset("stylized", bp)
    scene.ok("""
hh.cylinder('seat', radius=0.2, height=0.05, at=(0, 0, 0.45), anchor='bottom', color='#9C6B3F')
hh.beam('leg_R', (0.12, 0.12, 0), (0.12, 0.12, 0.45), width=0.04, color='#7B4A22')
hh.mirror('leg_R')
hh.sphere('lost', radius=0.03, at=(0, 0, 0.9), color='red')
""")
    raw = scene.call("analyze")
    report = spatial.analyze(raw, bp, get_style("stylized"))
    assert [i["code"] for i in report["issues"] if i["level"] != "info"] == ["floating"]
    assert "'lost'" in report["blocking"][0] and "BLUEPRINT: 3/3" in report["text"]
    assert sorted(report["touches"]["seat"]) == ["leg_L", "leg_R"]

    views = scene.call("render_views", views=vision.view_plan(30, 15), out_dir=str(tmp_path), size=256)
    assert [v["name"] for v in views["views"]] == ["matched", "rear", "front", "right", "top"]
    assert all(os.path.getsize(v["file"]) > 1000 for v in views["views"])
    sheet = vision.compose_sheet(None, views, raw["objects"], tile=256, title="test")
    assert sheet.image.size[0] >= 3 * 256 and sheet.image.size[1] >= 2 * 256 and len(sheet.captions) >= 5

    glb = str(tmp_path / "scene.glb")
    scene.call("export_glb", path=glb)
    doc = glb_json(glb)
    assert {m["name"] for m in doc["meshes"]} >= {"seat", "leg_L", "leg_R", "lost"}
    assert len(doc["materials"]) == 3

    final = scene.call("finalize", out_dir=str(tmp_path / "final"), az=30, el=15, look=get_style("stylized").look,
                       size=256, engine="auto", samples=8, timeout=300)
    assert os.path.getsize(final["files"]["render"]) > 5000 and os.path.exists(final["files"]["blend"])
    assert not any(n["name"].startswith("_HH_") or "Backdrop" in n["name"] for n in glb_json(final["files"]["glb"])["nodes"])


@pytest.mark.parametrize("style", ["cartoon", "lowpoly", "stylized", "realistic"])
def test_the_final_render_does_not_wash_out_light_colours(scene, tmp_path, style):
    """A white ball must keep its form and a skin tone its colour: in a real job the studio lights were so strong
    that both came out as flat white and pale yellow."""
    import numpy as np
    from PIL import Image
    scene.reset(style)
    scene.ok("""
hh.sphere('white', radius=0.2, at=(-0.22, 0, 0.2), color='#F2F2F2')
hh.sphere('skin', radius=0.2, at=(0.22, 0, 0.2), color='#FFD9AC')
""")
    look = get_style(style).look
    final = scene.call("finalize", out_dir=str(tmp_path / "final"), az=0, el=5, look=look, size=256, engine="auto",
                       samples=8, timeout=300)
    pixels = np.asarray(Image.open(final["files"]["render"]).convert("RGB")).astype(float)
    h, w, _ = pixels.shape
    body = pixels[int(h * 0.3):int(h * 0.7)]
    white, skin = body[:, int(w * 0.2):int(w * 0.42)], body[:, int(w * 0.58):int(w * 0.8)]
    blown = float((white.min(axis=2) >= 253).mean())
    assert blown < 0.12, f"{blown:.0%} of the white ball is pure white - its form is gone"
    assert np.median(white.max(axis=2)) > 165, "the white ball must still read as white"
    tone = np.median(skin.reshape(-1, 3), axis=0)
    # a filmic transform takes some colour out of bright tones by design
    assert tone[0] - tone[2] > (35 if look["view_transform"] == "Standard" else 22), f"the skin tone lost its colour: {tone}"
    if look["view_transform"] == "Standard":
        wall = pixels[: h // 12, : w // 12].reshape(-1, 3).mean(axis=0)
        want = np.array([int(look["backdrop"][i:i + 2], 16) for i in (1, 3, 5)], dtype=float)
        assert np.abs(wall - want).max() < 45 and (wall < 253).sum() >= 2, f"backdrop {wall.round()} vs {look['backdrop']}"


def test_blockout_builds_the_blueprint_as_plain_solids(scene):
    bp, _ = spatial.normalize_blueprint({
        "subject": "lamp", "view": {"azimuth": 20, "elevation": 10}, "dimensions": [0.3, 0.3, 0.6],
        "parts": [{"name": "base", "shape": "cylinder", "size": [0.2, 0.2, 0.03], "center": [0, 0, 0.015], "color": "#333333"},
                  {"name": "stem", "shape": "cylinder", "size": [0.02, 0.02, 0.4], "center": [0, 0, 0.23]},
                  {"name": "shade", "shape": "cone", "size": [0.3, 0.3, 0.2], "center": [0, 0, 0.5], "color": "#F2E3B3"}]})
    scene.reset("stylized", bp)
    scene.call("blockout", parts=bp["parts"])
    raw = scene.call("analyze")
    sizes = {o["name"]: o["size"] for o in raw["objects"]}
    assert set(sizes) == {"base", "stem", "shade"}
    assert abs(sizes["base"][2] - 0.03) < 0.002 and abs(sizes["stem"][2] - 0.4) < 0.002, "a flat disc must stand on its flat side"


def test_blockout_builds_a_limb_between_its_two_points(scene):
    """A model plans arms the way hh.limb takes them: two end points and a radius.  The proxy has to run from one
    point to the other on both sides of the body - and be what hh.limb builds from the same numbers."""
    start, end, radius = [0.18, 0.0, 0.38], [0.60, -0.05, 0.30], 0.07
    bp, notes = spatial.normalize_blueprint({
        "subject": "toy", "symmetry": "x", "view": {"azimuth": 20, "elevation": 10},
        "parts": [{"name": "body", "shape": "sphere", "size": [0.4, 0.3, 0.5], "center": [0, 0, 0.25], "color": "#FFFFFF"},
                  {"name": "arm", "shape": "limb", "start": start, "end": end, "radius": radius, "color": "#FFD9AC",
                   "mirror_x": True},
                  {"name": "tail", "shape": "cone", "start": [0, 0.14, 0.12], "end": [0, 0.34, 0.2], "radius": 0.04}]})
    assert not notes, notes
    scene.reset("cartoon", bp)
    built = scene.call("blockout", parts=bp["parts"])
    assert not built.get("problems") and built["built"] == ["body", "arm_R", "arm_L", "tail"], built
    planned = {o["name"]: (o["min"], o["max"]) for o in scene.call("analyze")["objects"]}
    lo, hi = planned["arm_R"]
    for i in range(3):                       # a capsule: a ball of the radius around each of the two points
        assert abs(lo[i] - (min(start[i], end[i]) - radius)) < 0.004 and abs(hi[i] - (max(start[i], end[i]) + radius)) < 0.004, (i, lo, hi)
    left = planned["arm_L"]
    assert left[0][0] == pytest.approx(-hi[0], abs=1e-4) and left[1][0] == pytest.approx(-lo[0], abs=1e-4)
    assert left[0][1:] == pytest.approx(lo[1:], abs=1e-4) and left[1][1:] == pytest.approx(hi[1:], abs=1e-4)
    lo, hi = planned["tail"]                 # a cone points from its start (the wide end) to its end
    assert lo[1] == pytest.approx(0.14 - 0.04 * 0.08 / math.hypot(0.2, 0.08), abs=0.004) and hi[1] == pytest.approx(0.34, abs=0.004)

    scene.ok(f"""
hh.clear()
hh.sphere('body', size=(0.4, 0.3, 0.5), at=(0, 0, 0.25), color='#FFFFFF')
hh.limb('arm_R', {tuple(start)}, {tuple(end)}, {radius}, color='#FFD9AC')
hh.mirror('arm_R')
hh.limb('tail', (0, 0.14, 0.12), (0, 0.34, 0.2), 0.04, radius_end=0.004, caps='flat', color='#FFFFFF')
""")
    report = spatial.analyze(scene.call("analyze"), bp, get_style("cartoon"))
    assert "BLUEPRINT: 4/4 planned parts built" in report["text"], report["text"]
    assert "differs from plan" not in report["text"], "what hh.limb builds from the planned points is the plan"
