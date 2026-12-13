"""Generated textures on the harness's side: the request to the image generator, and what becomes of its picture."""
from __future__ import annotations

import io
import json

import numpy as np
import pytest
from PIL import Image

from harness import textures


def png(pixels: np.ndarray) -> bytes:
    data = io.BytesIO()
    Image.fromarray(np.clip(pixels, 0, 255).astype("uint8")).save(data, "PNG")
    return data.getvalue()


def blobs(side: int = 400, seed: int = 3, slope: float = 0.0, width: int | None = None) -> np.ndarray:
    """A surface of dark dots on green, as an image generator paints it: nothing at its edges continues on the
    other side. slope: how much brighter the right side is than the left one."""
    rng = np.random.default_rng(seed)
    width = width or side
    a = np.empty((side, width, 3), dtype=np.float64)
    a[:] = (70, 140, 60)
    yy, xx = np.ogrid[:side, :width]
    for _ in range(140):
        x, y, r = rng.integers(0, width), rng.integers(0, side), rng.integers(8, 26)
        a[(xx - x) ** 2 + (yy - y) ** 2 < r * r] = rng.integers(20, 60, 3)
    return a * (1.0 + slope * (xx / width - 0.5))[..., None]


def grain(side: int = 400, seed: int = 4, slope: float = 0.0) -> np.ndarray:
    """A fine even grain - thousands of small specks on brown, nothing of it larger than a few pixels - whose right
    side is `slope` brighter than its left one: light that fell unevenly."""
    rng = np.random.default_rng(seed)
    a = np.empty((side, side, 3), dtype=np.float64)
    a[:] = (150, 110, 70)
    yy, xx = np.ogrid[:side, :side]
    for _ in range(2500):
        x, y, r = rng.integers(0, side), rng.integers(0, side), rng.integers(2, 5)
        a[(xx - x) ** 2 + (yy - y) ** 2 < r * r] = rng.integers(60, 120, 3)
    return a * (1.0 + slope * (xx / side - 0.5))[..., None]


RED, CREAM, BLUE = (196.0, 52.0, 44.0), (243.0, 229.0, 190.0), (40.0, 70.0, 140.0)


def checks(side: int, squares: float, drift: float = 0.0, seed: int = 3) -> np.ndarray:
    """Red and cream checks, `squares` of them across the picture - not a whole number: the last one is cut off, as
    an image generator leaves it. drift: how much smaller the checks get from one side to the other."""
    yy, xx = np.mgrid[:side, :side].astype(np.float64)
    u, v = (c / side * squares * (1 + drift * c / side) for c in (xx, yy))
    odd = (np.floor(u) + np.floor(v)) % 2 == 1
    a = np.where(odd[..., None], np.array(RED), np.array(CREAM))
    return a + np.random.default_rng(seed).normal(0, 3, a.shape)


def stripes(side: int, count: float, seed: int = 3) -> np.ndarray:
    """Blue and cream stripes that lie across the picture, `count` of them from top to bottom."""
    yy = np.mgrid[:side, :side][0]
    a = np.where((np.floor(yy / side * count) % 2 == 1)[..., None], np.array(BLUE), np.array(CREAM))
    return a + np.random.default_rng(seed).normal(0, 3, a.shape)


def bricks(side: int, courses: float, per_course: float, seed: int = 3) -> np.ndarray:
    """A wall in running bond. Every brick has a tone of its own: only the lines of the mortar repeat."""
    yy, xx = np.mgrid[:side, :side].astype(np.float64)
    high, wide = side / courses, side / per_course
    course = np.floor(yy / high)
    along = xx + (course % 2) * wide / 2
    tone = (np.sin(course * 12.9898 + np.floor(along / wide) * 78.233) * 43758.5453) % 1.0
    a = np.stack([150 + 50 * tone, 70 + 25 * tone, 50 + 20 * tone], axis=2)
    a[((yy % high) < 4) | ((along % wide) < 4)] = (205, 200, 190)
    return a + np.random.default_rng(seed).normal(0, 4, a.shape)


def load(path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0


def runs(line: np.ndarray) -> np.ndarray:
    """The lengths of the stretches of one colour along a line of a tile that repeats: light (cream) or dark (red,
    blue). The line goes round - what ends at its end goes on at its beginning."""
    light = line[:, 1] > 0.55
    change = np.flatnonzero(light != np.roll(light, 1))
    if not len(change):
        return np.array([len(light)])
    return np.diff(np.concatenate((change, [change[0] + len(light)])))


def test_a_texture_goes_by_a_snake_case_name():
    assert textures.name_of("frog_skin") == "frog_skin"
    assert textures.name_of(" Frog Skin ") == "frog_skin" and textures.name_of("oak-bark 2") == "oak_bark_2"
    for bad in ("", "#FF0000", "2fast", "skin!", "a" * 41, "größe", None, 7):
        assert textures.name_of(bad) == "", bad


def test_the_generator_is_asked_for_a_surface_that_repeats():
    prompt = textures.image_prompt("  bumpy green frog skin\nwith darker warts  ", "cartoon")
    assert "Surface: bumpy green frog skin with darker warts" in prompt, "one line, as it was written"
    assert "seamless" in prompt and "square" in prompt.lower() and "no cast shadows" in prompt
    assert "Not an object" in prompt and "text" in prompt
    assert textures.LOOK["cartoon"] in prompt and textures.LOOK["realistic"] not in prompt
    assert "Surface: oak planks" in textures.image_prompt("oak planks", "a style nobody knows")
    assert len(textures.image_prompt("x" * 2000)) < 1400, "a description without end is cut"


def test_a_picture_becomes_a_texture_of_the_job(tmp_path):
    folder = tmp_path / "textures"
    info = textures.process(png(blobs(400, width=600)), folder, "Frog Skin", "  green   skin ", prompt="P", seconds=31.5,
                            revised="", step=4)
    assert info["name"] == "frog_skin" and info["file"] == "frog_skin.jpg" and info["view"] == "frog_skin.view.jpg"
    assert info["description"] == "green skin" and info["prompt"] == "P" and info["step"] == 4 and "revised" not in info
    with Image.open(folder / "frog_skin.jpg") as im:
        assert im.size[0] == im.size[1] == info["size"] and 300 <= info["size"] <= 400 and im.mode == "RGB"
    with Image.open(folder / "frog_skin.view.jpg") as im:
        assert im.size[0] == im.size[1] <= textures.VIEW
    assert json.loads((folder / "frog_skin.json").read_text(encoding="utf-8")) == info
    r, g, b = (int(info["mean"][i:i + 2], 16) for i in (1, 3, 5))
    assert g > r and g > b, "its average colour, as the harness reports it"
    assert [t["name"] for t in textures.listing(folder)] == ["frog_skin"]
    assert textures.listing(tmp_path / "nowhere") == []


def test_a_large_picture_is_kept_at_a_size_that_is_of_use(tmp_path):
    info = textures.process(png(blobs(400).repeat(6, axis=0).repeat(6, axis=1)), tmp_path, "big")
    assert 0.85 * textures.SIZE <= info["size"] <= textures.SIZE, "2400 pixels came, and mending took a strip of them"
    with Image.open(tmp_path / "big.view.jpg") as view:
        assert max(view.size) == textures.VIEW


def test_edges_that_do_not_meet_are_mended(tmp_path):
    raw = blobs(400)
    assert max(textures.seam(raw / 255.0)) > 1.4 and all(textures.shows(raw / 255.0)), "as it came: its edges show"
    info = textures.process(png(raw), tmp_path, "skin")
    assert info["seam"]["mended"] and max(info["seam"]["before"]) > 1.4
    assert info["seam"]["how"] == ["blended", "blended"], "dots without order: there is no pattern to cut"
    assert info["regular"] is False
    assert max(info["seam"]["after"]) < 1.2 and max(info["seam"]["after"]) < max(info["seam"]["before"]) - 0.25
    a = load(tmp_path / "skin.jpg")
    assert max(textures.seam(a)) < 1.25 and not any(textures.shows(a)), "... and the file repeats without a visible edge"


def test_light_that_fell_unevenly_is_taken_out(tmp_path):
    raw = grain(400, slope=0.25)
    left, right = raw[:, :100].mean() / 255, raw[:, -100:].mean() / 255
    assert right - left > 0.06, "as it came: the right side is a quarter brighter than the left one"
    info = textures.process(png(raw), tmp_path, "cork")
    assert info["seam"]["mended"]
    a = load(tmp_path / "cork.jpg")
    left, right = a[:, :100].mean(), a[:, -100:].mean()
    assert abs(left - right) < 0.012, f"the slope of light is gone: {left:.3f} {right:.3f}"
    assert not any(textures.shows(a))


def test_a_picture_that_repeats_as_it_came_is_not_touched(tmp_path):
    # What a generator paints for "seamless" often is - a flat ground with a few large spots, say. Nothing in it
    # is a reason to change it: not that most of its spots lie on one side (that is no slope of light), and not a
    # step across its edge that is a few times the steps inside when both are a fraction of a grey level.
    rng = np.random.default_rng(8)
    a = np.empty((400, 400, 3), dtype=np.float64)
    a[:] = (126, 184, 95)
    yy, xx = np.ogrid[:400, :400]
    for x, y, r in ((60, 70, 34), (110, 300, 26), (150, 180, 30), (40, 200, 22), (395, 120, 30), (230, 398, 24)):
        for dx in (-400, 0, 400):                       # a spot that crosses an edge goes on at the other side
            for dy in (-400, 0, 400):
                a[(xx - x - dx) ** 2 + (yy - y - dy) ** 2 < r * r] = (56, 111, 54)
    raw = a + rng.normal(0, 0.4, a.shape)
    raw[:, 0] += 1.0                                    # not to the last digit: one column is a shade lighter
    info = textures.process(png(raw), tmp_path, "spots")
    assert info["seam"]["how"] == ["", ""] and not info["seam"]["mended"] and info["shape"] == [400, 400]
    assert info["regular"] is False
    assert float(np.abs(load(tmp_path / "spots.jpg") * 255 - np.clip(raw, 0, 255)).mean()) < 2.5, "as it came"


def clouds(side: int = 400, seed: int = 5) -> np.ndarray:
    """Soft clouds of two greens that run into each other: no hard edge anywhere."""
    rng = np.random.default_rng(seed)
    small = Image.fromarray((rng.random((side // 40 + 2, side // 40 + 2)) * 255).astype("uint8"))
    share = np.asarray(small.resize((side, side), Image.BICUBIC), dtype=np.float64)[:, :, None] / 255.0
    return np.array((40.0, 96.0, 44.0)) * (1 - share) + np.array((120.0, 190.0, 96.0)) * share


def test_a_print_is_told_from_a_surface_with_a_grain_and_from_soft_clouds(tmp_path):
    # Flat shapes with hard edges - a cartoon's spots, checks - change sides in a line where the surface of the
    # model turns (hh_texture.SHARP_PRINT); what has a grain, or no hard edge, is blended there.
    a = np.empty((400, 400, 3), dtype=np.float64)
    a[:] = (126, 184, 95)
    yy, xx = np.ogrid[:400, :400]
    for x, y, r in ((60, 70, 34), (110, 300, 26), (150, 180, 30), (40, 200, 22), (300, 120, 30), (230, 330, 24)):
        a[(xx - x) ** 2 + (yy - y) ** 2 < r * r] = (56, 111, 54)
    a += np.random.default_rng(8).normal(0, 1.5, a.shape)           # a print still, with a faint grain on it
    found = {name: textures.process(png(pixels), tmp_path, name)
             for name, pixels in (("spots", a), ("checks", checks(600, 6.0)), ("grain", grain()), ("clouds", clouds()))}
    assert {name: info["print"] for name, info in found.items()} == {
        "spots": True, "checks": True, "grain": False, "clouds": False}
    assert found["checks"]["regular"] and not found["spots"]["regular"]
    assert json.loads((tmp_path / "spots.json").read_text(encoding="utf-8"))["print"] is True
    assert not textures.is_print(np.full((64, 64, 3), 0.5)), "one colour: there is nothing in it to cut"


def test_a_picture_that_already_repeats_is_left_alone(tmp_path):
    yy, xx = np.mgrid[:256, :256]
    wave = 128 + 60 * np.sin(2 * np.pi * xx / 64) * np.sin(2 * np.pi * yy / 32)
    tile = np.stack([wave, wave * 0.8, wave * 0.5], axis=2)
    info = textures.process(png(tile), tmp_path, "weave")
    assert not info["seam"]["mended"] and info["size"] == 256
    with Image.open(tmp_path / "weave.jpg") as im:
        kept = np.asarray(im.convert("RGB"), dtype=np.float64)
    assert float(np.abs(kept - np.clip(tile, 0, 255)).mean()) < 4.0


def test_a_regular_pattern_is_cut_after_whole_repeats_instead_of_being_blended(tmp_path):
    # 7.6 checks across: laid side by side, a strip of 0.6 of a check would stand next to a whole one. Blending
    # the two sides tears such a pattern - it has to end where it can begin again.
    info = textures.process(png(checks(600, 7.6)), tmp_path, "gingham")
    assert info["seam"]["how"] == ["cut", "cut"] and info["seam"]["mended"] and info["regular"] is True
    wide, high = info["shape"]
    assert abs(wide - 6 * 600 / 7.6) <= 3 and abs(high - wide) <= 3, "six whole checks are left of the 7.6, both ways"
    assert info["size"] == max(wide, high)
    tile, check = load(tmp_path / "gingham.jpg"), wide / 6
    assert tile.shape[:2] == (high, wide)
    for line in (tile[int(0.5 * check)], tile[int(2.5 * check)], tile[:, int(0.5 * check)], tile[:, int(3.5 * check)]):
        found = runs(line)
        assert len(found) == 6 and found.min() > 0.93 * found.max(), f"six checks of one size, round the tile: {found}"


def test_a_pattern_that_repeats_as_it_came_is_left_alone(tmp_path):
    # its hard edges are steps of the kind the measure of a seam looks for - they are no reason to mend anything
    raw = checks(512, 8)
    assert max(textures.seam(raw / 255.0)) > 5
    info = textures.process(png(raw), tmp_path, "gingham")
    assert info["seam"]["how"] == ["", ""] and not info["seam"]["mended"] and info["shape"] == [512, 512]
    assert info["regular"] is True, "the worker lays a regular pattern on with narrower joins between its sides"
    assert float(np.abs(load(tmp_path / "gingham.jpg") * 255 - np.clip(raw, 0, 255)).mean()) < 4.0


def test_checks_that_are_not_quite_even_still_meet(tmp_path):
    # no generator draws a pattern to the pixel: here the checks get 6 % smaller across the picture
    info = textures.process(png(checks(600, 6.4, drift=0.03)), tmp_path, "gingham")
    assert info["seam"]["how"] == ["cut", "cut"]
    wide, high = info["shape"]
    tile, check = load(tmp_path / "gingham.jpg"), wide / 6
    for line in (tile[int(0.5 * check)], tile[:, int(0.5 * check)]):
        found = runs(line)
        assert len(found) == 6 and found.min() > 0.85 * found.max(), f"no sliver of a check where the tile ends: {found}"


def test_stripes_keep_their_width_and_the_tile_its_proportions(tmp_path):
    folder = tmp_path / "textures"
    info = textures.process(png(stripes(640, 6.5)), folder, "stripes")
    assert info["seam"]["how"] == ["cut", ""], "top and bottom are cut, left and right meet as they are"
    assert info["regular"] is True, "regular one way is regular"
    wide, high = info["shape"]
    assert wide == 640 and abs(high - 6 * 640 / 6.5) <= 3, "six of the six and a half stripes - at their own width"
    tile = load(folder / "stripes.jpg")
    found = runs(tile[:, 300])
    assert len(found) == 6 and found.min() > 0.93 * found.max(), found
    # a picture that begins with a light stripe and ends with a dark one has no slope of light to take out
    light = tile[..., 1] > 0.55
    upper, lower = tile[:high // 3][light[:high // 3]].mean(), tile[2 * high // 3:][light[2 * high // 3:]].mean()
    assert abs(upper - lower) < 0.01, (upper, lower)
    with Image.open(folder / "stripes.view.jpg") as view:
        assert max(view.size) <= textures.VIEW and abs(view.size[1] / view.size[0] - high / wide) < 0.01
    # the model is shown it two by two, as every texture - in its own proportions
    out = textures.swatches([info], folder, folder / "_sheets" / "turn_001.jpg")
    with Image.open(out) as sheet:
        a = np.asarray(sheet.convert("RGB"), dtype=np.float64)
    one = (144, int(round(144 * high / wide)))
    shown = a[10:10 + 2 * one[1], 10:10 + 2 * one[0]]
    assert float(np.abs(shown[:one[1], :one[0]] - shown[one[1]:, one[0]:]).mean()) < 6.0
    assert float(np.abs(a[10 + 2 * one[1] + 2:10 + 288, 12:290] - 246).mean()) < 4.0, "below them: the sheet's ground"


def test_a_slope_of_light_is_taken_out_of_a_pattern_too(tmp_path):
    raw = checks(512, 8) * (1.0 + 0.3 * (np.mgrid[:512, :512][1] / 512 - 0.5))[..., None]
    info = textures.process(png(raw), tmp_path, "gingham")
    assert info["shape"] == [512, 512] and not info["seam"]["mended"], "it repeats as it came"
    tile = load(tmp_path / "gingham.jpg")
    light = tile[..., 1] > 0.55
    left, right = tile[:, :128][light[:, :128]].mean(), tile[:, -128:][light[:, -128:]].mean()
    assert abs(left - right) < 0.03, f"the right side was a third brighter than the left one: {left:.3f} {right:.3f}"


def test_a_pattern_of_lines_whose_fields_differ_in_colour_is_cut_by_its_lines(tmp_path):
    info = textures.process(png(bricks(640, 7.4, 3.6)), tmp_path, "bricks")
    assert info["seam"]["how"] == ["cut", "cut"], info["seam"]
    wide, high = info["shape"]
    assert abs(wide - 3 * 640 / 3.6) <= 4 and abs(high - 6 * 640 / 7.4) <= 4, f"three bricks by six courses: {wide} x {high}"


def test_a_texture_that_is_made_again_takes_the_place_of_the_old_one(tmp_path):
    first = textures.process(png(blobs(300, seed=1)), tmp_path, "skin", "green")
    other = textures.process(png(blobs(300, seed=2)), tmp_path, "bark", "brown")
    again = textures.process(png(blobs(300, seed=5) * (1.2, 0.6, 0.6)), tmp_path, "skin", "red")
    assert again["stamp"] > other["stamp"] > first["stamp"] and again["mean"] != first["mean"]
    listed = textures.listing(tmp_path)
    assert [(t["name"], t["description"]) for t in listed] == [("bark", "brown"), ("skin", "red")], "the oldest first"


def test_what_is_not_a_usable_picture_is_refused(tmp_path):
    with pytest.raises((OSError, ValueError)):
        textures.process(b"this is not a picture", tmp_path, "skin")
    with pytest.raises(ValueError, match="only 32 x 32 pixels"):
        textures.process(png(blobs(32)), tmp_path, "skin")
    with pytest.raises(ValueError, match="cannot be the name of a texture"):
        textures.process(png(blobs(300)), tmp_path, "#FFFFFF")
    assert textures.listing(tmp_path) == [], "nothing half-made is left behind"


def test_the_model_is_shown_its_textures_repeated(tmp_path):
    folder = tmp_path / "textures"
    infos = [textures.process(png(blobs(300, seed=n)), folder, name) for n, name in enumerate(("skin", "bark"))]
    out = textures.swatches(infos, folder, folder / "_sheets" / "turn_003.jpg")
    with Image.open(out) as sheet:
        assert sheet.size[0] > 2 * 288 and sheet.size[1] > 288
        a = np.asarray(sheet.convert("RGB"), dtype=np.float64)
    tile = a[10:298, 10:298]
    assert float(np.abs(tile[:144, :144] - tile[144:, 144:]).mean()) < 6.0, "each texture twice in both directions"
    assert textures.swatches([], folder, folder / "none.jpg") is None
    assert [t["name"] for t in textures.listing(folder)] == ["skin", "bark"], "the sheet is not taken for a texture"
