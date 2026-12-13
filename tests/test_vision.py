import numpy as np
import pytest
from PIL import Image, ImageDraw

from harness import vision


def subject_on(background, size=400, shadow=False):
    img = Image.new("RGB", (size, size), background)
    d = ImageDraw.Draw(img)
    if shadow:
        shade = tuple(int(c * 0.8) for c in background)
        d.ellipse([200, 290, 380, 330], fill=shade)
    d.rectangle([120, 80, 260, 320], fill=(40, 90, 200))
    return img


def save(tmp_path, img, name="ref.png"):
    path = tmp_path / name
    img.save(path)
    return str(path)


def test_mask_from_a_plain_background(tmp_path):
    ref = vision.load_reference(save(tmp_path, subject_on((240, 240, 235))))
    assert ref.mask_source == "background" and ref.mask is not None
    x0, y0, x1, y1 = ref.bbox_grid
    assert abs(x0 - 30) < 2 and abs(y0 - 20) < 2 and abs(x1 - 65.25) < 2 and abs(y1 - 80.25) < 2


def test_cast_shadow_is_not_part_of_the_subject(tmp_path):
    ref = vision.load_reference(save(tmp_path, subject_on((240, 240, 235), shadow=True)))
    assert ref.bbox_grid[2] < 70, ref.bbox_grid


def test_mask_from_transparency(tmp_path):
    img = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    ImageDraw.Draw(img).ellipse([50, 20, 150, 180], fill=(200, 50, 50, 255))
    ref = vision.load_reference(save(tmp_path, img))
    assert ref.mask_source == "alpha" and ref.image.mode == "RGB"
    assert ref.image.getpixel((2, 2)) == (255, 255, 255), "transparent pixels are flattened onto white"
    assert abs(ref.bbox_grid[0] - 25) < 1.5 and abs(ref.bbox_grid[3] - 90) < 1.5


def test_busy_background_gives_no_mask(tmp_path):
    rng = np.random.default_rng(0)
    noise = Image.fromarray(rng.integers(0, 255, (200, 200, 3), dtype=np.uint8), "RGB")
    ref = vision.load_reference(save(tmp_path, noise))
    assert ref.mask is None and ref.bbox_grid is None


def test_large_images_are_downscaled(tmp_path):
    ref = vision.load_reference(save(tmp_path, subject_on((250, 250, 250), size=1600)), max_side=1024)
    assert max(ref.image.size) == 1024


def test_reconcile_trusts_an_agreeing_box_and_distrusts_a_wrong_one(tmp_path):
    path = save(tmp_path, subject_on((240, 240, 235)))
    ref = vision.load_reference(path)
    assert ref.reconcile([30, 20, 65, 80]) > 0.9 and ref.trusted
    ref = vision.load_reference(path)
    assert ref.reconcile([70, 70, 95, 95]) < 0.2 and not ref.trusted


def test_reconcile_cuts_a_tinted_shadow_off_using_the_models_box(tmp_path):
    img = subject_on((250, 245, 215))
    ImageDraw.Draw(img).ellipse([250, 280, 390, 322], fill=(240, 200, 150))     # warm shadow: not a pure darkening
    ref = vision.load_reference(save(tmp_path, img))
    assert ref.bbox_grid[2] > 90, "the tinted shadow fools the automatic mask"
    score = ref.reconcile([30, 20, 65, 80])
    assert ref.trusted and score >= 0.8 and ref.bbox_grid[2] <= 68.5 and ref.info["cropped_to_subject_box"]


def test_grid_overlay_keeps_the_size_and_draws_on_it(tmp_path):
    img = subject_on((240, 240, 235))
    grid = vision.grid_overlay(img)
    assert grid.size[0] >= img.size[0] and grid.size[1] >= img.size[1]
    assert np.asarray(grid.convert("RGB")).tobytes() != np.asarray(img).tobytes()


def test_silhouette_metrics_compare_shapes_not_positions():
    tall = np.zeros((200, 200), dtype=bool)
    tall[20:180, 80:120] = True
    shifted = np.zeros((300, 300), dtype=bool)
    shifted[100:260, 200:240] = True
    wide = np.zeros((200, 200), dtype=bool)
    wide[80:120, 20:180] = True
    same = vision.silhouette_metrics(tall, shifted)
    different = vision.silhouette_metrics(tall, wide)
    assert same["iou"] > 0.9 and different["iou"] < 0.4
    assert abs(same["ref_aspect"] - 0.25) < 0.02 and abs(different["model_aspect"] - 4.0) < 0.3
    text = vision.silhouette_text(different)
    assert "SILHOUETTE" in text and "%" in text
    assert vision.silhouette_metrics(tall, np.zeros((50, 50), dtype=bool)) is None


def test_view_plan_has_the_matched_camera_first():
    views = vision.view_plan(30, 12)
    assert [v["name"] for v in views] == ["matched", "rear", "front", "right", "top"]
    assert views[0]["az"] == 30 and views[0]["el"] == 12 and views[0]["kind"] == "persp"
    assert all(v["kind"] == "ortho" for v in views[2:])
    front_on = vision.view_plan(0, 10)
    assert abs((front_on[1]["az"] - front_on[0]["az"]) % 360 - 180) > 20, "the rear view of a front-on shot is turned to show depth"


def test_data_url_round_trip():
    import base64
    import io
    url = vision.to_data_url(subject_on((240, 240, 235), size=64))
    head, _, body = url.partition(",")
    assert head == "data:image/jpeg;base64"
    assert Image.open(io.BytesIO(base64.b64decode(body))).size == (64, 64)


def test_closeup_windows_follow_the_longer_side():
    tall = vision.closeup_windows(0.5)
    assert [n for n, _ in tall] == ["TOP", "MIDDLE", "BOTTOM"]
    assert tall[0][1][:2] == (0.0, 0.0) and tall[-1][1][3] == pytest.approx(1.0)
    assert all(w[2] - w[0] == pytest.approx(1.0) and w[3] - w[1] == pytest.approx(0.42) for _, w in tall)
    assert tall[0][1][3] > tall[1][1][1], "neighbouring windows overlap"
    wide = vision.closeup_windows(2.0)
    assert [n for n, _ in wide] == ["LEFT", "CENTRE", "RIGHT"] and wide[-1][1][2] == pytest.approx(1.0)
    assert vision.closeup_windows(1.0, count=1) == [("WHOLE", (0.0, 0.0, 1.0, 1.0))]


def render_of(tmp_path, size=600, box=(200, 100, 400, 500)):
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rectangle(box, fill=(200, 60, 60, 255))
    d.rectangle([box[0], box[1], box[2], box[1] + 40], fill=(250, 230, 40, 255))       # a yellow cap on top
    path = tmp_path / "zoom_matched.png"
    img.save(path)
    return str(path)


def test_closeups_show_the_same_region_of_reference_and_model(tmp_path):
    ref = vision.load_reference(save(tmp_path, subject_on((250, 250, 250))))
    sheet = vision.compose_closeups(ref, render_of(tmp_path), tile=448, title="CLOSE-UPS")
    assert sheet is not None
    assert sheet.size[0] <= 3 * 448 + 16 and sheet.size[1] <= 2 * 448 + 90, sheet.size
    px = np.asarray(sheet).astype(int)
    blue = (np.abs(px - np.array([40, 90, 200])).sum(axis=2) < 40)
    red = (np.abs(px - np.array([200, 60, 60])).sum(axis=2) < 40)
    yellow = (np.abs(px - np.array([250, 230, 40])).sum(axis=2) < 60)
    assert blue.sum() > 20000 and red.sum() > 20000, "both the reference and the model are on the sheet"
    half = sheet.size[1] // 2
    assert blue[:half].sum() > 0.95 * blue.sum() and red[half:].sum() > 0.95 * red.sum(), "reference above, model below"
    # the yellow cap is at the top of the model: only the first (TOP) pair shows it
    third = sheet.size[0] // 3
    assert yellow[:, :third].sum() > 500 and yellow[:, third + 20:].sum() == 0


def test_closeups_need_a_reference_and_a_model(tmp_path):
    ref = vision.load_reference(save(tmp_path, subject_on((250, 250, 250))))
    empty = tmp_path / "empty.png"
    Image.new("RGBA", (300, 300), (0, 0, 0, 0)).save(empty)
    assert vision.compose_closeups(ref, str(empty)) is None
    assert vision.compose_closeups(None, render_of(tmp_path)) is None


def test_closeups_of_a_wide_subject_are_stacked_or_side_by_side_within_the_same_size(tmp_path):
    wide = Image.new("RGB", (800, 400), (250, 250, 250))
    ImageDraw.Draw(wide).rectangle([60, 150, 740, 300], fill=(40, 90, 200))
    ref = vision.load_reference(save(tmp_path, wide, "wide.png"))
    sheet = vision.compose_closeups(ref, render_of(tmp_path, box=(60, 220, 540, 380)), tile=448)
    assert sheet is not None and sheet.size[0] <= 3 * 448 + 16 and sheet.size[1] <= 2 * 448 + 60, sheet.size


def test_components_and_the_main_body_of_a_mask():
    mask = np.zeros((400, 300), dtype=bool)
    mask[40:240, 80:220] = True            # the body
    mask[380:390, 100:110] = True          # a speck far below it
    parts = vision.components(mask)
    assert len(parts) == 2 and parts[0][0] > 990 and parts[1][0] < 10
    x0, y0, x1, y1 = parts[0][1]
    assert abs(x0 - 80) <= 4 and abs(y0 - 40) <= 4 and abs(x1 - 220) <= 4 and abs(y1 - 240) <= 4
    assert vision.mask_bbox(mask)[3] == 390, "the plain box is stretched by the speck"
    assert abs(vision.main_box(mask)[3] - 240) <= 4, "the main body is not"
    assert vision.components(np.zeros((50, 50), dtype=bool)) == [] and vision.main_box(np.zeros((50, 50), dtype=bool)) is None
    two = np.zeros((200, 400), dtype=bool)
    two[50:150, 20:160] = True
    two[50:150, 240:380] = True            # a pair of shoes: both halves are the subject
    assert vision.main_box(two)[0] <= 24 and vision.main_box(two)[2] >= 376


def test_a_partial_mask_is_not_trusted_even_if_stray_specks_stretch_its_box(tmp_path):
    """A figure on a dark background: only the bright shirt separates, plus a few specks down at the boots.

    The box of that mask spans the whole figure, so it used to pass the cross-check, and the silhouette
    comparison then told the model that its legs were far too wide.
    """
    img = Image.new("RGB", (400, 600), (30, 30, 32))
    d = ImageDraw.Draw(img)
    d.rectangle([140, 90, 260, 280], fill=(225, 225, 228))          # shirt: stands out
    d.rectangle([150, 280, 250, 560], fill=(36, 38, 46))            # jeans: almost the background
    d.rectangle([170, 30, 230, 90], fill=(34, 32, 30))              # dark hair
    d.rectangle([150, 552, 158, 560], fill=(200, 190, 180))         # a glint on a boot
    ref = vision.load_reference(save(tmp_path, img, "figure.png"))
    assert ref.mask is not None and vision.mask_bbox(ref.mask)[3] > 540
    agreement = ref.reconcile([35.0, 5.0, 65.0, 94.0])              # the model's box: the whole figure
    assert agreement is not None and agreement < 0.7 and ref.trusted is False
    tile = vision.reference_tile(ref, 256, [35.0, 5.0, 65.0, 94.0])
    px = np.asarray(tile).astype(int)
    jeans = (np.abs(px - np.array([36, 38, 46])).sum(axis=2) < 12).sum()
    assert jeans > 3000, "the reference tile shows the model's subject box, not the mask's"
    sheet = vision.compose_closeups(ref, render_of(tmp_path), bbox_grid=[35.0, 5.0, 65.0, 94.0])
    assert sheet is not None


def lit_scene(shadow=True, soft=14, subject=(150, 104, 70), blur_subject=0):
    """A toy on a floor so bright that it clips, with a soft warm cast shadow - like a typical product render.

    The floor's true colour is brighter than white can show; in the shadow it comes back into range, so the
    shadow is NOT simply a darker version of the visible background colour.
    """
    from PIL import ImageFilter
    w = h = 480
    floor = np.array([318.0, 277.0, 227.0])
    k = Image.new("L", (w, h), 255)
    if shadow:
        ImageDraw.Draw(k).ellipse([250, 330, 460, 380], fill=178)        # 0.70 of the light gets there
        k = k.filter(ImageFilter.GaussianBlur(soft))
    light = np.asarray(k, dtype=np.float64)[..., None] / 255.0
    img = Image.fromarray(np.clip(light * floor, 0, 255).astype(np.uint8), "RGB")
    toy = Image.new("RGB", (w, h), subject)
    d = ImageDraw.Draw(toy)
    d.ellipse([190, 210, 260, 310], fill=(255, 236, 170))                # a cream belly: close to the shadow's hue
    shape = Image.new("L", (w, h), 0)
    ImageDraw.Draw(shape).ellipse([150, 100, 300, 370], fill=255)
    if blur_subject:
        shape = shape.filter(ImageFilter.GaussianBlur(blur_subject))
    img.paste(toy, (0, 0), shape)
    return img


def test_a_soft_tinted_shadow_is_found_without_the_models_help(tmp_path):
    ref = vision.load_reference(save(tmp_path, lit_scene()))
    assert ref.info.get("soft_shadow", 0) > 0.05, ref.info
    x0, y0, x1, y1 = ref.bbox_grid
    assert abs(x0 - 31.25) < 2 and abs(y0 - 20.8) < 2 and abs(x1 - 62.7) < 2.5 and abs(y1 - 77.3) < 2, ref.bbox_grid
    inside = ref.mask[int(0.45 * 480):int(0.6 * 480), int(0.42 * 480):int(0.52 * 480)]
    assert inside.all(), "the cream belly has the shadow's hue but stays part of the subject"
    plain = [m for m, info in ref.candidates if "soft_shadow" not in info]
    assert plain and vision.mask_bbox(plain[0])[2] > 0.9 * 480, "the other variants still contain the shadow"
    score = ref.reconcile([31, 21, 63, 77])
    assert score > 0.9 and ref.trusted and "cropped_to_subject_box" not in ref.info and ref.info["soft_shadow"] > 0.05


def test_no_shadow_no_shadow_variant(tmp_path):
    ref = vision.load_reference(save(tmp_path, lit_scene(shadow=False)))
    assert all("soft_shadow" not in info for _, info in ref.candidates)
    assert abs(ref.bbox_grid[2] - 62.7) < 2
    assert vision.estimate_mask(lit_scene(shadow=False), "soft")[0] is None


def test_a_hard_shadow_is_left_to_the_other_variants(tmp_path):
    ref = vision.load_reference(save(tmp_path, lit_scene(soft=0)))
    assert all("soft_shadow" not in info for _, info in ref.candidates), "a crisp shadow has an edge like any object"
    score = ref.reconcile([31, 21, 63, 77])
    assert ref.trusted and score >= 0.8 and ref.info.get("cropped_to_subject_box")


def test_the_shadow_search_does_not_eat_a_soft_edged_subject(tmp_path):
    """An out-of-focus subject fades into the background just as a shadow does: whatever the shadow variant
    makes of it, the mask that is finally chosen has to agree with the subject's box."""
    for subject in ((150, 104, 70), (236, 214, 176)):
        ref = vision.load_reference(save(tmp_path, lit_scene(shadow=False, subject=subject, blur_subject=5)))
        score = ref.reconcile([31, 21, 63, 77])
        assert score > 0.85 and ref.trusted, (subject, score, ref.info)
        assert ref.mask[240, 225], "the middle of the subject is in the mask"


# --------------------------------------------------------------------------- colours

FLAT = [[1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0], [0, 0, 0, 1]]       # world x -> right, world z -> up, no perspective


def colour_scene(tmp_path, parts, reference_colours, size=256, texture=None, name="c", shift=None):
    """A flat 'render' of boxes and a reference that shows the same boxes in other colours.

    parts: [(name, x0, z0, x1, z1, hex, extra material fields)], world units in -1..1.
    reference_colours: {name: rgb}
    shift: {name: dx} - the reference shows that part this far to the side (world units)
    """
    def px(x, z):
        return (x + 1) / 2 * size, (1 - z) / 2 * size

    render = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ref = Image.new("RGB", (size, size), (244, 244, 240))
    dr, df = ImageDraw.Draw(render), ImageDraw.Draw(ref)
    objects = []
    for part_name, x0, z0, x1, z1, colour, extra in parts:
        (ax, ay), (bx, by) = px(x0, z1), px(x1, z0)
        rgb = tuple(int(colour[i:i + 2], 16) for i in (1, 3, 5))
        dr.rectangle([ax, ay, bx - 1, by - 1], fill=rgb + (255,))
        off = (shift or {}).get(part_name, 0.0) / 2 * size
        df.rectangle([ax + off, ay, bx - 1 + off, by - 1], fill=reference_colours.get(part_name, rgb))
        objects.append({"name": part_name, "min": [x0, -0.1, z0], "max": [x1, 0.1, z1],
                        "center": [(x0 + x1) / 2, 0.0, (z0 + z1) / 2],
                        "materials": [dict({"hex": colour, "alpha": 1.0, "gradient": False, "emissive": False}, **extra)]})
    if texture:
        (ax, ay), (bx, by) = px(texture[0], texture[3]), px(texture[2], texture[1])
        for y in range(int(ay), int(by), 6):
            df.rectangle([ax, y, bx - 1, y + 2], fill=(250, 250, 250))
    file = tmp_path / f"{name}_render.png"
    render.save(file)
    reference = vision.load_reference(save(tmp_path, ref, f"{name}_ref.png"))
    xs = [v for p in parts for v in (p[1], p[3])]
    zs = [v for p in parts for v in (p[2], p[4])]
    box = [(min(xs) + 1) * 50, (1 - max(zs)) * 50, (max(xs) + 1) * 50, (1 - min(zs)) * 50]
    reference.reconcile(box)          # as the agent does once the model has said where the subject is
    return reference, {"name": "matched", "file": str(file), "matrix": FLAT, "box": box}, objects


FIGURE = [("shirt", -0.3, 0.0, 0.3, 0.7, "#E9E5DD", {}), ("jeans", -0.3, -0.8, 0.3, 0.0, "#5A6C82", {})]
BOX = [35.0, 15.0, 65.0, 90.0]        # where the figure is in the reference, in grid units


def test_a_large_part_of_the_wrong_colour_is_reported(tmp_path):
    """The detective job: jeans built in a light blue-grey while the reference shows near-black denim."""
    ref, view, objects = colour_scene(tmp_path, FIGURE, {"jeans": (30, 31, 34)})
    hints = vision.colour_hints(ref, view, objects, bbox_grid=BOX)
    assert [h["names"] for h in hints] == [["jeans"]], hints
    assert hints[0]["model"] == "#5A6C82" and "much darker" in hints[0]["words"]
    r, g, b = (int(hints[0]["reference"][i:i + 2], 16) for i in (1, 3, 5))
    assert max(abs(r - 30), abs(g - 31), abs(b - 34)) <= 4
    text = vision.colour_text(hints)
    assert text.startswith("COLOURS vs reference") and "jeans: #5A6C82 in your model" in text and "much darker" in text
    assert vision.colour_text([]) == ""


def test_matching_colours_give_no_hint(tmp_path):
    ref, view, objects = colour_scene(tmp_path, FIGURE, {})
    assert vision.colour_hints(ref, view, objects, bbox_grid=BOX) == []
    # a little lighter or darker is lighting, not a wrong colour
    ref, view, objects = colour_scene(tmp_path, FIGURE, {"jeans": (106, 124, 146), "shirt": (214, 210, 202)}, name="d")
    assert vision.colour_hints(ref, view, objects, bbox_grid=BOX) == []


def test_left_and_right_parts_of_one_colour_are_one_finding(tmp_path):
    parts = [("shirt", -0.3, 0.0, 0.3, 0.7, "#E9E5DD", {}),
             ("leg_L", -0.3, -0.8, -0.02, 0.0, "#5A6C82", {}), ("leg_R", 0.02, -0.8, 0.3, 0.0, "#5A6C82", {})]
    ref, view, objects = colour_scene(tmp_path, parts, {"leg_L": (30, 31, 34), "leg_R": (32, 30, 36)})
    hints = vision.colour_hints(ref, view, objects, bbox_grid=BOX)
    assert len(hints) == 1 and sorted(hints[0]["names"]) == ["leg_L", "leg_R"]
    assert "leg_L, leg_R:" in vision.colour_text(hints) or "leg_R, leg_L:" in vision.colour_text(hints)


def test_small_special_and_hidden_parts_are_not_judged(tmp_path):
    parts = FIGURE + [("button", -0.03, 0.3, 0.03, 0.36, "#202020", {})]
    ref, view, objects = colour_scene(tmp_path, parts, {"button": (250, 40, 40)})
    assert vision.colour_hints(ref, view, objects, bbox_grid=BOX) == [], "a button is too small to compare"

    for extra in ({"gradient": True}, {"emissive": True}, {"alpha": 0.4}):
        parts = [FIGURE[0], ("jeans", -0.3, -0.8, 0.3, 0.0, "#5A6C82", extra)]
        ref, view, objects = colour_scene(tmp_path, parts, {"jeans": (30, 31, 34)}, name="e")
        assert vision.colour_hints(ref, view, objects, bbox_grid=BOX) == [], extra

    # an object that lies behind another one: what is seen at its place is not its own colour
    ref, view, objects = colour_scene(tmp_path, FIGURE, {"jeans": (30, 31, 34)}, name="f")
    objects.append({"name": "spine", "min": [-0.2, 0.2, -0.7], "max": [0.2, 0.3, -0.1], "center": [0.0, 0.25, -0.4],
                    "materials": [{"hex": "#FF00FF", "alpha": 1.0}]})
    assert [h["names"] for h in vision.colour_hints(ref, view, objects, bbox_grid=BOX)] == [["jeans"]]


def test_a_patterned_reference_region_gives_no_verdict(tmp_path):
    ref, view, objects = colour_scene(tmp_path, FIGURE, {"jeans": (30, 31, 34)}, texture=(-0.3, -0.8, 0.3, 0.0))
    assert vision.colour_hints(ref, view, objects, bbox_grid=BOX) == []


def test_colour_check_needs_a_render_and_a_reference(tmp_path):
    ref, view, objects = colour_scene(tmp_path, FIGURE, {"jeans": (30, 31, 34)})
    assert vision.colour_hints(None, view, objects) == []
    assert vision.colour_hints(ref, None, objects) == [] and vision.colour_hints(ref, {"file": view["file"]}, objects) == []
    assert vision.colour_hints(ref, view, []) == []
    lab = vision.rgb_to_lab(np.array([[255, 255, 255], [0, 0, 0], [255, 0, 0]]))
    assert abs(lab[0][0] - 100) < 0.5 and abs(lab[1][0]) < 0.5 and abs(lab[2][0] - 53.2) < 0.6 and lab[2][1] > 75
    assert vision.hex_of((255.4, 0, 16)) == "#FF0010"


def test_colours_are_compared_inside_a_trusted_mask_too(tmp_path):
    parts = [("coat", -0.3, 0.0, 0.3, 0.7, "#C03030", {}), ("jeans", -0.3, -0.8, 0.3, 0.0, "#5A6C82", {})]
    ref, view, objects = colour_scene(tmp_path, parts, {"jeans": (30, 31, 34)})
    assert ref.trusted and ref.mask is not None
    hints = vision.colour_hints(ref, view, objects, bbox_grid=BOX)
    assert [h["names"] for h in hints] == [["jeans"]] and "darker" in hints[0]["words"]
    ref, view, objects = colour_scene(tmp_path, parts, {"coat": (40, 150, 60)}, name="g")
    hints = vision.colour_hints(ref, view, objects, bbox_grid=BOX)
    assert [h["names"] for h in hints] == [["coat"]], hints


def test_thin_parts_are_not_judged(tmp_path):
    """A chair leg that is a few pixels off lands on the background of the reference - that says nothing
    about its colour."""
    parts = [("seat", -0.4, 0.0, 0.4, 0.5, "#9C6B3F", {}),
             ("leg_L", -0.38, -0.8, -0.32, 0.0, "#7B4A22", {}), ("leg_R", 0.32, -0.8, 0.38, 0.0, "#7B4A22", {})]
    ref, view, objects = colour_scene(tmp_path, parts, {"leg_L": (236, 236, 232), "leg_R": (236, 236, 232)})
    assert vision.colour_hints(ref, view, objects, bbox_grid=view["box"]) == []


def test_the_colour_of_a_neighbouring_part_means_a_different_layout_not_a_wrong_colour(tmp_path):
    parts = [("seat", -0.4, -0.5, 0.4, 0.0, "#9C6B3F", {}), ("cushion", -0.4, 0.0, 0.4, 0.4, "#C0392B", {})]
    swapped = {"seat": (192, 57, 43), "cushion": (156, 107, 63)}       # in the reference the two are the other way round
    ref, view, objects = colour_scene(tmp_path, parts, swapped)
    assert vision.colour_hints(ref, view, objects, bbox_grid=view["box"]) == []
    # ... but a colour that no neighbour has is reported
    ref, view, objects = colour_scene(tmp_path, parts, {"seat": (40, 60, 150)}, name="h")
    assert [h["names"] for h in vision.colour_hints(ref, view, objects, bbox_grid=view["box"])] == [["seat"]]
    # a small neighbour of that colour (a belt next to the trousers) does not explain a whole part away
    parts = FIGURE + [("belt", -0.3, -0.04, 0.3, 0.02, "#1E1F22", {})]
    ref, view, objects = colour_scene(tmp_path, parts, {"jeans": (30, 31, 34)}, name="i")
    assert [h["names"] for h in vision.colour_hints(ref, view, objects, bbox_grid=BOX)] == [["jeans"]]


def test_a_part_in_the_background_colour_is_reported_with_a_caveat(tmp_path):
    parts = [("coat", -0.3, 0.0, 0.3, 0.7, "#C03030", {}), ("jeans", -0.3, -0.8, 0.3, 0.0, "#5A6C82", {})]
    ref, view, objects = colour_scene(tmp_path, parts, {"jeans": (242, 242, 238)})     # jeans as pale as the backdrop
    assert ref.mask is None or not ref.trusted, "the mask found only the coat"
    hints = vision.colour_hints(ref, view, objects, bbox_grid=BOX)
    assert [h["names"] for h in hints] == [["jeans"]] and hints[0]["backdrop"] is True
    assert "that is also the background colour" in vision.colour_text(hints)
    ref, view, objects = colour_scene(tmp_path, parts, {"jeans": (30, 31, 34)}, name="j")
    hints = vision.colour_hints(ref, view, objects, bbox_grid=BOX)
    assert hints[0]["backdrop"] is False and "background colour" not in vision.colour_text(hints)
    # with a shirt as pale as the backdrop next to them, pale trousers could just as well be the shirt: no verdict
    ref, view, objects = colour_scene(tmp_path, FIGURE, {"jeans": (242, 242, 238)}, name="k")
    assert vision.colour_hints(ref, view, objects, bbox_grid=BOX) == []


# --------------------------------------------------------------------------- palette

def test_the_palette_lists_the_measured_colours_with_role_and_place(tmp_path):
    ref = vision.load_reference(save(tmp_path, lit_scene()))
    colours = vision.palette(ref)
    roles = [c["role"] for c in colours]
    assert roles[0] == "background" and roles.count("background") == 1 and colours[0]["share"] > 0.5
    brown = next(c for c in colours if c["role"] == "subject" and c["share"] > 0.08)
    r, g, b = (int(brown["hex"][i:i + 2], 16) for i in (1, 3, 5))
    assert abs(r - 150) < 12 and abs(g - 104) < 12 and abs(b - 70) < 12 and brown["where"] == "all over"
    shadow = [c for c in colours if c["role"] == "outside"]
    assert shadow and shadow[0]["where"] in ("bottom", "lower part"), colours
    text = vision.palette_text(colours)
    assert text.startswith("COLOURS MEASURED IN THE IMAGE (hex - share of the picture - where):")
    assert f"{brown['hex']} - " in text and "floor or cast shadow" in text and "the background" in text
    assert vision.palette(ref) == colours, "the same picture gives the same palette"
    assert vision.palette(None) == [] and vision.palette_text([]) == ""


def test_the_palette_reports_the_lit_tone_of_a_shaded_material(tmp_path):
    """A white ball lit from the top left is mostly light grey in the picture - its colour is still white."""
    size = 240
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    r = np.hypot(xx - 120, yy - 120)
    shade = np.clip(1.0 - np.hypot(xx - 85, yy - 85) / 170.0, 0.35, 1.0)        # 1 = lit ... 0.35 = shaded
    img = np.zeros((size, size, 4), dtype=np.uint8)
    img[..., :3] = (np.array([238.0, 240.0, 244.0])[None, None, :] * shade[..., None]).astype(np.uint8)
    img[..., 3] = np.where(r < 90, 255, 0)
    ref = vision.load_reference(save(tmp_path, Image.fromarray(img, "RGBA")))
    assert ref.mask_source == "alpha"
    colours = vision.palette(ref)
    assert all(c["role"] == "subject" and c["of"] == "subject" for c in colours)
    top = colours[0]
    r_, g_, b_ = (int(top["hex"][i:i + 2], 16) for i in (1, 3, 5))
    assert min(r_, g_, b_) > 170, f"the lit tone, not the average grey: {colours}"
    assert "share of the subject" in vision.palette_text(colours) and "background" not in vision.palette_text(colours)


def test_a_picture_that_is_all_background_has_no_palette_text():
    ref = vision.Reference(Image.new("RGB", (64, 64), (240, 240, 235)), None, None, None, {})
    colours = vision.palette(ref)
    assert [c["role"] for c in colours] == ["background"] and vision.palette_text(colours) == ""


# --------------------------------------------------------------------------- colours: shifted parts, repeats

CHAIR = [("seat", -0.4, 0.0, 0.4, 0.5, "#9C6B3F", {}),
         ("leg_L", -0.4, -0.8, -0.28, 0.0, "#5A3A1C", {}), ("leg_R", 0.28, -0.8, 0.4, 0.0, "#5A3A1C", {})]


def test_a_part_that_stands_a_little_to_the_side_in_the_reference_is_not_a_wrong_colour(tmp_path):
    """The legs of the reference chair stand further in. Where the model's legs are the reference shows
    background - but the legs' colour is right next to it: shifted, not wrongly coloured."""
    ref, view, objects = colour_scene(tmp_path, CHAIR, {}, shift={"leg_L": 0.14, "leg_R": -0.14})
    ref.reconcile([0.0, 0.0, 30.0, 30.0])                   # the automatic mask is not believed: no help from it
    assert not ref.trusted
    assert vision.colour_hints(ref, view, objects, bbox_grid=view["box"]) == []
    # the same legs, but the reference has nothing of that colour anywhere near: that is reported
    blank = {"leg_L": (244, 244, 240), "leg_R": (244, 244, 240)}
    ref, view, objects = colour_scene(tmp_path, CHAIR, blank, name="s")
    ref.reconcile([0.0, 0.0, 30.0, 30.0])
    hints = vision.colour_hints(ref, view, objects, bbox_grid=view["box"])
    assert [sorted(h["names"]) for h in hints] == [["leg_L", "leg_R"]] and hints[0]["backdrop"] is True


def test_a_colour_hint_is_repeated_only_a_few_times():
    hints = [{"names": ["thigh_L", "thigh_R"], "model": "#5A6C82", "reference": "#242324", "delta": 41.0,
              "words": "much darker", "backdrop": False}]
    findings = vision.colour_findings(hints)
    assert [f["key"] for f in findings] == ["colour:thigh_L:#5A6C82", "colour:thigh_R:#5A6C82"]
    assert all(f["gap"] == 41.0 for f in findings)
    first = vision.colour_text(hints)
    assert "thigh_L, thigh_R: #5A6C82 in your model" in first and "reminder" not in first
    assert vision.colour_text(hints, {f["key"]: 1 for f in findings}) == first
    last = vision.colour_text(hints, {f["key"]: 2 for f in findings})
    assert last.endswith("[last reminder - if you looked and it is right, leave it]")
    assert vision.colour_text(hints, {f["key"]: 3 for f in findings}) == ""
    # a part that joined the group later is still told
    late = vision.colour_text(hints, {"colour:thigh_L:#5A6C82": 3, "colour:thigh_R:#5A6C82": 0})
    assert "  thigh_R: #5A6C82" in late and "thigh_L" not in late and "reminder" not in late


def test_the_tracker_counts_colour_hints_next_to_outline_findings():
    from harness import progress

    tracker = progress.Tracker()
    outline = [{"key": "bottom:narrower", "gap": 0.2}]
    colour = vision.colour_findings([{"names": ["jeans"], "model": "#5A6C82", "delta": 40.0}])
    assert tracker.repeats(outline + colour) == {"bottom:narrower": 0, "colour:jeans:#5A6C82": 0}
    assert tracker.repeats(outline + colour) == {"bottom:narrower": 1, "colour:jeans:#5A6C82": 1}
    # the model repaints the part: a new colour is a new finding
    again = vision.colour_findings([{"names": ["jeans"], "model": "#2B2B30", "delta": 33.0}])
    assert tracker.repeats(outline + again) == {"bottom:narrower": 2, "colour:jeans:#2B2B30": 0}


# --------------------------------------------------------------------------- where the outlines differ

def figure_mask(head_width=160, arms=(180, 210), size=400, head_end=140, arm_width=240, feet=None):
    """A figure of boxes, 300 px tall (rows 50-350): a head (the top 30%), a body 80 wide and a bar of arms 240 wide.
    arms=None: no arms. feet=(row, width): a block from that row down to the ground."""
    m = np.zeros((size, size), dtype=bool)
    m[50:head_end, 200 - head_width // 2:200 + head_width // 2] = True
    m[head_end:350, 160:240] = True
    if arms:
        m[arms[0]:arms[1], 200 - arm_width // 2:200 + arm_width // 2] = True
    if feet:
        m[feet[0]:350, 200 - feet[1] // 2:200 + feet[1] // 2] = True
    return m


def test_the_measurement_carries_a_profile_and_the_frame_of_the_model():
    m = vision.silhouette_metrics(figure_mask(), figure_mask(head_width=100))
    profile = m["profile"]
    assert len(profile["reference"]) == len(profile["model"]) == vision.SLICES == 40
    assert abs(profile["reference"][5] - 160 / 300) < 0.01 and abs(profile["model"][5] - 100 / 300) < 0.01
    assert abs(profile["reference"][30] - 80 / 300) < 0.01
    assert m["frame"] == [80, 50, 320, 350, 400, 400]
    assert "surely" not in profile and "unsure" not in m, "a mask without doubt has no margin"
    assert [b["band"] for b in m["bands"]] == ["top", "upper-middle", "middle", "lower-middle", "bottom"]


def test_a_part_that_is_too_narrow_is_found_at_its_height():
    found = vision.silhouette_findings(vision.silhouette_metrics(figure_mask(), figure_mask(head_width=100)))
    assert len(found) == 1, found
    f = found[0]
    assert (f["kind"], f["way"], f["key"]) == ("width", "narrower", "top:narrower")
    assert abs(f["top"] - 0.05) < 1e-6 and abs(f["bottom"] - 0.30) < 1e-6, "the outermost slices say nothing"
    assert abs(f["reference"] - 0.533) < 0.01 and abs(f["model"] - 0.333) < 0.01 and abs(f["gap"] - 0.2) < 0.01
    assert f["text"] == "5-30% from the top: your model is NARROWER than the reference there (0.33 vs 0.53 of the height)"
    wider = vision.silhouette_findings(vision.silhouette_metrics(figure_mask(head_width=100), figure_mask()))
    assert [(f["kind"], f["way"]) for f in wider] == [("width", "wider")] and "WIDER" in wider[0]["text"]


def test_a_part_that_sits_too_high_is_one_finding_and_not_two():
    """Arms a tenth of the height too high: wider above and narrower below - one fact, said as one."""
    found = vision.silhouette_findings(vision.silhouette_metrics(figure_mask(), figure_mask(arms=(150, 180))))
    assert len(found) == 1, found
    f = found[0]
    assert (f["kind"], f["way"], f["key"]) == ("shift", "higher", "middle:higher")
    assert abs(f["by"] - 0.10) < 1e-6 and 0.30 <= f["top"] <= 0.35 and 0.53 <= f["bottom"] <= 0.56
    assert "what is wide there sits about 10% of the height HIGHER in your model than in the reference" in f["text"]
    lower = vision.silhouette_findings(vision.silhouette_metrics(figure_mask(), figure_mask(arms=(210, 240))))
    assert [(f["kind"], f["way"]) for f in lower] == [("shift", "lower")]


LOW_ARMS = (260, 290)


def test_the_end_of_a_wide_part_in_the_wrong_place_is_not_a_width():
    """A head that ends a tenth of the height too early: the model is narrower there, but nothing is too narrow -
    the head has to reach further down. Said with widths, a model scales the wrong part by them."""
    ref = figure_mask(arms=LOW_ARMS)
    short = vision.silhouette_metrics(ref, figure_mask(arms=LOW_ARMS, head_end=110))
    found = vision.silhouette_findings(short)
    assert len(found) == 1, found
    f = found[0]
    assert (f["kind"], f["way"], f["key"], f["reach"]) == ("width", "narrower", "upper-middle:narrower", "down")
    assert abs(f["by"] - 0.10) < 1e-6 and abs(f["top"] - 0.20) < 1e-6 and abs(f["bottom"] - 0.30) < 1e-6
    assert f["gap"] == f["by"], "what shrinks when the model corrects it is the distance"
    assert f["text"] == ("20-30% from the top: your model is NARROWER than the reference there - what is wide just "
                         "above it has to reach about 10% of the height further DOWN")
    long = vision.silhouette_findings(vision.silhouette_metrics(ref, figure_mask(arms=LOW_ARMS, head_end=170)))
    assert [(f["way"], f["reach"], round(f["by"], 3)) for f in long] == [("wider", "down", 0.1)]
    assert long[0]["text"] == ("30-40% from the top: your model is WIDER than the reference there - what is wide "
                               "there reaches about 10% of the height too far DOWN")
    # the other way round: a block of feet that begins too low, and one that begins too high
    ref = figure_mask(arms=None, feet=(260, 200))
    low = vision.silhouette_findings(vision.silhouette_metrics(ref, figure_mask(arms=None, feet=(290, 200))))
    assert [(f["way"], f["reach"], round(f["by"], 3)) for f in low] == [("narrower", "up", 0.1)]
    assert low[0]["text"].endswith("what is wide just below it has to reach about 10% of the height further UP")
    high = vision.silhouette_findings(vision.silhouette_metrics(ref, figure_mask(arms=None, feet=(230, 200))))
    assert [(f["way"], f["reach"], round(f["by"], 3)) for f in high] == [("wider", "up", 0.1)]
    assert high[0]["text"].endswith("what is wide there reaches about 10% of the height too far UP")
    # in metres too, once the heights of the model are known
    objects = [{"name": "body", "min": [-0.2, -0.1, -0.75], "max": [0.2, 0.1, 0.45]},
               {"name": "head", "min": [-0.4, -0.1, 0.45], "max": [0.4, 0.1, 0.75]}]
    placed = vision.place_findings(found, objects, {"matrix": FLAT, "el": 0.0}, short)[0]
    assert abs(placed["metres"] - 0.15) < 1e-6 and placed["beside"] == [("head", 0.45, 0.75, "above")]
    assert placed["text"].endswith("what is wide just above it has to reach about 10% of the height, 0.15 m, further "
                                   "DOWN. Parts at that height: body (z -0.75-0.45). A wide part just above it: "
                                   "head (z 0.45-0.75)")


def test_a_part_that_the_model_does_not_have_is_not_the_end_of_another():
    """The outline next to a missing part is found above AND below it: its width is the fact, not a place."""
    found = vision.silhouette_findings(vision.silhouette_metrics(figure_mask(), figure_mask(arms=None)))
    assert [(f["kind"], f["way"]) for f in found] == [("width", "narrower")] and "reach" not in found[0]
    assert found[0]["model"] < 0.30 and found[0]["reference"] > 0.60, "the widths of the arms, not of a slice beside them"
    # ... nor when what lies below is a different part: its flank is not the end of the missing one
    ref = figure_mask(arms=(230, 260), feet=(268, 160))
    found = vision.silhouette_findings(vision.silhouette_metrics(ref, figure_mask(arms=None, feet=(268, 160))))
    assert [(f["kind"], f["way"]) for f in found] == [("width", "narrower")] and "reach" not in found[0]
    extra = vision.silhouette_findings(vision.silhouette_metrics(figure_mask(arms=None), figure_mask()))
    assert [(f["kind"], f["way"]) for f in extra] == [("width", "wider")] and "reach" not in extra[0]


def outline(reference, model, aspect=0.85):
    """A measurement from two lists of widths (40 slices; the lists start at the slice given by their first key)."""
    ref, mod = [0.30] * 40, [0.30] * 40
    for start, values in reference.items():
        ref[start:start + len(values)] = values
    for start, values in model.items():
        mod[start:start + len(values)] = values
    return {"iou": 0.8, "ref_aspect": aspect, "model_aspect": aspect, "bands": [],
            "profile": {"reference": ref, "model": mod}}


def test_the_widths_do_not_carry_what_one_slice_explains():
    """A brim that is a fifth too wide and sits one slice too high. Held against the reference at the same heights
    it is 0.60 against 0.41 wide - a model that scales by that makes it far too small. One slice is what the two
    outlines may be apart anyway, so the reference one slice further counts too: 0.60 against 0.50."""
    m = outline({3: [0.33, 0.34, 0.36, 0.54, 0.59, 0.34]}, {3: [0.31, 0.41, 0.68, 0.70, 0.59, 0.40]})
    found = vision.silhouette_findings(m)
    assert len(found) == 1 and found[0]["kind"] == "width" and "reach" not in found[0], found
    f = found[0]
    assert abs(f["top"] - 0.10) < 1e-6 and abs(f["bottom"] - 0.175) < 1e-6
    assert abs(f["model"] - 0.597) < 0.005 and abs(f["reference"] - 0.497) < 0.005 and abs(f["gap"] - 0.10) < 0.005
    assert f["text"] == "10-18% from the top: your model is WIDER than the reference there (0.60 vs 0.50 of the height)"
    # a part of the wrong width at the right place keeps its widths, wide or thin
    thick = vision.silhouette_findings(outline({10: [0.20] * 3}, {10: [0.31] * 3}))
    assert [(f["way"], f["model"], f["reference"]) for f in thick] == [("wider", 0.31, 0.2)]
    thin = vision.silhouette_findings(outline({10: [0.60, 0.60]}, {}))
    assert [(f["way"], f["model"], f["reference"]) for f in thin] == [("narrower", 0.3, 0.6)]


def test_a_difference_that_one_slice_explains_is_the_place_of_a_part():
    """Measured on a real model: a pair of arms that begins one slice early. At the same heights it is 0.39 against
    0.29 wide; one slice further down the reference has the same outline."""
    ref = {20: [0.28, 0.27, 0.24, 0.18, 0.21, 0.26, 0.30, 0.39, 0.53, 0.51, 0.38, 0.33, 0.30, 0.34]}
    mod = {20: [0.28, 0.27, 0.25, 0.22, 0.28, 0.36, 0.43, 0.48, 0.50, 0.48, 0.28, 0.28, 0.28, 0.30]}
    found = vision.silhouette_findings(outline(ref, mod))
    assert [(f["kind"], f["way"], f.get("reach"), round(f["by"], 3)) for f in found] == [("width", "wider", "up", 0.025)]
    assert found[0]["text"] == ("60-70% from the top: your model is WIDER than the reference there - what is wide "
                                "there reaches about 2% of the height too far UP")


def test_differences_that_could_be_the_camera_are_not_findings():
    same = vision.silhouette_metrics(figure_mask(), figure_mask(head_width=170))
    assert same["iou"] > 0.9 and vision.silhouette_findings(same) == []
    text = vision.silhouette_text(same)
    assert text.startswith("SILHOUETTE vs reference") and "Where the outline differs" not in text


def test_a_finding_is_traced_to_the_parts_at_that_height():
    """World x runs to the right and z up; the model's picture shows z 0.75 at the top of the figure, -0.75 at its feet."""
    m = vision.silhouette_metrics(figure_mask(), figure_mask(head_width=100))
    objects = [{"name": "body", "min": [-0.2, -0.1, -0.75], "max": [0.2, 0.1, 0.30]},
               {"name": "head", "min": [-0.25, -0.1, 0.30], "max": [0.25, 0.1, 0.75]},
               {"name": "arms", "min": [-0.6, -0.1, -0.05], "max": [0.6, 0.1, 0.10]}]
    found = vision.silhouette_findings(m)
    placed = vision.place_findings(found, objects, {"matrix": FLAT, "el": 0.0}, m)
    f = placed[0]
    assert f["objects"] == ["head"] and f["parts"] == [("head", 0.3, 0.75)]
    assert abs(f["z"][0] - 0.30) < 0.01 and abs(f["z"][1] - 0.675) < 0.01
    assert f["text"].startswith("5-30% from the top (about z 0.30 to 0.6")
    assert f["text"].endswith("(0.33 vs 0.53 of the height). Parts at that height: head (z 0.30-0.75)")
    assert f["key"] == found[0]["key"] and "objects" not in found[0], "the findings themselves are left as they were"
    # a shift is also given in metres
    high = vision.silhouette_metrics(figure_mask(), figure_mask(arms=(150, 180)))
    moved = dict(objects[2], min=[-0.6, -0.1, 0.10], max=[0.6, 0.1, 0.25])
    shift = vision.place_findings(vision.silhouette_findings(high), objects[:2] + [moved], {"matrix": FLAT, "el": 0.0}, high)[0]
    assert abs(shift["metres"] - 0.15) < 1e-6 and "arms" in shift["objects"] and ", 0.15 m, HIGHER" in shift["text"]
    # too narrow where nothing wide is, and a wide part sits just above: that part is named, it is the one to move
    brim = {"name": "brim", "min": [-0.6, -0.3, 0.70], "max": [0.6, 0.3, 0.74]}
    beside = vision.place_findings(found, [objects[0], dict(objects[1], max=[0.25, 0.1, 0.70]), brim],
                                   {"matrix": FLAT, "el": 0.0}, m)[0]
    assert beside["beside"] == [("brim", 0.7, 0.74, "above")] and beside["objects"] == ["head", "brim"]
    assert beside["text"].endswith("Parts at that height: head (z 0.30-0.70). A wide part just above it: brim (z 0.70-0.74)")
    assert "beside" not in f, "a part at the height itself is not 'beside' it"
    # from a camera that looks steeply down a row of the picture is not a height
    assert vision.place_findings(found, objects, {"matrix": FLAT, "el": 60.0}, m) == found
    assert vision.place_findings(found, objects, None, m) == found and vision.place_findings([], objects, {"matrix": FLAT}, m) == []


def test_the_text_lists_each_difference_on_a_line_of_its_own():
    m = vision.silhouette_metrics(figure_mask(), figure_mask(head_width=100))
    text = vision.silhouette_text(m)
    lines = text.splitlines()
    assert lines[1] == "  Where the outline differs (0% = the top of the subject, 100% = its bottom):"
    assert lines[2] == "  - 5-30% from the top: your model is NARROWER than the reference there (0.33 vs 0.53 of the height)."
    assert "By height band" not in text
    stale = vision.silhouette_text(m, {"top:narrower": 3})
    assert "[told 3 times, your edits did not change it]." in stale and "judge that part by eye" in stale
    assert "top" not in vision.silhouette_text(m, {"top:narrower": 5}).split("\n", 1)[-1], "dropped after five"


# --------------------------------------------------------------------------- what the reference cannot prove

CREAM = (254, 254, 226)


def pale_robot(antenna=True, size=400):
    """A blue body with a WHITE head in front of a cream wall: the head differs from the wall too little to be
    found as subject. The red antenna on top of it is found, the body is found."""
    img = Image.new("RGB", (size, size), CREAM)
    d = ImageDraw.Draw(img)
    if antenna:
        d.rectangle([195, 40, 204, 79], fill=(220, 40, 40))
    d.rectangle([150, 80, 249, 159], fill=(237, 229, 216))
    d.rectangle([140, 160, 259, 339], fill=(40, 90, 200))
    return img


def robot_alpha(head_width=100, size=400):
    m = np.zeros((size, size), dtype=bool)
    m[40:80, 195:205] = True
    m[80:160, 200 - head_width // 2:200 + head_width // 2] = True
    m[160:340, 140:260] = True
    return m


def test_a_pale_part_is_not_in_the_mask_but_in_its_margin(tmp_path):
    ref = vision.load_reference(save(tmp_path, pale_robot()))
    assert ref.mask[250, 200] and ref.mask[60, 200] and not ref.mask[120, 200], "body and antenna, no head"
    surely, possibly = ref.doubt()
    assert possibly[120, 200] and possibly[100, 160] and not surely[120, 200]
    assert not possibly[120, 100] and not possibly[20, 200], "the wall is not in doubt"
    assert (surely == ref.mask).all()


def test_a_pale_part_is_not_held_against_the_model(tmp_path):
    """What happened with a white-headed robot on a cream backdrop: 'your model is WIDER at 15-38% from the top
    (0.30 vs 0.13)' in every step - the model's head was right, the harness could not see the reference's."""
    ref = vision.load_reference(save(tmp_path, pale_robot()))
    blind = vision.silhouette_findings(vision.silhouette_metrics(ref.mask, robot_alpha()))
    assert [(f["way"], f["key"]) for f in blind] == [("wider", "upper-middle:wider")], blind
    m = vision.silhouette_metrics(ref.mask, robot_alpha(), doubt=ref.doubt())
    assert vision.silhouette_findings(m) == []
    assert max(m["profile"]["possibly"][6:15]) > 0.3 and max(m["profile"]["reference"][6:15]) < 0.05
    assert m["profile"]["surely"] == m["profile"]["reference"] and "unsure" not in m
    # a head that is wider than anything the reference could show is still reported
    big = vision.silhouette_findings(vision.silhouette_metrics(ref.mask, robot_alpha(head_width=230), doubt=ref.doubt()))
    assert [(f["way"], f["key"]) for f in big] == [("wider", "upper-middle:wider")]


def test_without_a_known_top_no_height_is_compared(tmp_path):
    ref = vision.load_reference(save(tmp_path, pale_robot(antenna=False)))
    assert not ref.mask[120, 200] and vision.mask_bbox(ref.mask)[1] >= 158
    m = vision.silhouette_metrics(ref.mask, robot_alpha(), doubt=ref.doubt())
    assert m["unsure"]["above"] > 0.3 and vision.silhouette_findings(m) == []
    text = vision.silhouette_text(m)
    assert "pale against the background" in text and "by eye" in text and "Where the outline differs" not in text
    assert vision.silhouette_findings(vision.silhouette_metrics(ref.mask, robot_alpha())), "what it prevents"


def test_a_cast_shadow_that_was_recognised_is_not_in_doubt(tmp_path):
    ref = vision.load_reference(save(tmp_path, lit_scene()))
    assert "soft_shadow" in ref.info and not ref.mask[355, 355]
    doubt = ref.doubt()
    assert doubt is None or not doubt[1][355, 355], "the shadow is not something the subject might be"
    assert doubt is None or doubt[1].sum() < 1.03 * ref.mask.sum()
    # the other reading of the same picture keeps the shadow: there it may be subject or shadow
    mask, info = next(c for c in ref.candidates if "soft_shadow" not in c[1])
    ref.mask, ref.info = mask, info
    surely, possibly = ref.doubt()
    assert mask[355, 355] and not surely[355, 355] and possibly[355, 355]
    assert surely[240, 225], "the middle of the subject is certain in every reading"


def test_a_cut_out_leaves_no_doubt(tmp_path):
    img = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    ImageDraw.Draw(img).rectangle([60, 40, 140, 160], fill=(250, 250, 250, 255))
    ref = vision.load_reference(save(tmp_path, img))
    assert ref.mask_source == "alpha" and ref.doubt() is None and ref.maybe is None


def test_the_margin_bounds_both_directions():
    flat = [0.5] * 40
    m = {"iou": 0.8, "ref_aspect": 0.5, "model_aspect": 0.5, "bands": [],
         "profile": {"reference": flat, "model": [0.5] * 10 + [0.3] * 10 + [0.5] * 20}}
    assert [f["key"] for f in vision.silhouette_findings(m)] == ["upper-middle:narrower"]
    m["profile"]["possibly"] = flat
    m["profile"]["surely"] = [0.5] * 10 + [0.32] * 10 + [0.5] * 20      # some of the reference there may be shadow
    assert vision.silhouette_findings(m) == []
    m["profile"]["surely"] = [0.5] * 10 + [0.45] * 10 + [0.5] * 20      # ... but not that much of it
    assert [f["key"] for f in vision.silhouette_findings(m)] == ["upper-middle:narrower"]


def test_the_sheet_measures_with_the_margin(tmp_path):
    ref = vision.load_reference(save(tmp_path, pale_robot()))
    rgba = np.zeros((400, 400, 4), dtype=np.uint8)
    rgba[robot_alpha()] = (90, 120, 200, 255)
    file = tmp_path / "view_matched.png"
    Image.fromarray(rgba, "RGBA").save(file)
    render = {"views": [{"name": "matched", "kind": "persp", "file": str(file), "matrix": FLAT, "az": 0.0, "el": 0.0}],
              "bounds": {"center": [0, 0, 0], "size": [1, 1, 1], "min": [-0.5, -0.5, -0.5], "max": [0.5, 0.5, 0.5]}}
    sheet = vision.compose_sheet(ref, render, [], tile=400, annotate=False)
    assert "possibly" in sheet.metrics["profile"] and vision.silhouette_findings(sheet.metrics) == []
