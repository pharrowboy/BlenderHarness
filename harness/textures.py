"""Generated textures: from the picture an image generator made to a surface the model can use.

The model asks for a texture in words (`TEXTURE frog_skin: bumpy green skin with darker warts`), Codex's image
skill paints it (codex.CodexClient.image), and this module turns the picture into what the Blender worker lays
onto the model (blender/worker/hh_texture.py):

    <job>/textures/<name>.jpg         the texture: one repeat of the surface, without visible edges
    <job>/textures/<name>.view.jpg    a small copy for the preview in the browser
    <job>/textures/<name>.json        what it is: the request, its average colour, when it was made, what was mended

A generated picture is asked to be seamless and often is: then it is kept as it came. What keeps the others from
repeating - a slope of light from one side to the other, edges that do not quite continue each other, a pattern
that ends in half a check - is taken out here. What kind of surface the picture is - a regular pattern, a print of
flat shapes, or neither - is found here too: it decides how its three projections meet on the model.
"""
from __future__ import annotations

import io
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import finishes, vision

FOLDER = "textures"             # inside the job's folder
SIZE = 2048                     # a texture keeps the size it was made at, up to this
VIEW = 512                      # the copy the browser's preview shows
SEAM_LIMIT = 1.2                # edges that differ this much more than neighbouring rows do are mended ...
SEAM_STEP = 1.5 / 255.0         # ... when that is a step one can see
SLOPE_BANDS = 8                 # see _slope(): a slope of light is one that all parts of the picture agree on
SLOPE_SURE = 4.0
SLOPE_MOST = 0.35               # one side this much brighter than the other is taken out at most: more is the picture
BAND = 0.1                      # the share of the picture that is given up to mend them
# A regular pattern - checks, stripes, a weave - is not mended by blending its two sides, which would tear it: it is
# cut after a whole number of its repeats. It counts as regular when, moved along by one repeat, it differs from
# itself at most MATCH times as much as it does when moved by any other distance. At least KEEP of the picture is
# kept, and what the two sides still differ by fades out over a strip of MATCH_BAND of it.
MATCH = 0.45
MATCH_BAND = 0.04
KEEP = 0.45
PRINT = 0.6                     # see is_print(): a print has this much of itself in areas where nothing changes ...
PRINT_TONES = 8                 # ... and 85% of it in no more than this many of 24 steps of brightness
MAX_DESCRIPTION = 400

name_of = finishes._names.texture_key           # "Frog skin" -> "frog_skin"; "" when it cannot be a name

# how the picture is painted, by the style of the job
LOOK = {
    "realistic": "photorealistic, true to the real material, with its natural fine detail",
    "cartoon": "a clean cartoon look: simple bold shapes, flat saturated colours, soft edges, no photographic detail",
    "lowpoly": "flat hand-painted game art: few plain colours, simple shapes, no gradients, no fine detail",
    "stylized": "hand-painted stylised game art: clean simplified shapes, soft painterly shading, harmonious colours",
}


def image_prompt(description: str, style: str = "") -> str:
    """What the image generator is asked for."""
    look = LOOK.get(style, "")
    return (
        "Make one image: a seamless, tileable surface texture for a 3D model.\n"
        f"Surface: {' '.join(str(description).split())[:MAX_DESCRIPTION]}\n"
        + (f"Look: {look}.\n" if look else "")
        + "Requirements: square 1:1. The surface is seen straight on and fills the whole image from edge to edge "
          "at one even scale. It repeats seamlessly: the left edge continues the right edge and the top edge "
          "continues the bottom edge. Even, flat light: no cast shadows, no highlights, no vignette, no "
          "perspective. Not an object and not a scene: no border, frame, text, label, logo or watermark.")


# --------------------------------------------------------------------------- the picture

def _srgb_to_linear(a: np.ndarray) -> np.ndarray:
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(a: np.ndarray) -> np.ndarray:
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * np.clip(a, 0.0, None) ** (1 / 2.4) - 0.055)


def mean_hex(a: np.ndarray) -> str:
    """The average colour of a picture (H x W x 3, 0..1), averaged as light."""
    mean = _linear_to_srgb(_srgb_to_linear(a.reshape(-1, 3).astype(np.float64)).mean(axis=0))
    return "#" + "".join(f"{int(round(float(np.clip(v, 0.0, 1.0)) * 255)):02X}" for v in mean)


def _steps(a: np.ndarray) -> list[tuple[float, float]]:
    """For top/bottom and for left/right: (the step from the last row to the first one, the 90th percentile of
    the steps between rows that lie next to each other inside the picture), 0..1."""
    a = a.astype(np.float64)
    found = []
    for lines in (a, a.transpose(1, 0, 2)):                 # the first axis is the one that wraps
        steps = np.abs(np.roll(lines, -1, axis=0) - lines).mean(axis=(1, 2))
        found.append((float(steps[-1]), float(np.quantile(steps[:-1], 0.9))))
    return found


def seam(a: np.ndarray) -> tuple[float, float]:
    """How much the edges of a tile show when it repeats: (top/bottom, left/right).

    The step from the last row to the first one, compared with the steps between rows that lie next to each other
    inside the picture - with the larger ones of them (their 90th percentile): in a picture of dots, stripes or
    waves those steps differ a lot from one row to the next, and the edge only shows when it is a step that the
    picture does not have anywhere else. About 1 or less = the picture goes on across its edge as it does inside."""
    floor = 0.5 / 255.0
    top, side = ((wrap + floor) / (inside + floor) for wrap, inside in _steps(a))
    return float(top), float(side)


def shows(a: np.ndarray) -> tuple[bool, bool]:
    """Do the edges of a tile show when it repeats: (top/bottom, left/right)? They do when the step across the edge
    is larger than the steps inside by SEAM_LIMIT - and by enough to be seen: a flat cartoon surface has hardly
    any steps inside, and a step of a third of a grey level is many times those and still nothing."""
    top, side = (wrap > SEAM_LIMIT * inside and wrap - inside > SEAM_STEP for wrap, inside in _steps(a))
    return bool(top), bool(side)


def _slope(a: np.ndarray, period: float | None = None) -> np.ndarray:
    """How much lighter the right side of a picture is than its left side, for each channel, as a share of its
    brightness (0.2 = a fifth lighter) - or nothing, when what looks like a slope is only where its dark and light
    parts happen to lie.

    The picture is looked at in SLOPE_BANDS bands, one below the other. Light that falls unevenly gives every band
    the same slope; a few large spots give each band another one, and so do bricks of different tones. So a slope
    counts when the bands agree on it (their mean is SLOPE_SURE times its own uncertainty).

    In each band a line is fitted through the averages of its columns. A regular pattern (period: after how many
    columns it repeats) is no slope of light either, but such a line finds one - the half stripe at one end of a
    striped picture, or simply that it begins light and ends dark - so there the line goes through the averages
    of its whole repeats, which the pattern alone leaves equal."""
    n, nothing = a.shape[1], np.zeros(a.shape[2])
    if period:
        count = int(n // period)
        if count < 2:
            return nothing
        ends = [int(round(i * period)) for i in range(count + 1)]
        at = np.array([(ends[i] + ends[i + 1]) / 2.0 for i in range(count)]) / n
    else:
        at = (np.arange(n) + 0.5) / n
    at = at - at.mean()
    slopes = []
    for band in np.array_split(a, SLOPE_BANDS, axis=0):
        if not len(band):
            continue
        if period:
            values = np.array([band[:, ends[i]:ends[i + 1]].mean(axis=(0, 1)) for i in range(count)])
        else:
            values = band.mean(axis=0)
        mean = values.mean(axis=0)
        rise = (at[:, None] * (values - mean)).sum(axis=0) / float((at ** 2).sum())
        slopes.append(rise / np.maximum(mean, 0.05))
    if len(slopes) < 4:
        return nothing
    slopes = np.array(slopes)
    slope, grey = slopes.mean(axis=0), slopes.mean(axis=1)
    unsure = float(grey.std(ddof=1)) / np.sqrt(len(grey))
    seen = float(np.abs(slope * a.reshape(-1, a.shape[2]).mean(axis=0)).max())         # in grey levels, side to side
    if seen < 2.0 / 255.0 or abs(float(grey.mean())) < SLOPE_SURE * unsure:
        return nothing
    return np.clip(slope, -SLOPE_MOST, SLOPE_MOST)


def level(a: np.ndarray, across: float | None = None, down: float | None = None) -> np.ndarray:
    """Take an even slope of light out of a picture: one side a little brighter than the other is a step at
    every edge of the repeated tile. Light multiplies what it falls on - it brightens the light parts of a
    pattern more than the dark ones - so the picture is divided by the slope.

    across, down: after how many columns and rows a regular pattern in the picture repeats - see _slope(). A
    picture without one is only levelled where its edges show: more spots on one side than on the other look
    like a slope too, and "levelling" a picture that repeats as it is would give it the step it did not have."""
    h, w, _ = a.shape
    top, side = shows(a)
    nothing = np.zeros(a.shape[2])
    sx = _slope(a, across) if across or side else nothing
    sy = _slope(a.transpose(1, 0, 2), down) if down or top else nothing
    if not (sx.any() or sy.any()):
        return a
    x = ((np.arange(w) + 0.5) / w - 0.5)[None, :, None]
    y = ((np.arange(h) + 0.5) / h - 0.5)[:, None, None]
    return np.clip(a / (1.0 + x * sx[None, None, :] + y * sy[None, None, :]), 0.0, 1.0)


def _path(cost: np.ndarray, start: int) -> tuple[float, np.ndarray]:
    """The cheapest way down through `cost` (rows x columns) that begins in column `start`, moves at most one
    column a row and ends next to where it began - so that the row after the last can be the first again."""
    h, w = cost.shape
    total = np.full((h, w), np.inf)
    total[0, start] = cost[0, start]
    step = np.zeros((h, w), dtype=np.int8)
    for y in range(1, h):
        prev = total[y - 1]
        stacked = np.stack([np.concatenate(([np.inf], prev[:-1])), prev, np.concatenate((prev[1:], [np.inf]))])
        pick = stacked.argmin(axis=0)
        total[y] = cost[y] + stacked[pick, np.arange(w)]
        step[y] = pick - 1
    lo, hi = max(0, start - 1), min(w, start + 2)
    end = lo + int(total[-1, lo:hi].argmin())
    path = np.empty(h, dtype=np.int64)
    path[-1] = end
    for y in range(h - 1, 0, -1):
        path[y - 1] = path[y] + step[y, path[y]]
    return float(total[-1, end]), path


def _overlap(a: np.ndarray, band: int) -> np.ndarray:
    """A picture whose left and right edges continue each other: `band` columns narrower than `a`.

    The last `band` columns are laid over the first ones. The two layers part along the path on which they differ
    least (as in image quilting) instead of along a straight line, softened over a few pixels."""
    h, w, _ = a.shape
    left, right = a[:, :band].astype(np.float64), a[:, w - band:].astype(np.float64)
    soft = max(2, band // 16)
    cost = ((left - right) ** 2).sum(axis=2)
    cost[:, :soft + 1] = np.inf                       # at its two sides the band is one layer only
    cost[:, band - soft - 1:] = np.inf
    free = np.flatnonzero(np.isfinite(cost[0]))
    if not len(free):
        return a
    starts = sorted({int(free[i]) for i in np.linspace(0, len(free) - 1, min(7, len(free))).astype(int)})
    path = min((_path(cost, s) for s in starts), key=lambda found: found[0])[1]
    ramp = (np.arange(band)[None, :] - path[:, None]) / (2.0 * soft) + 0.5
    ramp = np.clip(ramp, 0.0, 1.0)
    mask = (ramp * ramp * (3.0 - 2.0 * ramp))[:, :, None]            # 0 = the layer from the right, 1 = the left one
    out = a[:, :w - band].astype(np.float64).copy()
    out[:, :band] = right * (1.0 - mask) + left * mask
    return out


def _fade(a: np.ndarray, band: int) -> np.ndarray:
    """As _overlap(), for two layers that show the same thing - a pattern, cut after whole repeats: the one fades
    evenly into the other across the band, so that a shade of difference between them is no line at all."""
    w = a.shape[1]
    t = (np.arange(band) + 0.5) / band
    t = (t * t * (3.0 - 2.0 * t))[None, :, None]
    out = a[:, :w - band].astype(np.float64).copy()
    out[:, :band] = a[:, w - band:] * (1.0 - t) + a[:, :band] * t
    return out


def _fewer(a: np.ndarray, most: int, axis: int) -> np.ndarray:
    """`a` with its rows (axis 0) or columns (axis 1) averaged in blocks so that about `most` are left."""
    n = a.shape[axis]
    block = max(1, n // max(1, most))
    if block == 1:
        return a
    cut = (n // block) * block
    if axis == 0:
        return a[:cut].reshape(cut // block, block, *a.shape[1:]).mean(axis=1)
    return a[:, :cut].reshape(a.shape[0], cut // block, block, *a.shape[2:]).mean(axis=2)


def _smooth(a: np.ndarray, k: int, axis: int) -> np.ndarray:
    """A running average over `k` (odd) neighbours along one axis of a 2D array."""
    if k < 3:
        return a
    a = np.moveaxis(a, axis, 1)
    pad = np.pad(a, ((0, 0), (k // 2, k // 2)), mode="edge")
    total = np.cumsum(np.pad(pad, ((0, 0), (1, 0))), axis=1)
    return np.moveaxis((total[:, k:] - total[:, :-k]) / k, 1, axis)


def _edges(a: np.ndarray) -> np.ndarray:
    """Where the brightness of a picture changes (rows x columns x 1): its lines, without its colours. The grain
    of the surface is smoothed away before and after, as far as lines of a few pixels allow."""
    lum = a.mean(axis=2)
    k = max(3, (lum.shape[1] // 256) | 1)
    lum = _smooth(_smooth(lum, k, 1), 3, 0)
    gx = np.zeros_like(lum)
    gy = np.zeros_like(lum)
    gx[:, 1:-1] = np.abs(lum[:, 2:] - lum[:, :-2])
    gy[1:-1] = np.abs(lum[2:] - lum[:-2])
    return _smooth(_smooth(gx + gy, k, 1), 3, 0)[:, :, None]


def is_print(a: np.ndarray) -> bool:
    """Whether a picture is a print: shapes of flat colour with hard edges, as a cartoon paints spots, checks or
    stripes - not a surface with a grain, and not soft clouds of colour. Most of a print lies in areas where
    nothing changes, and nearly all of it has one of a few brightnesses.

    On the model the three projections of a print change sides in a line (hh_texture.SHARP_PRINT): a spot that is
    cut there looks right, the two pale ones that a soft change would show do not."""
    lum = _fewer(_fewer(a.mean(axis=2), 512, 0), 512, 1)
    lum = _smooth(_smooth(lum, 3, 0), 3, 1)                 # a faint grain on a print does not count
    low, high = (float(v) for v in np.quantile(lum, (0.05, 0.95)))
    span = high - low
    if span < 2.0 / 255.0:
        return False                                        # one colour: there is nothing that could be cut
    inner = lum[1:-1, 1:-1]
    change = np.abs(lum[1:-1, 2:] - lum[1:-1, :-2]) + np.abs(lum[2:, 1:-1] - lum[:-2, 1:-1])
    if float((change < 0.04 * span + 0.6 / 255.0).mean()) < PRINT:
        return False
    counts, _ = np.histogram(inner, bins=24, range=(low - 0.15 * span, high + 0.15 * span))
    most = np.cumsum(np.sort(counts)[::-1])
    return int(np.searchsorted(most, 0.85 * inner.size)) < PRINT_TONES


def _moved(a: np.ndarray, by: int) -> float:
    """How much a picture differs from itself moved `by` columns along, over the columns that both have."""
    return float(np.abs(a[:, by:] - a[:, :a.shape[1] - by]).mean())


def _dip(a: np.ndarray) -> int | None:
    """After how many columns `a` repeats itself, or None when it does not.

    It is compared with itself moved along by every distance up to three quarters of its width. A pattern shows
    as distances at which the two agree far better than at most others; the smallest of those that is about as
    good as the best one is the repeat itself rather than several of them."""
    n = a.shape[1]
    lo, hi = max(2, n // 64), int(n * 0.75)
    if hi - lo < 8:
        return None
    differs = np.array([_moved(a, by) for by in range(lo, hi + 1)])
    unrelated = float(np.median(differs))
    if unrelated < 0.5 / 255.0:
        return None
    risen = np.maximum.accumulate(differs) >= 0.7 * unrelated          # past the first rise: not "hardly moved"
    dips = [i for i in range(1, len(differs) - 1)
            if risen[i] and differs[i] <= differs[i - 1] and differs[i] <= differs[i + 1]
            and differs[i] <= MATCH * unrelated]
    if not dips:
        return None
    best = min(float(differs[i]) for i in dips)
    good = max(1.3 * best, best + 0.5 / 255.0)
    return lo + next(i for i in dips if differs[i] <= good)


def _basis(a: np.ndarray, kind: str) -> np.ndarray:
    """What of a picture is compared to find its repeat: its colours, or (kind "lines") only where they change."""
    small = _fewer(a.astype(np.float64), 256, 0)
    return _edges(small) if kind == "lines" else small


def _period(a: np.ndarray) -> tuple[float, str] | None:
    """After how many columns a regular pattern repeats itself, and what repeats: (columns, "colours" or "lines").
    None for a picture without such a pattern.

    Checks, stripes and weaves repeat in their colours. Bricks, tiles and planks repeat only in their lines -
    every brick has a colour of its own - so those are looked at when the colours show nothing."""
    w = a.shape[1]
    block = max(1, w // 512)
    for kind in ("colours", "lines"):
        basis = _basis(a, kind)
        found = _dip(_fewer(basis, w // block, 1))
        if found is None:
            continue
        period = found * block
        if block > 1:                                                   # to the column
            period = min(range(max(2, period - block), min(w - 2, period + block) + 1), key=lambda by: _moved(basis, by))
        times = int(0.75 * w // period)
        if times > 1:                                                   # and to a part of one, over several repeats
            several = min(range(times * (period - 1), min(w - 2, times * (period + 1)) + 1), key=lambda by: _moved(basis, by))
            return several / times, kind
        return float(period), kind
    return None


def _whole_repeats(a: np.ndarray, period: float, kind: str, strip: int) -> int | None:
    """The width at which a pattern that repeats every `period` columns can be cut so that it goes on from its
    left edge: a whole number of repeats that leaves `strip` columns over, set right by a few columns where the
    pattern is not quite even - by comparing the strip after the cut with the first one of the picture."""
    w = a.shape[1]
    count = int((w - strip) // period)
    if count < 1 or count * period < KEEP * w:
        return None
    at = int(round(count * period))
    basis = _basis(a, kind)
    reach = max(3, int(round(period / 10)))
    places = [c for c in range(at - reach, at + reach + 1) if KEEP * w <= c <= w - strip]
    if not places:
        return None
    found = {c: float(np.abs(basis[:, c:c + strip] - basis[:, :strip]).mean()) for c in places}
    best = min(found.values())
    good = max(1.05 * best, best + 0.25 / 255.0)
    return min((c for c in places if found[c] <= good), key=lambda c: abs(c - at))


def _join(a: np.ndarray, band: int, pattern: tuple[float, str] | None) -> tuple[np.ndarray, str]:
    """Make the left and right edges of a picture continue each other: (the picture, what was done).

    pattern: what _period() found. "" = the edges meet already; "cut" = a regular pattern, cut after a whole number
    of its repeats (what little the two sides differ there fades out over a narrow strip); "blended" = the last
    `band` columns laid over the first ones. Either makes the picture narrower."""
    w = a.shape[1]
    if pattern:
        period, kind = pattern
        if abs(w - round(w / period) * period) <= max(1.5, 0.002 * w):
            return a, ""                               # a whole number of repeats as it came
        strip = max(8, int(round(w * MATCH_BAND)))
        at = _whole_repeats(a, period, kind, strip)
        if at is not None:
            return _fade(a[:, :at + strip], strip), "cut"
    if not shows(a)[1]:
        return a, ""
    return _overlap(a, band), "blended"


def make_seamless(a: np.ndarray, band: float = BAND, report: dict | None = None) -> np.ndarray:
    """The picture (H x W x 3, 0..1) as a tile that repeats without visible edges and is evenly lit - see level().
    What is cut away to get there makes the tile smaller, and it need not be square any more: nothing is
    stretched, a check stays a square.

    report: a dict that is given "how" - [what was done to top/bottom, to left/right], see _join() - and "regular":
    whether the picture is a regular pattern, across or down."""
    h, w, _ = a.shape
    cut = max(8, int(round(min(h, w) * band)))
    how, across, down = ["", ""], None, None
    if min(h, w) >= 4 * cut:
        across, down = _period(a), _period(a.transpose(1, 0, 2))
        a = level(a, across[0] if across else None, down[0] if down else None)
        a, how[1] = _join(a, cut, across)                                   # left / right
        a, how[0] = _join(a.transpose(1, 0, 2), cut, down)                  # top / bottom
        a = a.transpose(1, 0, 2)
    if report is not None:
        report.update(how=how, regular=bool(across or down))
    return a


def _square(im: Image.Image) -> Image.Image:
    """The picture as a square RGB image of at most SIZE pixels: its middle, on its own average where it is clear."""
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        px = np.asarray(rgba, dtype=np.float64)
        seen = px[..., 3] > 8
        fill = px[..., :3][seen].mean(axis=0) if seen.any() else np.array([128.0, 128.0, 128.0])
        ground = Image.new("RGBA", rgba.size, (*[int(round(v)) for v in fill], 255))
        ground.alpha_composite(rgba)
        im = ground.convert("RGB")
    else:
        im = im.convert("RGB")
    side = min(im.size)
    x, y = (im.size[0] - side) // 2, (im.size[1] - side) // 2
    im = im.crop((x, y, x + side, y + side))
    if side > SIZE:
        im = im.resize((SIZE, SIZE), Image.LANCZOS)
    return im


def _write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _jpeg(a: np.ndarray, size: int | None = None, quality: int = 92) -> bytes:
    im = Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))
    if size and max(im.size) > size:
        im = im.resize(tuple(max(1, int(round(v * size / max(im.size)))) for v in im.size), Image.LANCZOS)
    out = io.BytesIO()
    im.save(out, "JPEG", quality=quality, subsampling=0 if quality >= 90 else 1, optimize=True)
    return out.getvalue()


def process(source: bytes | str | os.PathLike, folder: Path, name: str, description: str = "", **more) -> dict:
    """Turn the generator's picture into the texture `name` of a job. Returns what <name>.json says.

    more: what else is worth keeping - the prompt, the generator's own wording of it, seconds, the step."""
    key = name_of(name)
    if not key:
        raise ValueError(f"{name!r} cannot be the name of a texture")
    raw = source if isinstance(source, (bytes, bytearray)) else Path(source).read_bytes()
    with Image.open(io.BytesIO(raw)) as opened:
        opened.load()
        im = _square(opened)
    if min(im.size) < 64:
        raise ValueError(f"the picture is only {im.size[0]} x {im.size[1]} pixels")
    a = np.asarray(im, dtype=np.float64) / 255.0
    before = seam(a)
    done: dict = {}
    a = make_seamless(a, report=done)
    how = list(done.get("how") or ["", ""])
    mended = bool(how[0] or how[1])
    after = seam(a)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    _write(folder / f"{key}.jpg", _jpeg(a))
    _write(folder / f"{key}.view.jpg", _jpeg(a, VIEW, 85))
    info = {
        "name": key, "file": f"{key}.jpg", "view": f"{key}.view.jpg", "mean": mean_hex(a),
        # pixels: of the longer side, and [across, down] - one repeat need not be square once its edges are mended
        "size": int(max(a.shape[:2])), "shape": [int(a.shape[1]), int(a.shape[0])],
        # a regular pattern - checks, stripes, bricks: on the model its three projections meet in a narrower strip
        "regular": bool(done.get("regular")),
        # flat shapes with hard edges - a cartoon's spots: they meet in a line, see is_print()
        "print": is_print(a),
        "stamp": f"{time.time():.3f}", "description": " ".join(str(description).split())[:MAX_DESCRIPTION],
        # how the edges were made to meet, top/bottom and left/right: "" (they did), "cut" (a regular pattern, cut
        # after whole repeats) or "blended". before/after: seam() - which says little about a pattern of hard
        # edges, whose own lines are steps of the kind it looks for
        "seam": {"before": [round(v, 2) for v in before], "after": [round(v, 2) for v in after], "mended": mended,
                 "how": how},
        **{k: v for k, v in more.items() if v not in (None, "")},
    }
    _write(folder / f"{key}.json", json.dumps(info, indent=1, ensure_ascii=False).encode("utf-8"))
    return info


def listing(folder: Path) -> list[dict]:
    """The textures of a job, the oldest first."""
    found = []
    try:
        notes = sorted(Path(folder).glob("*.json"))
    except OSError:
        return []
    for note in notes:
        try:
            info = json.loads(note.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(info, dict) and name_of(note.stem) == note.stem and (note.parent / str(info.get("file") or "")).is_file():
            info["name"] = note.stem
            found.append(info)
    return sorted(found, key=lambda i: str(i.get("stamp") or ""))


def swatches(infos: list[dict], folder: Path, out: Path, tile: int = 288) -> Path | None:
    """One picture of textures for the model to look at: each repeated two by two, with its name."""
    shown = [i for i in infos if (Path(folder) / str(i.get("view") or i.get("file") or "")).is_file()][:6]
    if not shown:
        return None
    label, gap = 26, 10
    sheet = Image.new("RGB", (len(shown) * tile + (len(shown) + 1) * gap, tile + label + 2 * gap), (245, 245, 247))
    draw = ImageDraw.Draw(sheet)
    font = vision.font(15)
    for n, info in enumerate(shown):
        with Image.open(Path(folder) / str(info.get("view") or info["file"])) as im:
            scale = (tile // 2) / max(im.size)
            one = im.convert("RGB").resize(tuple(max(1, int(round(v * scale))) for v in im.size), Image.LANCZOS)
        x = gap + n * (tile + gap)
        for dx in (0, one.size[0]):
            for dy in (0, one.size[1]):
                sheet.paste(one, (x + dx, gap + dy))
        draw.rectangle((x, gap, x + 2 * one.size[0] - 1, gap + 2 * one.size[1] - 1), outline=(120, 120, 128))
        draw.text((x + 2, gap + tile + 5), f"{info['name']}  {info.get('mean', '')}"[:40], fill=(20, 20, 24), font=font)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, "JPEG", quality=88)
    return out
