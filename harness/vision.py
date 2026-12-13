"""Host-side image work for the spatial enhancer.

* reference preparation: orientation, downscale, subject mask (alpha or uniform background)
* measurement grid overlay (0-100 coordinates) so a VLM can measure proportions
* feedback sheet: reference + matched view + rear view + three ruled orthographic
  views in one image, with numbered object markers and an axis gizmo
* silhouette comparison between the reference subject and the matched render
* close-up sheet for the detail pass: the same regions of the reference and of the model, magnified, in pairs
* colour check: the colour of each part as rendered against the colour of the reference at the same place
"""
from __future__ import annotations

import base64
import functools
import io
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

TILE_BG = (243, 244, 247)
INK = (38, 42, 52)
MUTED = (120, 126, 140)
GRID = (214, 218, 226)
GRID_STRONG = (176, 182, 196)
GROUND = (168, 112, 60)
CENTER = (70, 120, 210)
AXIS_COLORS = ((214, 62, 62), (64, 160, 70), (60, 110, 220))
OUTLINE = (230, 30, 200)


@functools.lru_cache(maxsize=16)
def font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


# --------------------------------------------------------------------------- reference

@dataclass
class Reference:
    image: Image.Image                 # RGB, longest side <= max_side
    mask: np.ndarray | None            # bool HxW, True = subject
    mask_source: str | None            # "alpha" | "background" | None
    bbox: tuple[int, int, int, int] | None   # subject box in pixels (x0, y0, x1, y1)
    info: dict
    candidates: list[tuple[np.ndarray, dict]] | None = None   # alternative masks to choose between
    trusted: bool = True               # False once the mask disagrees with the model's own subject box
    maybe: np.ndarray | None = None    # bool HxW: everything that differs from the background at all (faint_map)

    def _grid(self, box: tuple[int, int, int, int]) -> list[float]:
        w, h = self.image.size
        return [round(100 * box[0] / w, 1), round(100 * box[1] / h, 1), round(100 * box[2] / w, 1), round(100 * box[3] / h, 1)]

    @property
    def bbox_grid(self) -> list[float] | None:
        """Subject box in 0-100 grid units."""
        return self._grid(self.bbox) if self.bbox is not None else None

    def reconcile(self, model_bbox_grid: list[float] | None, threshold: float = 0.75) -> float | None:
        """Cross-check the mask against the subject box the vision model reported.

        Picks the candidate mask that agrees best; if none agrees the mask is marked
        untrusted (so silhouette comparisons are skipped). Returns the best box IoU.
        """
        if not model_bbox_grid or self.mask_source == "alpha" or not (self.candidates or self.mask is not None):
            return None
        options = self.candidates or [(self.mask, self.info)]
        best = None
        for mask, info in options:
            box, body = mask_bbox(mask), main_box(mask)
            if box is None or body is None:
                continue
            # scored on the main body of the mask: stray specks far away must not make a partial mask
            # (say, only the bright shirt of a figure on a dark background) look as large as the subject
            score = box_iou(self._grid(body), model_bbox_grid)
            if best is None or score > best[0]:
                best = (score, mask, info, box)
        if best is None:
            return None
        if best[0] < threshold:
            # Typical cause: a cast shadow or a bit of floor that the mask took for subject. The model knows
            # what the subject is, so cut the mask to its box - but only if that removes a minor part.
            best = self._cropped(options, model_bbox_grid) or best
        score, mask, info, box = best
        self.mask, self.info, self.bbox = mask, dict(info, box_agreement=round(score, 2)), box
        self.trusted = score >= threshold
        return score

    def doubt(self) -> tuple[np.ndarray, np.ndarray] | None:
        """(surely, possibly): the pixels that are subject whichever way the picture is read, and the ones that
        might be. None when the outline is certain (a cut-out with transparency) or there is no mask.

        The mask is one reading of the picture. Where another reading found a soft cast shadow the mask may hold
        shadow, and what hangs on the subject but differs from the backdrop only a little - a white glove in front
        of a white wall - may be subject that the mask lacks (a cast shadow that was recognised as one, with the rim
        it fades out in, is not in doubt). A comparison of outlines must not blame the model for a difference
        that lies inside that margin (silhouette_metrics takes both).
        """
        if self.mask is None or self.mask_source == "alpha":
            return None
        surely, maybe = self.mask, self.maybe
        for mask, info in self.candidates or []:
            if "soft_shadow" in info and mask.shape == self.mask.shape:
                surely = surely & mask
        shadow = self.info.get("_shadow")       # what THIS reading of the picture has found to be the cast shadow
        if maybe is not None and shadow is not None and shadow.shape == maybe.shape:
            maybe = maybe & ~shadow
        possibly = _grow(self.mask, maybe) if maybe is not None and maybe.shape == self.mask.shape else self.mask
        if not (possibly & ~surely).any():
            return None
        return surely, possibly

    def _cropped(self, options: list, model_bbox_grid: list[float], margin: float = 3.0):
        w, h = self.image.size
        g = model_bbox_grid
        x0, y0 = max(0, int((g[0] - margin) / 100 * w)), max(0, int((g[1] - margin) / 100 * h))
        x1, y1 = min(w, math.ceil((g[2] + margin) / 100 * w)), min(h, math.ceil((g[3] + margin) / 100 * h))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        best = None
        for mask, info in options:
            cut = np.zeros_like(mask)
            cut[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
            kept = float(cut.sum()) / max(float(mask.sum()), 1.0)
            box, body = mask_bbox(cut), main_box(cut)
            if box is None or body is None or kept < 0.7:
                continue
            score = box_iou(self._grid(body), g)
            if score >= 0.8 and (best is None or score > best[0]):
                best = (score, cut, dict(info, cropped_to_subject_box=True, kept=round(kept, 2)), box)
        return best


def box_iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _shift_or(m: np.ndarray) -> np.ndarray:
    out = m.copy()
    out[1:] |= m[:-1]
    out[:-1] |= m[1:]
    out[:, 1:] |= m[:, :-1]
    out[:, :-1] |= m[:, 1:]
    return out


def _grow(seed: np.ndarray, into: np.ndarray, side: int = 256) -> np.ndarray:
    """`seed` plus every part of `into` that hangs on it. Worked out on a small copy: this is about regions."""
    h, w = seed.shape
    k = max(1, math.ceil(max(h, w) / side))

    def small(m: np.ndarray) -> np.ndarray:
        pad = np.zeros((math.ceil(h / k) * k, math.ceil(w / k) * k), dtype=bool)
        pad[:h, :w] = m
        return pad.reshape(pad.shape[0] // k, k, pad.shape[1] // k, k).any(axis=(1, 3))

    region, can = small(seed), small(seed | into)
    for _ in range(sum(region.shape)):
        grown = _shift_or(region) & can
        if grown.sum() == region.sum():
            break
        region = grown
    reached = np.repeat(np.repeat(region, k, axis=0), k, axis=1)[:h, :w]
    return seed | (reached & into)


def _dilate(m: np.ndarray, n: int = 1) -> np.ndarray:
    for _ in range(n):
        m = _shift_or(m)
    return m


def _erode(m: np.ndarray, n: int = 1) -> np.ndarray:
    return ~_dilate(~m, n)


def mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask)
    if not len(xs):
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def components(mask: np.ndarray, limit: int = 128) -> list[tuple[int, tuple[int, int, int, int]]]:
    """Connected regions of a mask (8-neighbourhood), found on a reduced copy.

    Returns [(share of the mask in per mille, box in mask pixels)], largest first.
    """
    h, w = mask.shape
    scale = max(1.0, max(h, w) / float(limit))
    sw, sh = max(1, round(w / scale)), max(1, round(h / scale))
    small = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((sw, sh), Image.BOX)) > 48
    seen = np.zeros_like(small)
    found = []
    for y0, x0 in zip(*np.nonzero(small)):
        if seen[y0, x0]:
            continue
        seen[y0, x0] = True
        stack = [(int(y0), int(x0))]
        count, x_lo, x_hi, y_lo, y_hi = 0, sw, -1, sh, -1
        while stack:
            y, x = stack.pop()
            count += 1
            x_lo, x_hi, y_lo, y_hi = min(x_lo, x), max(x_hi, x), min(y_lo, y), max(y_hi, y)
            for ny in range(max(0, y - 1), min(sh, y + 2)):
                for nx in range(max(0, x - 1), min(sw, x + 2)):
                    if small[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
        found.append((count, (int(x_lo * w / sw), int(y_lo * h / sh),
                              min(w, math.ceil((x_hi + 1) * w / sw)), min(h, math.ceil((y_hi + 1) * h / sh)))))
    total = sum(n for n, _ in found) or 1
    found.sort(key=lambda c: -c[0])
    return [(round(1000 * n / total), box) for n, box in found]


def main_box(mask: np.ndarray, share: float = 0.02) -> tuple[int, int, int, int] | None:
    """Box around the substantial parts of a mask: connected regions smaller than `share` of it are left out.

    Small enough to keep a robot's hands (their thin arms may not separate from the background), large enough
    to drop stray specks.
    """
    parts = components(mask)
    if not parts:
        return None
    boxes = [box for n, box in parts if n >= share * 1000] or [parts[0][1]]
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


LUMA_WEIGHT = 0.4  # de-emphasise brightness so soft shadows mostly stay background


def _flood(a: np.ndarray, start: np.ndarray, can: np.ndarray, tau: float) -> np.ndarray:
    """Grow `start` into `can`, stepping only between neighbouring pixels whose colours differ by less than tau."""
    region = start.copy()
    down = np.linalg.norm(a[1:] - a[:-1], axis=2) < tau
    right = np.linalg.norm(a[:, 1:] - a[:, :-1], axis=2) < tau
    h, w = start.shape
    for _ in range(2 * (h + w)):
        new = np.zeros_like(region)
        new[1:] |= region[:-1] & down
        new[:-1] |= region[1:] & down
        new[:, 1:] |= region[:, :-1] & right
        new[:, :-1] |= region[:, 1:] & right
        new &= can & ~region
        if not new.any():
            break
        region |= new
    return region


def _soft_shadow(small: Image.Image, a: np.ndarray, model: np.ndarray, fg: np.ndarray, bg: np.ndarray,
                 resid: float, faint: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray] | None:
    """The cast shadow that hangs on the subject and the rim it fades out in, or None when there is none to be found.

    A shadow on the floor fades into the background, while the subject has an edge. So: walk from the
    background into the foreground, but only between neighbouring pixels that are almost the same. What is
    reached that way is shadow (pass 1, deliberately timid: it only has to find some of it). A shadow is the
    floor's own colour, only darker - one direction in linear RGB - so pass 2 carries on from there across
    steeper gradients too, but only over pixels of exactly that colour. The subject next to the shadow has
    another colour, and where it has the same one it has an edge; either stops the walk.
    """
    luma, floor = a[..., 0] / LUMA_WEIGHT, model[..., 0] / LUMA_WEIGHT
    can = fg & (luma <= floor + 3.0) & (luma >= 0.3 * floor)
    if not can.any():
        return None
    first = _flood(a, bg, can, max(2.0, 1.5 * resid)) & fg
    if first.sum() < max(16, 0.01 * fg.sum()):
        return None
    lin = _linear(np.asarray(small))
    samples = lin[first]
    unclipped = samples[samples.max(axis=1) < 0.92]
    if len(unclipped) >= max(8, 0.3 * len(samples)):
        samples = unclipped
    ray = np.median(samples / np.maximum(np.linalg.norm(samples, axis=1, keepdims=True), 1e-6), axis=0)
    ray = ray / max(float(np.linalg.norm(ray)), 1e-6)
    length = np.linalg.norm(lin, axis=2)
    on_ray = (lin @ ray >= 0.990 * length) & (length > 0.02)          # within about 8 degrees of the shadow's colour
    shadow = first | (_flood(a, first, can & on_ray, max(6.0, 4.0 * resid)) & fg)
    shadow = _dilate(_erode(shadow, 1), 1) & shadow                    # a thin fringe is anti-aliasing, not shadow
    share = float(shadow.sum()) / max(float(fg.sum()), 1.0)
    if share < 0.02 or share > 0.65:
        return None                                                    # nothing worth removing / it would eat the subject
    # The rim: around the shadow the floor is still a little darker than elsewhere - too little to have counted as
    # foreground at all. It is told apart from a pale part of the subject (which differs just as little) by
    # hanging on the shadow and fading; Reference.doubt needs to know.
    rim = np.zeros_like(shadow)
    if faint is not None:
        rim = _flood(a, shadow, faint & (luma <= floor + 3.0), max(3.0, 2.0 * resid)) & ~shadow
    return shadow, rim


def _backdrop(rgb: Image.Image) -> dict:
    """The picture on a small scale and the best plain model of its background: flat, or a gradient down or across."""
    w0, h0 = rgb.size
    scale = 256.0 / max(w0, h0)
    small = rgb.resize((max(8, round(w0 * scale)), max(8, round(h0 * scale))), Image.BILINEAR) if scale < 1 else rgb
    a = np.asarray(small.convert("YCbCr"), dtype=np.float32).copy()
    a[..., 0] *= LUMA_WEIGHT
    h, w = a.shape[:2]
    m = max(2, round(0.03 * min(h, w)))
    border = np.zeros((h, w), dtype=bool)
    border[:m] = border[-m:] = True
    border[:, :m] = border[:, -m:] = True

    flat = np.broadcast_to(np.median(a[border], axis=0), a.shape)
    rows = np.median(np.concatenate([a[:, :m], a[:, -m:]], axis=1), axis=1)
    cols = np.median(np.concatenate([a[:m], a[-m:]], axis=0), axis=0)

    def smooth(v: np.ndarray, k: int) -> np.ndarray:
        k = max(1, k) | 1
        pad = np.pad(v, ((k // 2, k // 2), (0, 0)), mode="edge")
        return np.stack([np.convolve(pad[:, c], np.ones(k) / k, mode="valid") for c in range(v.shape[1])], axis=1)

    models = (
        ("flat", flat),
        ("vertical gradient", np.broadcast_to(smooth(rows, h // 12)[:, None, :], a.shape)),
        ("horizontal gradient", np.broadcast_to(smooth(cols, w // 12)[None, :, :], a.shape)),
    )
    best = None
    for name, model in models:
        dist = np.linalg.norm(a - model, axis=2)
        resid = float(np.percentile(dist[border], 85))
        if best is None or resid < best[1]:
            best = (name, resid, dist, model)
    name, resid, dist, model = best
    return {"small": small, "a": a, "border": border, "name": name, "resid": resid, "dist": dist, "model": model}


def _full(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(size, Image.NEAREST)) > 127


def faint_map(rgb: Image.Image, backdrop: dict | None = None) -> np.ndarray | None:
    """Every pixel that differs from the background at all - also the ones that differ too little to be called
    subject: a pale part in front of a pale backdrop (a white glove on a white wall), the far end of a shadow, a
    vignette. From its colour alone nobody can tell which, so these pixels are where an outline is not certain
    (Reference.doubt). None when the background is too busy to say anything."""
    b = backdrop or _backdrop(rgb)
    if b["resid"] > 13.0:
        return None
    return _full(b["dist"] > max(5.0, b["resid"] * 3.0), rgb.size)


def estimate_mask(rgb: Image.Image, drop_shadows: bool | str = True, backdrop: dict | None = None
                  ) -> tuple[np.ndarray | None, dict]:
    """Segment the subject when the background is (nearly) uniform or a smooth gradient.

    drop_shadows:
      "soft"  finds the cast shadow by the way it fades into the background (see _soft_shadow); the result is
              (None, {...}) when the picture has no such shadow.
      True    treats pixels that have the background's hue but are moderately darker as background. That also
              eats neutral grey subjects.
      False   keeps everything that differs from the background.
    No variant is right for every picture, so callers keep several and let `Reference.reconcile` choose.
    Returns (mask, info); mask is None when the background is too busy to trust. `backdrop` = _backdrop(rgb), for
    callers that ask for several variants of one picture.
    """
    b = backdrop or _backdrop(rgb)
    small, a, border, name, resid, dist, model = (b[k] for k in ("small", "a", "border", "name", "resid", "dist", "model"))
    h, w = a.shape[:2]
    if resid > 13.0:
        return None, {"reason": "background is not uniform", "residual": round(resid, 1)}
    fg = dist > max(15.0, resid * 3.0)
    soft = drop_shadows == "soft"
    if drop_shadows and not soft:
        chroma = np.hypot(a[..., 1] - model[..., 1], a[..., 2] - model[..., 2])
        bg_luma = model[..., 0] / LUMA_WEIGHT
        darker = bg_luma - a[..., 0] / LUMA_WEIGHT
        fg &= ~((chroma < 6.5) & (darker > 0) & (darker < 0.55 * bg_luma))

    def outside(fg: np.ndarray) -> np.ndarray:
        bg = border & ~fg
        for _ in range(h + w):
            grown = _shift_or(bg) & ~fg
            if grown.sum() == bg.sum():
                break
            bg = grown
        return bg

    bg = outside(fg)
    shadow_share = explained = None
    if soft:
        found = _soft_shadow(small, a, model, fg, bg, resid, (dist > max(5.0, resid * 3.0)) & ~fg)
        if found is None:
            return None, {"reason": "no soft cast shadow found"}
        shadow, rim = found
        shadow_share = round(float(shadow.sum()) / max(float(fg.sum()), 1.0), 3)
        explained = shadow | rim
        bg = outside(fg & ~shadow)
    mask = _dilate(_erode(~bg))
    coverage = float(mask.mean())
    edge = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    touching = float(edge.mean())
    if coverage < 0.012 or coverage > 0.85 or touching > 0.4:
        return None, {"reason": "no clear subject/background split", "coverage": round(coverage, 3),
                      "border_contact": round(touching, 3)}
    info = {"background": name, "residual": round(resid, 1), "coverage": round(coverage, 3),
            "shadows_dropped": bool(drop_shadows)}
    if shadow_share is not None:
        info["soft_shadow"] = shadow_share
        info["_shadow"] = _full(_dilate(explained), rgb.size)      # for Reference.doubt, not for display
    return _full(mask, rgb.size), info


def load_reference(src: bytes | str, max_side: int = 1024) -> Reference:
    """Open the user's image, fix orientation, flatten transparency and find the subject."""
    img = Image.open(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src)
    img.load()
    img = ImageOps.exif_transpose(img)
    if img.mode in ("P", "LA", "PA") or (img.mode == "RGB" and "transparency" in img.info):
        img = img.convert("RGBA")
    alpha = None
    if img.mode == "RGBA":
        ch = np.asarray(img.getchannel("A"))
        if float((ch < 250).mean()) > 0.02:
            alpha = img.getchannel("A")
        flat = Image.new("RGBA", img.size, (255, 255, 255, 255))
        flat.alpha_composite(img)
        rgb = flat.convert("RGB")
    else:
        rgb = img.convert("RGB")
    if max(rgb.size) > max_side:
        ratio = max_side / max(rgb.size)
        new = (max(1, round(rgb.size[0] * ratio)), max(1, round(rgb.size[1] * ratio)))
        rgb = rgb.resize(new, Image.LANCZOS)
        if alpha is not None:
            alpha = alpha.resize(new, Image.BILINEAR)
    candidates = maybe = None
    if alpha is not None:
        mask = np.asarray(alpha) > 127
        source, info = "alpha", {"coverage": round(float(mask.mean()), 3)}
        if mask.mean() < 0.01:
            mask, source = None, None
    else:
        # no single way of telling subject from shadow is right for every picture: keep the variants and let
        # reconcile() choose once the model has said where the subject is. The first one is used until then.
        backdrop = _backdrop(rgb)
        found = [c for c in (estimate_mask(rgb, kind, backdrop) for kind in ("soft", True, False)) if c[0] is not None]
        mask, info = found[0] if found else estimate_mask(rgb, True, backdrop)
        candidates = found or None
        source = "background" if mask is not None else None
        maybe = faint_map(rgb, backdrop) if mask is not None else None
    bbox = mask_bbox(mask) if mask is not None else None
    return Reference(rgb, mask, source, bbox, info, candidates, maybe=maybe)


def grid_overlay(img: Image.Image, divisions: int = 10) -> Image.Image:
    """The image with a labelled measurement grid: coordinates 0-100 from the top-left corner."""
    w, h = img.size
    ml, mt, mr, mb = 40, 28, 14, 14
    canvas = Image.new("RGBA", (w + ml + mr, h + mt + mb), (22, 24, 30, 255))
    canvas.paste(img.convert("RGB"), (ml, mt))
    ov = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    f = font(14)
    for i in range(divisions + 1):
        t = i / divisions
        x = ml + round(t * (w - 1))
        y = mt + round(t * (h - 1))
        major = i % 5 == 0
        dark, light = (0, 0, 0, 85 if major else 45), (255, 255, 255, 175 if major else 100)
        d.line([(x + 1, mt), (x + 1, mt + h - 1)], fill=dark)
        d.line([(x, mt), (x, mt + h - 1)], fill=light)
        d.line([(ml, y + 1), (ml + w - 1, y + 1)], fill=dark)
        d.line([(ml, y), (ml + w - 1, y)], fill=light)
        label = str(round(t * 100))
        d.text((x, mt - 5), label, fill=(236, 239, 246, 255), font=f, anchor="mb")
        d.text((ml - 7, y), label, fill=(236, 239, 246, 255), font=f, anchor="rm")
    d.text((ml - 7, mt - 5), "x>", fill=(150, 200, 255, 255), font=font(12), anchor="rb")
    return Image.alpha_composite(canvas, ov).convert("RGB")


def to_data_url(img: Image.Image, quality: int = 90) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality, subsampling=0, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def image_bytes(img: Image.Image, fmt: str = "PNG", quality: int = 90) -> bytes:
    buf = io.BytesIO()
    if fmt.upper() in ("JPG", "JPEG"):
        img.convert("RGB").save(buf, "JPEG", quality=quality, subsampling=0)
    else:
        img.save(buf, fmt)
    return buf.getvalue()


# --------------------------------------------------------------------------- projection & drawing

def project(matrix: list[list[float]], p, size: int) -> tuple[float, float, float]:
    """World point -> (pixel x, pixel y, clip w) using a world->clip matrix."""
    x, y, z = float(p[0]), float(p[1]), float(p[2])
    cx = matrix[0][0] * x + matrix[0][1] * y + matrix[0][2] * z + matrix[0][3]
    cy = matrix[1][0] * x + matrix[1][1] * y + matrix[1][2] * z + matrix[1][3]
    cw = matrix[3][0] * x + matrix[3][1] * y + matrix[3][2] * z + matrix[3][3]
    if abs(cw) < 1e-12:
        return 0.0, 0.0, 0.0
    return (cx / cw + 1) / 2 * size, (1 - cy / cw) / 2 * size, cw


def nice_step(span: float, target: int = 6) -> float:
    if span <= 0:
        return 1.0
    raw = span / target
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag


def _fmt_tick(v: float, step: float) -> str:
    digits = max(0, -int(math.floor(math.log10(step) + 1e-9))) if step < 1 else 0
    s = f"{v:.{digits}f}"
    return "0" if float(s) == 0 else s


def _dashed(d: ImageDraw.ImageDraw, p0, p1, fill, dash: int = 6, gap: int = 4, width: int = 1) -> None:
    x0, y0, x1, y1 = p0[0], p0[1], p1[0], p1[1]
    length = math.hypot(x1 - x0, y1 - y0)
    if length < 1:
        return
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    t = 0.0
    while t < length:
        e = min(t + dash, length)
        d.line([(x0 + ux * t, y0 + uy * t), (x0 + ux * e, y0 + uy * e)], fill=fill, width=width)
        t += dash + gap


def _ortho_layer(view: dict, bounds: dict, size: int) -> tuple[Image.Image, Image.Image, str]:
    """Graph-paper background and ruler labels for an orthographic view. Returns (under, over, axes text)."""
    under = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    over = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    du, do = ImageDraw.Draw(under), ImageDraw.Draw(over)
    right, up = view["right"], view["up"]
    hi = max(range(3), key=lambda i: abs(right[i]))
    vi = max(range(3), key=lambda i: abs(up[i]))
    center = list(bounds["center"])
    span = float(view.get("ortho_scale") or max(bounds["size"]) or 1.0)
    step = nice_step(span, 7)
    f = font(11)
    m = view["matrix"]
    lo_h, hi_h = center[hi] - span / 2, center[hi] + span / 2
    lo_v, hi_v = center[vi] - span / 2, center[vi] + span / 2
    strip = 15
    do.rectangle([0, size - strip, size, size], fill=(255, 255, 255, 215))
    do.rectangle([0, 0, 30, size - strip], fill=(255, 255, 255, 215))
    k = math.ceil(lo_h / step)
    while k * step <= hi_h + 1e-9:
        v = k * step
        p = center.copy()
        p[hi] = v
        x, _, _ = project(m, p, size)
        if 30 <= x <= size - 2:
            zero = abs(v) < step * 1e-6
            if zero:
                _dashed(du, (x, 0), (x, size - strip), CENTER + (190,), width=1)
            else:
                du.line([(x, 0), (x, size - strip)], fill=GRID + (255,))
            do.line([(x, size - strip), (x, size - strip + 3)], fill=MUTED + (255,))
            if 42 <= x <= size - 14:
                do.text((x, size - 1), _fmt_tick(v, step), fill=(CENTER if zero else INK) + (255,), font=f, anchor="mb")
        k += 1
    k = math.ceil(lo_v / step)
    while k * step <= hi_v + 1e-9:
        v = k * step
        p = center.copy()
        p[vi] = v
        _, y, _ = project(m, p, size)
        if 2 <= y <= size - strip:
            zero = abs(v) < step * 1e-6
            is_ground = zero and vi == 2
            if is_ground:
                du.line([(30, y), (size, y)], fill=GROUND + (255,), width=2)
            elif zero:
                _dashed(du, (30, y), (size, y), CENTER + (190,), width=1)
            else:
                du.line([(30, y), (size, y)], fill=GRID + (255,))
            do.line([(27, y), (30, y)], fill=MUTED + (255,))
            do.text((26, y), _fmt_tick(v, step), fill=(GROUND if is_ground else (CENTER if zero else INK)) + (255,),
                    font=f, anchor="rm")
        k += 1
    names = "XYZ"
    hs = "" if right[hi] > 0 else "-"
    vs = "" if up[vi] > 0 else "-"
    return under, over, f"right = {hs}{names[hi]}, up = {vs}{names[vi]} (metres)"


def _persp_layer(view: dict, bounds: dict, size: int) -> Image.Image:
    """Ground-plane grid (z=0) for a perspective view, drawn underneath the model."""
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    m = view["matrix"]
    cx, cy = bounds["center"][0], bounds["center"][1]
    reach = max(bounds["size"][0], bounds["size"][1], bounds["size"][2] * 0.6, 1e-6)
    step = nice_step(reach * 1.2, 5)
    n = max(3, math.ceil(reach * 1.5 / step))
    ox, oy = round(cx / step) * step, round(cy / step) * step

    def polyline(pts, fill, width=1):
        prev = None
        for p in pts:
            x, y, w = project(m, p, size)
            cur = (x, y) if w > 1e-6 and -size <= x <= 2 * size and -size <= y <= 2 * size else None
            if prev and cur:
                d.line([prev, cur], fill=fill, width=width)
            prev = cur

    for i in range(-n, n + 1):
        gx, gy = ox + i * step, oy + i * step
        seg = [j / 20 for j in range(21)]
        lo, hi_ = -n * step, n * step
        cx_axis, cy_axis = abs(gx) < step * 1e-6, abs(gy) < step * 1e-6
        polyline([(gx, oy + lo + (hi_ - lo) * t, 0.0) for t in seg],
                 AXIS_COLORS[1] + (150,) if cx_axis else GRID + (255,), 2 if cx_axis else 1)
        polyline([(ox + lo + (hi_ - lo) * t, gy, 0.0) for t in seg],
                 AXIS_COLORS[0] + (150,) if cy_axis else GRID + (255,), 2 if cy_axis else 1)
    return layer


def _gizmo(d: ImageDraw.ImageDraw, view: dict, origin: tuple[float, float], length: float = 24.0) -> None:
    right, up = view["right"], view["up"]
    arrows = []
    for i, name in enumerate("XYZ"):
        dx, dy = right[i] * length, -up[i] * length
        arrows.append((math.hypot(dx, dy), i, name, dx, dy))
    for mag, i, name, dx, dy in sorted(arrows):
        col = AXIS_COLORS[i] + (255,)
        if mag < 4:
            d.ellipse([origin[0] - 3, origin[1] - 3, origin[0] + 3, origin[1] + 3], fill=col)
            continue
        end = (origin[0] + dx, origin[1] + dy)
        d.line([origin, end], fill=col, width=2)
        d.text((end[0] + dx / mag * 7, end[1] + dy / mag * 7), name, fill=col, font=font(12), anchor="mm")


def _screen_half(view: dict, o: dict, size: int) -> float:
    """Half of the smaller on-screen dimension of an object's bounding box, in pixels."""
    mn, mx = o.get("min"), o.get("max")
    if not mn or not mx:
        return 1e9
    xs, ys = [], []
    for cx in (mn[0], mx[0]):
        for cy in (mn[1], mx[1]):
            for cz in (mn[2], mx[2]):
                px, py, pw = project(view["matrix"], (cx, cy, cz), size)
                if pw > 1e-6:
                    xs.append(px)
                    ys.append(py)
    if not xs:
        return 1e9
    return min(max(xs) - min(xs), max(ys) - min(ys)) / 2


def _markers(d: ImageDraw.ImageDraw, view: dict, objects: list[dict], size: int, limit: int = 18) -> None:
    """Numbered part markers.  A marker sits on its part when the part is big enough to carry it;
    small parts (eyes, buttons, knobs) get the marker beside them with a leader line, so they stay visible."""
    f = font(11)
    chosen = sorted(objects, key=lambda o: -max(o["size"]))[:limit]
    items = []
    for o in sorted(chosen, key=lambda o: o.get("id", 0)):
        x, y, w = project(view["matrix"], o["center"], size)
        if w > 1e-6:
            items.append((o, x, y, _screen_half(view, o, size)))
    if not items:
        return
    mid_x = sum(i[1] for i in items) / len(items)
    mid_y = sum(i[2] for i in items) / len(items)
    small = [(x, y) for _o, x, y, half in items if half < 15]
    placed: list[tuple[float, float]] = []

    def inside(px: float, py: float) -> bool:
        return 12 <= px <= size - 12 and 12 <= py <= size - 26

    for o, x, y, half in items:
        label = str(o.get("id", "?"))
        r = 8 if len(label) < 2 else 10
        leader = False
        if half >= 15:
            px, py = min(max(x, 12), size - 12), min(max(y, 12), size - 26)
            for _ in range(6):
                if all(math.hypot(px - qx, py - qy) >= 17 for qx, qy in placed):
                    break
                py = min(py + 17, size - 26)
                px = min(px + 6, size - 12)
        else:
            leader = True
            away = math.atan2(y - mid_y, x - mid_x) if math.hypot(x - mid_x, y - mid_y) > 1.0 else -math.pi / 4
            reach = max(half, 3.0) + r + 9
            px = py = None
            for extra in (0.0, 10.0, 22.0):
                for turn in (0, 45, -45, 90, -90, 135, -135, 180):
                    a = away + math.radians(turn)
                    qx, qy = x + math.cos(a) * (reach + extra), y + math.sin(a) * (reach + extra)
                    if (inside(qx, qy) and all(math.hypot(qx - sx, qy - sy) >= 2 * r + 3 for sx, sy in placed)
                            and all(math.hypot(qx - sx, qy - sy) >= r + 5 for sx, sy in small if (sx, sy) != (x, y))):
                        px, py = qx, qy
                        break
                if px is not None:
                    break
            if px is None:
                px, py = min(max(x + reach * 0.7, 12), size - 12), min(max(y - reach * 0.7, 12), size - 26)
        placed.append((px, py))
        if leader:
            dist = math.hypot(x - px, y - py)
            if dist > r + 2:
                ux, uy = (x - px) / dist, (y - py) / dist
                stop = max(dist - max(half * 0.7, 2.5), r + 1)
                a0, a1 = (px + ux * r, py + uy * r), (px + ux * stop, py + uy * stop)
                d.line([a0, a1], fill=(28, 32, 44, 235), width=3)
                d.line([a0, a1], fill=(255, 255, 255, 255), width=1)
        d.ellipse([px - r, py - r, px + r, py + r], fill=(28, 32, 44, 225), outline=(255, 255, 255, 255))
        d.text((px, py), label, fill=(255, 255, 255, 255), font=f, anchor="mm")


def render_tile(view: dict, bounds: dict, objects: list[dict], size: int, annotate: bool = True,
                markers: bool = True, outline: np.ndarray | None = None) -> tuple[Image.Image, np.ndarray, str]:
    """Composite one rendered view onto an annotated background. Returns (tile RGB, alpha mask, axes text)."""
    render = Image.open(view["file"]).convert("RGBA")
    if render.size != (size, size):
        render = render.resize((size, size), Image.LANCZOS)
    alpha = np.asarray(render.getchannel("A")) > 96
    tile = Image.new("RGBA", (size, size), TILE_BG + (255,))
    axes = ""
    over = None
    if annotate:
        if view["kind"] == "ortho":
            under, over, axes = _ortho_layer(view, bounds, size)
            tile.alpha_composite(under)
        else:
            tile.alpha_composite(_persp_layer(view, bounds, size))
    tile.alpha_composite(render)
    if outline is not None and outline.shape == (size, size):
        arr = np.zeros((size, size, 4), dtype=np.uint8)
        arr[outline] = OUTLINE + (235,)
        tile.alpha_composite(Image.fromarray(arr, "RGBA"))
    top = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    if over is not None:
        top.alpha_composite(over)
    d = ImageDraw.Draw(top)
    if annotate and markers and objects:
        _markers(d, view, objects, size)
    if annotate:
        _gizmo(d, view, (size - 40, 40) if view["kind"] == "ortho" else (40, size - 40))
    tile.alpha_composite(top)
    return tile.convert("RGB"), alpha, axes


def reference_tile(ref: Reference, size: int, bbox_grid: list[float] | None = None) -> Image.Image:
    """The reference cropped to its subject (when known) and letterboxed into a square tile."""
    img = ref.image
    w, h = img.size
    box = ref.bbox if ref.trusted or not bbox_grid else None     # an untrusted mask must not choose the crop
    if box is None and bbox_grid:
        box = (int(bbox_grid[0] / 100 * w), int(bbox_grid[1] / 100 * h), int(bbox_grid[2] / 100 * w), int(bbox_grid[3] / 100 * h))
    if box is not None:
        pad = 0.07 * max(box[2] - box[0], box[3] - box[1])
        crop = (max(0, int(box[0] - pad)), max(0, int(box[1] - pad)), min(w, int(box[2] + pad)), min(h, int(box[3] + pad)))
        if crop[2] - crop[0] > 8 and crop[3] - crop[1] > 8:
            img = img.crop(crop)
    tile = Image.new("RGB", (size, size), TILE_BG)
    fit = ImageOps.contain(img, (size, size), Image.LANCZOS)
    tile.paste(fit, ((size - fit.size[0]) // 2, (size - fit.size[1]) // 2))
    return tile


# --------------------------------------------------------------------------- silhouettes

def _normalize(mask: np.ndarray, by_width: bool, canvas: int) -> np.ndarray | None:
    box = mask_bbox(mask)
    if box is None:
        return None
    crop = mask[box[1]:box[3], box[0]:box[2]]
    ch, cw = crop.shape
    scale = (canvas * 0.9) / (cw if by_width else ch)
    nw, nh = max(1, round(cw * scale)), max(1, round(ch * scale))
    limit = canvas * 3
    if nw > limit or nh > limit:
        s = limit / max(nw, nh)
        nw, nh = max(1, round(nw * s)), max(1, round(nh * s))
    img = Image.fromarray(crop.astype(np.uint8) * 255).resize((nw, nh), Image.BILINEAR)
    out = np.zeros((canvas * 3, canvas * 3), dtype=bool)
    x0 = (out.shape[1] - nw) // 2
    y0 = out.shape[0] - nh
    out[y0:y0 + nh, x0:x0 + nw] = np.asarray(img) > 127
    return out


SLICES = 40                 # the two outlines are compared in this many slices, from the top of the subject to its bottom
UNSURE_TOP = 0.04           # the subject may begin this much of its height above the mask: no comparison by height
NEARBY = 0.08               # a wide part this close above or below a stretch that is too narrow is named with it
EXPLAINED = 0.5             # at most this share of a difference is left where a displacement explains it ...
ONE_SIDED = 0.8             # ... and at least this share is left in the opposite direction
_BANDS = ("top", "upper-middle", "middle", "lower-middle", "bottom")


def _widths(mask: np.ndarray, box: tuple[int, int, int, int], n: int) -> list[float]:
    """The mean width of a mask in n slices of its box, top to bottom, as a fraction of the box's height."""
    x0, y0, x1, y1 = box
    h = y1 - y0
    out = []
    for i in range(n):
        rows = mask[y0 + h * i // n: y0 + max(h * (i + 1) // n, h * i // n + 1), x0:x1]
        out.append(float(rows.sum(axis=1).mean()) / h)
    return out


def silhouette_metrics(ref_mask: np.ndarray, model_alpha: np.ndarray, canvas: int = 128,
                       doubt: tuple[np.ndarray, np.ndarray] | None = None) -> dict | None:
    """Compare two silhouettes after normalising scale (bottom-centre aligned).

    Only meaningful when the model is viewed from roughly the reference's camera angle.
    "bands" are five coarse widths (for display), "profile" the widths in SLICES slices from top to bottom - what
    silhouette_findings() reads - and "frame" the model's box in its picture plus that picture's size, so that a
    height of the outline can be traced back to the parts of the model (place_findings).

    `doubt` = Reference.doubt(): where the reference's outline is not certain the profile also carries the least
    and the most that the subject can be wide ("surely", "possibly"), and "unsure" says by how much of its height
    the subject might reach beyond the top and the bottom of the mask.
    """
    rb, mb = mask_bbox(ref_mask), mask_bbox(model_alpha)
    if rb is None or mb is None:
        return None
    rw, rh = rb[2] - rb[0], rb[3] - rb[1]
    mw, mh = mb[2] - mb[0], mb[3] - mb[1]
    if min(rw, rh, mw, mh) < 4:
        return None
    by_width = rw > rh * 1.15
    a, b = _normalize(ref_mask, by_width, canvas), _normalize(model_alpha, by_width, canvas)
    if a is None or b is None:
        return None
    union = float((a | b).sum())
    iou = float((a & b).sum()) / union if union else 0.0
    ref_aspect, model_aspect = rw / rh, mw / mh
    bands = [{"band": name, "reference": round(r, 3), "model": round(m, 3)}
             for name, r, m in zip(_BANDS, _widths(ref_mask, rb, 5), _widths(model_alpha, mb, 5))]
    profile = {"reference": [round(v, 3) for v in _widths(ref_mask, rb, SLICES)],
               "model": [round(v, 3) for v in _widths(model_alpha, mb, SLICES)]}
    out = {"iou": round(iou, 3), "ref_aspect": round(ref_aspect, 3), "model_aspect": round(model_aspect, 3),
           "bands": bands, "profile": profile,
           "frame": [int(v) for v in mb] + [int(model_alpha.shape[1]), int(model_alpha.shape[0])]}
    if doubt is not None and doubt[0].shape == ref_mask.shape == doubt[1].shape:
        surely, possibly = doubt
        rows = (0, rb[1], ref_mask.shape[1], rb[3])                   # the same slices, the whole width of the picture
        low = [round(min(v, r), 3) for v, r in zip(_widths(surely & ref_mask, rows, SLICES), profile["reference"])]
        high = [round(max(v, r), 3) for v, r in zip(_widths(possibly | ref_mask, rows, SLICES), profile["reference"])]
        if low != profile["reference"] or high != profile["reference"]:
            profile["surely"], profile["possibly"] = low, high
        # a row counts as "the subject might be here" when it holds more than a speck
        wide = np.flatnonzero((possibly | ref_mask).sum(axis=1) >= max(3.0, 0.03 * rh))
        if len(wide):
            above, below = max(0, rb[1] - int(wide[0])) / rh, max(0, int(wide[-1]) + 1 - rb[3]) / rh
            if above >= 0.01 or below >= 0.01:
                out["unsure"] = {"above": round(above, 3), "below": round(below, 3)}
    return out


def _band_findings(m: dict) -> list[dict]:
    """The coarse comparison, for measurements that carry no profile: bands whose width is clearly off."""
    found = []
    for b in m.get("bands") or []:
        r, mo = b["reference"], b["model"]
        if r < 0.04 and mo < 0.04:
            continue
        d = (mo - r) / max(r, 0.04)
        if abs(d) > 0.25 and abs(mo - r) > 0.05:
            way = "wider" if d > 0 else "narrower"
            found.append({"key": f"{b['band']}:{way}", "gap": round(abs(mo - r), 3), "kind": "band", "way": way,
                          "text": f"{b['band']} is {way} than the reference ({mo:.2f} vs {r:.2f} of the height)"})
    return found


def _runs(ref: list[float], mod: list[float], unit: float, low: list[float] | None = None,
          high: list[float] | None = None) -> list[dict]:
    """Stretches of the height over which the model's outline is clearly wider or narrower than the reference's.

    A slice counts when the difference is at least 5% of the subject's longer side and an eighth of the width
    there; a stretch when it is long enough and big enough to be a part in the wrong size or place and not the
    lighting, a rounded edge or the two cameras. The outermost slices are left out: both outlines are scaled to
    end there, so they say nothing. Where the reference's own width is not certain (`low`, `high`: the least and
    the most it can be) the model is only wider when it is wider than the most, narrower when narrower than the
    least.
    """
    n = len(ref)
    edge = max(1, n // 20)
    low, high = low or ref, high or ref
    d = [max(0.0, b - high[i]) if b > a else min(0.0, b - low[i]) for i, (a, b) in enumerate(zip(ref, mod))]

    def counts(i: int) -> bool:
        return edge <= i < n - edge and abs(d[i]) >= 0.05 * unit and abs(d[i]) >= 0.12 * max(ref[i], mod[i])

    runs, i = [], 0
    while i < n:
        if not counts(i):
            i += 1
            continue
        j = i
        while j + 1 < n and counts(j + 1) and (d[j + 1] > 0) == (d[i] > 0):
            j += 1
        size = [abs(v) for v in d[i:j + 1]]
        length, peak, mean = (j - i + 1) / n, max(size), sum(size) / len(size)
        if (length >= 0.074 and peak >= 0.10 * unit) or (length >= 0.099 and mean >= 0.07 * unit) \
                or (length >= 0.049 and peak >= 0.18 * unit):
            runs.append({"first": i, "last": j, "sign": 1 if d[i] > 0 else -1, "gap": mean,
                         "reference": sum(ref[i:j + 1]) / (j - i + 1), "model": sum(mod[i:j + 1]) / (j - i + 1)})
        i = j + 1
    return runs


def _shift(ref: list[float], mod: list[float], upper: dict, lower: dict) -> int:
    """Two neighbouring stretches, one wider and one narrower, usually are ONE fact: something wide sits higher or
    lower in the model than in the reference. Returns by how many slices (positive = lower), or 0 if moving the
    model's outline up or down does not explain the two."""
    n = len(ref)
    lo, hi = max(0, upper["first"] - 3), min(n - 1, lower["last"] + 3)

    def error(s: int) -> float:
        return sum((mod[min(n - 1, max(0, i + s))] - ref[i]) ** 2 for i in range(lo, hi + 1))

    reach = max(2, round(0.15 * n))
    best = min((s for s in range(-reach, reach + 1) if s), key=error)
    # wider above and narrower below = the wide part is too high: the model shows at row i - k what the
    # reference shows at row i, so the best displacement must be negative - anything else is a coincidence
    upwards = upper["sign"] > 0
    if error(0) > 0 and error(best) <= 0.4 * error(0) and (best < 0) == upwards:
        return best
    return 0


def _rest(mod: list[float], low: list[float], high: list[float], run: dict, s: int) -> float | None:
    """How much of a stretch's difference is left when the model's outline is held against the reference's outline
    `s` slices further down (1.0 = as much as where it is). The outline is taken from |s| slices before the place
    where the two part: an end of a part that is merely somewhere else looks the same on both of its sides -
    without that, the flank of a part the model does not have at all would pass for one. None: beyond the subject.
    """
    a, b = run["first"], run["last"]
    if a - abs(s) < 0 or b + abs(s) >= len(mod):
        return None
    here = sum(max(0.0, mod[i] - high[i], low[i] - mod[i]) for i in range(a, b + 1))
    there = sum(max(0.0, mod[i] - high[i + s], low[i + s] - mod[i]) for i in range(min(a, a - s), max(b, b - s) + 1))
    return there / here if here > 0 else None


def _slide(mod: list[float], low: list[float], high: list[float], run: dict) -> int:
    """A stretch in which the model is wider or narrower is often not a part of the wrong WIDTH but the END of a
    wide part in the wrong PLACE: then the model's outline in the stretch is the reference's outline of a little
    further up or down. Returns by how many slices further down the reference has it (negative: further up), or 0
    when it has not.

    It must be so in ONE direction only: an outline that is found both above and below is a part that is missing
    or too thin, and the widths at that height are the fact to report.
    """
    n = len(mod)
    a, b = run["first"], run["last"]
    rests = {}
    for k in range(1, min(max(2, round(0.15 * n)), b - a + 2) + 1):
        for s in (k, -k):
            rest = _rest(mod, low, high, run, s)
            if rest is not None:
                rests[s] = rest
    if not rests or min(rests.values()) > EXPLAINED:
        return 0
    s = min((s for s, rest in rests.items() if rest <= min(EXPLAINED, min(rests.values()) + 0.1)), key=abs)
    return s if rests.get(-s, 9.9) >= ONE_SIDED else 0


def _allowing(mod: list[float], low: list[float], high: list[float], run: dict, unit: float) -> dict:
    """The widths of a stretch that are SURELY different. The two outlines are not aligned better than one slice,
    and next to a wide part one slice makes a large difference in width that is none: a model that scaled its
    part by such numbers would overshoot. So every slice may also be held against the reference one slice
    further - all of them in the same direction - and only what is left counts.

    {"model", "reference"}: the mean widths over the slices where a difference is left; {"slide": +1 | -1}: hardly
    any is left - in that direction only - so the stretch is the reference's outline of one slice further down
    (up); {}: the allowance changes nothing, or cannot be made.
    """
    n = len(mod)
    a, b = run["first"], run["last"]
    wider = run["sign"] > 0
    whole = run["gap"] * (b - a + 1)
    tried = {}
    for s in (1, -1):
        if a + min(s, 0) < 0 or b + max(s, 0) >= n:
            continue
        bound = [max(high[i], high[i + s]) if wider else min(low[i], low[i + s]) for i in range(a, b + 1)]
        over = [mod[a + k] - v if wider else v - mod[a + k] for k, v in enumerate(bound)]
        sure = [k for k, v in enumerate(over) if v >= 0.03 * unit]
        tried[s] = (sum(over[k] for k in sure), sure, bound)
    if not tried or whole <= 0:
        return {}
    s = min(tried, key=lambda s: (tried[s][0], -s))
    left, sure, bound = tried[s]
    other = tried[-s][0] if -s in tried else whole
    if left <= EXPLAINED * whole and other >= ONE_SIDED * whole:
        return {"slide": s}
    if not sure or left >= 0.9 * whole:
        return {}
    return {"model": sum(mod[a + k] for k in sure) / len(sure), "reference": sum(bound[k] for k in sure) / len(sure)}


def silhouette_findings(m: dict | None) -> list[dict]:
    """Where the model's outline differs from the reference's: [{"key", "gap", "kind", "way", "text", ...}].

    kind "width": between "top" and "bottom" (fractions of the height, measured from the top) the model is "wider"
    or "narrower"; with "reach" ("up" / "down") and "by" it is the end of a wide part that is in the wrong place -
    for "wider" the part reaches that far too much, for "narrower" the part next to the stretch has to reach that
    far further. kind "shift": what is wide there sits "higher" or "lower" in the model, by "by" of the height.
    The key names the fifth of the height and the direction, so that it stays the same from step to step.
    """
    if not m:
        return []
    profile = m.get("profile") or {}
    ref, mod = profile.get("reference") or [], profile.get("model") or []
    if not ref or len(ref) != len(mod):
        return _band_findings(m)
    n = len(ref)
    if (m.get("unsure") or {}).get("above", 0.0) > UNSURE_TOP:
        return []                  # where the subject begins is not known, so no height of it can be compared
    unit = max(1.0, float(m.get("ref_aspect") or 1.0))
    low, high = profile.get("surely"), profile.get("possibly")
    low, high = low if low and len(low) == n else ref, high if high and len(high) == n else ref
    runs = _runs(ref, mod, unit, low, high)
    found, i = [], 0
    while i < len(runs):
        a = runs[i]
        b = runs[i + 1] if i + 1 < len(runs) else None
        moved = _shift(ref, mod, a, b) if b and b["sign"] != a["sign"] and b["first"] - a["last"] <= 3 else 0
        if moved:
            top, bottom = a["first"] / n, (b["last"] + 1) / n
            found.append({"kind": "shift", "way": "higher" if moved < 0 else "lower", "top": top, "bottom": bottom,
                          "by": abs(moved) / n, "gap": abs(moved) / n})
            i += 2
            continue
        f = {"kind": "width", "way": "wider" if a["sign"] > 0 else "narrower", "top": a["first"] / n,
             "bottom": (a["last"] + 1) / n, "gap": round(a["gap"], 3), "reference": round(a["reference"], 3),
             "model": round(a["model"], 3)}
        slices = _slide(mod, low, high, a)
        sure = {} if slices else _allowing(mod, low, high, a, unit)
        slices = slices or sure.get("slide", 0)
        if slices:
            # the end of a wide part in the wrong place: no widths, they would be taken for a scale. Its size is
            # the distance, as for a part that sits too high: that is what gets smaller when the model corrects it
            f["reach"], f["by"] = "up" if (slices > 0) == (a["sign"] > 0) else "down", abs(slices) / n
            f["gap"] = f["by"]
        elif sure:
            f["model"], f["reference"] = round(sure["model"], 3), round(sure["reference"], 3)
            f["gap"] = round(abs(sure["model"] - sure["reference"]), 3)
        found.append(f)
        i += 1
    keyed: dict[str, dict] = {}
    for f in found:
        band = _BANDS[min(len(_BANDS) - 1, int((f["top"] + f["bottom"]) / 2 * len(_BANDS)))]
        f["key"] = f"{band}:{f['way']}"
        f["text"] = _finding_text(f)
        if f["key"] not in keyed or f["gap"] > keyed[f["key"]]["gap"]:
            keyed[f["key"]] = f
    return sorted(keyed.values(), key=lambda f: f["top"])


def _finding_text(f: dict) -> str:
    where = f"{f['top'] * 100:.0f}-{f['bottom'] * 100:.0f}% from the top"
    z = f.get("z")
    if z:
        where += f" (about z {z[0]:.2f} to {z[1]:.2f})"
    if f["kind"] == "shift":
        metres = f", {f['metres']:.2f} m," if f.get("metres") else ""
        text = (f"{where}: what is wide there sits about {f['by'] * 100:.0f}% of the height{metres} "
                f"{f['way'].upper()} in your model than in the reference")
    elif f.get("reach"):
        # not the width of what is there but where a wide part ends
        metres = f", {f['metres']:.2f} m," if f.get("metres") else ""
        by, way = f"about {f['by'] * 100:.0f}% of the height{metres}", f["reach"].upper()
        text = f"{where}: your model is {f['way'].upper()} than the reference there - "
        text += (f"what is wide there reaches {by} too far {way}" if f["way"] == "wider" else
                 f"what is wide just {'above' if way == 'DOWN' else 'below'} it has to reach {by} further {way}")
    else:
        text = (f"{where}: your model is {f['way'].upper()} than the reference there "
                f"({f['model']:.2f} vs {f['reference']:.2f} of the height)")
    parts = f.get("parts") or []
    if parts:
        text += ". Parts at that height: " + ", ".join(f"{name} (z {lo:.2f}-{hi:.2f})" for name, lo, hi in parts)
    for name, lo, hi, side in f.get("beside") or []:
        text += f". A wide part just {side} it: {name} (z {lo:.2f}-{hi:.2f})"
    return text


def place_findings(findings: list[dict], objects: list[dict], view: dict | None, m: dict | None,
                   limit: int = 5) -> list[dict]:
    """Say where in the MODEL each outline finding is: the world heights of its stretch and the parts found there.

    `view` is the MATCHED render (its world->clip matrix), `m` the measurement the findings came from. A stretch of
    the outline is a range of picture rows; the parts whose boxes fall on those rows are the ones to look at, the
    widest first. Where the model is too narrow, a wide part that sits just above or below the stretch is named as
    well ("beside"): it is usually the one that has to move. "objects" lists all of them - what progress.Tracker
    needs to tell a difference the model worked on from one it never touched. From a camera that looks steeply
    down a picture row is not a height: no answer.
    """
    frame = (m or {}).get("frame")
    if not findings or not view or not view.get("matrix") or not frame or abs(float(view.get("el") or 0.0)) > 40.0:
        return findings
    y0, size = frame[1], frame[4]
    height = float(frame[3] - y0)
    boxes = [o for o in objects if o.get("min") and o.get("max")]
    if height < 4 or not boxes:
        return findings
    matrix = view["matrix"]
    lo = [min(o["min"][k] for o in boxes) for k in range(3)]
    hi = [max(o["max"][k] for o in boxes) for k in range(3)]
    zs = np.linspace(lo[2], hi[2], 33)
    rows = np.array([(project(matrix, ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, z), size)[1] - y0) / height for z in zs])
    if not np.all(np.diff(rows) < 0):               # higher up in the world must be higher up in the picture
        return findings
    spans = []
    for o in boxes:
        corners = [project(matrix, (x, y, z), size) for x in (o["min"][0], o["max"][0])
                   for y in (o["min"][1], o["max"][1]) for z in (o["min"][2], o["max"][2])]
        if any(c[2] <= 0 for c in corners):
            continue
        ys, xs = [c[1] for c in corners], [c[0] for c in corners]
        spans.append((o["name"], (min(ys) - y0) / height, (max(ys) - y0) / height, max(xs) - min(xs),
                      float(o["min"][2]), float(o["max"][2])))
    out = []
    for f in findings:
        if "top" not in f:
            out.append(f)
            continue
        top, bottom = f["top"], f["bottom"]
        z_low, z_high = float(np.interp(bottom, rows[::-1], zs[::-1])), float(np.interp(top, rows[::-1], zs[::-1]))
        there = []
        for name, a, b, width, z_min, z_max in spans:
            shared = min(b, bottom) - max(a, top)
            if shared >= 0.25 * min(b - a, bottom - top) and shared > 0:
                there.append((width, name, z_min, z_max))
        there.sort(key=lambda t: -t[0])
        # Too narrow at a height where nothing wide is: often the wide part is there, only a little too high or
        # too low (a hat brim, a pair of arms). So a part that ends just above the stretch or begins just below
        # it, and is wider than the model is in the stretch, is named too.
        beside = []
        if f.get("kind") == "width" and f.get("way") == "narrower":
            inside = {t[1] for t in there}
            for name, a, b, width, z_min, z_max in spans:
                # (a part that ends exactly where the stretch begins must not fall between the two lists)
                above, below = -0.02 <= top - b <= NEARBY, -0.02 <= a - bottom <= NEARBY
                if name not in inside and (above or below) and width > 1.15 * f["model"] * height:
                    beside.append((width, name, z_min, z_max, "above" if above else "below"))
            beside.sort(key=lambda t: -t[0])
            beside = beside[:2]
        g = dict(f, z=(round(z_low, 3), round(z_high, 3)), objects=[t[1] for t in there] + [t[1] for t in beside],
                 parts=[(t[1], round(t[2], 3), round(t[3], 3)) for t in there[:limit]])
        if beside:
            g["beside"] = [(t[1], round(t[2], 3), round(t[3], 3), t[4]) for t in beside]
        if g["kind"] == "shift" or g.get("reach"):
            g["metres"] = round(g["by"] * (hi[2] - lo[2]), 3)
        g["text"] = _finding_text(g)
        out.append(g)
    return out


def silhouette_text(m: dict | None, repeats: dict[str, int] | None = None, stale_after: int = 3,
                    drop_after: int = 5, findings: list[dict] | None = None) -> str:
    """The comparison in words. `findings` = silhouette_findings(m), possibly placed in the model (place_findings).
    `repeats` = how often a finding was already reported without getting better although the model worked on it:
    such a finding is first marked, then no longer repeated (see harness.progress)."""
    if not m:
        return ""
    rel = m["model_aspect"] / m["ref_aspect"] - 1.0
    if abs(rel) < 0.08:
        shape = "overall width:height matches the reference"
    else:
        shape = (f"your model is {abs(rel) * 100:.0f}% {'WIDER' if rel > 0 else 'NARROWER'} relative to its height than "
                 f"the reference (width/height {m['model_aspect']:.2f} vs {m['ref_aspect']:.2f})")
    lines = [f"SILHOUETTE vs reference (MATCHED view, approximate): overlap {m['iou'] * 100:.0f}%; {shape}."]
    off, stale, coarse = [], False, True
    for f in silhouette_findings(m) if findings is None else findings:
        n = (repeats or {}).get(f["key"], 0)
        if n >= drop_after:
            continue
        coarse = coarse and f.get("kind", "band") == "band"
        if n >= stale_after:
            stale = True
            off.append(f"{f['text']} [told {n} times, your edits did not change it]")
        else:
            off.append(f["text"])
    if (m.get("unsure") or {}).get("above", 0.0) > UNSURE_TOP:
        lines.append("  The top of the subject is pale against the background of the reference, so its outline cannot "
                     "be measured there: compare tile 2 with tile 1 by eye.")
    elif off and coarse:
        lines.append("  By height band: " + "; ".join(off) + ".")
    elif off:
        lines.append("  Where the outline differs (0% = the top of the subject, 100% = its bottom):")
        lines += [f"  - {t}." for t in off]
    if stale:
        lines.append("  A difference that your edits do not change is probably not comparable (the camera angle, a "
                     "shadow in the reference). Stop adjusting for it and judge that part by eye.")
    return "\n".join(lines)


def reference_outline(ref_mask: np.ndarray, model_alpha: np.ndarray, size: int) -> np.ndarray | None:
    """The reference silhouette outline scaled onto the model's footprint in a render tile."""
    rb, mb = mask_bbox(ref_mask), mask_bbox(model_alpha)
    if rb is None or mb is None:
        return None
    rw, rh = rb[2] - rb[0], rb[3] - rb[1]
    mw, mh = mb[2] - mb[0], mb[3] - mb[1]
    if min(rw, rh, mw, mh) < 4:
        return None
    scale = (mw / rw) if rw > rh * 1.15 else (mh / rh)
    nw, nh = max(2, round(rw * scale)), max(2, round(rh * scale))
    crop = Image.fromarray(ref_mask[rb[1]:rb[3], rb[0]:rb[2]].astype(np.uint8) * 255).resize((nw, nh), Image.BILINEAR)
    placed = np.zeros((size, size), dtype=bool)
    x0 = round((mb[0] + mb[2]) / 2 - nw / 2)
    y0 = mb[3] - nh
    src = np.asarray(crop) > 127
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    cw, ch = min(nw - sx0, size - dx0), min(nh - sy0, size - dy0)
    if cw <= 0 or ch <= 0:
        return None
    placed[dy0:dy0 + ch, dx0:dx0 + cw] = src[sy0:sy0 + ch, sx0:sx0 + cw]
    return _dilate(placed) & ~_erode(placed)


# --------------------------------------------------------------------------- feedback sheet

@dataclass
class Sheet:
    image: Image.Image
    metrics: dict | None
    captions: list[str]


_CAPTIONS = {
    "matched": "MATCHED - same camera as the reference",
    "rear": "REAR 3/4 - the opposite side",
    "front": "FRONT ortho",
    "right": "RIGHT SIDE ortho",
    "top": "TOP ortho",
    "back": "BACK ortho",
    "left": "LEFT SIDE ortho",
}


def compose_sheet(ref: Reference | None, render: dict, objects: list[dict], *, tile: int = 448, title: str = "",
                  annotate: bool = True, compare: bool = True, outline: bool = False,
                  bbox_grid: list[float] | None = None, reference_caption: str = "REFERENCE - the target") -> Sheet:
    """Build the single feedback image the model sees after every step."""
    views = {v["name"]: v for v in render.get("views", [])}
    bounds = render.get("bounds") or {"center": [0, 0, 0], "size": [1, 1, 1], "min": [0, 0, 0], "max": [1, 1, 1]}
    order = [n for n in ("matched", "rear", "front", "right", "top", "back", "left") if n in views]
    tiles: list[tuple[str, Image.Image]] = []
    metrics = None
    if ref is not None:
        tiles.append((reference_caption, reference_tile(ref, tile, bbox_grid)))
    for name in order:
        v = views[name]
        ol = None
        if name == "matched" and ref is not None and ref.mask is not None and ref.trusted and compare:
            raw = Image.open(v["file"]).convert("RGBA")
            if raw.size != (tile, tile):
                raw = raw.resize((tile, tile), Image.LANCZOS)
            alpha = np.asarray(raw.getchannel("A")) > 96
            metrics = silhouette_metrics(ref.mask, alpha, doubt=ref.doubt())
            if outline:
                ol = reference_outline(ref.mask, alpha, tile)
        img, _alpha, axes = render_tile(v, bounds, objects, tile, annotate=annotate,
                                        markers=name in ("matched", "front", "right", "top"), outline=ol)
        cap = _CAPTIONS.get(name, name.upper())
        if name == "matched" and ol is not None:
            cap += " | magenta: reference outline"
        if axes:
            cap += f" | {axes}"
        tiles.append((cap, img))
    cols = 3 if len(tiles) > 4 else max(1, min(2, len(tiles)))
    rows = math.ceil(len(tiles) / cols)
    cap_h, head_h, gap = 22, 30 if title else 0, 4
    width = cols * tile + (cols + 1) * gap
    height = head_h + rows * (tile + cap_h) + (rows + 1) * gap
    sheet = Image.new("RGB", (width, height), (26, 28, 35))
    d = ImageDraw.Draw(sheet)
    if title:
        d.text((gap + 4, head_h // 2 + 1), title, fill=(240, 242, 248), font=font(15), anchor="lm")
    captions = []
    for i, (cap, img) in enumerate(tiles):
        r, c = divmod(i, cols)
        x = gap + c * (tile + gap)
        y = head_h + gap + r * (tile + cap_h + gap)
        label = f"{i + 1}. {cap}"
        f = font(13)
        while d.textlength(label, font=f) > tile - 8 and len(label) > 12:
            label = label[:-4] + "..."
        d.rectangle([x, y, x + tile, y + cap_h], fill=(44, 48, 60))
        d.text((x + 6, y + cap_h // 2), label, fill=(236, 239, 246), font=f, anchor="lm")
        sheet.paste(img, (x, y + cap_h))
        captions.append(cap)
    return Sheet(sheet, metrics, captions)


# --------------------------------------------------------------------------- close-ups

def closeup_windows(aspect: float, count: int = 3, cover: float = 0.42) -> list[tuple[str, tuple[float, float, float, float]]]:
    """Regions of a subject box to magnify: `count` overlapping bands along its longer side.

    `aspect` is width / height of the box. Returns [(name, (x0, y0, x1, y1))] in box coordinates (0-1, y down).
    Upright and roughly square subjects are cut into top / middle / bottom - for most things that separates
    head, body and feet, or back, seat and legs.
    """
    count = max(1, int(count))
    cover = min(1.0, max(cover, 1.0 / count))
    across = aspect > 1.25
    if count == 1:
        return [("WHOLE", (0.0, 0.0, 1.0, 1.0))]
    names = {2: ("LEFT", "RIGHT") if across else ("TOP", "BOTTOM"),
             3: ("LEFT", "CENTRE", "RIGHT") if across else ("TOP", "MIDDLE", "BOTTOM")}.get(
                 count, tuple(f"PART {i + 1}" for i in range(count)))
    out = []
    for i in range(count):
        a = (1.0 - cover) * i / (count - 1)
        out.append((names[i], (a, 0.0, a + cover, 1.0) if across else (0.0, a, 1.0, a + cover)))
    return out


def _window(box: tuple[float, float, float, float], win: tuple[float, float, float, float], pad: float) -> tuple[float, float, float, float]:
    """A window given in box coordinates as pixel coordinates, grown by `pad` pixels on every side."""
    w, h = box[2] - box[0], box[3] - box[1]
    return (box[0] + win[0] * w - pad, box[1] + win[1] * h - pad, box[0] + win[2] * w + pad, box[1] + win[3] * h + pad)


def _crop_fit(img: Image.Image, rect: tuple[float, float, float, float], size: tuple[int, int]) -> Image.Image:
    """`rect` of an image (it may reach past the borders) scaled into a tile of `size`, on the tile background."""
    x0, y0, x1, y1 = (int(round(v)) for v in rect)
    x1, y1 = max(x1, x0 + 2), max(y1, y0 + 2)
    canvas = Image.new("RGB", (x1 - x0, y1 - y0), TILE_BG)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, img.size[0]), min(y1, img.size[1])
    if sx1 > sx0 and sy1 > sy0:
        part = img.crop((sx0, sy0, sx1, sy1))
        if part.mode == "RGBA":
            canvas.paste(part, (sx0 - x0, sy0 - y0), part)
        else:
            canvas.paste(part.convert("RGB"), (sx0 - x0, sy0 - y0))
    tile = Image.new("RGB", size, TILE_BG)
    fit = ImageOps.contain(canvas, size, Image.LANCZOS)
    tile.paste(fit, ((size[0] - fit.size[0]) // 2, (size[1] - fit.size[1]) // 2))
    return tile


def compose_closeups(ref: Reference | None, render_file: str, *, bbox_grid: list[float] | None = None,
                     tile: int = 448, title: str = "", count: int = 3) -> Image.Image | None:
    """The detail-pass image: the same regions of the reference and of the model, magnified, side by side.

    `render_file` is a render of the MATCHED view on a transparent background (the larger the better). The
    regions are bands of the subject's box in both pictures, so a pair shows the same part of the subject as
    long as the proportions agree. Returns None when there is nothing to compare.
    """
    if ref is None:
        return None
    rw, rh = ref.image.size
    box = ref.bbox if ref.trusted or not bbox_grid else None
    if box is None and bbox_grid:
        box = (bbox_grid[0] / 100 * rw, bbox_grid[1] / 100 * rh, bbox_grid[2] / 100 * rw, bbox_grid[3] / 100 * rh)
    if box is None:
        box = (0, 0, rw, rh)
    render = Image.open(render_file).convert("RGBA")
    mbox = mask_bbox(np.asarray(render.getchannel("A")) > 96)
    if mbox is None or min(box[2] - box[0], box[3] - box[1]) < 8 or min(mbox[2] - mbox[0], mbox[3] - mbox[1]) < 8:
        return None
    aspect = (box[2] - box[0]) / (box[3] - box[1])
    windows = closeup_windows(aspect, count)
    x0, y0, x1, y1 = windows[0][1]
    shape = ((x1 - x0) * aspect) / (y1 - y0)                 # width / height of one window, in the reference
    cap_h, gap, head_h = 22, 4, 30 if title else 0
    full_w = 3 * tile + 4 * gap                              # as wide as the feedback sheet
    max_h = 2 * tile + 2 * cap_h + 3 * gap + head_h          # and no taller
    n = len(windows)
    # either the windows side by side (reference row above model row) or stacked (reference left, model right)
    w_cols = min((full_w - (n + 1) * gap) // n, int(((max_h - head_h - 3 * gap) // 2 - cap_h) * shape))
    w_rows = min((full_w - 3 * gap) // 2, int(((max_h - head_h - (n + 1) * gap) // n - cap_h) * shape))
    stacked = w_rows > w_cols * 1.05
    tw = max(96, w_rows if stacked else w_cols)
    th = max(64, int(round(tw / shape)))
    cols, rows = (2, n) if stacked else (n, 2)
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * gap, head_h + rows * (th + cap_h) + (rows + 1) * gap), (26, 28, 35))
    d = ImageDraw.Draw(sheet)
    if title:
        d.text((gap + 4, head_h // 2 + 1), title, fill=(240, 242, 248), font=font(15), anchor="lm")
    pad_ref = 0.04 * max(box[2] - box[0], box[3] - box[1])
    pad_model = 0.04 * max(mbox[2] - mbox[0], mbox[3] - mbox[1])
    for i, (name, win) in enumerate(windows):
        letter = chr(ord("A") + i)
        pair = ((f"{letter}. REFERENCE - {name}", _crop_fit(ref.image, _window(box, win, pad_ref), (tw, th)), (44, 48, 60)),
                (f"{letter}. YOUR MODEL - {name}", _crop_fit(render, _window(mbox, win, pad_model), (tw, th)), (36, 62, 92)))
        for j, (label, img, colour) in enumerate(pair):
            c, r = (j, i) if stacked else (i, j)
            x = gap + c * (tw + gap)
            y = head_h + gap + r * (th + cap_h + gap)
            f = font(13)
            while d.textlength(label, font=f) > tw - 8 and len(label) > 12:
                label = label[:-4] + "..."
            d.rectangle([x, y, x + tw, y + cap_h], fill=colour)
            d.text((x + 6, y + cap_h // 2), label, fill=(236, 239, 246), font=f, anchor="lm")
            sheet.paste(img, (x, y + cap_h))
    return sheet


# --------------------------------------------------------------------------- colours

def _linear(rgb: np.ndarray) -> np.ndarray:
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _srgb(linear: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(linear, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055) * 255.0


def rgb_to_lab(rgb) -> np.ndarray:
    """sRGB (0-255) -> CIE L*a*b* (D65)."""
    lin = _linear(rgb)
    m = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    return np.stack([116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])], axis=-1)


def hex_of(rgb) -> str:
    r, g, b = (int(round(min(255.0, max(0.0, float(v))))) for v in rgb)
    return f"#{r:02X}{g:02X}{b:02X}"


def _hex_rgb(text: str) -> np.ndarray | None:
    t = str(text or "").split(">")[0].strip().lstrip("#")
    if len(t) != 6:
        return None
    try:
        return np.array([int(t[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float64)
    except ValueError:
        return None


def _patch_colour(pixels: np.ndarray, keep: np.ndarray | None = None) -> np.ndarray | None:
    """Median colour of an image window (only where `keep` is set); None when there is too little of it."""
    flat = pixels.reshape(-1, pixels.shape[-1])[:, :3].astype(np.float64)
    if keep is not None:
        flat = flat[keep.reshape(-1)]
    if len(flat) < 6:
        return None
    return np.median(flat, axis=0)


def _lab_to_rgb(lab) -> np.ndarray:
    lab = np.asarray(lab, dtype=np.float64)
    fy = (lab[..., 0] + 16.0) / 116.0
    f = np.stack([fy + lab[..., 1] / 500.0, fy, fy - lab[..., 2] / 200.0], axis=-1)
    xyz = np.where(f > 0.206893, f ** 3, (f - 16.0 / 116.0) / 7.787) * np.array([0.95047, 1.0, 1.08883])
    m = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560], [0.0556434, -0.2040259, 1.0572252]])
    return _srgb(xyz @ m.T)


def palette(ref: Reference | None, limit: int = 7) -> list[dict]:
    """The main colours of the picture, measured: [{"hex", "share", "role", "where"}], largest first.

    A small model tends to colour parts from what it knows about such things (jeans are blue) instead of from
    the picture (these are black). Measured values give it something to copy.

    Shades of one material are counted as one colour: lightness weighs half when colours are grouped, and
    groups of similar hue that blend into each other smoothly in the picture (shading) are joined, while groups
    that meet at an edge (two materials) stay apart. The value reported is the LIT tone - the brighter part of
    the group, short of the highlights - because that is what a material colour has to be: a white cap is
    white, not the grey of its shaded side.
    role  = "background" (the colour of the picture's border), "outside" (mostly outside the subject as far as
            the automatic mask can tell: floor or cast shadow) or "subject"
    where = where in the height of the subject that colour mostly is: "top" ... "bottom", or "all over"
    share = of the subject when the picture has a transparent background (the mask is exact), else of the picture
    """
    if ref is None:
        return []
    w0, h0 = ref.image.size
    scale = 96.0 / max(w0, h0)
    size = (max(4, round(w0 * scale)), max(4, round(h0 * scale))) if scale < 1 else (w0, h0)
    small = np.asarray(ref.image.resize(size, Image.BOX), dtype=np.float64)
    h, w = small.shape[:2]
    rgb = small.reshape(-1, 3)
    lab = rgb_to_lab(rgb)
    mask = None
    if ref.mask is not None:
        mask = (np.asarray(Image.fromarray(ref.mask.astype(np.uint8) * 255).resize(size, Image.BOX)) > 127).reshape(-1)
    exact = ref.mask_source == "alpha" and mask is not None and int(mask.sum()) >= 16
    use = mask if exact else np.ones(len(lab), dtype=bool)        # an exact mask: only the subject is measured
    frame = max(1, round(0.04 * min(h, w)))
    border = np.zeros((h, w), dtype=bool)
    border[:frame] = border[-frame:] = True
    border[:, :frame] = border[:, -frame:] = True
    backdrop = None if exact else np.median(lab[border.reshape(-1)], axis=0)

    feat = lab[use] * np.array([0.5, 1.0, 1.0])                   # shades of one hue belong together
    n = len(feat)
    # k-means from a farthest-point start: the same picture always gives the same palette
    centres = [np.median(feat, axis=0) if backdrop is None else backdrop * np.array([0.5, 1.0, 1.0])]
    dist = np.linalg.norm(feat - centres[0], axis=1)
    for _ in range(9):
        centres.append(feat[int(np.argmax(dist))])
        dist = np.minimum(dist, np.linalg.norm(feat - centres[-1], axis=1))
    centres = np.array(centres)
    for _ in range(12):
        label = np.argmin(np.linalg.norm(feat[:, None, :] - centres[None, :, :], axis=2), axis=1)
        for k in range(len(centres)):
            if (label == k).any():
                centres[k] = feat[label == k].mean(axis=0)
    counts = np.bincount(label, minlength=len(centres)).astype(np.float64)
    groups = [[k] for k in range(len(centres)) if counts[k] > 0]
    while len(groups) > 1:                                         # merge what the eye takes for one colour
        best = None
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                ci = np.average(centres[groups[i]], axis=0, weights=counts[groups[i]])
                cj = np.average(centres[groups[j]], axis=0, weights=counts[groups[j]])
                d = float(np.linalg.norm(ci - cj))
                if best is None or d < best[0]:
                    best = (d, i, j)
        if best[0] >= 10.0:
            break
        groups[best[1]] += groups.pop(best[2])

    # shading: groups of similar hue that meet in a smooth gradient are one material in different light
    k = len(centres)
    layout = np.full(h * w, -1, dtype=np.int64)
    layout[np.nonzero(use)[0]] = label
    layout = layout.reshape(h, w)
    picture = (lab * np.array([0.5, 1.0, 1.0])).reshape(h, w, 3)
    contact, soft = np.zeros((k, k)), np.zeros((k, k))
    for a, b, step in ((layout[:, :-1], layout[:, 1:], np.linalg.norm(picture[:, :-1] - picture[:, 1:], axis=2)),
                       (layout[:-1], layout[1:], np.linalg.norm(picture[:-1] - picture[1:], axis=2))):
        differ = (a != b) & (a >= 0) & (b >= 0)
        np.add.at(contact, (a[differ], b[differ]), 1.0)
        np.add.at(soft, (a[differ], b[differ]), (step[differ] < 5.0).astype(np.float64))
    contact, soft = contact + contact.T, soft + soft.T
    merged = True
    while merged and len(groups) > 1:
        merged = False
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                touch = float(contact[np.ix_(groups[i], groups[j])].sum())
                smooth = float(soft[np.ix_(groups[i], groups[j])].sum())
                ci = np.average(centres[groups[i]], axis=0, weights=counts[groups[i]])
                cj = np.average(centres[groups[j]], axis=0, weights=counts[groups[j]])
                if touch >= 12 and smooth >= 0.6 * touch and float(np.linalg.norm(ci[1:] - cj[1:])) < 14.0:
                    groups[i] += groups.pop(j)
                    merged = True
                    break
            if merged:
                break

    ys = np.repeat(np.arange(h), w).astype(np.float64)[use]
    inside = mask[use] if mask is not None else None
    pixels, light = rgb[use], lab[use][:, 0]
    box = ref.bbox
    y0, y1 = (box[1] * h / h0, box[3] * h / h0) if box is not None else (0.0, float(h))
    out = []
    for members in groups:
        own = np.isin(label, members)
        lo, hi = np.percentile(light[own], [65, 90])
        lit = own & (light >= lo) & (light <= hi)
        tone = np.median(pixels[lit if lit.any() else own], axis=0)
        if backdrop is not None and float(np.linalg.norm(rgb_to_lab(np.median(pixels[own], axis=0)) - backdrop)) < 10.0:
            role = "background"
        elif inside is not None and not exact and float(inside[own].mean()) < 0.35:
            role = "outside"
        else:
            role = "subject"
        rel = np.clip((ys[own] - y0) / max(y1 - y0, 1.0), 0.0, 1.0)
        q_lo, mid, q_hi = np.percentile(rel, [15, 50, 85])
        where = "all over" if q_hi - q_lo > 0.55 else ("top", "upper part", "middle", "lower part", "bottom")[min(4, int(mid * 5))]
        out.append({"hex": hex_of(tone), "share": round(float(own.sum()) / n, 3), "role": role, "where": where,
                    "of": "subject" if exact else "picture"})
    out.sort(key=lambda c: -c["share"])
    backgrounds = [c for c in out if c["role"] == "background"]
    if len(backgrounds) > 1:                                       # one line for the background
        backgrounds[0]["share"] = round(sum(c["share"] for c in backgrounds), 3)
        out = [c for c in out if c["role"] != "background" or c is backgrounds[0]]
        out.sort(key=lambda c: -c["share"])
    keep = [c for c in out if c["share"] >= 0.012] or out[:1]
    return keep[:limit]


def palette_text(colours: list[dict]) -> str:
    if not colours or all(c["role"] == "background" for c in colours):
        return ""
    of = colours[0].get("of", "picture")
    lines = [f"COLOURS MEASURED IN THE IMAGE (hex - share of the {of} - where):"]
    for c in colours:
        if c["role"] == "background":
            what = "the background (parts of the subject may have this colour too)"
        elif c["role"] == "outside":
            what = f"probably not the subject: floor or cast shadow, {c['where']}"
        else:
            what = f"subject, {c['where']}"
        lines.append(f"   {c['hex']} - {max(1, round(c['share'] * 100))}% - {what}")
    lines.append("   These are the lit tones of the materials (their shaded sides are darker). Take the colours of the "
                 "parts from this list, not from what such things usually look like. A small part - eyes, buttons, "
                 "thin trim - can be too small to be listed: read its colour off the image itself.")
    return "\n".join(lines)


def colour_hints(ref: Reference | None, view: dict, objects: list[dict], *, bbox_grid: list[float] | None = None,
                 limit: int = 4, threshold: float = 30.0) -> list[dict]:
    """Large parts whose colour is clearly different from the reference at the same place.

    `view` is the MATCHED render (file + world->clip matrix). A part is sampled at five places of its projected
    box in the render, and at the same relative places of the subject's box in the reference. The two pictures
    are lit differently and never line up exactly, so this is deliberately cautious - a wrong hint costs the
    model more steps than a missing one:

    * only parts that cover a good share of the subject and are not thin are compared (eyes, buttons, chair
      legs: a slight misalignment would compare them with something else);
    * the part must really be seen at the sampled places, and these must map onto ONE evenly coloured region;
    * only a large difference counts;
    * if the reference shows, at that place, the colour of a NEIGHBOURING part of the model, the two pictures
      are simply laid out differently there - no verdict;
    * the same if the part's own colour IS in the reference close by, in an amount that could be this part
      (thin legs that stand a few pixels to the side): shifted, not wrongly coloured;
    * if it shows the background colour and the mask cannot settle whether that is subject, the hint says so.
    """
    if ref is None or not view or not view.get("file") or not view.get("matrix"):
        return []
    render = Image.open(view["file"]).convert("RGBA")
    size = render.size[0]
    rgba = np.asarray(render)
    alpha = rgba[..., 3] > 96
    mb = mask_bbox(alpha)
    rw, rh = ref.image.size
    trusted = ref.mask is not None and ref.trusted
    rb = ref.bbox if trusted or not bbox_grid else None
    if rb is None and bbox_grid:
        rb = (bbox_grid[0] / 100 * rw, bbox_grid[1] / 100 * rh, bbox_grid[2] / 100 * rw, bbox_grid[3] / 100 * rh)
    if mb is None or rb is None or min(mb[2] - mb[0], mb[3] - mb[1]) < 8 or min(rb[2] - rb[0], rb[3] - rb[1]) < 8:
        return []
    ref_px = np.asarray(ref.image)
    mw, mh = mb[2] - mb[0], mb[3] - mb[1]
    sx, sy = (rb[2] - rb[0]) / mw, (rb[3] - rb[1]) / mh
    frame = max(2, round(0.03 * min(rw, rh)))
    edge = np.concatenate([ref_px[:frame].reshape(-1, 3), ref_px[-frame:].reshape(-1, 3),
                           ref_px[:, :frame].reshape(-1, 3), ref_px[:, -frame:].reshape(-1, 3)])
    backdrop = rgb_to_lab(np.median(edge, axis=0))

    boxes = {}                                                    # every part: where it is on screen, its colour
    for o in objects:
        mats = o.get("materials") or []
        colour = _hex_rgb(mats[0].get("hex")) if mats else None
        lo, hi = o.get("min"), o.get("max")
        if colour is None or not lo or not hi:
            continue
        corners = [project(view["matrix"], (x, y, z), size) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        if any(c[2] <= 0 for c in corners):
            continue
        xs, ys = [c[0] for c in corners], [c[1] for c in corners]
        boxes[o["name"]] = (min(xs), min(ys), max(xs), max(ys), colour, rgb_to_lab(colour))

    def looks_like_a_neighbour(name: str, lab: np.ndarray) -> bool:
        """Does the reference show, where `name` is, the colour of a sizeable part next to it in the model?"""
        x0, y0, x1, y1, own, own_lab = boxes[name]
        pad = 0.1 * max(mw, mh)
        for other, (a0, b0, a1, b1, _c, other_lab) in boxes.items():
            if other == name or float(np.linalg.norm(other_lab - own_lab)) < 10.0:
                continue                                          # itself, or a part of the same colour
            if a0 > x1 + pad or a1 < x0 - pad or b0 > y1 + pad or b1 < y0 - pad:
                continue
            if (a1 - a0) * (b1 - b0) < 0.25 * (x1 - x0) * (y1 - y0):
                continue                                          # too small to be mistaken for this part
            if float(np.linalg.norm(other_lab - lab)) < 20.0:
                return True
        return False

    ref_lab: list[np.ndarray] = []                                # the whole reference in Lab, made when first needed

    def only_shifted(name: str, lab_seen: np.ndarray) -> bool:
        """Is the colour of `name` in the reference close to where the part should be, and enough of it?

        "The colour" means its hue: lightness counts half, because the two pictures are lit differently. A grey
        coat next to blue trousers must not pass for the trousers.
        """
        x0, y0, x1, y1, _own, own_lab = boxes[name]
        px, py = 0.1 * mw, 0.1 * mh
        a0 = int(max(0, np.floor(rb[0] + (x0 - px - mb[0]) * sx)))
        a1 = int(min(rw, np.ceil(rb[0] + (x1 + px - mb[0]) * sx)))
        b0 = int(max(0, np.floor(rb[1] + (y0 - py - mb[1]) * sy)))
        b1 = int(min(rh, np.ceil(rb[1] + (y1 + py - mb[1]) * sy)))
        if a1 - a0 < 2 or b1 - b0 < 2:
            return False
        if not ref_lab:
            ref_lab.append(rgb_to_lab(ref_px.reshape(-1, 3)).reshape(rh, rw, 3))
        near = ref_lab[0][b0:b1, a0:a1]
        weigh = np.array([0.5, 1.0, 1.0])
        alike = ((np.linalg.norm((near - lab_seen) * weigh, axis=2) < 12.0)
                 | (np.linalg.norm((near - own_lab) * weigh, axis=2) < 12.0))
        return float(alike.sum()) >= 0.25 * (x1 - x0) * sx * (y1 - y0) * sy

    found = []
    for o in objects:
        mats = o.get("materials") or []
        if o["name"] not in boxes or mats[0].get("gradient") or mats[0].get("emissive") or float(mats[0].get("alpha", 1.0)) < 0.9:
            continue
        x_lo, y_lo, x_hi, y_hi, base, _lab = boxes[o["name"]]
        bw, bh = x_hi - x_lo, y_hi - y_lo
        if bw * bh < 0.02 * mw * mh or min(bw, bh) < max(6.0, 0.12 * min(mw, mh)):
            continue                                              # too small or too thin on screen to compare safely
        cx, cy = (x_lo + x_hi) / 2, (y_lo + y_hi) / 2
        half = int(min(10, max(2, round(min(bw, bh) * 0.12))))
        base_lab = rgb_to_lab(base)
        seen, wanted = [], []
        for dx, dy in ((0, 0), (-0.22, 0), (0.22, 0), (0, -0.22), (0, 0.22)):
            px, py = cx + dx * bw, cy + dy * bh
            x0, y0 = int(round(px)) - half, int(round(py)) - half
            if x0 < 0 or y0 < 0 or x0 + 2 * half >= size or y0 + 2 * half >= size:
                continue
            here = _patch_colour(rgba[y0:y0 + 2 * half + 1, x0:x0 + 2 * half + 1], alpha[y0:y0 + 2 * half + 1, x0:x0 + 2 * half + 1])
            if here is None or float(np.linalg.norm(rgb_to_lab(here) - base_lab)) > 30.0:
                continue                                          # something else is seen there
            rx = rb[0] + (px - mb[0]) / mw * (rb[2] - rb[0])
            ry = rb[1] + (py - mb[1]) / mh * (rb[3] - rb[1])
            hx, hy = max(2, int(round(half * sx))), max(2, int(round(half * sy)))
            a0, b0, a1, b1 = int(round(rx)) - hx, int(round(ry)) - hy, int(round(rx)) + hx + 1, int(round(ry)) + hy + 1
            if a0 < 0 or b0 < 0 or a1 > rw or b1 > rh:
                continue
            keep = ref.mask[b0:b1, a0:a1] if trusted else None
            if keep is not None and float(keep.mean()) < 0.8:
                continue                                          # background in the reference
            there = _patch_colour(ref_px[b0:b1, a0:a1], keep)
            if there is None:
                continue
            seen.append(here)
            wanted.append(there)
        if len(wanted) < 3:
            continue
        labs = rgb_to_lab(np.array(wanted))
        middle = np.median(labs, axis=0)
        if float(np.linalg.norm(labs - middle, axis=1).max()) > 14.0:
            continue                                              # not one evenly coloured region: no verdict
        lab_seen, lab_ref = rgb_to_lab(np.median(np.array(seen), axis=0)), middle
        delta = float(np.linalg.norm(lab_seen - lab_ref))
        if delta < threshold or looks_like_a_neighbour(o["name"], lab_ref) or only_shifted(o["name"], lab_seen):
            continue
        words = []
        dl = float(lab_ref[0] - lab_seen[0])
        if abs(dl) >= 10:
            words.append(("much " if abs(dl) >= 28 else "") + ("lighter" if dl > 0 else "darker"))
        dc = float(np.hypot(lab_ref[1], lab_ref[2]) - np.hypot(lab_seen[1], lab_seen[2]))
        if abs(dc) >= 12:
            words.append("more colourful" if dc > 0 else "greyer")
        if not words:
            words.append("a different hue")
        target = np.median(np.array(wanted), axis=0)
        found.append({"name": o["name"], "model": hex_of(base), "reference": hex_of(target), "delta": round(delta, 1),
                      "words": " and ".join(words), "weight": delta * bw * bh,
                      "texture": str(mats[0].get("texture") or ""),     # a generated texture: `model` is its average
                      "backdrop": not trusted and float(np.linalg.norm(lab_ref - backdrop)) < 14.0})
    # parts of one colour that are off in the same way are one finding (left and right legs ...)
    groups: list[dict] = []
    for f in sorted(found, key=lambda f: -f["weight"]):
        twin = next((g for g in groups if g["model"] == f["model"] and g["texture"] == f["texture"] and float(np.linalg.norm(
            rgb_to_lab(_hex_rgb(g["reference"])) - rgb_to_lab(_hex_rgb(f["reference"])))) < 14.0), None)
        if twin:
            twin["names"].append(f["name"])
        else:
            groups.append({**{k: f[k] for k in ("model", "reference", "delta", "words", "backdrop", "texture")},
                           "names": [f["name"]]})
    return groups[:limit]


def colour_findings(hints: list[dict]) -> list[dict]:
    """The hints as findings for progress.Tracker.repeats(): one per part and model colour."""
    return [{"key": f"colour:{name}:{h['model']}", "gap": float(h.get("delta", 0.0))}
            for h in hints for name in h["names"]]


def colour_text(hints: list[dict], repeats: dict[str, int] | None = None, drop_after: int = 3) -> str:
    """repeats: how often each finding (see colour_findings) was already reported. A colour hint is advice, not
    a measurement of a fault: after `drop_after` reports the model has evidently decided, and it is not repeated."""
    repeats = repeats or {}
    lines = []
    for h in hints:
        told = {name: repeats.get(f"colour:{name}:{h['model']}", 0) for name in h["names"]}
        names = [name for name in h["names"] if told[name] < drop_after]
        if not names:
            continue
        worn = f"texture '{h['texture']}' (average {h['model']})" if h.get("texture") else h["model"]
        line = (f"  {', '.join(names[:6])}{' ...' if len(names) > 6 else ''}: {worn} in your model, but the "
                f"reference is {h['words']} there - about {h['reference']}")
        if h.get("texture"):        # a texture is not repainted: its colours are shifted as a whole
            line += f"; hh.texture(None, '{h['texture']}', tint='{h['reference']}') shifts the texture to that colour"
        if h.get("backdrop"):
            line += (" (that is also the background colour: either the part really is that colour, or the "
                     "reference has nothing at that place)")
        if min(told[name] for name in names) >= drop_after - 1 and drop_after > 1:
            line += " [last reminder - if you looked and it is right, leave it]"
        lines.append(line)
    if not lines:
        return ""
    return "\n".join(["COLOURS vs reference (large parts, sampled where they show in the MATCHED view; the lighting "
                      "differs, so only big differences are listed - look at the image before you change a colour):"]
                     + lines)


def view_plan(az: float = 25.0, el: float = 12.0) -> list[dict[str, Any]]:
    """The camera set rendered after every step.

    Azimuth 0 looks at the front (camera on -Y); positive azimuth moves the camera
    toward +X.  The rear view shows what the matched view cannot: the back and the
    opposite flank.
    """
    rear = az + 180.0 if abs(az) > 12.0 else az + 215.0
    return [
        {"name": "matched", "kind": "persp", "az": az, "el": el, "lens": 50.0},
        {"name": "rear", "kind": "persp", "az": rear, "el": max(el, 18.0), "lens": 50.0},
        {"name": "front", "kind": "ortho", "az": 0.0, "el": 0.0},
        {"name": "right", "kind": "ortho", "az": 90.0, "el": 0.0},
        {"name": "top", "kind": "ortho", "az": 0.0, "el": 90.0},
    ]
