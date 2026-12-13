"""3D style presets.

A style is applied at three levels so that it holds even with a weak model:

1. `guide`  - modeling guidance injected into the system prompt.
2. `params` - defaults adopted by the in-Blender `hh` helpers (segment counts,
   shading, bevels, roughness ...), so plain helper calls already come out in style.
3. `lint`   - measurable rules checked in every spatial report (triangle budget,
   shading), plus `look` for the final studio render.
4. `detail` - the style's checklist for the detail pass that follows the main build.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

# "mesh detail" settings by name; the number multiplies the mesh resolution of a style in every direction
MESH_DETAIL = {"standard": 1.0, "high": 2.0, "ultra": 3.0, "extreme": 4.0}
MAX_MESH_DETAIL = 4.0


@dataclass(frozen=True)
class Style:
    key: str
    label: str
    tagline: str
    guide: str
    params: dict
    tri_budget: int
    lint: dict = field(default_factory=dict)
    look: dict = field(default_factory=dict)
    detail: tuple = ()

    def public(self) -> dict:
        return {"key": self.key, "label": self.label, "tagline": self.tagline, "tri_budget": self.tri_budget}

    def with_detail(self, detail: float) -> "Style":
        """This style at `detail` times its mesh resolution (1 = as defined, at most 4).

        Round forms get that many times the segments, hh.fuse that many times the voxels across the model, so
        the triangle count - and the budget - grows with the square. A faceted style stays as it is: its few
        faces are the look.
        """
        m = max(1.0, min(float(detail or 1.0), MAX_MESH_DETAIL))
        if m <= 1.0 or self.lint.get("flat_only"):
            return self
        p = dict(self.params)
        for key, cap in (("segments", 256), ("sphere_segments", 256), ("tube_sides", 128), ("curve_res", 64),
                         ("fuse_res", 4096), ("fuse_max", 4096)):
            if key in p:
                p[key] = min(cap, int(round(p[key] * m)))
        for key in ("segments", "sphere_segments", "tube_sides"):         # even, so halves and quarters line up
            if key in p:
                p[key] += p[key] % 2
        p["bevel_segments"] = min(16, int(round(p.get("bevel_segments", 3) * (1.0 + (m - 1.0) / 2.0))))
        p["ico_subdiv"] = min(7, int(p.get("ico_subdiv", 2)) + int(round(math.log2(m))))
        p["mesh_detail"] = m
        return replace(self, params=p, tri_budget=int(round(self.tri_budget * m * m)))


REALISTIC = Style(
    key="realistic",
    label="Realistic",
    tagline="True proportions, real-world scale, physically based materials.",
    guide="""\
Target: a believable real-world object - true proportions, true scale, plausible materials.
- Geometry: use real dimensions in metres and reproduce the proportions you measure in the image exactly; do not exaggerate.
  Real objects have no razor-sharp edges: keep the small default bevel on boxes and cylinders.
  Curved surfaces are smooth and dense (the defaults are already high). Thin parts need real thickness.
  After the main forms are right, add the secondary forms that sell realism: rims, lips, seams, feet, caps,
  handles, buttons, panel gaps, fasteners. On organic subjects, sculpt them (hh.fuse, then hh.sculpt): brow and
  cheek masses, muscle groups, folds, knuckles; hh.noise for rock and bark.
- Materials: choose PBR values by what the surface really is -
  painted or plastic: metallic 0, roughness 0.3-0.5 | bare metal: metallic 1, roughness 0.2-0.45 |
  wood: roughness 0.6-0.8 | rubber: roughness 0.85-0.95 | fabric: roughness 0.9-1.0 |
  glazed ceramic: roughness 0.15-0.3 | glass: transmission 1, roughness 0.02-0.1.
  Sample colours from the image and keep them natural (real surfaces are rarely fully saturated).
- Avoid: flat shading, cartoon exaggeration, pure primary colours, floating or intersecting parts that could not exist physically.""",
    params={
        "name": "realistic", "fuse_max": 260, "finish": 1.0, "finish_default": "plastic",
        "fuse_res": 140, "segments": 64, "sphere": "uv", "sphere_segments": 64, "ico_subdiv": 4,
        "shade": "auto", "auto_angle": 40.0, "bevel": 0.025, "bevel_segments": 3, "roughness": 0.5,
        "tube_sides": 24, "curve_res": 12, "round_caps": False,
    },
    tri_budget=300_000,
    detail=(
        "SEAMLESS JOINS: living things and soft objects are one continuous skin, not primitives stuck together. "
        "hh.fuse([body, head, limbs ...], 'body') melts overlapping parts into one surface (colours and colour areas "
        "are kept); then shape it with hh.sculpt. Hard-surface parts stay separate objects.",
        "SECONDARY FORMS: add what the close-ups show and your model lacks - rims, lips, seams, feet, caps, handles, "
        "buttons, panel gaps, fasteners; on creatures brow and cheek masses, muscle groups, folds "
        "(hh.sculpt 'draw' / 'inflate' / 'crease'), fingers and toes (hh.fingers(hand, 4), before the hand is fused).",
        "EDGES AND MATERIALS: no razor-sharp edges (hh.bevel), no visible facets on round forms (hh.subsurf(obj, 1)), "
        "roughness and metallic chosen per real material.",
    ),
    look={"backdrop": "#D8DADF", "world": "#F3F5F9", "world_strength": 0.5, "key": 3.2, "key_color": "#FFF1DE",
          "fill": 0.8, "fill_color": "#DCE6FF", "rim": 1.2, "view_transform": "AgX",
          "look": "AgX - Medium High Contrast"},      # plain AgX is flat and hazy on a studio shot
)

CARTOON = Style(
    key="cartoon",
    label="Cartoony",
    tagline="Exaggerated, rounded, toy-like forms with bold flat colours.",
    guide="""\
Target: a friendly, toy-like cartoon version of the subject - exaggerated, rounded and bold.
- Proportions: exaggerate what makes the subject recognisable. Bigger head, eyes, hands and feet; thicker limbs;
  shorter, squatter bodies; chunkier handles, wheels and knobs. Push features 30-60% beyond reality.
- Geometry: everything is soft and round - spheres, capsules, hh.limb, lathes and generously bevelled boxes
  (the default bevel is already large). Use hh.subsurf for pillowy shapes and hh.fuse to melt body parts into one
  smooth blob, then hh.sculpt with a large radius for cheeks, snouts and bellies.
  Keep forms thick and simple: no thin spindly parts, no fine detail, no sharp edges.
- Colour: 4-7 bold, saturated flat colours with a smooth, slightly glossy vinyl-toy finish (roughness 0.35-0.5).
  Avoid metallic unless essential.
- Faces and characters: big simple eyes (white sphere + dark pupil + a tiny white highlight), simple mouth and nose shapes.
- Avoid: realistic detail, noise, many small parts, muted colours.""",
    params={
        "name": "cartoon", "fuse_max": 260, "finish": 0.7, "finish_default": "plastic",
        "fuse_res": 110, "segments": 48, "sphere": "uv", "sphere_segments": 48, "ico_subdiv": 3,
        "shade": "auto", "auto_angle": 60.0, "bevel": 0.18, "bevel_segments": 5, "roughness": 0.42,
        "tube_sides": 24, "curve_res": 10, "round_caps": True,
    },
    tri_budget=150_000,
    detail=(
        "SEAMLESS JOINS: where head, body and limbs grow out of each other they should flow together softly instead "
        "of showing where one primitive enters the next. hh.fuse([body, head, arms, legs ...], 'body') melts them "
        "into one smooth skin (colours and colour areas are kept). Eyes, nose and accessories stay separate.",
        "FACE AND CHARACTER: check the face close-up - eye size, spacing and highlights; nose; a mouth line "
        "(hh.sculpt 'crease' along a stroke of points); cheek and snout volume (hh.sculpt 'inflate' / 'grab'); "
        "inner ears (hh.patch, or a dent with hh.sculpt 'draw' and negative strength). Hands and feet: where the "
        "reference shows fingers, toes or claws, a plain ball is not a hand - hh.fingers(hand, 3) before it is fused.",
        "FINISH: everything soft and round with no visible facets (hh.subsurf(obj, 1) on blocky parts), bold clean "
        "colours, a slightly glossy toy surface.",
    ),
    look={"backdrop": "#F8DDB9", "world": "#FFF8EE", "world_strength": 0.45, "key": 2.0, "key_color": "#FFFFFF",
          "fill": 0.8, "fill_color": "#FFEFE0", "rim": 1.0, "view_transform": "Standard"},
)

LOWPOLY = Style(
    key="lowpoly",
    label="Low Poly",
    tagline="Faceted, minimal geometry with flat shading and a tight palette.",
    guide="""\
Target: a faceted low-polygon model, like a stylised indie-game asset.
- Geometry: use the FEWEST polygons that keep the silhouette. The helper defaults are already low-poly
  (8-sided cylinders, icospheres, 6-sided limbs, no bevels) - do not raise segment counts.
  Build from boxes, tapered boxes (hh.taper), cones, low-sided cylinders and extrusions of simple outlines.
  Silhouette beats detail: drop small details or suggest them with one block or one colour patch.
  A little irregularity looks hand-made: taper forms, tilt things a few degrees, hh.noise on rocks and foliage.
- Shading: FLAT everywhere (the default) so every facet reads. Never use hh.subsurf, hh.bevel or smooth shading.
  If you use hh.fuse or hh.sculpt, follow it with hh.decimate.
- Colour: a tight palette of 4-8 flat matte colours (roughness about 0.9). Separate forms with different shades;
  use hh.paint_faces for two-tone parts. No gradients, no textures, no gloss.
- Budget: stay under 5,000 triangles in total (the report tracks it).""",
    params={
        "name": "lowpoly", "fuse_max": 260, "finish": 0.0, "finish_default": "",
        "fuse_res": 48, "segments": 8, "sphere": "ico", "sphere_segments": 8, "ico_subdiv": 2,
        "shade": "flat", "auto_angle": 30.0, "bevel": 0.0, "bevel_segments": 1, "roughness": 0.9,
        "tube_sides": 6, "curve_res": 3, "round_caps": False,
    },
    tri_budget=5_000,
    lint={"flat_only": True},
    detail=(
        "SILHOUETTE DETAILS: add the two to five small blocks that make the subject recognisable (ears, horns, "
        "handles, spikes, buttons, the fingers of an open hand with hh.fingers(hand, 3)) - one low-polygon piece each.",
        "FACETS: keep every part faceted and cheap. Replace round-looking parts by fewer-sided ones; after hh.fuse or "
        "hh.sculpt always hh.decimate. Stay inside the triangle budget.",
        "COLOUR: two-tone parts with hh.patch or hh.paint_faces, a consistent palette, flat matte surfaces.",
    ),
    look={"backdrop": "#CDE4F1", "world": "#FFFFFF", "world_strength": 0.4, "key": 2.2, "key_color": "#FFF6E8",
          "fill": 0.6, "fill_color": "#DDEEFF", "rim": 0.8, "view_transform": "Standard"},
)

STYLIZED = Style(
    key="stylized",
    label="Stylized",
    tagline="Clean, appealing game-art forms: chunky, tapered, softly bevelled.",
    guide="""\
Target: an appealing stylised game / animation asset - clean simplified forms and a confident silhouette.
- Form: reduce the subject to clear primary shapes, then push them: taper forms (hh.taper), add gentle curves
  (hh.bend), make proportions chunkier than reality (thicken and exaggerate characteristic features by 10-25%).
  Keep the wide soft default bevels - they catch the light. Slight asymmetry or tilt adds charm.
- Detail: a few well-chosen secondary shapes (bands, rims, studs, planks, straps) instead of fine realistic detail.
  Medium polygon density; smooth curves. Characters and creatures: hh.fuse the body, then a few broad hh.sculpt
  strokes (brow, cheeks, snout, belly) - keep it chunky.
- Colour: a harmonious limited palette with one accent colour. Use hh.gradient (darker at the bottom, lighter on
  top) on the main forms for a hand-painted feel. Roughness 0.5-0.7; metal parts metallic 1 with roughness 0.4-0.5.
- Avoid: photoreal micro-detail, lifeless perfectly straight boxes, noise, razor-sharp edges.""",
    params={
        "name": "stylized", "fuse_max": 260, "finish": 0.8, "finish_default": "clay",
        "fuse_res": 100, "segments": 32, "sphere": "uv", "sphere_segments": 40, "ico_subdiv": 3,
        "shade": "auto", "auto_angle": 45.0, "bevel": 0.08, "bevel_segments": 3, "roughness": 0.6,
        "tube_sides": 16, "curve_res": 8, "round_caps": True,
    },
    tri_budget=100_000,
    detail=(
        "SEAMLESS JOINS (characters and creatures): hh.fuse([body, head, limbs ...], 'body') melts the body parts "
        "into one clean surface (colours are kept); then a few broad hh.sculpt strokes - brow, cheeks, snout, belly. "
        "Props and hard-surface parts stay separate objects.",
        "SECONDARY SHAPES: the few well-chosen extras the close-ups show - bands, rims, studs, planks, straps, "
        "stitches - each as a simple chunky form; fingers, toes or claws where the reference shows them "
        "(hh.fingers(hand, 3), before the hand is fused).",
        "COLOUR AND FINISH: hh.gradient on the main forms (darker below, lighter on top), one accent colour, soft "
        "bevels that catch the light, no visible facets on round forms.",
    ),
    look={"backdrop": "#E4DEEC", "world": "#FBF8FF", "world_strength": 0.44, "key": 2.1, "key_color": "#FFF0DC",
          "fill": 0.7, "fill_color": "#DCE4FF", "rim": 1.3, "rim_color": "#FFE9D0", "view_transform": "Standard"},
)

STYLES: dict[str, Style] = {s.key: s for s in (REALISTIC, CARTOON, LOWPOLY, STYLIZED)}


def lit_level(look: dict) -> float:
    """How bright the studio of a look shows a surface that faces its key light: 1.0 = in its own colour.

    A sun of strength s lights a matt surface that faces it to s / pi of its colour, and the sky adds its strength
    all round.  With the "Standard" view transform everything above 1 is cut off, so a look that adds up to 1.5
    turns every light colour white - skin goes pale yellow, a white cap loses its form, the backdrop changes its
    hue.  The cartoon, low-poly and stylized looks did exactly that.  Keep them at about 1.05: the colours the
    model picked from the picture are then the colours of the final render.  ("AgX" rolls bright values off
    softly and can take more.)
    """
    return float(look.get("key", 3.0)) / math.pi + float(look.get("world_strength", 0.55))
DEFAULT_STYLE = "stylized"

_ALIASES = {
    "cartoony": "cartoon", "toon": "cartoon", "low-poly": "lowpoly", "low_poly": "lowpoly", "low poly": "lowpoly",
    "stylised": "stylized", "real": "realistic", "photoreal": "realistic", "photorealistic": "realistic",
}


def get_style(key: str | None) -> Style:
    k = (key or DEFAULT_STYLE).strip().lower()
    k = _ALIASES.get(k, k)
    if k not in STYLES:
        raise KeyError(f"unknown style {key!r}; choose one of {', '.join(STYLES)}")
    return STYLES[k]
