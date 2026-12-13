import pytest

from harness.styles import MAX_MESH_DETAIL, STYLES, get_style, lit_level


def test_the_studio_lights_show_a_colour_as_it_is():
    """The final render of a real job came out washed: its lights added up to 1.6 times a surface's own colour."""
    for style in STYLES.values():
        level = lit_level(style.look)
        if style.look.get("view_transform", "Standard") == "Standard":
            assert 0.95 <= level <= 1.12, (style.key, round(level, 2))
        else:
            assert 1.0 <= level <= 1.7, (style.key, round(level, 2))      # a filmic transform has headroom


def test_every_style_has_what_the_harness_reads():
    assert set(STYLES) == {"realistic", "cartoon", "lowpoly", "stylized"}
    for style in STYLES.values():
        assert style.guide and style.params and style.tri_budget > 0 and style.detail
        assert {"backdrop", "world", "world_strength", "key", "fill", "rim", "view_transform"} <= set(style.look)
        assert style.public()["key"] == style.key


def test_mesh_detail_multiplies_the_resolution_of_a_style():
    cartoon = get_style("cartoon")
    assert cartoon.with_detail(1) is cartoon and cartoon.with_detail(None) is cartoon and cartoon.with_detail(0.2) is cartoon
    fine = cartoon.with_detail(2)
    for key in ("segments", "sphere_segments", "tube_sides", "curve_res", "fuse_res", "fuse_max"):
        assert fine.params[key] == cartoon.params[key] * 2, key
    assert fine.params["ico_subdiv"] == cartoon.params["ico_subdiv"] + 1          # one subdivision = twice as fine
    assert cartoon.params["bevel_segments"] < fine.params["bevel_segments"] <= cartoon.params["bevel_segments"] * 2
    assert fine.tri_budget == cartoon.tri_budget * 4                              # faces grow with the square
    assert fine.params["mesh_detail"] == 2.0 and "mesh_detail" not in cartoon.params
    assert (fine.key, fine.label, fine.guide, fine.look, fine.lint) == (cartoon.key, cartoon.label, cartoon.guide, cartoon.look, cartoon.lint)
    assert cartoon.params["segments"] == 48                                       # the style itself is not changed


@pytest.mark.parametrize("detail", [1.5, 2, 3, 4])
def test_every_round_form_stays_even_and_within_bounds(detail):
    for style in STYLES.values():
        fine = style.with_detail(detail)
        p = fine.params
        if style.lint.get("flat_only"):
            assert fine is style
            continue
        assert p["segments"] % 2 == 0 and p["sphere_segments"] % 2 == 0 and p["tube_sides"] % 2 == 0
        assert p["segments"] <= 256 and p["ico_subdiv"] <= 7 and p["bevel_segments"] <= 16
        assert p["fuse_max"] >= p["fuse_res"] > style.params["fuse_res"]
        assert fine.tri_budget == round(style.tri_budget * detail * detail)


def test_mesh_detail_stops_at_its_maximum_and_leaves_low_poly_alone():
    cartoon, low = get_style("cartoon"), get_style("lowpoly")
    assert cartoon.with_detail(99).params == cartoon.with_detail(MAX_MESH_DETAIL).params
    assert low.with_detail(4) is low and low.tri_budget == 5000


def test_every_style_says_how_it_draws_what_parts_are_made_of():
    for style in STYLES.values():
        assert 0.0 <= style.params["finish"] <= 1.0 and "finish_default" in style.params and style.params["fuse_max"] >= 200
    assert get_style("lowpoly").params["finish"] == 0.0 and get_style("realistic").params["finish"] == 1.0
