from harness.parsing import loads_lenient, parse_action, parse_blueprint_reply, strip_json_noise


def test_code_step_with_reasoning():
    a = parse_action("The seat comes first.\n\n```python\nhh.box('seat', size=(1, 1, 0.1))\n```\n")
    assert a.kind == "code" and a.code == "hh.box('seat', size=(1, 1, 0.1))"
    assert a.text == "The seat comes first." and not a.incomplete and not a.also_done


def test_unlabelled_block_is_python_when_it_looks_like_it():
    assert parse_action("```\nhh.sphere('a', radius=1)\n```").kind == "code"
    assert parse_action("```text\nhh.sphere('a', radius=1)\n```").kind == "none"


def test_several_blocks_are_joined_in_order():
    a = parse_action("```python\na = 1\n```\nthen\n```python\nb = a + 1\n```")
    assert a.code == "a = 1\n\nb = a + 1"


def test_done_variants():
    for text in ("DONE", "done.", "The model matches.\n\nDONE", "**DONE**", "> DONE!"):
        assert parse_action(text).kind == "done", text
    assert parse_action("I am not done yet, more to do.").kind == "none"


def test_code_and_done_in_one_reply_runs_the_code_first():
    a = parse_action("Last fix.\n```python\nhh.ground()\n```\nDONE")
    assert a.kind == "code" and a.also_done


def test_reply_cut_off_inside_a_block_is_incomplete():
    a = parse_action("Building...\n```python\nhh.box('a', size=(1, 1, 1))\nhh.sphere('b', rad")
    assert a.kind == "none" and a.incomplete


def test_complete_block_followed_by_cut_off_block_keeps_the_complete_one():
    a = parse_action("```python\nx = 1\n```\n```python\ny = ")
    assert a.kind == "code" and a.code == "x = 1" and a.incomplete


def test_blueprint_json_block():
    a = parse_blueprint_reply('Here it is.\n```json\n{"subject": "chair", "parts": []}\n```')
    assert a.kind == "json" and a.data["subject"] == "chair"


def test_blueprint_json_without_fence_and_with_noise():
    a = parse_blueprint_reply('Sure: {"subject": "mug", // the thing\n "parts": [1, 2,], "ok": True}')
    assert a.kind == "json" and a.data == {"subject": "mug", "parts": [1, 2], "ok": True}


def test_blueprint_ok_and_garbage():
    assert parse_blueprint_reply("OK").kind == "ok"
    assert parse_blueprint_reply("Looks right to me.\n\nOK.").kind == "ok"
    bad = parse_blueprint_reply('```json\n{"subject": \n```')
    assert bad.kind == "none" and bad.error
    assert parse_blueprint_reply("I am not sure what you want.").kind == "none"


def test_strip_json_noise_keeps_strings_intact():
    assert strip_json_noise('{"url": "http://x/y", /* c */ "a": [1, 2,],}') == '{"url": "http://x/y",  "a": [1, 2]}'


def test_loads_lenient_rejects_nonsense():
    import pytest
    with pytest.raises(ValueError):
        loads_lenient("no json here")


# --------------------------------------------------------------------------- requests for generated textures

def test_a_step_can_ask_for_textures_above_its_code():
    a = parse_action("The skin is spotted.\nTEXTURE frog_skin: bumpy green frog skin with small darker warts, olive and moss green\n"
                     "```python\nhh.sphere('body', 0.2, color='frog_skin')\n```")
    assert a.kind == "code" and a.code == "hh.sphere('body', 0.2, color='frog_skin')"
    assert a.textures == [("frog_skin", "bumpy green frog skin with small darker warts, olive and moss green")]
    plain = parse_action("```python\nx = 1\n```")
    assert plain.textures == [] and plain.kind == "code"


def test_the_ways_a_model_writes_the_texture_line():
    reply = ("**TEXTURE frog_skin:** bumpy green skin\n- TEXTURE `bark` - rough brown oak bark\n"
             "TEXTURE: 'Plaid Cloth' = red and green tartan\n> TEXTURE frog-skin2 :   blue   scales  \n```python\nx = 1\n```")
    assert parse_action(reply).textures == [("frog_skin", "bumpy green skin"), ("bark", "rough brown oak bark"),
                                            ("Plaid Cloth", "red and green tartan"), ("frog-skin2", "blue scales")]
    twice = parse_action("TEXTURE skin: first try\nTEXTURE skin: second, better\n```python\nx = 1\n```")
    assert twice.textures == [("skin", "second, better")], "a name counts once, with its last description"


def test_what_is_not_a_request_for_a_texture():
    reply = ("Texture detail: I will add spots later.\nTEXTURE NOTE: nothing to add\nThe TEXTURE frog_skin: is used here\n"
             "TEXTURE frog_skin\nTEXTURE x: ab\n```python\nx = 1\n# TEXTURE inside: code is not a request\n```")
    assert parse_action(reply).textures == []


def test_textures_with_more_steps_or_without_a_step():
    a = parse_action("MORE STEPS: 2\nTEXTURE scales: blue fish scales\n```python\nx = 1\n```")
    assert (a.kind, a.more_steps, a.textures) == ("code", 2, [("scales", "blue fish scales")])
    alone = parse_action("TEXTURE wood: oak planks, warm brown")
    assert alone.kind == "none" and alone.textures == [("wood", "oak planks, warm brown")] and not alone.incomplete
    asked_and_done = parse_action("TEXTURE wood: oak planks\n\nDONE")
    assert asked_and_done.kind == "none" and asked_and_done.textures, "a request for a texture is not a DONE"


def test_texture_lines_inside_the_code_block_are_read_and_taken_out_of_the_code():
    # a model that was told "above the code block" wrote them at the top of the block - the step must not fail on it
    a = parse_action("The patterns are missing.\n```python\n# Step 6: generated textures\n"
                     "TEXTURE frog_skin: green frog skin with dark green spots\n"
                     "  TEXTURE red_checker:  red and cream checked cloth  \n\n"
                     "hh.texture('head', 'frog_skin', size=0.3)\n```")
    assert a.kind == "code" and a.textures == [("frog_skin", "green frog skin with dark green spots"),
                                               ("red_checker", "red and cream checked cloth")]
    assert a.code == "# Step 6: generated textures\n\nhh.texture('head', 'frog_skin', size=0.3)"
    both = parse_action("TEXTURE skin: first wording\n```python\nTEXTURE skin: second wording\nx = 1\n```")
    assert both.textures == [("skin", "second wording")] and both.code == "x = 1"


def test_what_stays_code():
    code = "TEXTURE_size = 0.3\n# TEXTURE frog_skin: a comment stays a comment\nTEXTURE = 'bark'\nhh.paint('a', TEXTURE)"
    a = parse_action(f"```python\n{code}\n```")
    assert a.kind == "code" and a.code == code and a.textures == []


def test_a_block_of_nothing_but_texture_lines_is_no_step():
    only = parse_action("```python\n# the textures first\nTEXTURE wood: oak planks, warm brown\n```")
    assert only.kind == "none" and only.textures == [("wood", "oak planks, warm brown")] and not only.code
    apart = parse_action("```\nTEXTURE wood: oak planks, warm brown\n```\n```python\nhh.box('a', color='wood')\n```")
    assert apart.kind == "code" and apart.textures == [("wood", "oak planks, warm brown")]
    assert apart.code == "hh.box('a', color='wood')"

