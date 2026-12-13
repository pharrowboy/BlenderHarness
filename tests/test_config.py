import json

import pytest

from harness.config import Settings, SettingsStore, same_server


@pytest.fixture()
def clean_env(monkeypatch):
    for name in ("HH_PROVIDER", "HH_BASE_URL", "HH_API_KEY", "HH_MODEL"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_values_are_coerced_and_clamped():
    s = Settings().updated({"max_steps": "500", "temperature": "0.25", "blueprint": "no", "tile": 10,
                            "extra_body": '{"top_k": 40}', "render_engine": "unreal", "nonsense": 1, "model": None})
    assert s.max_steps == 60 and s.temperature == 0.25 and s.blueprint is False and s.tile == 256
    assert s.extra_body == {"top_k": 40} and s.render_engine == "auto" and s.model == ""
    with pytest.raises(ValueError):
        Settings().updated({"max_steps": "many"})
    with pytest.raises(ValueError):
        Settings().updated({"extra_body": "[1, 2]"})


def test_the_public_view_never_contains_the_key():
    public = Settings(api_key="sk-secret").public()
    assert public["api_key"] == "" and public["has_api_key"] is True and "sk-secret" not in json.dumps(public)


def test_same_server_ignores_spelling_differences():
    assert same_server("192.168.1.211:8000", "http://192.168.1.211:8000/v1/")
    assert same_server("http://HOST:8000/v1/chat/completions", "http://host:8000/v1")
    assert not same_server("http://host:8000/v1", "http://host:8001/v1")
    assert not same_server("", "http://host:8000/v1")


def test_store_round_trip_and_key_rules(tmp_path, clean_env):
    path = tmp_path / "settings.json"
    store = SettingsStore(path)
    store.update({"base_url": "http://one:8000/v1", "api_key": "sk-one", "max_steps": 9})
    assert SettingsStore(path).settings.api_key == "sk-one" and SettingsStore(path).settings.max_steps == 9
    store.update({"api_key": "", "max_steps": 10})
    assert store.settings.api_key == "sk-one", "an empty key field keeps the stored key"
    store.update({"base_url": "one:8000"})
    assert store.settings.api_key == "sk-one", "the same server written differently keeps the key"
    store.update({"base_url": "http://two:8000/v1"})
    assert store.settings.api_key == "", "another server does not inherit the key"
    store.update({"base_url": "http://three:8000/v1", "api_key": "sk-three"})
    assert store.settings.api_key == "sk-three"
    store.update({"clear_api_key": True})
    assert store.settings.api_key == "" and json.loads(path.read_text())["api_key"] == ""


def test_environment_overrides_are_not_written_to_the_file(tmp_path, clean_env):
    path = tmp_path / "settings.json"
    SettingsStore(path).update({"base_url": "http://file:8000/v1", "model": "from-file"})
    clean_env.setenv("HH_API_KEY", "sk-from-env")
    clean_env.setenv("HH_MODEL", "from-env")
    store = SettingsStore(path)
    assert store.settings.api_key == "sk-from-env" and store.settings.model == "from-env"
    store.update({"max_steps": 7})
    on_disk = json.loads(path.read_text())
    assert on_disk["api_key"] == "" and on_disk["model"] == "from-file" and on_disk["max_steps"] == 7
    assert store.settings.api_key == "sk-from-env", "the environment value stays in effect"
    store.update({"model": "picked-in-ui"})
    assert json.loads(path.read_text())["model"] == "picked-in-ui"


def test_a_broken_settings_file_falls_back_to_defaults(tmp_path, clean_env):
    path = tmp_path / "settings.json"
    path.write_text("{ not json", encoding="utf-8")
    assert SettingsStore(path).settings == Settings()
    path.write_text('["a list"]', encoding="utf-8")
    assert SettingsStore(path).settings == Settings()


def test_the_detail_pass_is_on_by_default_and_its_length_is_bounded():
    s = Settings()
    assert s.detail_pass is True and s.detail_steps == 5
    assert Settings().updated({"detail_steps": "99"}).detail_steps == 20
    assert Settings().updated({"detail_steps": 0}).detail_steps == 1
    off = Settings().updated({"detail_pass": "false"})
    assert off.detail_pass is False and "detail_pass" in off.public()


def test_texture_size_is_one_of_the_sizes_on_offer():
    assert Settings().texture_size == 2048
    for given, want in ((8192, 8192), ("8192", 8192), (8000, 8192), (5000, 4096), (3000, 2048), (1500, 1024), (700, 1024),
                        (400, 0), (0, 0), (-5, 0), (99999, 8192), ("off", 0), ("8k", 8192), ("4K", 4096), (" 2k ", 2048)):
        assert Settings().updated({"texture_size": given}).texture_size == want, given
    with pytest.raises(ValueError):
        Settings().updated({"texture_size": "huge"})


def test_mesh_detail_and_the_step_limit_are_bounded():
    s = Settings()
    assert s.mesh_detail == 1.0 and s.auto_steps is True and s.max_steps == 14
    assert s.step_limit == 0, "no step limit unless one is set"
    assert Settings().updated({"mesh_detail": "3"}).mesh_detail == 3.0
    assert Settings().updated({"mesh_detail": 0}).mesh_detail == 1.0
    assert Settings().updated({"mesh_detail": 64}).mesh_detail == 4.0
    assert Settings().updated({"step_limit": -3}).step_limit == 0
    assert Settings().updated({"step_limit": "25"}).step_limit == 25
    assert Settings().updated({"step_limit": 10 ** 9}).step_limit == 100_000
    assert Settings().updated({"auto_steps": "false"}).auto_steps is False
    assert Settings().updated({"final_render_size": 9000}).final_render_size == 4096
    assert {"mesh_detail", "texture_size", "auto_steps", "step_limit"} <= set(s.public())


def test_a_job_can_choose_its_own_quality_and_steps():
    from harness.jobs import JOB_OVERRIDES
    from harness.server import WEB_SETTINGS
    assert {"mesh_detail", "texture_size", "auto_steps", "step_limit", "max_steps"} <= set(JOB_OVERRIDES)
    assert {"mesh_detail", "texture_size", "auto_steps", "step_limit"} <= set(WEB_SETTINGS)
    assert {"codex_model", "codex_effort"} <= set(JOB_OVERRIDES) and "provider" not in JOB_OVERRIDES
    assert {"provider", "codex_model", "codex_effort", "codex_context_tokens"} <= set(WEB_SETTINGS)


def test_codex_is_the_model_unless_a_server_is_chosen():
    s = Settings()
    assert (s.provider, s.codex_model, s.codex_effort) == ("codex", "gpt-6.3-astra", "persistent")
    assert s.model_name() == "gpt-6.3-astra"
    config = s.codex()
    assert (config.model, config.effort) == ("gpt-6.3-astra", "persistent")
    budget, keep_recent, max_images = s.conversation()
    assert budget == 160000 and keep_recent >= 6 and max_images >= 24, "Codex keeps a long conversation"
    server = s.updated({"provider": "OpenAI", "model": "local-vlm"})
    assert server.provider == "openai" and server.model_name() == "local-vlm"
    assert server.conversation() == (32000, 3, 4)
    own = s.updated({"codex_model": "", "codex_effort": ""})
    assert own.codex().model == "" and own.codex().effort == "", "empty = as Codex itself is set"
    with pytest.raises(ValueError):
        s.updated({"provider": "somewhere"})


def test_a_settings_file_from_before_codex_moves_to_codex_and_loses_its_step_limit(tmp_path, clean_env):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"base_url": "http://192.168.1.211:8000/v1", "model": "", "max_steps": 14,
                                "auto_steps": True, "step_limit": 40, "mesh_detail": 4.0, "texture_size": 8192}),
                    encoding="utf-8")
    store = SettingsStore(path)
    s = store.settings
    assert (s.provider, s.codex_model, s.codex_effort, s.step_limit) == ("codex", "gpt-6.3-astra", "persistent", 0)
    assert (s.mesh_detail, s.texture_size, s.max_steps) == (4.0, 8192, 14), "everything else stays as it was saved"
    store.update({"max_steps": 12})
    on_disk = json.loads(path.read_text())
    assert on_disk["provider"] == "codex" and on_disk["step_limit"] == 0
    store.update({"step_limit": 25})
    assert SettingsStore(path).settings.step_limit == 25, "a limit that is set now is kept"
    clean_env.setenv("HH_PROVIDER", "openai")
    assert SettingsStore(path).settings.provider == "openai"
    assert json.loads(path.read_text())["provider"] == "codex"


def test_generated_textures_can_be_switched_off_and_counted():
    s = Settings()
    assert s.image_textures is True and s.max_textures == 8 and s.textures() == 8
    assert s.updated({"image_textures": "off"}).textures() == 0
    assert s.updated({"max_textures": 0}).textures() == 0
    assert s.updated({"max_textures": 99}).max_textures == 24 and s.updated({"max_textures": -3}).max_textures == 0
    assert s.updated({"max_textures": "3"}).textures() == 3
