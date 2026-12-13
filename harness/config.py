"""Settings: defaults, validation and persistence."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from .codex import DEFAULT_EFFORT, DEFAULT_MODEL, CodexConfig
from .llm import LLMConfig, LLMError, normalize_base_url

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
DEFAULT_BASE_URL = "http://192.168.1.211:8000/v1"
PROVIDERS = ("codex", "openai")
# With Codex the conversation is kept much longer than with a small local model: its models read 250,000 tokens
# and more, and a thread that is only added to answers from the prompt cache.
CODEX_KEEP_RECENT = 6
CODEX_MAX_IMAGES = 24


def data_dir() -> Path:
    return Path(os.environ.get("HH_DATA") or (ROOT / "data")).resolve()


@dataclass
class Settings:
    # --- the model
    provider: str = "codex"            # codex: OpenAI's Codex and its ChatGPT sign-in | openai: an OpenAI-compatible server
    codex_model: str = DEFAULT_MODEL   # "" = the model Codex itself is set to (~/.codex/config.toml)
    codex_effort: str = DEFAULT_EFFORT  # reasoning effort; "" = the one Codex itself is set to
    codex_context_tokens: int = 160000  # the conversation budget with Codex
    # --- model server (provider "openai")
    base_url: str = DEFAULT_BASE_URL
    api_key: str = ""
    model: str = ""                    # empty = first suitable model the server lists
    temperature: float = 0.6
    top_p: float = 0.0                 # 0 = server default
    max_tokens: int = 0                # 0 = server default (reasoning tokens count against it)
    reasoning_effort: str = ""         # "" = server default; passed through verbatim otherwise
    extra_body: dict = field(default_factory=dict)
    request_timeout: float = 900.0
    # --- agent
    max_steps: int = 14                # the plan when the model names no number of its own; the fixed budget if auto_steps is off
    auto_steps: bool = True            # the model plans how many steps it needs and can take more when it is not finished
    step_limit: int = 0                # with auto_steps: the most steps one job may take (main build + detail pass);
                                       # 0 = no limit, the job ends when the model says it is done
    followup_steps: int = 6
    blueprint: bool = True
    blueprint_rounds: int = 1          # how often the model may correct the blockout
    final_check: bool = True           # one critical look before finishing (used when the detail pass is off)
    detail_pass: bool = True           # after the main build: close-up comparison, flush colour areas, small details
    detail_steps: int = 5              # how many steps the detail pass may take
    context_tokens: int = 32000
    keep_recent: int = 3
    max_images: int = 4
    # --- spatial feedback
    annotate: bool = True              # rulers, ground grid, object markers
    silhouette: bool = True            # silhouette comparison with the reference
    outline: bool = True               # draw the reference outline on the matched view
    colour_check: bool = True          # compare the colour of large parts with the reference
    tile: int = 448                    # size of one feedback tile in pixels
    # --- output quality
    mesh_detail: float = 1.0           # mesh resolution: 1 = the style's own, 2 = twice as fine in every direction ... 4
    texture_size: int = 2048           # bake texture maps of this size into the final model: 0 (off), 1024 ... 8192
    image_textures: bool = True        # the model may ask for generated images as textures (Codex's image skill)
    max_textures: int = 8              # ... at most this many in one job: each takes about half a minute of the plan
    # --- blender
    blender_path: str = ""             # empty = newest supported install
    render_engine: str = "auto"        # auto | eevee | workbench | cycles
    step_timeout: float = 120.0
    final_render_size: int = 1024
    final_render_samples: int = 64
    allow_unsafe: bool = False         # skip the code guard (only for models and images you trust)

    _LIMITS = {
        "temperature": (0.0, 2.0), "top_p": (0.0, 1.0), "max_tokens": (0, 200_000), "request_timeout": (30.0, 7200.0),
        "max_steps": (1, 60), "step_limit": (0, 100_000), "followup_steps": (1, 30), "detail_steps": (1, 20),
        "blueprint_rounds": (0, 4), "mesh_detail": (1.0, 4.0), "texture_size": (0, 8192), "max_textures": (0, 24),
        "context_tokens": (6000, 2_000_000), "codex_context_tokens": (16000, 2_000_000),
        "keep_recent": (1, 12), "max_images": (1, 16), "tile": (256, 768), "step_timeout": (10.0, 1800.0),
        "final_render_size": (256, 4096), "final_render_samples": (1, 512),
    }
    TEXTURE_SIZES = (0, 1024, 2048, 4096, 8192)

    def public(self) -> dict:
        d = asdict(self)
        d["api_key"] = ""
        d["has_api_key"] = bool(self.api_key)
        return d

    def updated(self, changes: dict[str, Any] | None) -> "Settings":
        """A validated copy with `changes` applied; unknown keys are ignored."""
        current = asdict(self)
        types = {f.name: f.type for f in fields(self)}
        for key, value in (changes or {}).items():
            if key not in types or value is None:
                continue
            kind = type(current[key])
            if key == "texture_size" and isinstance(value, str):          # "8k", "4K", "off"
                word = value.strip().lower()
                if word in ("off", "none", "no", "false", ""):
                    value = 0
                elif word.endswith("k") and word[:-1].isdigit():
                    value = int(word[:-1]) * 1024
            try:
                if kind is bool:
                    value = value if isinstance(value, bool) else str(value).strip().lower() in ("1", "true", "yes", "on")
                elif kind is int:
                    value = int(float(value))
                elif kind is float:
                    value = float(value)
                elif kind is dict:
                    if isinstance(value, str):
                        value = json.loads(value) if value.strip() else {}
                    if not isinstance(value, dict):
                        raise ValueError("must be a JSON object")
                else:
                    value = str(value).strip()
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid value for {key}: {exc}") from None
            if key in self._LIMITS:
                lo, hi = self._LIMITS[key]
                value = kind(min(hi, max(lo, value)))
            current[key] = value
        if current["render_engine"] not in ("auto", "eevee", "workbench", "cycles"):
            current["render_engine"] = "auto"
        current["provider"] = current["provider"].lower()
        if current["provider"] not in PROVIDERS:
            raise ValueError(f"invalid value for provider: it is one of {', '.join(PROVIDERS)}")
        # a texture is a power of two: "8k" is 8192; anything in between goes to the nearest size on offer
        current["texture_size"] = min(self.TEXTURE_SIZES, key=lambda size: abs(size - current["texture_size"]))
        return Settings(**current)

    def llm(self) -> LLMConfig:
        return LLMConfig(base_url=self.base_url, api_key=self.api_key, model=self.model,
                         temperature=self.temperature, top_p=self.top_p or None, max_tokens=self.max_tokens,
                         reasoning_effort=self.reasoning_effort, extra_body=dict(self.extra_body),
                         timeout=self.request_timeout)

    def codex(self) -> CodexConfig:
        return CodexConfig(model=self.codex_model, effort=self.codex_effort)

    def textures(self) -> int:
        """How many generated textures a job may ask for; 0 = the model works with plain colours only."""
        return self.max_textures if self.image_textures else 0

    def model_name(self) -> str:
        """The model a job asks for ('' = the server's or Codex's own choice)."""
        return self.codex_model if self.provider == "codex" else self.model

    def conversation(self) -> tuple[int, int, int]:
        """What the conversation with the model may hold: tokens, recent steps kept in full, pictures."""
        if self.provider == "codex":
            return (self.codex_context_tokens, max(self.keep_recent, CODEX_KEEP_RECENT),
                    max(self.max_images, CODEX_MAX_IMAGES))
        return self.context_tokens, self.keep_recent, self.max_images


def same_server(a: str, b: str) -> bool:
    """Do two base URLs name the same model server?"""
    try:
        return normalize_base_url(a).lower() == normalize_base_url(b).lower()
    except LLMError:
        return False


class SettingsStore:
    """Settings in a JSON file. HH_PROVIDER / HH_BASE_URL / HH_API_KEY / HH_MODEL override the file while the
    process runs; a value that came from the environment is never written into the file."""

    ENV = (("HH_PROVIDER", "provider"), ("HH_BASE_URL", "base_url"), ("HH_API_KEY", "api_key"), ("HH_MODEL", "model"))

    def __init__(self, path: Path):
        self.path = path
        self.saved = Settings()          # what the file holds
        self.settings = Settings()       # what is in effect (file + environment)
        self.load()

    def load(self) -> Settings:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            raw = dict(raw) if isinstance(raw, dict) else {}
            if "provider" not in raw:
                # A file from before Codex. The model is Codex's from now on, and the step limit that those
                # versions wrote into every file (40) goes: a job ends when the model says it is done.
                raw.pop("step_limit", None)
            self.saved = Settings().updated(raw)
        except (OSError, ValueError):
            self.saved = Settings()
        over = {key: os.environ[env] for env, key in self.ENV if os.environ.get(env)}
        self.settings = self.saved.updated(over) if over else self.saved
        return self.settings

    def update(self, changes: dict[str, Any]) -> Settings:
        changes = dict(changes or {})
        if changes.pop("clear_api_key", False):
            changes["api_key"] = ""
        elif not changes.get("api_key"):
            changes.pop("api_key", None)          # an empty field means "keep the stored key" ...
            if changes.get("base_url") and self.settings.api_key \
                    and not same_server(str(changes["base_url"]), self.settings.base_url):
                changes["api_key"] = ""           # ... but a key is only ever sent to the server it was entered for
        self.settings = self.settings.updated(changes)
        keep = asdict(self.settings)
        for env, key in self.ENV:
            if os.environ.get(env) and key not in changes:
                keep[key] = getattr(self.saved, key)
        self.saved = Settings(**keep)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self.saved), indent=2), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)                  # the file can hold an API key (no effect on Windows)
        except OSError:
            pass
        os.replace(tmp, self.path)
        return self.settings
