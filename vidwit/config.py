from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path


DEFAULT_VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".webm", ".avi")

CONFIG_FILENAME = "vidwit.toml"


@dataclass(slots=True)
class LLMConfig:
    provider: str = "dummy"  # "anthropic" | "openai" | "lmstudio" | "dummy"
    model: str = ""
    base_url: str | None = None
    api_key: str | None = None
    max_output_tokens: int = 8192           # room for thinking models; only used tokens are billed
    request_timeout: float | None = None    # seconds; None = provider default (anthropic 180, local 600)
    thinking: str | None = None             # anthropic: "off" | "adaptive"; None = model default
    extra_body: dict = field(default_factory=dict)  # merged into chat-completions payload
    extra_headers: dict = field(default_factory=dict)  # added to every LLM HTTP request
    client_cert: Path | None = None         # PEM client certificate for mTLS endpoints
    client_key: Path | None = None          # PEM private key; None = key is inside client_cert


@dataclass(slots=True)
class Config:
    fps: float = 1.0
    window: float = 10.0
    overlap: float = 1.0
    overwrite: bool = False
    resume: bool = True  # reuse cached transcript/frames/chunks from scratch dir
    keep_scratch: bool = False
    jobs: int = field(default_factory=lambda: max(1, os.cpu_count() or 1))
    paths_home: Path | None = None  # final .md output dir override
    paths_temp: Path | None = None  # scratch dir override
    video_exts: tuple[str, ...] = DEFAULT_VIDEO_EXTS
    default_speaker: str | None = None
    prompt_path: Path | None = None
    whisper_model: str = "small"
    whisper_device: str = "auto"  # "auto" | "cpu" | "cuda"
    transcript_path: Path | None = None  # external transcript JSON; skips whisper
    audio_language: str | None = None  # ISO code, e.g. "de"; forces whisper language
    notes: str | None = None           # free-text forwarded to LLM capture metadata
    output_override: Path | None = None  # explicit -o/--output path; single-input only
    output_language: str | None = None # language for the written descriptions; quotes stay verbatim
    frame_width: int = 256             # downscale frames to fit within W x H (aspect preserved)
    frame_height: int = 144
    skip_identical_frames: bool = False  # drop frames near-identical to the last kept one; fps = ceiling
    mpdecimate: str = ""               # ffmpeg mpdecimate options for skip_identical_frames ("" = ffmpeg defaults)
    max_tokens: int | None = None      # cumulative LLM token cap per video; abort + assemble when exceeded
    llm: LLMConfig = field(default_factory=LLMConfig)


def from_env(base: Config | None = None) -> Config:
    cfg = base or Config()
    env = os.environ
    return replace(
        cfg,
        whisper_model=env.get("VIDWIT_WHISPER_MODEL", cfg.whisper_model),
        whisper_device=env.get("VIDWIT_WHISPER_DEVICE", cfg.whisper_device),
        llm=replace(
            cfg.llm,
            provider=env.get("VIDWIT_LLM_PROVIDER", cfg.llm.provider),
            model=env.get("VIDWIT_LLM_MODEL", cfg.llm.model),
            base_url=env.get("VIDWIT_LLM_BASE_URL", cfg.llm.base_url),
            api_key=env.get(
                "VIDWIT_LLM_API_KEY",
                env.get("ANTHROPIC_API_KEY") or env.get("OPENAI_API_KEY") or cfg.llm.api_key,
            ),
            max_output_tokens=int(
                env.get("VIDWIT_LLM_MAX_OUTPUT_TOKENS", cfg.llm.max_output_tokens)
            ),
            client_cert=_env_path("VIDWIT_LLM_CLIENT_CERT", cfg.llm.client_cert),
            client_key=_env_path("VIDWIT_LLM_CLIENT_KEY", cfg.llm.client_key),
        ),
    )


def _env_path(name: str, default: Path | None) -> Path | None:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default


def from_file(path: Path, base: Config | None = None) -> Config:
    """Load TOML config. Unknown keys ignored. Empty/missing file → base unchanged."""
    cfg = base or Config()
    if not path.exists():
        return cfg
    data = tomllib.loads(path.read_text(encoding="utf-8"))

    defaults = data.get("defaults", {}) or {}
    cfg = replace(
        cfg,
        fps=float(defaults.get("fps", cfg.fps)),
        window=float(defaults.get("window", cfg.window)),
        overlap=float(defaults.get("overlap", cfg.overlap)),
        jobs=int(defaults.get("jobs", cfg.jobs)),
        default_speaker=defaults.get("default_speaker", cfg.default_speaker),
        prompt_path=Path(defaults["prompt"]).expanduser() if "prompt" in defaults else cfg.prompt_path,
        frame_width=int(defaults.get("frame_width", cfg.frame_width)),
        frame_height=int(defaults.get("frame_height", cfg.frame_height)),
        skip_identical_frames=bool(defaults.get("skip_identical_frames", cfg.skip_identical_frames)),
        mpdecimate=str(defaults.get("mpdecimate", cfg.mpdecimate)),
        max_tokens=defaults.get("max_tokens", cfg.max_tokens),
        output_language=defaults.get("output_language", cfg.output_language),
    )

    whisper = data.get("whisper", {}) or {}
    cfg = replace(
        cfg,
        whisper_model=whisper.get("model", cfg.whisper_model),
        whisper_device=whisper.get("device", cfg.whisper_device),
    )

    video = data.get("video", {}) or {}
    cfg = replace(
        cfg,
        audio_language=video.get("audio_language", cfg.audio_language),
        notes=video.get("notes", cfg.notes),
    )

    llm_data = data.get("llm", {}) or {}
    eb = llm_data.get("extra_body") or {}
    eh = llm_data.get("extra_headers") or {}
    cfg = replace(
        cfg,
        llm=LLMConfig(
            provider=llm_data.get("provider", cfg.llm.provider),
            model=llm_data.get("model", cfg.llm.model),
            base_url=llm_data.get("base_url", cfg.llm.base_url),
            api_key=llm_data.get("api_key", cfg.llm.api_key),
            max_output_tokens=int(llm_data.get("max_output_tokens", cfg.llm.max_output_tokens)),
            request_timeout=(
                float(llm_data["request_timeout"]) if "request_timeout" in llm_data
                else cfg.llm.request_timeout
            ),
            thinking=llm_data.get("thinking", cfg.llm.thinking),
            extra_body=dict(eb) if isinstance(eb, dict) else {},
            extra_headers=(
                {str(k): str(v) for k, v in eh.items()} if isinstance(eh, dict) else {}
            ),
            client_cert=(
                Path(llm_data["client_cert"]).expanduser() if "client_cert" in llm_data
                else cfg.llm.client_cert
            ),
            client_key=(
                Path(llm_data["client_key"]).expanduser() if "client_key" in llm_data
                else cfg.llm.client_key
            ),
        ),
    )

    paths = data.get("paths", {}) or {}
    cfg = replace(
        cfg,
        paths_home=Path(paths["home"]).expanduser() if "home" in paths else cfg.paths_home,
        paths_temp=Path(paths["temp"]).expanduser() if "temp" in paths else cfg.paths_temp,
    )
    return cfg


def find_config_file() -> Path | None:
    """Search standard locations for a vidwit.toml. First hit wins."""
    cwd = Path.cwd() / CONFIG_FILENAME
    xdg = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    home = xdg / "vidwit" / CONFIG_FILENAME
    for cand in (cwd, home):
        if cand.is_file():
            return cand
    return None
