from __future__ import annotations

import base64
import http.client
import json
import logging
import mimetypes
import random
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .config import LLMConfig


@dataclass(slots=True, frozen=True)
class CaptureMeta:
    """Conditions under which the input materials were produced. Forwarded
    to the LLM so it can interpret frame gaps + transcript precision."""
    fps: float                       # sampling rate of frames passed in this request
    window_s: float                  # window length
    overlap_s: float                 # overlap with adjacent windows
    source_fps: float | None = None  # original video fps, if probed
    width: int | None = None
    height: int | None = None
    whisper_model: str | None = None
    duration_s: float | None = None  # full video duration
    detected_language: str | None = None        # whisper-detected language code
    detected_language_probability: float | None = None
    audio_language_hint: str | None = None      # user-supplied --audio-language
    notes: str | None = None                    # free-text from --notes
    skip_identical: bool = False                # fps is a ceiling; unchanged frames dropped


@dataclass(slots=True, frozen=True)
class ChunkRequest:
    system: str
    rolling_summary: str
    tail_chunks: list[str]
    transcript_lines: list[str]
    frames: list[Path]
    window_start_s: float
    window_end_s: float
    meta: CaptureMeta | None = None
    frame_times: list[float] | None = None  # seconds per frame; set when spacing is irregular


@dataclass(slots=True, frozen=True)
class Usage:
    """Normalised token usage returned by an LLM call."""
    input_tokens: int = 0
    output_tokens: int = 0
    truncated: bool = False   # answer was cut off at max_output_tokens

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


class Provider(Protocol):
    def vision_chat(
        self, req: ChunkRequest, max_output_tokens: int
    ) -> tuple[str, Usage]: ...


def build(cfg: LLMConfig) -> Provider:
    p = cfg.provider.lower()
    if p == "dummy":
        return DummyProvider()
    ssl_context = client_ssl_context(cfg.client_cert, cfg.client_key)
    if p == "anthropic":
        return AnthropicProvider(
            model=cfg.model or "claude-sonnet-5",
            api_key=cfg.api_key,
            request_timeout=cfg.request_timeout if cfg.request_timeout is not None else _HOSTED_TIMEOUT,
            thinking=cfg.thinking,
            extra_body=dict(cfg.extra_body),
            extra_headers=dict(cfg.extra_headers),
            ssl_context=ssl_context,
        )
    if p in ("openai", "lmstudio", "openai-compat"):
        return OpenAICompatProvider(
            model=cfg.model,
            base_url=cfg.base_url or "https://api.openai.com/v1",
            api_key=cfg.api_key or "lm-studio",
            request_timeout=cfg.request_timeout if cfg.request_timeout is not None else _LOCAL_TIMEOUT,
            extra_body=dict(cfg.extra_body),
            extra_headers=dict(cfg.extra_headers),
            ssl_context=ssl_context,
        )
    raise ValueError(f"unknown llm provider: {cfg.provider}")


def client_ssl_context(cert: Path | None, key: Path | None) -> ssl.SSLContext | None:
    """TLS context that presents a client certificate (mTLS), or None when no
    certificate is configured. The server is verified against the system CAs
    as usual. Loaded once up front, so a wrong path fails before any work."""
    if cert is None:
        if key is not None:
            raise ValueError("client_key is set but client_cert is not")
        return None
    ctx = ssl.create_default_context()
    try:
        ctx.load_cert_chain(certfile=cert, keyfile=key)
    except (OSError, ssl.SSLError) as e:
        raise RuntimeError(
            f"cannot load TLS client certificate {cert}"
            + (f" with key {key}" if key else "") + f": {e}"
        ) from e
    return ctx


def _b64_image(path: Path) -> tuple[str, str]:
    mime, _ = mimetypes.guess_type(path)
    mime = mime or "image/jpeg"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return mime, data


def _frame_label(t: float) -> str:
    return f"frame at {_fmt(t)}"


def _user_text(req: ChunkRequest) -> str:
    parts: list[str] = [f"Window: [{req.window_start_s:.3f}s – {req.window_end_s:.3f}s)"]
    if req.meta is not None:
        parts.append(_meta_block(req.meta, req))
    if req.rolling_summary:
        parts.append("\n# Story so far\n" + req.rolling_summary)
    if req.tail_chunks:
        parts.append("\n# Recent witness output (verbatim tail)\n" + "\n---\n".join(req.tail_chunks))
    if req.transcript_lines:
        parts.append(
            "\n# Speech segments (whisper, this window)\n"
            "# Each line is a single utterance with word-precise timecodes.\n"
            "# Quote them verbatim inside `>` blockquotes; do not re-synthesise.\n"
            + "\n".join(req.transcript_lines)
        )
    parts.append(
        "\n# Task\n"
        "Write the witness record for this window only, following the format conventions."
    )
    return "\n".join(parts)


def _meta_block(m: CaptureMeta, req: ChunkRequest) -> str:
    spacing = (1.0 / m.fps) if m.fps else float("nan")
    lines = ["\n# Capture metadata"]
    if m.skip_identical:
        lines += [
            f"- frame sampling: change-driven, at most {m.fps:g} fps (≥ {spacing:.3f} s "
            "apart). A frame is attached only when the picture changed since the "
            "previous attached frame; a gap between timestamps means nothing "
            "visible changed.",
            f"- frames attached: {len(req.frames)} (in time order, each preceded by "
            "a `frame at MM:SS.mmm` label)",
            "- a gap between frames is a still picture, not missing footage: describe "
            "the window as you would from continuous footage and do not invent "
            "activity during the gap",
        ]
        if req.frame_times:
            if req.frame_times[0] < req.window_start_s:
                lines.append(
                    f"- the first frame predates this window: it shows the picture "
                    f"as it has been since {_fmt(req.frame_times[0])}, still "
                    f"unchanged at the window start"
                )
    else:
        lines += [
            f"- frame sampling: {m.fps:g} fps (≈ {spacing:.3f} s between attached frames)",
            f"- frames attached: {len(req.frames)} (sequential, in time order)",
        ]
    lines.append(f"- window length: {m.window_s:g} s, overlap with neighbours: {m.overlap_s:g} s")
    if m.source_fps is not None:
        lines.append(f"- original video fps: {m.source_fps:g}")
    if m.width and m.height:
        lines.append(f"- video resolution: {m.width}x{m.height}")
    if m.whisper_model:
        lines.append(f"- transcript model: faster-whisper {m.whisper_model} (word-level timestamps)")
    if m.duration_s is not None:
        lines.append(f"- total video duration: {m.duration_s:.2f} s")
    if m.audio_language_hint:
        lines.append(f"- audio language (user-supplied hint): {m.audio_language_hint}")
    if m.detected_language:
        conf = (
            f" (confidence {m.detected_language_probability:.2f})"
            if m.detected_language_probability is not None else ""
        )
        lines.append(f"- audio language (whisper-detected): {m.detected_language}{conf}")
    if m.notes:
        lines.append(f"- notes: {m.notes}")
    lines.append(
        "Note: events shorter than the frame spacing may be missed visually; "
        "rely on transcript timing for sub-frame events."
    )
    return "\n".join(lines)


# Transient failures worth retrying: rate limits, overload (Anthropic 529),
# gateway errors, and dropped connections. Timeouts are retried only where the
# caller says so (hosted APIs, where a timeout means a hung connection); on a
# local model a timeout usually means a slow model, and retrying multiplies the wait.
_RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}
_RETRY_ATTEMPTS = 6        # 1 try + 5 retries
_RETRY_BASE_DELAY = 2.0    # seconds; doubles each retry, plus jitter
_RETRY_MAX_DELAY = 60.0

# Default per-request timeouts when none is configured. A hosted API answers a
# chunk in well under a minute, so 180 s catches hung connections early; local
# models on modest hardware can legitimately take many minutes.
_HOSTED_TIMEOUT = 180.0
_LOCAL_TIMEOUT = 600.0

log = logging.getLogger("vidwit.llm")


def _post_json(
    url: str, payload: dict, headers: dict,
    timeout: float = _LOCAL_TIMEOUT, retry_timeouts: bool = False,
    ssl_context: ssl.SSLContext | None = None,
) -> dict:
    body = json.dumps(payload).encode("utf-8")
    for attempt in range(1, _RETRY_ATTEMPTS + 1):
        req = urllib.request.Request(url, data=body, method="POST")
        for k, v in headers.items():
            req.add_header(k, v)
        req.add_header("Content-Type", "application/json")
        retry_after: float | None = None
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ssl_context) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            if e.code not in _RETRY_STATUS or attempt == _RETRY_ATTEMPTS:
                raise RuntimeError(f"HTTP {e.code} from {url}: {detail}") from e
            reason = f"HTTP {e.code}"
            retry_after = _parse_retry_after(e.headers.get("retry-after"))
        except (urllib.error.URLError, ConnectionError, TimeoutError, http.client.HTTPException) as e:
            if (_is_timeout(e) and not retry_timeouts) or attempt == _RETRY_ATTEMPTS:
                raise
            reason = "timed out" if _is_timeout(e) else (str(getattr(e, "reason", e)) or type(e).__name__)
        delay = retry_after if retry_after is not None else min(
            _RETRY_BASE_DELAY * 2 ** (attempt - 1), _RETRY_MAX_DELAY,
        ) + random.uniform(0, 1)
        log.warning("LLM request failed (%s); retry %d/%d in %.1fs",
                    reason, attempt, _RETRY_ATTEMPTS - 1, delay)
        time.sleep(delay)
    raise AssertionError("unreachable")


def _is_timeout(e: BaseException) -> bool:
    reason = getattr(e, "reason", e)
    return isinstance(reason, TimeoutError) or isinstance(e, TimeoutError)


def _parse_retry_after(value: str | None) -> float | None:
    try:
        return min(float(value), _RETRY_MAX_DELAY) if value else None
    except ValueError:
        return None  # HTTP-date form; fall back to exponential backoff


class DummyProvider:
    """No-network placeholder. Useful for scaffolding + offline tests."""

    def vision_chat(self, req: ChunkRequest, max_output_tokens: int) -> tuple[str, Usage]:
        ts = f"[{_fmt(req.window_start_s)} – {_fmt(req.window_end_s)})"
        body = [
            f"### {ts} — (dummy chunk)",
            "",
            f"_DummyProvider: {len(req.frames)} frames, "
            f"{len(req.transcript_lines)} transcript lines._",
            "",
        ]
        if req.transcript_lines:
            body.append("> " + " ".join(req.transcript_lines))
        return "\n".join(body), Usage()


class AnthropicProvider:
    """Anthropic Messages API via raw HTTPS (no SDK)."""

    API_URL = "https://api.anthropic.com/v1/messages"
    API_VERSION = "2023-06-01"

    def __init__(
        self,
        model: str,
        api_key: str | None,
        request_timeout: float = 600.0,
        thinking: str | None = None,
        extra_body: dict | None = None,
        extra_headers: dict | None = None,
        ssl_context: ssl.SSLContext | None = None,
    ):
        if not api_key:
            raise RuntimeError("anthropic provider needs api_key (ANTHROPIC_API_KEY)")
        if thinking not in (None, "off", "adaptive"):
            raise ValueError(f"thinking must be 'off' or 'adaptive', got {thinking!r}")
        self.model = model
        self.api_key = api_key
        self.request_timeout = request_timeout
        self.thinking = thinking
        self.extra_body = extra_body or {}
        self.extra_headers = extra_headers or {}
        self.ssl_context = ssl_context

    def vision_chat(self, req: ChunkRequest, max_output_tokens: int) -> tuple[str, Usage]:
        content: list[dict] = []
        for i, f in enumerate(req.frames):
            if req.frame_times:
                content.append({"type": "text", "text": _frame_label(req.frame_times[i])})
            mime, data = _b64_image(f)
            content.append({
                "type": "image",
                "source": {"type": "base64", "media_type": mime, "data": data},
            })
        content.append({"type": "text", "text": _user_text(req)})
        payload = {
            "model": self.model,
            "max_tokens": max_output_tokens,
            "system": req.system,
            "messages": [{"role": "user", "content": content}],
        }
        if self.thinking:
            payload["thinking"] = {"type": "disabled" if self.thinking == "off" else "adaptive"}
        payload.update(self.extra_body)
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": self.API_VERSION,
            **self.extra_headers,
        }
        data = _post_json(
            self.API_URL, payload, headers,
            timeout=self.request_timeout, retry_timeouts=True,
            ssl_context=self.ssl_context,
        )
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        u = data.get("usage") or {}
        usage = Usage(
            input_tokens=int(u.get("input_tokens") or 0),
            output_tokens=int(u.get("output_tokens") or 0),
            truncated=data.get("stop_reason") == "max_tokens",
        )
        return text, usage


class OpenAICompatProvider:
    """OpenAI Chat Completions schema (works for OpenAI + LM Studio)."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str,
        request_timeout: float = 600.0,
        extra_body: dict | None = None,
        extra_headers: dict | None = None,
        ssl_context: ssl.SSLContext | None = None,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.request_timeout = request_timeout
        self.extra_body = extra_body or {}
        self.extra_headers = extra_headers or {}
        self.ssl_context = ssl_context

    def vision_chat(self, req: ChunkRequest, max_output_tokens: int) -> tuple[str, Usage]:
        content: list[dict] = []
        for i, f in enumerate(req.frames):
            if req.frame_times:
                content.append({"type": "text", "text": _frame_label(req.frame_times[i])})
            mime, data = _b64_image(f)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{data}"},
            })
        content.append({"type": "text", "text": _user_text(req)})
        payload = {
            "model": self.model,
            "max_tokens": max_output_tokens,
            "messages": [
                {"role": "system", "content": req.system},
                {"role": "user", "content": content},
            ],
            **self.extra_body,
        }
        headers = {"Authorization": f"Bearer {self.api_key}", **self.extra_headers}
        data = _post_json(
            f"{self.base_url}/chat/completions", payload, headers,
            timeout=self.request_timeout, ssl_context=self.ssl_context,
        )
        u = data.get("usage") or {}
        choices = data.get("choices") or []
        usage = Usage(
            input_tokens=int(u.get("prompt_tokens") or 0),
            output_tokens=int(u.get("completion_tokens") or 0),
            truncated=bool(choices) and choices[0].get("finish_reason") == "length",
        )
        if not choices:
            return "", usage
        msg = choices[0].get("message", {})
        return (msg.get("content") or ""), usage


def _fmt(t: float) -> str:
    m, s = divmod(t, 60)
    return f"{int(m):02d}:{s:06.3f}"
