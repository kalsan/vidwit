# Changelog

All notable changes to vidwit are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- An optional TLS client certificate for the LLM endpoint (`client_cert`
  and `client_key` in `[llm]`, `--client-cert`/`--client-key`,
  `VIDWIT_LLM_CLIENT_CERT`/`VIDWIT_LLM_CLIENT_KEY`), so vidwit can reach a
  self-hosted model behind mutual TLS over the internet instead of only
  through the LAN or a VPN. Unset, requests are made as before. A missing
  or unreadable certificate fails at start-up, before any transcription.
- Extra HTTP headers for every LLM request (`[llm.extra_headers]` or a
  repeatable `--header 'Name: value'`), for gateways and proxies in front
  of a model that are steered by request headers.

### Changed
- The LLM provider is set up before transcription instead of after it, so a
  missing Anthropic API key or certificate is reported at once rather than
  after whisper has run.

## [1.5.0] - 2026-09-29

### Changed
- The default Anthropic model is `claude-sonnet-5` instead of
  `claude-sonnet-4-6`, also in the `vidwit init` template. On busy screen
  recordings it produced equally complete witness records at about 30% lower
  cost. Claude Sonnet 5.5 was also measured: same content, but about 14% more
  expensive through longer answers. Note that Sonnet 5.5 rejects
  `--thinking off`.
- The README explains how `mpdecimate` decides what counts as a change and
  recommends `--mpdecimate 'hi=64*255:lo=64*5:frac=0.02'` for full-resolution
  screen recordings, where cursor, spinner and counter movement otherwise
  keeps nearly every frame. Measured on a chat-heavy 1280×720 recording: 34%
  fewer frames and about 21% fewer tokens, same content. The `vidwit init`
  template carries the same example instead of the previous one, which
  barely helped.

### Fixed
- Whisper no longer conditions each segment on the previous text, which let
  a hallucinated phrase repeat itself for the rest of the audio. On a 44-min
  German screen recording, one run collapsed from minute 13 on into 156
  consecutive "Okay." and lost two thirds of its speech, including a whole
  phone call, and a rerun looped again in other places; without
  conditioning, the same audio transcribed cleanly (longest repeat: 3
  words). Voice-activity filtering also avoided the loop
  but dropped the quieter voice of a call partner, so it is not used.
- A transcript with 10 or more identical words in a row now logs a warning
  with the affected time range, since that almost always means whisper
  looped and the speech there is missing.
- The time range in each block header (and so in the table of contents) now
  comes from the planned window instead of the model; only the model's title
  and tag are kept. With `--skip-identical-frames` the model often copied the
  timestamp of the last kept frame over still stretches, so several windows
  had the same range and the table of contents was out of order. Cached
  chunks are corrected on resume, and a block without a header gets one.

## [1.4.1] - 2026-09-28

### Changed
- The default `max_output_tokens` is 8192 instead of 2048. Thinking models such
  as Claude Sonnet 5 regularly use 1.6k–3.7k output tokens per window on busy
  screen recordings, so 2048 cut answers off. Only the tokens actually used are
  billed. A `vidwit.toml` that sets `max_output_tokens` explicitly still wins.

### Fixed
- An answer cut off at the output limit is retried once with double the budget
  (up to 16384). If it is still cut off, the window is kept with a visible
  `[⚠ output truncated …]` warning, which also appears under content warnings,
  and the next resume redoes it. Before, a truncated window was cached as
  finished and never redone.

## [1.4.0] - 2026-09-28

### Added
- `--thinking off|adaptive` (`thinking` under `[llm]`): control the thinking of
  Anthropic models. Without it the model's own default applies. On Claude
  Sonnet 5, `off` measurably worsened witness records (summarised instead of
  verbatim on-screen text, paraphrased narration), so leave it unset unless a
  model needs it.
- Each chunk's log line now splits tokens into input and output, and a warning
  is logged when an answer is cut off at `max_output_tokens`.

### Changed
- The default prompt now requires on-screen text (chat messages, AI replies,
  e-mails, form fields) to be quoted in full instead of shortened with "…", and
  forbids repeating a speech quote outside the window it belongs to. Both
  mistakes were observed on Claude Sonnet 5 with busy screen recordings; the
  rules also apply to the `vidwit init` prompt template.

## [1.3.0] - 2026-09-28

### Added
- `--output-language LANG` (`output_language` under `[defaults]`): write all
  descriptions, block titles and summaries in the given language, while quotes
  of speech and on-screen text stay verbatim. Without it the model picks the
  language, which can differ from one run to the next.

### Changed
- Anthropic requests now default to a 180 s timeout, and timeouts are retried
  like dropped connections: on a hosted API a timeout means a hung connection,
  not a slow model. OpenAI-compatible / LM Studio requests keep 600 s and still
  fail on timeout. `--timeout` overrides both.

### Fixed
- `request_timeout` and `extra_body` set in `vidwit.toml` were silently reset
  to their defaults when environment variables were applied.

## [1.2.1] - 2026-09-25

### Fixed
- LLM requests are retried on transient failures instead of aborting the run:
  dropped connections and HTTP 408/409/429/5xx/529, up to 5 retries with
  exponential backoff (honouring `retry-after`). Timeouts and other 4xx errors
  still fail immediately.

## [1.2.0] - 2026-09-25

### Added
- `--skip-identical-frames` flag (`skip_identical_frames` under `[defaults]`):
  keep a frame only if it differs from the last kept one, so `--fps` becomes a
  maximum rate reached only during continuous movement. Aimed at screen
  recordings, where long still stretches otherwise cost tokens for identical
  frames. Detection uses ffmpeg's `mpdecimate` on the downscaled frames;
  `--mpdecimate OPTS` tunes it. Each frame sent to the LLM is labelled with its
  timestamp, the capture metadata tells the model that gaps are still pictures,
  and a window without a change at its start also receives the last kept frame
  before it. Requires ffmpeg ≥ 5.1.

### Changed
- Resume now re-extracts cached frames when fps, frame size or the
  identical-frame settings differ from the cached run.

## [1.1.0] - 2026-06-04

### Added
- `--transcript FILE` flag: use a pre-computed transcript JSON instead of
  running whisper. Accepts both the vidwit-native `{words:[...]}` shape and the
  segment-level faster-whisper / openai-whisper `{segments:[...]}` shape; each
  segment is expanded into evenly-timed pseudo-words so downstream
  window-slicing stays aligned. Single-input only — rejected with multiple
  inputs, since one transcript cannot describe a batch.

## [1.0.0] - 2026-05-26

First public release.

### Added
- Core pipeline: iterate fixed-length time windows over a video, sampling
  frames and whisper word-level transcript per window, and assemble the
  per-window LLM results into one Markdown document with verbatim transcript
  citations and speaker labels.
- LLM providers: `anthropic`, `openai`, `lmstudio`, `dummy`.
- LLM tuning: `--timeout`, `--extra-body` (repeatable, merged into the
  chat-completions payload), `--max-tokens` (cumulative per-video token cap;
  abort and assemble what is done).
- Prompt safeguards and output sanitizing tuned for less capable local models,
  including handling of unreliable transcripts and burned-in subtitles
  (`[⚠ transcript unreliable]`).
- Frame autoscaling (`--frame-width`, `--frame-height`) to optimize for vision
  LLMs.
- Resume by default: cached transcript, frames, and chunks reused from scratch;
  `--no-resume` to force re-run.
- Path overrides (`--paths home:DIR`, `--paths temp:DIR`), `-o/--output`,
  multi-input and directory recursion, custom `--prompt`, `--default-speaker`,
  `--audio-language`, `--notes`.
- CI and packaging for publishing to PyPI.

[1.5.0]: https://github.com/kalsan/vidwit/compare/v1.4.1...v1.5.0
[1.4.1]: https://github.com/kalsan/vidwit/compare/v1.4.0...v1.4.1
[1.4.0]: https://github.com/kalsan/vidwit/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/kalsan/vidwit/compare/v1.2.1...v1.3.0
[1.2.1]: https://github.com/kalsan/vidwit/compare/v1.2.0...v1.2.1
[1.2.0]: https://github.com/kalsan/vidwit/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/kalsan/vidwit/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/kalsan/vidwit/releases/tag/v1.0.0
