# Changelog

All notable changes to this project are documented here.
The format is based on [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

### Added
- **One-step macOS installer** (`installer/`) — double-click "Install Hinglish
  Transcriber" (or a Terminal one-liner). Installs a private Python via a pinned,
  checksum-verified `uv`, hash-locked packages, the pinned model, the drag-and-drop
  app and automatic transcription, then proves it with a test transcription. No
  Xcode, Homebrew or admin password needed. Self-healing: every step is idempotent
  and resumable, a daily health check repairs breakage, and the launcher repairs a
  broken installation and retries the file. Repair/Uninstall from the same app.
- The engine needs no system ffmpeg (bundled via imageio-ffmpeg) and no torchaudio
  audio backend; the default model revision is pinned and loads fully offline.
- **Folder watcher (macOS)** — `scripts/install-watcher.sh DIR` transcribes new
  recordings automatically and opens the transcript (LaunchAgent + a tiny applet
  that holds the folder permission; backlog untouched; files still being
  written are waited for; changed files retried at most 3 times; edited
  transcripts never overwritten). `--voice-memos` also imports new Voice Memos
  recordings (iPhone ones included) — needs Full Disk Access for the applet; read
  the security trade-off in `docs/WATCHER.md` first.
- **Accuracy harness** (`evaluation/`, see `docs/ACCURACY.md`) — Hinglish-aware
  WER/CER (romanisation folding), term recall/precision, paired block bootstrap,
  atomic experiment runs, and a pre-registered keep/reject rule.
- `PipelineOptions` (+ `--option key=value`): typed, validated decoding knobs
  whose defaults reproduce the original pipeline exactly; per-segment seeding
  makes runs reproducible (temperature fallback used to sample unseeded).
- Launcher (`scripts/transcribe-wrapper.sh`): one transcription at a time,
  per-run logs, default args from `~/.config/hinglish-transcriber/transcriber.args`.
- **SRT/VTT/JSON export** (`formats.py` + `--format txt,srt,vtt,json` on the CLI
  and daemon) — per-segment timestamps written as subtitles or JSON.
- **Expanded test suite → 62 tests** with property-based (Hypothesis), golden-file,
  and fuzz tests; added `ruff`, `bandit`, and `pytest-cov` to dev tooling + CI
  (see `docs/TESTING.md`). Fuzz-testing caught a NaN/Inf crash in the timestamp
  formatter before it shipped.
- **Investigated a faster-whisper / CTranslate2 backend** — conversion succeeds
  but this model yields unusable output (Devanagari gibberish + NaN features)
  through CTranslate2, so it was **not** shipped; `transformers` remains the
  supported path. See the Roadmap note in the README.
- **Persistent daemon mode** (`server.py` + `client.py` + `protocol.py`) — loads
  the Whisper model **once** and serves jobs over a token-authenticated,
  loopback-only (`127.0.0.1`) socket, eliminating the per-run model reload.
  `client.py transcribe` auto-detects a running daemon and falls back to
  in-process one-shot otherwise. See `docs/DAEMON.md`. Implements the design
  agreed when resolving the LLD's CRITICAL blockers (synchronous connection-
  scoped delivery, path allowlist, bounded queue → BUSY, token auth).
- **`engine.py`** — reusable, model-resident `TranscriberEngine` extracted from
  `transcribe.py`; both the CLI and the daemon share one orchestration (lazy
  model load preserves the empty-VAD skip for the one-shot CLI).
- **Test suite** (`tests/`) — 46 pytest tests: engine helpers, the wire protocol
  (codec/validation/framing), and the daemon (auth, path allowlist, version
  rejection, BUSY backpressure, shutdown) using a model-free FakeEngine.
- **Continuous integration** (`.github/workflows/ci.yml`) — cross-platform test
  matrix (Ubuntu / macOS / Windows × Python 3.9 & 3.12) plus a `black` lint job.
- `requirements-dev.txt` for development/test dependencies.
- Code-review report at `docs/CODE-REVIEW.md`.

### Fixed (accuracy-study groundwork)
- **Decoder language token is now `en` (was `hi`).** This fine-tune was trained
  with `<|en|>` for romanised Hinglish (it detects `en` with p≈1.0, and its
  model card decodes with `en`); forcing `hi` silently dropped whole segments
  (empty segments 10/40 → 5/40 on the dev set; silver-reference WER also fell
  ~2.4 pt, though the arbiters share the `en` token). `--option language=hi`
  restores the old behaviour and is right for stock Whisper models.
- The engine no longer writes a 0-byte transcript when VAD found speech but
  nothing decoded — it raises `EmptyTranscriptError` (and drops the model's
  literal `nan.` artifact, not only exact `nan`).
- Launcher: `set -e` exited before failures could be reported; concurrent
  drops each loaded the model in parallel; a stale `.txt` could be reported as new.
- `format_timestamp` overflowed on huge finite values (found by Hypothesis).
- `requirements-dev.txt` was ignored by the `*.txt` rule, so CI could not install it.

### Fixed (from the internal code review — see docs/CODE-REVIEW.md)
- **CRITICAL** — On CUDA (`fp16`), the processor output was cast wholesale with
  `.to(device, dtype)`, which corrupted the integer `attention_mask`. Now only
  `input_features` is cast to the compute dtype.
- **CRITICAL** — The preprocessing temp-WAV could leak if an error occurred
  before the `try` block. `wav_path` is now initialised to `None`, preprocessing
  runs inside the `try`, and the `finally` cleanup is guarded.
- **HIGH** — Inference now runs under `model.eval()` + `torch.inference_mode()`
  (lower memory, no autograd graph).
- **HIGH** — When VAD detects no speech, an empty transcript is written and the
  (costly) model load is skipped entirely.
- **HIGH** — `notify()` in `transcribe-wrapper.sh` now escapes `"`/`\` before
  interpolating into `osascript`, preventing AppleScript injection via crafted
  filenames.
- **MEDIUM** — Model/processor loading is wrapped with a friendly error message
  instead of a raw traceback; the `--prompt` file is read via a context manager;
  the top-level entry point catches exceptions and `KeyboardInterrupt`.
- **MEDIUM** — The macOS droplet AppleScript uses `quoted form of wrapperPath()`
  so repo paths containing spaces/quotes work.
- **LOW** — `transcribe-wrapper.sh` honours `--output` when opening the result
  on macOS; pipeline step comments renumbered consistently (1 → 6).

### Changed
- `transcribe.py` reformatted with `black` for consistent style.

## [v5] — portable engine
- Device auto-detection (CUDA ▸ MPS ▸ CPU) with per-device dtype.
- Configurable model, input directory, domain prompt, correction dictionary,
  and output path via CLI flags.
- Cross-platform launchers (bash wrapper, Windows `.bat`, macOS droplet).
