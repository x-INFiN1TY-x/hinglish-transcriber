# Changelog

All notable changes to this project are documented here.
The format is based on [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

### Added
- **Test suite** (`tests/test_transcribe.py`) — 24 pytest unit tests covering
  device/dtype resolution, VAD segment merging, fuzzy correction, text cleanup,
  correction-dictionary loading, and duration formatting.
- **Continuous integration** (`.github/workflows/ci.yml`) — cross-platform test
  matrix (Ubuntu / macOS / Windows × Python 3.9 & 3.12) plus a `black` lint job.
- `requirements-dev.txt` for development/test dependencies.
- Code-review report at `docs/CODE-REVIEW.md`.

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
