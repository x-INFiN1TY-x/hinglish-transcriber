# Code Review — Hinglish Transcriber

**Date:** 2026-07-31 · **Reviewer:** automated multi-level review (design + syntax) with live verification
**Subject:** `transcribe.py` (engine) + launcher scripts + the daemon/backends LLD
**Verdict:** ✅ Shipped code is production-ready after this pass. ⚠️ The daemon LLD is *not* implementation-ready (3 design blockers — deferred to design).

> **Update (post-review):** The 3 CRITICAL LLD blockers were subsequently **resolved** and the persistent daemon was **implemented and tested** (test suite now 46 passing). See the "Blockers Resolved" addendum in the [LLD](LLD-daemon-backends-quantization-batching.md) and the [daemon guide](DAEMON.md).

---

## Methodology

- **Level 1 (design/logic):** function-by-function read of `transcribe.py`; SOLID/architecture, error-handling, performance, security, maintainability; each non-trivial decision weighed against alternatives.
- **Level 2 (syntax/compile):** `py_compile`, `black`, `bash -n`, `osacompile`, JSON validation.
- **Runtime (black-box):** real end-to-end run on synthetic `say`-generated speech + an empty-audio edge case. **No confidential audio was used.**
- **White-box:** 24 pytest unit tests.
- **Change base:** repository `git init` + baseline commit (11 files) established before review.

**Tooling note:** `pyflakes`/`ruff`/`shellcheck`/`bandit` were not available in the environment; `black` + `python3` + manual AST-level inspection were used instead. Installing `shellcheck`/`ruff` in CI is a recommended follow-up.

---

## Task 1 — Change detection & inventory

Repository was not under version control; a baseline commit now anchors change detection. Tracked files:

```text
transcribe.py · requirements.txt · requirements-dev.txt · .gitignore · LICENSE
corrections.example.json · README.md · CHANGELOG.md
scripts/{transcribe-wrapper.sh, transcribe.bat, hinglish-transcriber-droplet.applescript}
docs/{LLD-daemon-backends-quantization-batching.md, CODE-REVIEW.md}
tests/{test_transcribe.py, conftest.py} · .github/workflows/ci.yml
```

## Task 2 — File-organization audit

✅ Layout matches convention: engine at root, launchers under `scripts/`, design docs under `docs/`, tests under `tests/`, CI under `.github/workflows/`. Filenames are descriptive and consistent. No misplaced files.

---

## Level 2 — Static analysis results

| Check | Result |
|---|---|
| `python3 -m py_compile transcribe.py` | ✅ pass |
| `black --check transcribe.py tests` | ✅ pass (after formatting) |
| `bash -n scripts/transcribe-wrapper.sh` | ✅ pass |
| `osacompile` (droplet AppleScript) | ✅ compiles |
| `corrections.example.json` (JSON parse) | ✅ valid |
| `transcribe.py --help` | ✅ renders, matches documented flags |

---

## Level 1 + Code findings (20 total) and their status

Severity legend: ❌ CRITICAL · ⚠️ HIGH/MEDIUM · ✅ resolved / good.

### ❌ → ✅ CRITICAL (both fixed)

- **C-1 `input_features` dtype cast** — `processor(...).to(device, dtype)` cast the whole batch, including the integer `attention_mask`, to `fp16` on CUDA → corrupted generation. **Fixed:** cast only `inputs["input_features"]`; other tensors go to `device` only. *Verified:* MPS/fp32 run still correct.
- **C-2 temp-file leak / scope** — `wav_path` was assigned outside the `try`, so an early failure orphaned the temp WAV. **Fixed:** `wav_path = None`, preprocessing moved inside `try`, `finally` guarded with `if wav_path`.

### ⚠️ → ✅ HIGH

- **H-1 no `eval()` / `inference_mode`** — inference ran with autograd active. **Fixed:** `model.eval()` + `with torch.inference_mode():` around the loop.
- **H-3 empty-VAD wastes model load** — silence still loaded the ~1.6 GB model then produced nothing. **Fixed:** write empty transcript and `return` before loading the model. *Verified:* silent-audio run skips the model load.
- **H-4 AppleScript injection in `notify()`** — filename interpolated into `osascript` unescaped. **Fixed:** escape `\` and `"` before interpolation.
- **H-2 double-RAM on load** — `from_pretrained` → `.to(device)` copies the model. **Declined (documented):** `device_map=` is risky on MPS; `low_cpu_mem_usage=True` (already set) mitigates the double-allocation. Revisit if a CUDA-only fast path is added.
- **H-5 `.bat` unquoted `%*`** — cmd argument limitation. ⚠️ **Deferred (documented)**: acceptable for typical paths; noted for a future PowerShell launcher.

### ⚠️ → ✅ MEDIUM

- **M-2** `--prompt` file read without `with` → **Fixed** (context manager).
- **M-3** duplicate "Step 4" labels → **Fixed** (renumbered 1 → 6).
- **M-4** god-`main()` + no top-level error handling → **Partially fixed:** entry point now catches `KeyboardInterrupt`/`Exception` with a friendly message. Full package split is tracked in the LLD (phase P0).
- **M-6** droplet path not `quoted form` → **Fixed**.
- **M-1** `fuzzy_correct` is O(words × dict) → ⚠️ **Deferred:** fine for small dictionaries; documented for large-dict users.
- **M-5** `vad_segment` chunk remainder → ✅ **Confirmed non-issue** (the final `min(..., end)` reclaims the remainder).

### LOW

- **L-4** model-load error handling → **Fixed** (`try/except (OSError, EnvironmentError)`).
- **L-1, L-2, L-3, L-5, L-6, L-7** (magic numbers, threshold comment, `BrokenPipeError`, prompt heuristic, `--output` open, step-doc) → **L-6 fixed** (wrapper honours `--output`); the rest are minor and tracked as nice-to-haves.

### ✅ What was already good
Arg-list `subprocess` (no `shell=True`); `set -euo pipefail`; user file path already `quoted form`; longest-first multi-word corrections; responsive progress bar; clear device/dtype rationale.

---

## Task 4/5 — Test suite

✅ **24 unit tests pass** (`python3 -m pytest -q` → `24 passed`). Coverage: `pick_device` (all device/dtype branches + invalid), `merge_segments` (empty/merge/gap/cap/passthrough), `fuzzy_correct` (multi-word, single-word, short-word skip, unrelated), `clean_text` (nan/repeat/whitespace/empty), `load_corrections` (defaults + JSON), `fmt`, and a public-API smoke test.

✅ **Live end-to-end:** synthetic speech transcribed correctly end-to-end (device auto-detected `mps`/`fp32`); empty-audio edge path verified to skip the model load.

**Gaps (tracked, not blocking):** no test drives the actual model `generate()` (needs the 1.6 GB weights — done as a manual/e2e step, excluded from CI); no `shellcheck` in CI yet.

---

## LLD critique (docs/LLD-...md) — ⚠️ NOT implementation-ready

The daemon/backends/batching/quantization design was reviewed separately. **3 CRITICAL blockers must be resolved in the design before any code is written:**

- **❌ Socket ownership / response delivery** — the `Job` dataclass carries no connection reference, and the ack-vs-synchronous response model is self-contradictory. Pick one delivery model and add `conn` to `Job`.
- **❌ Path traversal** — the daemon's `path` field is an arbitrary string from any local client; needs `Path.resolve()` + absolute-path assertion + optional allowlist.
- **❌ Startup race / backpressure TOCTOU** — write pid/port/token *before* warmup; use a bounded `queue.Queue(maxsize=…)`.

These are **design** fixes, not code — the shipped tool is unaffected. Recommendation: revise the LLD, then implement in the documented P0→P4 order.

---

## Recommendations (prioritized)

1. ✅ Done this pass: correctness/security fixes, tests, CI, black.
2. ⚠️ Resolve the 3 LLD blockers before starting the daemon work.
3. ⚠️ Add `shellcheck` + `ruff` to CI for the scripts and Python.
4. Nice-to-have: extract `transcribe()` from `main()` (LLD P0), expose VAD/threshold magic numbers as flags, add a model-level e2e test behind a CI flag.
