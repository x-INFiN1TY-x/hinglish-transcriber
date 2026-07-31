# Testing Strategy

This project layers several testing methodologies. The goal: nothing ships
without evidence, and cheap fast checks catch most regressions before the
expensive model-dependent ones.

## Methodologies in use

| Methodology | Where it's applied | How to run |
|---|---|---|
| **Unit** | `tests/test_transcribe.py` (engine helpers), `tests/test_formats.py`, `tests/test_protocol.py` | `pytest` |
| **Integration** | `tests/test_server.py` — daemon over real sockets with a model-free `FakeEngine` | `pytest` |
| **Property-based** (Hypothesis) | `tests/test_properties.py` (`merge_segments` invariants, `protocol.decode`), `tests/test_formats.py` (timestamps) | `pytest` |
| **Golden / snapshot** | `tests/test_formats.py` — exact SRT/VTT strings | `pytest` |
| **Fuzz** | `tests/test_formats.py` (garbage segments), `tests/test_properties.py` (random bytes → `decode`) | `pytest` |
| **Contract** | `tests/test_protocol.py` — request/response schema + version rejection | `pytest` |
| **Concurrency / stress** | `tests/test_server.py::test_busy_under_saturation` | `pytest` |
| **Static analysis / lint** | `black --check`, `ruff check` | `black --check . && ruff check .` |
| **Security (SAST)** | `bandit` over the source + the daemon auth/path-traversal tests | `bandit -r . -x tests` |
| **Coverage** | `pytest-cov` | `pytest --cov=. --cov-report=term-missing` |
| **End-to-end / smoke** | real model on a `say`-generated clip through the full pipeline + daemon warm/serve/stop | manual (needs the ~1.6 GB model) |
| **Cross-platform** | GitHub Actions matrix: Ubuntu/macOS/Windows × Python 3.9 & 3.12 | CI on push/PR |

## Principles

- **Fast first.** Pure unit/property/fuzz/contract tests need no model and run in
  seconds — they gate every change. The model-dependent end-to-end run is a
  manual/CI-optional smoke test.
- **No model in unit tests.** The daemon is tested against a `FakeEngine`, so
  socket/auth/queue/shutdown logic is verified without downloading weights.
- **Every new module gets tests in the same change** — unit + property/fuzz
  where the input space is non-trivial (that's how the `format_timestamp`
  NaN/Inf crash was caught before shipping).
- **Design tests to break the code.** Fuzz strategies deliberately feed `None`,
  NaN, Inf, and random bytes.

## Not (yet) automated

- **Performance/RTF benchmarking** — hardware-dependent; the README records one
  measured data point rather than a CI gate.
- **WER accuracy harness** — needs reference transcripts; the real recordings are
  private, so only a synthetic fixture would be shippable.
- **Mutation testing** (mutmut) and **soak/endurance** — candidate future additions.
