# LLD: Daemon Mode, faster-whisper Backend, Batched Inference, fp16/int8 Quantization

**Status:** Draft — Implementation-Ready  
**Version:** 1.0.0  
**Date:** 2026-07-31  
**Authors:** Engineering (Hinglish Transcriber)

---

## Table of Contents

1. [Summary & Scope](#1-summary--scope)
2. [Context: Current Architecture](#2-context-current-architecture)
3. [WHO / WHAT / WHEN / WHERE / HOW](#3-who--what--when--where--how)
4. [Target Architecture & Package Tree](#4-target-architecture--package-tree)
5. [Mermaid Diagrams](#5-mermaid-diagrams)
6. [Detailed Design Per Feature](#6-detailed-design-per-feature)
7. [Data Model & Backend ABC](#7-data-model--backend-abc)
8. [Resolution Matrix](#8-resolution-matrix)
9. [Daemon Protocol Spec](#9-daemon-protocol-spec)
10. [Cross-Platform Compatibility Matrix](#10-cross-platform-compatibility-matrix)
11. [Dependencies & Packaging](#11-dependencies--packaging)
12. [Phasing & Rollout Plan](#12-phasing--rollout-plan)
13. [Risks & Mitigations](#13-risks--mitigations)
14. [Test Strategy](#14-test-strategy)
15. [Backward Compatibility](#15-backward-compatibility)
16. [Open Questions](#16-open-questions)

---

## 1. Summary & Scope

This document provides an implementation-grade low-level design for four roadmap features of the **Hinglish Transcriber** — an offline, privacy-preserving speech-to-text system for code-mixed Hindi+English audio. The current engine (`transcribe.py`, 471 lines) is a single-file script using HuggingFace `transformers` with silero-VAD segmentation, ffmpeg preprocessing, and fuzzy-dictionary post-processing. These four features extend it with a new backend abstraction layer, quantized inference, batched processing, and a persistent daemon mode — while providing a hard guarantee of **100% cross-platform compatibility** across all five target platforms.

**Features in scope:**
- **(2) Persistent server/daemon mode** — long-lived process with resident loaded model, TCP-loopback JSON protocol, and auto-detect client integration.
- **(3) faster-whisper / CTranslate2 backend** — alternative inference engine with CT2 model conversion pipeline and `ModelManager` cache.
- **(4) Batched multi-segment inference** — `--batch-size N` flag on both backends with documented temperature-fallback tradeoffs.
- **(5) fp16/int8 quantization via `--dtype`** — platform-aware dtype resolution; `int8` delivered exclusively through CTranslate2/faster-whisper; `bitsandbytes` is **not used**.

**Non-goals:**
- Real-time streaming / microphone input.
- Speaker diarization or word-level timestamps in output files.
- Model fine-tuning or training workflows.
- Remote/networked deployment (daemon is loopback-only by design).
- ROCm/AMD GPU support.
- Apple Metal/MPS acceleration in the faster-whisper backend (CTranslate2 has no Metal backend).
- bitsandbytes integration (no macOS-Intel wheel; requires Python 3.10+; not needed for inference quantization).

---

## 2. Context: Current Architecture

### 2.1 Current Code Map (`transcribe.py`, v5)

The current engine is a single `main()` orchestration function that calls five focused helpers in sequence:

| Function | Lines | Responsibility |
|---|---|---|
| `pick_device(requested)` | ~20 | Auto-detect CUDA→MPS→CPU; return `(device_str, torch_dtype)` |
| `preprocess_audio(path)` | ~20 | ffmpeg highpass+loudnorm → 16 kHz mono WAV tempfile |
| `vad_segment(wav_path)` | ~30 | silero-VAD speech timestamps; long-segment splitting |
| `merge_segments(segments)` | ~20 | Glue adjacent short segments (gap ≤1.5s, cap at 28s) |
| `fuzzy_correct(text, ...)` | ~20 | Multi-word phrase + per-word rapidfuzz replacement |
| `clean_text(text)` | ~10 | Strip `nan` artifacts, repeated phrases, extra whitespace |
| `load_corrections(path)` | ~15 | Load JSON correction dict; pre-split multi/single word |
| `pick_file(explicit, dir)` | ~35 | Resolve audio file; interactive selector for multiple files |
| `main()` | ~80 | Argparse + all steps orchestrated sequentially |

The model is loaded fresh per invocation via `AutoModelForSpeechSeq2Seq.from_pretrained` + `AutoProcessor.from_pretrained`. Transcription uses `model.generate()` with a six-temperature fallback schedule `(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)` applied per segment individually. No batching, no persistent model, no dtype flag.

### 2.2 Why These Features

| Pain Point | Feature |
|---|---|
| Cold-start model load (~8–15s) on every invocation | Daemon mode: load once, serve many |
| No int8 inference; fp16 only on CUDA | `--dtype` flag + faster-whisper CTranslate2 backend |
| Sequential segment processing on GPU underutilizes throughput | Batched inference (`--batch-size N`) |
| Single backend (transformers); no CPU-optimized path | faster-whisper backend for CPU int8 (2× speedup on CPU) |

---

## 3. WHO / WHAT / WHEN / WHERE / HOW

### WHAT — Features & Deliverables

| Feature | Deliverable |
|---|---|
| Package refactor | `hinglish_transcriber/` package + `transcribe.py` shim |
| `--dtype` flag | `fp32`, `fp16`, `int8` with per-platform resolution logic |
| faster-whisper backend | `FasterWhisperBackend` + `ModelManager` + `convert-model` CLI subcommand |
| Batched inference | `--batch-size N` on both backends; documented tradeoffs |
| Daemon mode | `server.py` + `client.py`; TCP loopback; JSON protocol; auto-detect in CLI |
| pyproject.toml | `hinglish-transcriber` console entry point; optional extras |

### WHY

- **int8 quantization via CTranslate2** reduces memory footprint ~50% vs fp32 and delivers ~2–3.7× CPU speedup with no Python 3.10+ constraint and full cross-platform wheel coverage.
- **Daemon mode** eliminates the 8–15s model load penalty for interactive use and Automator/droplet workflows.
- **Batching** improves GPU throughput for long recordings with many segments.
- **Package refactor** enables clean dependency injection, testability, and phased rollout.

### WHO — Component Ownership Table

| Responsibility | Module / Class |
|---|---|
| CLI parsing, orchestration, daemon auto-detect | `cli.py` |
| Config dataclasses, device/dtype resolution | `config.py` — `TranscriptionConfig`, `resolve_compute()` |
| Audio preprocessing (ffmpeg), VAD, segment merge | `audio.py` |
| Post-processing (clean, fuzzy correct) | `postprocess.py` |
| CT2 model conversion + cache management | `model_manager.py` — `ModelManager` |
| Backend abstraction contract | `backends/base.py` — `Backend` ABC |
| HuggingFace transformers inference | `backends/transformers_backend.py` — `TransformersBackend` |
| faster-whisper / CTranslate2 inference | `backends/faster_whisper_backend.py` — `FasterWhisperBackend` |
| JSON wire protocol (de)serialization | `protocol.py` |
| Daemon server (socket listener, queue, worker) | `server.py` — `DaemonServer` |
| Thin client + one-shot fallback | `client.py` — `DaemonClient` |

### WHEN — Phasing & Runtime Lifecycle Triggers

Phasing: P0 → P1 → P2 → P3 → P4 (details in Section 12).

Runtime triggers:
- **Model load**: once at daemon startup (warmup pass); or lazily on first `transcribe` call in one-shot mode.
- **Backend selection**: at `resolve_compute()` call time, before model load.
- **CT2 conversion**: on first `FasterWhisperBackend.load()` call if cached dir absent; subsequent calls are instant (cache hit).
- **Daemon autodetect**: every `transcribe` CLI invocation reads port+token file, pings daemon, falls back to one-shot on any failure.

### WHERE — Modules & Platform Targets

Modules: see package tree in Section 4.

Platform targets:
- macOS Apple Silicon (arm64)
- macOS Intel (x86_64)
- Linux x86_64 — CPU and NVIDIA CUDA
- Linux aarch64
- Windows x86_64 — CPU and NVIDIA CUDA

### HOW

Pointer to detailed designs: Section 6 (per-feature design), Section 7 (data model + ABC), Section 9 (daemon protocol).

### STACK / TOOLS

| Component | Version / Notes |
|---|---|
| faster-whisper | 1.2.1 |
| ctranslate2 | 4.8.1 (prebuilt wheels all 5 platforms, Python 3.9–3.14) |
| ct2-transformers-converter | Included with ctranslate2 pip install |
| transformers | >=4.46.3 |
| silero-vad | latest |
| ffmpeg CLI | System install (brew/apt/dnf/choco); required for highpass+loudnorm preprocessing |
| Python stdlib | `socket`, `queue`, `threading`, `json`, `argparse`, `uuid`, `secrets` |
| Testing | pytest, pytest-parametrize |
| CI | GitHub Actions — matrix: macOS-arm64, Linux-x86\_64, Windows CPU + CUDA lane |


---

## 4. Target Architecture & Package Tree

```text
hinglish-transcriber/           ← repo root
├── transcribe.py               ← SHIM only: imports cli.main(); backward-compatible
├── pyproject.toml              ← build config; extras; console_scripts entry point
├── corrections.example.json
├── hinglish_transcriber/
│   ├── __init__.py             ← re-exports TranscriptionConfig, SegmentResult
│   ├── __main__.py             ← enables `python -m hinglish_transcriber`; calls cli.main()
│   ├── cli.py                  ← argparse definitions; top-level orchestration; daemon autodetect
│   ├── config.py               ← TranscriptionConfig / Segment / SegmentResult / Job / JobResult dataclasses; resolve_compute()
│   ├── audio.py                ← preprocess_audio(); vad_segment(); merge_segments()
│   ├── postprocess.py          ← clean_text(); fuzzy_correct(); load_corrections()
│   ├── model_manager.py        ← ModelManager: CT2 conversion + ~/.cache/hinglish-transcriber/ct2/ caching
│   ├── protocol.py             ← JSON wire schema; serialize_request(); deserialize_response()
│   ├── server.py               ← DaemonServer: TCP accept loop; queue.Queue; ONE worker thread
│   ├── client.py               ← DaemonClient: ping; send_job(); one-shot fallback
│   └── backends/
│       ├── __init__.py         ← get_backend(name) registry; list_available()
│       ├── base.py             ← Backend ABC + ComputeChoice dataclass
│       ├── transformers_backend.py  ← TransformersBackend: wraps current generate() logic; MPS-capable
│       └── faster_whisper_backend.py ← FasterWhisperBackend: WhisperModel + BatchedInferencePipeline; CPU+CUDA only
└── tests/
    ├── unit/
    │   ├── test_resolution_matrix.py
    │   └── test_backends.py
    ├── regression/
    │   └── test_golden.py
    └── daemon/
        ├── test_protocol.py
        └── test_fallback.py
```

---

## 5. Mermaid Diagrams

### 5a. Component / Module Architecture

```mermaid
flowchart TD
    CLI[cli.py\nargparse + orchestration]
    CFG[config.py\nresolve_compute]
    AUD[audio.py\nffmpeg + VAD + merge]
    POST[postprocess.py\nclean + fuzzy]
    MM[model_manager.py\nCT2 convert + cache]
    BACK[backends/base.py\nBackend ABC]
    TB[transformers_backend.py\nHF transformers]
    FWB[faster_whisper_backend.py\nCTranslate2]
    PROTO[protocol.py\nJSON schema]
    SRV[server.py\nDaemonServer]
    CLT[client.py\nDaemonClient]
    SHIM[transcribe.py\nshim]

    SHIM --> CLI
    CLI --> CFG
    CLI --> AUD
    CLI --> POST
    CLI --> CLT
    CFG --> BACK
    BACK --> TB
    BACK --> FWB
    FWB --> MM
    CLT --> PROTO
    CLT --> SRV
    SRV --> PROTO
    SRV --> BACK
```

### 5b. Backend Abstraction Class Diagram

```mermaid
classDiagram
    class Backend {
        <<abstract>>
        +name() str
        +is_available(device) bool
        +resolve_compute(device, dtype) ComputeChoice
        +load(config) None
        +transcribe(audio_np, segments, config) list
        +supports_batching() bool
    }
    class TransformersBackend {
        -_model
        -_processor
        +name() str
        +is_available(device) bool
        +resolve_compute(device, dtype) ComputeChoice
        +load(config) None
        +transcribe(audio_np, segments, config) list
        +supports_batching() bool
    }
    class FasterWhisperBackend {
        -_model WhisperModel
        -_pipeline BatchedInferencePipeline
        +name() str
        +is_available(device) bool
        +resolve_compute(device, dtype) ComputeChoice
        +load(config) None
        +transcribe(audio_np, segments, config) list
        +supports_batching() bool
    }
    class ComputeChoice {
        +device str
        +compute_type str
        +torch_dtype str
        +warned bool
    }
    class ModelManager {
        +ensure_ct2_model(hf_id, quant) str
        -_cache_dir() Path
        -_sanitize_id(hf_id) str
        -_convert(hf_id, quant, out_dir) None
    }

    Backend <|-- TransformersBackend
    Backend <|-- FasterWhisperBackend
    FasterWhisperBackend --> ModelManager
```

### 5c. Backend / Device / dtype Resolution Decision Flowchart

```mermaid
flowchart TD
    A[Start: backend, device, dtype args] --> B{backend == auto?}
    B -- yes --> C{dtype == int8?}
    C -- yes --> D[route to faster-whisper]
    C -- no --> E{CUDA available?}
    E -- yes --> F[transformers\ncuda fp16]
    E -- no --> G{MPS available?}
    G -- yes --> H[transformers\nmps fp32]
    G -- no --> I[transformers\ncpu fp32]
    B -- no --> J{backend == transformers?}
    J -- yes --> K{dtype == int8?}
    K -- yes --> L[ERROR\nuse faster-whisper for int8]
    K -- no --> M{device == cuda?}
    M -- yes --> N[transformers\ncuda fp16 or fp32]
    M -- no --> O{device == mps?}
    O -- yes --> P{dtype == fp16?}
    P -- yes --> Q[transformers mps fp16\nWARN instability]
    P -- no --> R[transformers\nmps fp32]
    O -- no --> S{dtype == fp16?}
    S -- yes --> T[transformers cpu fp32\nWARN downgrade]
    S -- no --> U[transformers\ncpu fp32]
    J -- no --> V{backend == faster-whisper?}
    V -- yes --> W{device == mps?}
    W -- yes --> X[downgrade to cpu\nWARN no MPS in CT2]
    W -- no --> Y{dtype == fp16 + cpu?}
    Y -- yes --> Z[faster-whisper cpu int8\nWARN downgrade]
    Y -- no --> AA[faster-whisper\ncuda float16 or cpu int8]
```

### 5d. Daemon Runtime Sequence Diagram

```mermaid
sequenceDiagram
    participant C as Client
    participant S as DaemonServer
    participant Q as queue.Queue
    participant W as WorkerThread
    participant B as Backend

    Note over S,B: Startup: model loaded once
    S->>B: load(config)
    B-->>S: model ready
    S->>B: warmup 1s silent audio
    S-->>S: write pid/port/token files

    C->>S: TCP connect 127.0.0.1:18764
    C->>S: send JSON request + token
    S->>S: validate token
    S->>Q: enqueue Job
    S-->>C: ack queued + job id

    Q->>W: dequeue Job
    W->>B: transcribe(audio_np, segs, cfg)
    B-->>W: list of SegmentResult
    W->>W: postprocess text
    W-->>C: send JSON response

    C->>S: cmd shutdown
    S->>Q: enqueue sentinel
    W->>W: drain queue then exit
    S-->>S: remove pid/port/token files
```

### 5e. Model Conversion & Cache Flowchart

```mermaid
flowchart TD
    A[FasterWhisperBackend.load called] --> B[ModelManager.ensure_ct2_model\nhf_id, quant]
    B --> C{Cache dir exists?\n~/.cache/hinglish-transcriber/\nct2/sanitized-id-quant/}
    C -- yes --> D{model.bin present?}
    D -- yes --> E[Return cached path\nno conversion needed]
    D -- no --> F[Remove partial dir]
    F --> G[Run conversion]
    C -- no --> G
    G --> H[ct2-transformers-converter\n--model hf_id\n--output_dir tmp_dir\n--copy_files tokenizer.json\n--quantization quant]
    H --> I{Conversion success?}
    I -- yes --> J[Atomic rename tmp to cache dir]
    J --> E
    I -- no --> K[Raise CT2ConversionError\nwith stderr]
    K --> L[Caller falls back to\ntransformers backend]

    M[convert-model CLI subcommand] --> B
```

### 5f. Batched Inference Flowchart

```mermaid
flowchart TD
    A[transcribe called\nbatch_size N, segments list] --> B{backend?}

    B -- transformers --> C{batch_size == 1?}
    C -- yes --> D[Per-segment loop\nprocessor + model.generate\nFull temp fallback per seg]
    C -- no --> E[Batch N segments\nprocessor padding=longest\nSingle model.generate call]
    E --> F[WARN: temp fallback\nis batch-level not per-seg\ndefault bs=1 for accuracy]
    F --> G[batch_decode N results]
    D --> H[Collect SegmentResult list]
    G --> H

    B -- faster-whisper --> I{batch_size == 1?}
    I -- yes --> J[WhisperModel.transcribe\nper-segment\nFull temp fallback per seg]
    I -- no --> K[BatchedInferencePipeline\nbatch_size=N\nVAD internal]
    K --> L[WARN: temp fallback DISABLED\nonly temperatures-0 used\ndefault bs=1 for accuracy]
    J --> M[Collect SegmentResult list]
    L --> M
    H --> N[Return list of SegmentResult]
    M --> N
```

### 5g. Phasing / Dependency Graph

```mermaid
flowchart LR
    P0[P0: Package refactor\nBackend ABC\nTransformersBackend shim\nZERO behavior change]
    P1[P1: --dtype flag\nfp16 fp32 on transformers\nMPS warn\nresolution matrix]
    P2[P2: FasterWhisperBackend\nModelManager CT2 conversion\nint8 quantization]
    P3[P3: Batching\n--batch-size on both backends\ntemp-fallback tradeoff docs]
    P4[P4: Daemon mode\nserver.py + client.py\nautodetect + fallback]

    P0 --> P1
    P1 --> P2
    P2 --> P3
    P3 --> P4
```


---

## 6. Detailed Design Per Feature

### 6.1 Feature 5 — `--dtype` Flag & Quantization

#### Design

A new `--dtype {auto,fp32,fp16,int8}` CLI argument is added. Resolution is performed in `config.py::resolve_compute(device, dtype, backend)` before any model is loaded. The rules:

- `int8` on **any** device/backend combination routes to `FasterWhisperBackend` (the only backend that can deliver int8 on all platforms). Attempting `--backend transformers --dtype int8` is a hard `argparse` error with message: `"int8 quantization requires --backend faster-whisper (or auto). CTranslate2 delivers int8 on all platforms; bitsandbytes is not supported."`.
- `fp16` on CPU: downgrade to `fp32` (transformers) or `int8` (faster-whisper) with a `WARNING` printed to stderr.
- `fp16` on MPS with `transformers`: allowed but prints `WARNING: fp16 on MPS has known instability with Whisper; set --dtype fp32 to suppress.`
- `fp16` on CUDA: native, no warning.
- `auto` resolves to: CUDA→fp16/transformers, MPS→fp32/transformers, CPU→fp32/transformers (or int8/faster-whisper if `--backend faster-whisper`).

`bitsandbytes` is **never used** — quantization is delivered exclusively by CTranslate2 `compute_type`.

#### CLI Addition

```bash
hinglish-transcriber audio.m4a --dtype int8
hinglish-transcriber audio.m4a --dtype fp16 --device cuda
hinglish-transcriber audio.m4a --dtype auto   # default
```

#### CTranslate2 `compute_type` Mapping

| `--dtype` | Device | `compute_type` passed to WhisperModel |
|---|---|---|
| `int8` | cuda | `int8_float16` |
| `int8` | cpu | `int8` |
| `fp16` | cuda | `float16` |
| `fp16` | cpu | `int8` + WARN (fp16 unsupported on CT2 CPU) |
| `fp32` | any | `float32` |
| `auto` | cuda | `float16` |
| `auto` | cpu | `int8` |

#### Edge Cases

- User passes `--dtype int8 --backend transformers`: raise `SystemExit(1)` with explicit error message before model load.
- `fp16` + MPS + `faster-whisper`: downgrade device to `cpu`, use `int8`, emit double warning (no MPS in CT2; fp16→int8 downgrade).
- `--dtype int8` with no `faster-whisper` installed: `FasterWhisperBackend.is_available()` returns `False`; CLI prints install hint and exits cleanly.

---

### 6.2 Feature 3 — faster-whisper / CTranslate2 Backend + Model Conversion

#### Design

`FasterWhisperBackend` wraps `faster_whisper.WhisperModel` (single-segment) and `faster_whisper.BatchedInferencePipeline` (batched). The model **must** be in CTranslate2 format — raw HuggingFace model IDs are not accepted by `WhisperModel`. `ModelManager.ensure_ct2_model(hf_id, quant)` handles the one-time conversion and caches the result.

**Transcription parameter mapping** from current `model.generate()` to `WhisperModel.transcribe()`:

| transformers param | faster-whisper param |
|---|---|
| `temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)` | `temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0]` |
| `compression_ratio_threshold=1.35` | `compression_ratio_threshold=1.35` |
| `logprob_threshold=-1.0` | `log_prob_threshold=-1.0` |
| `no_speech_threshold=0.6` | `no_speech_threshold=0.6` |
| `condition_on_prev_tokens=False` | `condition_on_previous_text=False` |
| `language='hi'` | `language='hi'` |
| `task='transcribe'` | `task='transcribe'` |
| `prompt_ids` (token id tensor) | `initial_prompt` (pass as `Iterable[int]`) |

The return type of `WhisperModel.transcribe()` is `(generator[Segment], TranscriptionInfo)`. The generator **must** be materialised with `list()` before iteration — generators are consumed once.

#### ModelManager

```text
Cache location: ~/.cache/hinglish-transcriber/ct2/<sanitized_hf_id>-<quant>/
Sanitize rule:  replace "/" and ":" with "_"; lowercase
Example:        oriserve_whisper-hindi2hinglish-apex-int8/
Marker file:    <cache_dir>/CONVERSION_COMPLETE  (written after successful conversion)
```

Conversion is atomic: convert to a temp dir, write marker, then `os.rename()` to final location. If a partial dir exists (no marker), it is removed before re-conversion.

`convert-model` CLI subcommand: `hinglish-transcriber convert-model --model <hf_id> --quantization <float16|int8> [--output-dir <path>]`. Runs on all five platforms. Progress streamed to stderr.

#### Interface

```python
class FasterWhisperBackend(Backend):
    def load(self, config: TranscriptionConfig) -> None:
        ct2_path = ModelManager().ensure_ct2_model(config.model_id, self._quant(config.dtype))
        choice = self.resolve_compute(config.device, config.dtype)
        self._model = WhisperModel(
            ct2_path,
            device=choice.device,
            compute_type=choice.compute_type,
            cpu_threads=0,   # honour OMP_NUM_THREADS
            num_workers=1,
        )
        self._pipeline = BatchedInferencePipeline(self._model)
```

#### Edge Cases

- `--backend faster-whisper --device mps`: `is_available("mps")` returns `False`; `resolve_compute` downgrades device to `cpu` and emits `WARNING: CTranslate2 has no Metal/MPS backend; running on CPU.`
- Conversion fails (non-standard tokenizer, network error): `CT2ConversionError` is raised; `cli.py` catches it, emits message suggesting `transformers` backend, re-raises unless `--backend auto` (in which case it falls back transparently).
- `CONVERSION_COMPLETE` marker absent but dir exists: partial conversion; delete and retry.
- `WhisperModel.transcribe()` returns a generator: always call `list(segments)` immediately.

---

### 6.3 Feature 4 — Batched Multi-Segment Inference

#### Design

`--batch-size N` (default `1`). Both backends expose `supports_batching = True` but behave differently:

**TransformersBackend batch path:**
```text
segments [s0, s1, ..., sN-1]
→ processor([audio_np[s.start:s.end] for s in batch], padding="longest", ...)
→ single model.generate(input_features, attention_mask, prompt_ids, ...)
→ processor.batch_decode(outputs)
→ N SegmentResult objects
```
Temperature fallback in this path operates at **batch level**: if any sample in the batch triggers a threshold, the entire batch is re-run at the next temperature. This is less precise than per-segment fallback. **Default `--batch-size 1` preserves the existing per-segment accuracy.**

**FasterWhisperBackend batch path:**
```text
BatchedInferencePipeline.transcribe(audio_np, batch_size=N)
→ internal VAD + chunking → batched CT2 inference
```
`BatchedInferencePipeline` **disables temperature fallback entirely** — it uses only `temperatures[0]` (i.e., greedy/beam at temperature 0). The thresholds (`compression_ratio_threshold`, `log_prob_threshold`, `no_speech_threshold`) are accepted in `TranscriptionOptions` but not applied per-segment in batched mode. **This is a known upstream limitation.** Again, default `--batch-size 1` (uses `WhisperModel.transcribe()` non-batched path) preserves full per-segment fallback.

> **⚠️ Tradeoff Warning (display in CLI help and README):** `--batch-size > 1` improves throughput (up to 3.7× on GPU) but degrades temperature-fallback precision. For maximum transcription accuracy on challenging audio, keep `--batch-size 1` (default). For bulk processing of clean audio, `--batch-size 8` or `--batch-size 16` is recommended.

#### CLI Addition

```bash
hinglish-transcriber audio.m4a --batch-size 8 --backend faster-whisper --dtype int8
hinglish-transcriber audio.m4a --batch-size 4 --backend transformers --device cuda
```

#### Guardrails

- If `batch_size > 1` and `backend.supports_batching` is `False`: clamp to 1 with warning (future-proofing only; both backends currently support batching).
- Memory guardrail for `TransformersBackend`: warn if `batch_size * max_segment_duration_s > 240` (approximate VRAM pressure estimate).
- For `FasterWhisperBackend` with `batch_size > 1`: emit one-time warning about disabled temperature fallback.

#### Edge Cases

- `--batch-size 0` or negative: raise `argparse` error.
- Batch smaller than `batch_size` (last batch): handled naturally by `processor(padding="longest")` and `BatchedInferencePipeline`.
- Empty segment list: return `[]` immediately without calling backend.

---

### 6.4 Feature 2 — Persistent Server / Daemon Mode

#### Design

The daemon is a long-lived Python process that loads the model once at startup and serves transcription requests over a **TCP loopback socket** (`127.0.0.1:18764`, configurable). It is the only architecture that works identically on all five platforms — `AF_UNIX` is **not** used as the default because CPython does not expose it on Windows.

**Transport options:**
- `--transport tcp` (default, all platforms): `127.0.0.1:18764`
- `--transport unix` (macOS/Linux only, auto-disabled on Windows): `~/.local/share/hinglish-transcriber/daemon.sock` with mode `0o600`
- `--transport stdin` (all platforms): JSONL on stdin/stdout, one object per line; synchronous

**Security model:**
- TCP socket is bound **exclusively** to `127.0.0.1` — never `0.0.0.0`. This is a local, token-authenticated loopback endpoint, not network-exposed.
- A random 32-byte hex token is generated at startup with `secrets.token_hex(32)`.
- Token is written to `~/.local/share/hinglish-transcriber/daemon.token` with mode `0o600` (owner-read only).
- Every request **must** include `"token": "<value>"`. Requests with missing or incorrect tokens receive `{"status": "error", "error": {"code": "AUTH", "message": "invalid token"}}` and the connection is closed immediately.
- The token file is deleted on graceful shutdown.

**Concurrency model:**
- **One worker thread** serializes all inference (GPU context is not thread-safe for model.generate; single-GPU assumption).
- **Threaded acceptor**: one short-lived thread per accepted connection handles JSON read and enqueues the job; the acceptor thread itself is non-blocking.
- `queue.Queue` (unbounded) holds pending `Job` objects.
- Worker thread runs `backend.transcribe()`; result is written back to the originating connection socket.
- Graceful shutdown: `shutdown` command enqueues a sentinel `None`; worker drains the queue then exits; acceptor joins worker; process exits 0.

**Startup sequence:**
1. Parse args, resolve backend/device/dtype.
2. `backend.load(config)` — model loaded once.
3. Warmup: transcribe 1 second of silent audio to prime CUDA kernels / CT2 inference engine.
4. Write `daemon.pid`, `daemon.port`, `daemon.token` files (all `0o600`).
5. Enter accept loop.

**PID / port / token files:**
```text
~/.local/share/hinglish-transcriber/
├── daemon.pid    # integer PID
├── daemon.port   # integer port (default 18764)
└── daemon.token  # 64-char hex string; 0o600
```

**Liveness check in client:**
```python
def _daemon_running() -> bool:
    try:
        pid = int(Path(PID_FILE).read_text())
        port = int(Path(PORT_FILE).read_text())
        token = Path(TOKEN_FILE).read_text().strip()
    except (FileNotFoundError, ValueError):
        return False
    # OS-level liveness: os.kill(pid, 0) raises ProcessLookupError if dead
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        _cleanup_stale_files()
        return False
    # Protocol-level liveness: send ping
    try:
        result = _send_raw({"v":1,"id":"ping","token":token,"cmd":"ping"}, port, timeout=2.0)
        return result.get("status") == "ok"
    except OSError:
        return False
```

#### CLI Additions

```bash
hinglish-transcriber serve [--port 18764] [--transport tcp|unix|stdin] [--backend auto] [--dtype auto]
hinglish-transcriber transcribe audio.m4a [--no-daemon]
hinglish-transcriber status
hinglish-transcriber stop
hinglish-transcriber convert-model --model <hf_id> --quantization float16|int8
```

`transcribe` (default subcommand for backward compat): auto-detects running daemon, uses it if alive, else runs one-shot in-process. `--no-daemon` forces one-shot.

#### Edge Cases

- Port already in use: `OSError: [Errno 98] Address already in use` → try `port+1` up to 5 times; if all fail, print error and exit.
- Stale PID file (process dead): `_cleanup_stale_files()` removes pid/port/token; client falls back to one-shot.
- Daemon busy (queue depth > configurable threshold, default 10): respond with `{"status": "busy", "queue_depth": N}`. Client falls back to one-shot.
- `--transport unix` on Windows: `cli.py` prints `WARNING: Unix socket transport not available on Windows; using TCP.` and falls back to TCP.
- Request with `"path"` pointing to a non-existent file: worker returns `{"status": "error", "error": {"code": "FILE_NOT_FOUND", "message": "..."}}`.


---

## 7. Data Model & Backend ABC

### 7.1 Core Dataclasses (`config.py`)

```python
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class TranscriptionConfig:
    model_id:    str            = "Oriserve/Whisper-Hindi2Hinglish-Apex"
    backend:     str            = "auto"       # auto | transformers | faster-whisper
    device:      str            = "auto"       # auto | cuda | mps | cpu
    dtype:       str            = "auto"       # auto | fp32 | fp16 | int8
    batch_size:  int            = 1
    prompt:      str            = ""
    corrections: Optional[str] = None          # path to JSON correction dict
    language:    str            = "hi"
    task:        str            = "transcribe"
    output:      Optional[str] = None          # output .txt path
    formats:     list[str]      = field(default_factory=lambda: ["txt"])

@dataclass
class Segment:
    """Sample-index span at sr=16000."""
    start: int
    end:   int

    @property
    def duration_s(self) -> float:
        return (self.end - self.start) / 16_000

@dataclass
class SegmentResult:
    start:          float
    end:            float
    text:           str
    avg_logprob:    Optional[float] = None
    no_speech_prob: Optional[float] = None
    temperature:    Optional[float] = None

@dataclass
class Job:
    id:     str
    path:   str
    config: TranscriptionConfig

@dataclass
class JobResult:
    id:       str
    status:   str                        # ok | error | busy
    text:     str         = ""
    segments: list[SegmentResult] = field(default_factory=list)
    timing:   dict        = field(default_factory=dict)  # preprocess, vad, infer, total
    error:    Optional[dict] = None      # {code: str, message: str}

@dataclass
class ComputeChoice:
    """Resolved backend + device + compute parameters."""
    backend:      str
    device:       str
    compute_type: str   # CT2: int8 | int8_float16 | float16 | float32
    torch_dtype:  str   # transformers: float16 | float32 | bfloat16
    warned:       bool  = False
```

### 7.2 Backend ABC (`backends/base.py`)

```python
from abc import ABC, abstractmethod
import numpy as np
from hinglish_transcriber.config import (
    ComputeChoice, Segment, SegmentResult, TranscriptionConfig
)

class Backend(ABC):

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier: 'transformers' or 'faster-whisper'."""

    @abstractmethod
    def is_available(self, device: str) -> bool:
        """Return False for unsupported combos, e.g. faster-whisper + mps."""

    @abstractmethod
    def resolve_compute(self, device: str, dtype: str) -> ComputeChoice:
        """
        Map (device, dtype) to a fully-resolved ComputeChoice.
        Must apply all downgrade/warn rules (see resolution matrix).
        Must NOT raise — emit warnings and return a safe fallback instead.
        """

    @abstractmethod
    def load(self, config: TranscriptionConfig) -> None:
        """
        Load and warm the model.  Idempotent — if model is already loaded
        with the same config, this is a no-op.  Not thread-safe; caller
        must ensure single-threaded load (DaemonServer.start() handles this).
        """

    @abstractmethod
    def transcribe(
        self,
        audio_np: np.ndarray,
        segments: list[Segment],
        config: TranscriptionConfig,
    ) -> list[SegmentResult]:
        """
        Transcribe the given segments from audio_np (float32, sr=16000).
        Returns one SegmentResult per Segment in input order.
        Empty segment list must return [] without model invocation.
        """

    @property
    def supports_batching(self) -> bool:
        """Whether this backend supports batch_size > 1 meaningfully."""
        return False
```

### 7.3 `resolve_compute()` in `config.py`

```python
import sys
import warnings as _warnings

TEMP_SCHEDULE = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

def resolve_compute(
    backend: str, device: str, dtype: str
) -> ComputeChoice:
    """
    Authoritative resolution.  Applies locked decisions A-G.
    Raises SystemExit on hard errors (int8 + transformers).
    Emits warnings to stderr for soft downgrades.
    """
    import torch

    # Resolve actual device if "auto"
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    # Hard error: int8 + transformers
    if dtype == "int8" and backend == "transformers":
        print(
            "ERROR: --dtype int8 requires --backend faster-whisper (or auto). "
            "CTranslate2 delivers int8 on all platforms; bitsandbytes is not supported.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    # Auto backend: int8 forces faster-whisper
    if backend == "auto":
        if dtype == "int8":
            backend = "faster-whisper"
        elif device == "mps":
            backend = "transformers"   # only backend with MPS
        else:
            backend = "transformers"   # default; faster-whisper opt-in

    # faster-whisper: downgrade MPS -> CPU
    warned = False
    if backend == "faster-whisper" and device == "mps":
        _warnings.warn(
            "CTranslate2 has no Metal/MPS backend; running faster-whisper on CPU.",
            RuntimeWarning, stacklevel=3,
        )
        device = "cpu"
        warned = True

    # Resolve compute_type for faster-whisper
    if backend == "faster-whisper":
        if dtype == "fp16" and device == "cpu":
            _warnings.warn(
                "fp16 is not supported on CT2 CPU; downgrading to int8.",
                RuntimeWarning, stacklevel=3,
            )
            dtype = "int8"
            warned = True
        ct_map = {
            ("cuda", "fp16"):  "float16",
            ("cuda", "int8"):  "int8_float16",
            ("cuda", "fp32"):  "float32",
            ("cuda", "auto"):  "float16",
            ("cpu",  "int8"):  "int8",
            ("cpu",  "fp32"):  "float32",
            ("cpu",  "auto"):  "int8",
        }
        compute_type = ct_map.get((device, dtype), "int8")
        return ComputeChoice(
            backend="faster-whisper", device=device,
            compute_type=compute_type, torch_dtype="float32", warned=warned,
        )

    # transformers path
    if dtype == "fp16" and device == "cpu":
        _warnings.warn(
            "fp16 is not supported on CPU with transformers; using fp32.",
            RuntimeWarning, stacklevel=3,
        )
        dtype = "fp32"
        warned = True
    if dtype == "fp16" and device == "mps":
        _warnings.warn(
            "fp16 on MPS has known instability with Whisper; consider --dtype fp32.",
            RuntimeWarning, stacklevel=3,
        )
        warned = True
    td_map = {
        "fp16": "float16", "fp32": "float32",
        "auto": "float16" if device == "cuda" else "float32",
    }
    torch_dtype = td_map.get(dtype, "float32")
    return ComputeChoice(
        backend="transformers", device=device,
        compute_type="n/a", torch_dtype=torch_dtype, warned=warned,
    )
```

---

## 8. Resolution Matrix

The table below is authoritative. Implementations must match these outputs exactly.

| `--backend` | `--device` | `--dtype` | Resolved backend | Resolved device | Compute type | Action |
|---|---|---|---|---|---|---|
| auto | cuda | auto | transformers | cuda | torch.float16 | ✅ |
| auto | mps | auto | transformers | mps | torch.float32 | ✅ |
| auto | cpu | auto | transformers | cpu | torch.float32 | ✅ |
| auto | any | int8 | faster-whisper | cuda→cuda / mps→cpu / cpu→cpu | int8_float16 / int8 / int8 | ✅ (mps→cpu WARN) |
| transformers | cuda | fp16 | transformers | cuda | torch.float16 | ✅ |
| transformers | cuda | fp32 | transformers | cuda | torch.float32 | ✅ |
| transformers | mps | fp16 | transformers | mps | torch.float16 | ⚠️ WARN instability |
| transformers | mps | fp32 | transformers | mps | torch.float32 | ✅ |
| transformers | cpu | fp16 | transformers | cpu | torch.float32 | ⚠️ WARN downgrade→fp32 |
| transformers | cpu | fp32 | transformers | cpu | torch.float32 | ✅ |
| transformers | any | int8 | **ERROR** | — | — | ❌ EXIT with message |
| faster-whisper | cuda | fp16 | faster-whisper | cuda | float16 | ✅ |
| faster-whisper | cuda | int8 | faster-whisper | cuda | int8_float16 | ✅ |
| faster-whisper | cuda | fp32 | faster-whisper | cuda | float32 | ✅ |
| faster-whisper | mps | any | faster-whisper | **cpu** | int8 | ⚠️ WARN no MPS in CT2 |
| faster-whisper | cpu | int8 | faster-whisper | cpu | int8 | ✅ |
| faster-whisper | cpu | fp16 | faster-whisper | cpu | **int8** | ⚠️ WARN fp16→int8 |
| faster-whisper | cpu | fp32 | faster-whisper | cpu | float32 | ✅ |

---

## 9. Daemon Protocol Spec

### 9.1 Wire Protocol

All messages are newline-delimited JSON (`\n` terminated), encoded as UTF-8. Each connection carries one request and receives one response, then the connection is closed by the server.

### 9.2 Request Schema

```json
{
  "v": 1,
  "id": "550e8400-e29b-41d4-a716-446655440000",
  "token": "a3f8...64hex...chars",
  "cmd": "transcribe",
  "path": "/absolute/path/to/audio.m4a",
  "options": {
    "backend":     "auto",
    "device":      "auto",
    "dtype":       "auto",
    "batch_size":  1,
    "prompt":      "Technical Hinglish discussion...",
    "corrections": null,
    "output":      null,
    "formats":     ["txt"]
  }
}
```

`cmd` values: `transcribe` | `ping` | `status` | `shutdown`

For `ping`, `status`, `shutdown`: `path` and `options` may be omitted.

### 9.3 Response Schema

```json
{
  "v": 1,
  "id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "ok",
  "text": "Toh basically humne ek naya service deploy kiya hai...",
  "segments": [
    {"start": 0.0, "end": 3.4, "text": "Toh basically humne...", "avg_logprob": -0.28},
    {"start": 4.1, "end": 9.2, "text": "...aur uska config bhi update kar diya.", "avg_logprob": -0.31}
  ],
  "timing": {
    "preprocess": 1.2,
    "vad": 0.4,
    "infer": 8.1,
    "total": 9.7
  },
  "error": null
}
```

`status` values: `ok` | `error` | `busy` | `queued`

Error response:
```json
{
  "v": 1,
  "id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "error",
  "text": "",
  "segments": [],
  "timing": {},
  "error": {
    "code": "AUTH",
    "message": "invalid or missing token"
  }
}
```

Error codes: `AUTH` | `FILE_NOT_FOUND` | `BACKEND_ERROR` | `BUSY` | `PROTO_ERROR`

`status` subcommand response:
```json
{
  "v": 1,
  "id": "ping-001",
  "status": "ok",
  "daemon": {
    "pid": 12345,
    "uptime_s": 3600,
    "backend": "faster-whisper",
    "device": "cpu",
    "dtype": "int8",
    "queue_depth": 0,
    "jobs_completed": 42
  }
}
```

### 9.4 Security

- The daemon binds **only** to `127.0.0.1` (never `0.0.0.0`). It is a local, token-authenticated loopback endpoint, not network-exposed.
- The token is generated with `secrets.token_hex(32)` (256 bits of entropy) at each daemon startup.
- Token file `daemon.token` is written with `os.open(..., 0o600)` — readable only by the process owner.
- Token comparison uses `hmac.compare_digest()` to prevent timing attacks.
- Connections from anything other than `127.0.0.1` are rejected at the socket accept level (enforced by bind address).
- The token file is deleted on graceful shutdown; stale files are checked for liveness before use.

### 9.5 PID / Port / Token File Locations

```text
~/.local/share/hinglish-transcriber/   (XDG_DATA_HOME or fallback)
├── daemon.pid      # integer PID; mode 0600
├── daemon.port     # integer port; mode 0600
└── daemon.token    # 64-char hex; mode 0600
```

On Windows: `%LOCALAPPDATA%\hinglish-transcriber\` is used instead of `~/.local/share/`.


---

## 10. Cross-Platform Compatibility Matrix

> Every platform in the table can install and run the tool. The cells show either ✅ (native support), ⚠️ (works with documented fallback), or ❌ (not supported — graceful degradation active).

| Platform | Install | transformers backend | faster-whisper backend | fp16 | int8 | Batching | Daemon TCP | Daemon UNIX |
|---|---|---|---|---|---|---|---|---|
| macOS Apple Silicon (arm64) | ✅ pip wheel | ✅ MPS or CPU | ✅ CPU (Accelerate) | ✅ MPS ⚠️warn / CPU→fp32 | ✅ CT2 int8 CPU | ✅ both backends | ✅ 127.0.0.1 | ✅ optional |
| macOS Intel (x86_64) | ✅ pip wheel | ✅ CPU only | ✅ CPU (MKL) | ⚠️ CPU→fp32 warn | ✅ CT2 int8 CPU | ✅ both backends | ✅ 127.0.0.1 | ✅ optional |
| Linux x86_64 CPU | ✅ pip wheel | ✅ CPU | ✅ CPU (MKL/oneDNN) | ⚠️ CPU→fp32 warn | ✅ CT2 int8 CPU | ✅ both backends | ✅ 127.0.0.1 | ✅ optional |
| Linux x86_64 CUDA | ✅ pip wheel + CUDA install | ✅ CUDA fp16 | ✅ CUDA float16/int8 | ✅ native | ✅ CT2 int8_float16 | ✅ both backends | ✅ 127.0.0.1 | ✅ optional |
| Linux aarch64 | ✅ pip wheel | ✅ CPU | ✅ CPU (ARM64/NEON) | ⚠️ CPU→fp32 warn | ✅ CT2 int8 CPU | ✅ both backends | ✅ 127.0.0.1 | ✅ optional |
| Windows x86_64 CPU | ✅ pip wheel | ✅ CPU | ✅ CPU (MKL) | ⚠️ CPU→fp32 warn | ✅ CT2 int8 CPU | ✅ both backends | ✅ 127.0.0.1 | ❌ auto-disabled |
| Windows x86_64 CUDA | ✅ pip wheel + CUDA install | ✅ CUDA fp16 | ✅ CUDA float16/int8 | ✅ native | ✅ CT2 int8_float16 | ✅ both backends | ✅ 127.0.0.1 | ❌ auto-disabled |

### Graceful Degradation Guarantee

**Every platform listed above can install `hinglish-transcriber` with a standard `pip install` and run transcription without any manual compilation.** If a faster compute path is unavailable (e.g., CUDA not installed, MPS not available), the tool automatically falls back to CPU with a warning — it never crashes with an unhelpful error. The `--dtype auto` and `--device auto` defaults ensure a safe baseline on every platform.

### Gap List with Fallbacks

| Gap | Platform | Fallback |
|---|---|---|
| No NVIDIA GPU | macOS (all), Linux aarch64 | CPU inference via Apple Accelerate (arm64) or MKL (x86_64); auto-selected |
| No Metal/MPS in CTranslate2 | macOS (all) | `faster-whisper` runs on CPU; `transformers` retains MPS support |
| `AF_UNIX` not available in CPython on Windows | Windows | TCP loopback `127.0.0.1`; `--transport unix` auto-disabled with warning |
| `fp16` on CPU yields no benefit / unsupported in CT2 | All CPU platforms | Downgrade to `fp32` (transformers) or `int8` (faster-whisper) with warning |
| Raw HF model IDs rejected by `WhisperModel` | All | `ModelManager.ensure_ct2_model()` converts once and caches; transparent to user |
| CUDA 12 + cuDNN 9 not bundled in CT2 wheel | Linux/Windows CUDA | Documented install steps; pin fallbacks `ctranslate2==4.4.0` (cuDNN8), `==3.24.0` (CUDA11); CPU fallback always available |
| `bitsandbytes` no macOS-Intel wheel | macOS Intel | Excluded from all dependencies; int8 via CT2 only — full coverage maintained |
| `bitsandbytes` requires Python 3.10+ | Python 3.9 users | Excluded; project baseline Python 3.9 retained |

---

## 11. Dependencies & Packaging

### 11.1 `pyproject.toml` Structure

```toml
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.backends.legacy:build"

[project]
name = "hinglish-transcriber"
version = "0.6.0"
requires-python = ">=3.9"
dependencies = [
    "torch>=2.1.0",
    "transformers>=4.46.3",
    "silero-vad",
    "rapidfuzz>=3.0",
    "numpy>=1.24",
]

[project.optional-dependencies]
faster-whisper = [
    "faster-whisper==1.2.1",
    "ctranslate2==4.8.1",
]
# Pin fallbacks for older CUDA runtimes — install manually if needed:
# ctranslate2==4.4.0   for CUDA 12 + cuDNN 8
# ctranslate2==3.24.0  for CUDA 11
cuda = [
    "faster-whisper==1.2.1",
    "ctranslate2==4.8.1",
]

[project.scripts]
hinglish-transcriber = "hinglish_transcriber.cli:main"
```

### 11.2 Install Commands Per Platform

```bash
# Core (all platforms — transformers backend only)
pip install hinglish-transcriber

# With faster-whisper / CTranslate2 backend (all platforms)
pip install "hinglish-transcriber[faster-whisper]"

# CUDA-enabled (Linux/Windows with CUDA 12 + cuDNN 9 pre-installed)
pip install "hinglish-transcriber[cuda]"

# CUDA 12 + cuDNN 8 fallback
pip install "hinglish-transcriber[faster-whisper]" ctranslate2==4.4.0

# CUDA 11 fallback
pip install "hinglish-transcriber[faster-whisper]" ctranslate2==3.24.0
```

### 11.3 ffmpeg Installation

ffmpeg is required for the `preprocess_audio()` step (highpass+loudnorm). It is **independent of PyAV** — the CLI binary must be on `PATH`.

| Platform | Install command |
|---|---|
| macOS | `brew install ffmpeg` |
| Ubuntu / Debian | `sudo apt install ffmpeg` |
| RHEL / Fedora | `sudo dnf install ffmpeg` (enable RPM Fusion) |
| Windows (Chocolatey) | `choco install ffmpeg` |
| Windows (winget) | `winget install Gyan.FFmpeg` |
| All (static binary) | Download from https://github.com/BtbN/FFmpeg-Builds/releases — covers all platforms including Linux aarch64 |

### 11.4 CUDA Runtime Installation

```text
CUDA 12 + cuDNN 9  (for ctranslate2==4.8.1):
  Linux:    https://developer.nvidia.com/cuda-downloads
            pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"  # then set LD_LIBRARY_PATH
  Windows:  Install CUDA Toolkit 12.x from nvidia.com; cuDNN 9 DLLs alongside

ctranslate2==4.4.0 for CUDA 12 + cuDNN 8
ctranslate2==3.24.0 for CUDA 11.x
```

---

## 12. Phasing & Rollout Plan

| Phase | Scope | Key Dependencies | Risk |
|---|---|---|---|
| **P0** | Package refactor: split `transcribe.py` into `hinglish_transcriber/` package; `TransformersBackend` wraps current logic verbatim; `transcribe.py` shim; `pyproject.toml`; zero behavior change | None beyond current deps | Low — pure refactor; existing tests must pass unchanged |
| **P1** | `--dtype` flag; `resolve_compute()`; dtype resolution matrix unit tests; MPS fp16 warning; CPU fp16 downgrade | P0 complete | Low — no new deps; all changes gated behind flag defaults |
| **P2** | `FasterWhisperBackend`; `ModelManager` CT2 conversion + cache; `convert-model` CLI subcommand; int8 on all platforms | P1 complete; `ctranslate2==4.8.1`, `faster-whisper==1.2.1` as optional extras | Medium — CT2 conversion of Oriserve model UNVERIFIED; CI smoke test gates merge |
| **P3** | `--batch-size N` on both backends; `BatchedInferencePipeline` integration; temperature-fallback tradeoff documentation; memory guardrail warnings | P2 complete | Medium — accuracy regression risk on batched path; default `bs=1` mitigates |
| **P4** | `server.py` (DaemonServer); `client.py` (DaemonClient + one-shot fallback); TCP loopback protocol; token auth; `serve`/`status`/`stop` subcommands; Automator/droplet unchanged | P3 complete | Medium — cross-platform socket behavior; Windows TCP-only path tested in CI |

### P0 → P4 Dependency Graph

```text
P0 (refactor)
  └─→ P1 (dtype flag)
        └─→ P2 (faster-whisper + CT2)
               └─→ P3 (batching)
                     └─→ P4 (daemon)
```

Each phase is independently shippable and reviewable as a standalone pull request. P0 and P1 can be reviewed together if expedient.

---

## 13. Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| CT2 conversion of Oriserve/Whisper-Hindi2Hinglish-Apex (4-decoder-layer, BF16) fails or produces degraded output | Medium — non-standard decoder layer count; BF16 weights | High — blocks P2 | CI smoke test: convert + transcribe 10s fixture; assert WER vs transformers baseline ≤5%. If conversion fails, `FasterWhisperBackend.load()` raises `CT2ConversionError`; `--backend auto` transparently falls back to `TransformersBackend`. Document limitation. |
| Batched inference temperature-fallback accuracy regression | High — `BatchedInferencePipeline` drops fallback by design | Medium — affects quality on noisy/challenging audio | Default `--batch-size 1` preserves full per-segment fallback. Document tradeoff prominently in CLI help and README. Golden-transcript regression test asserts edit distance ≤5% vs `bs=1` baseline. |
| CUDA / cuDNN install friction on Linux/Windows | High — users unfamiliar with CUDA setup | Medium — blocks faster-whisper GPU path | Document exact install steps; provide pinned fallback versions (`4.4.0`, `3.24.0`); CPU fallback always available without CUDA. |
| Loopback daemon security — token file readable by other processes if umask misconfigured | Low — local-only exposure | Medium | `0o600` enforced with `os.open(..., os.O_WRONLY | os.O_CREAT, 0o600)`; bind to `127.0.0.1` only; token comparison via `hmac.compare_digest()`. Document in README. |
| Stale daemon PID/port/token files after crash | Medium — crash without cleanup | Low — causes one-shot fallback | Client liveness check: `os.kill(pid, 0)` + protocol-level ping; stale files cleaned automatically before one-shot fallback. |
| `BatchedInferencePipeline` GH#1396: coarser segment boundaries | Low — we pre-segment with VAD | Low — cosmetic | Pre-segmentation with silero-VAD means we control segment boundaries; FW batching operates within our segments. |
| Windows `AF_UNIX` auto-disabled causes confusion | Low — clear warning emitted | Low | `--transport unix` on Windows prints explicit warning and falls back to TCP. CLI help documents Windows limitation. |

---

## 14. Test Strategy

### 14.1 Unit Tests

**`tests/unit/test_resolution_matrix.py`** — parametrized over all rows of the resolution matrix:
```python
@pytest.mark.parametrize("backend,device,dtype,exp_backend,exp_device,exp_ct,exp_action", [
    ("auto", "cuda", "auto", "transformers", "cuda", "n/a", "ok"),
    ("transformers", "any", "int8", None, None, None, "error"),
    ("faster-whisper", "mps", "auto", "faster-whisper", "cpu", "int8", "warn"),
    # ... all 17 rows
])
def test_resolve_compute(backend, device, dtype, exp_backend, exp_device, exp_ct, exp_action):
    ...
```

**`tests/unit/test_backends.py`** — mock `AutoModelForSpeechSeq2Seq` and `WhisperModel`:
- `TransformersBackend.resolve_compute()` returns correct `ComputeChoice` for all device/dtype combos.
- `FasterWhisperBackend.is_available("mps")` returns `False`.
- `FasterWhisperBackend.transcribe()` materialises generator (no `StopIteration` bugs).

### 14.2 Backend Contract Tests

Each backend must satisfy the `Backend` ABC contract:
- `transcribe(audio, [], config)` returns `[]`
- `transcribe(audio, segments, config)` returns `len(segments)` results
- `SegmentResult.text` is a non-empty string for speech segments
- `load()` is idempotent (call twice, second is no-op)

### 14.3 Golden-Transcript Regression Tests

**`tests/regression/test_golden.py`**:
- 30-second Hinglish fixture (committed to `tests/fixtures/`; CC0 or synthetic)
- Run with `TransformersBackend` (`bs=1`) → assert `rapidfuzz.fuzz.ratio(output, GOLDEN) >= 95`
- Run with `FasterWhisperBackend` (`bs=1`) → assert same threshold
- Run with `FasterWhisperBackend` (`bs=8`) → assert `rapidfuzz.fuzz.ratio(output, GOLDEN) >= 90` (batched tolerance)

### 14.4 Converter Smoke Test

**`tests/unit/test_converter.py`**:
- Run `ct2-transformers-converter` on a tiny public Whisper model (e.g., `openai/whisper-tiny`).
- Assert output directory contains `model.bin`, `config.json`, `CONVERSION_COMPLETE` marker.
- Verify `ModelManager.ensure_ct2_model()` is idempotent (second call skips conversion).

### 14.5 Daemon Protocol Tests

**`tests/daemon/test_protocol.py`**:
- Spin up `DaemonServer` in a subprocess; wait for `daemon.pid` file.
- Send `ping` → assert `{"status": "ok"}`.
- Send `transcribe` with fixture audio → assert response contains `"text"` and `"timing"`.
- Send request with wrong token → assert `{"status": "error", "error": {"code": "AUTH"}}`.
- Send `shutdown` → assert process exits 0 within 5 seconds.

**`tests/daemon/test_fallback.py`**:
- With no daemon running, call `DaemonClient.send_job()` → assert one-shot path used (mock `Backend.transcribe`).
- Kill daemon mid-flight → assert `ConnectionResetError` caught and one-shot fallback triggered.

### 14.6 CI Matrix

```yaml
# .github/workflows/ci.yml  (outline)
strategy:
  matrix:
    os: [macos-14, ubuntu-22.04, windows-2022]
    python-version: ["3.9", "3.11"]
    include:
      - os: ubuntu-22.04
        cuda: true   # CUDA lane; self-hosted runner or CUDA Docker
```

| Lane | OS | Python | Backend tested | Extras |
|---|---|---|---|---|
| macOS arm64 | macos-14 | 3.9, 3.11 | transformers + faster-whisper CPU | brew ffmpeg |
| Linux x86_64 CPU | ubuntu-22.04 | 3.9, 3.11 | transformers + faster-whisper CPU | apt ffmpeg |
| Linux x86_64 CUDA | ubuntu-22.04 (GPU runner) | 3.11 | faster-whisper CUDA int8 + fp16 | CUDA 12 image |
| Windows x86_64 CPU | windows-2022 | 3.9, 3.11 | transformers + faster-whisper CPU | choco ffmpeg |

---

## 15. Backward Compatibility

### `transcribe.py` Shim

The file at the repo root is replaced with a two-line shim:

```python
#!/usr/bin/env python3
from hinglish_transcriber.cli import main
if __name__ == "__main__":
    main()
```

All existing invocations (`python transcribe.py audio.m4a`, `python transcribe.py --device cpu`, etc.) continue to work identically. The shim is preserved indefinitely.

### Default Behavior Unchanged

| Behavior | Before | After |
|---|---|---|
| Default backend | `transformers` (implicit) | `--backend auto` resolves to `transformers` on MPS/CPU |
| Default dtype | fp16 on CUDA, fp32 on MPS/CPU | `--dtype auto` reproduces exact same logic |
| Default batch size | 1 (sequential) | `--batch-size 1` (default) — identical |
| Temperature fallback | Per-segment, full schedule | Per-segment, full schedule (unchanged at `bs=1`) |
| ffmpeg preprocessing | highpass+loudnorm | Unchanged; moved to `audio.py` |
| Correction dict | DEFAULT_CORRECTIONS | Unchanged; moved to `postprocess.py` |
| Output file path | `<audio>.txt` | Unchanged |

### New Flags Are All Opt-In

`--dtype`, `--backend`, `--batch-size`, `--transport`, `--no-daemon`, `serve`, `stop`, `status`, `convert-model` are all new CLI surface. No existing flag is renamed or removed. Existing wrapper scripts and Automator droplets require zero changes.

---

## 16. Open Questions

| # | Question | Owner | Impact if unresolved |
|---|---|---|---|
| 1 | Does `ct2-transformers-converter` cleanly convert `Oriserve/Whisper-Hindi2Hinglish-Apex` (4-decoder-layer, BF16)? | P2 implementer | Blocks `FasterWhisperBackend`; fallback to `transformers` only |
| 2 | Should `--batch-size auto` be supported (auto-tune based on VRAM)? | Product | Deferred to post-P3 |
| 3 | Should the daemon support multiple simultaneous models (different dtype/device configs)? | Architecture | Current design: one resident model; multi-model requires DaemonServer refactor |
| 4 | Should `initial_prompt` in faster-whisper use string or token-id `Iterable[int]`? Verify behavior with non-Latin Devanagari prompt tokens. | P2 implementer | May affect Hinglish vocabulary bias; test with both forms |
| 5 | Is `linux/aarch64` + CUDA (NVIDIA Jetson) a target? Current matrix excludes it. | Platform | Would require CUDA arm64 wheel verification for ctranslate2 |
| 6 | Should the daemon support named-pipe transport on Windows as a future improvement? | P4+ | Low priority; TCP loopback is sufficient for all current use cases |
| 7 | Output formats beyond `.txt` (`.srt`, `.vtt`, `.json`)? | Feature | `formats` field in `TranscriptionConfig` is reserved; implementation deferred |


---

# Addendum — CRITICAL Blockers Resolved & Daemon Implemented (2026-07-31)

The three CRITICAL blockers from the LLD review were resolved and the daemon
(feature 2) was implemented and verified. faster-whisper/CTranslate2 (feature 3),
batching (feature 4), and the `--dtype int8` path (feature 5) remain future work
per the phasing plan; the daemon runs on the existing transformers engine.

## Blocker resolutions

**C-1 & C-2 — response delivery (were coupled).** Chose the **synchronous,
connection-scoped** model over async ack/poll or streaming. Each accepted
connection is handled by its own thread; a transcribe request becomes a `Job`
carrying a **private `result_queue`** (never the raw socket). The single worker
thread — sole owner of the resident model — puts the result on that queue and
the acceptor writes it back to its own socket. Sockets never cross threads, no
job-id registry is needed, and back-pressure is natural. This simultaneously
fixes **H-4**: the acceptor uses `work_queue.put_nowait()` on a bounded
`queue.Queue(maxsize=N)`; `queue.Full` → `BUSY` (atomic, no TOCTOU).

**C-3 — path traversal.** Requested paths are `realpath`-resolved, must be an
existing regular file, and must sit under an **allowlist** (the user's home dir
by default, extended with `--allow-dir`). Combined with loopback-only bind +
token auth. Documented threat model: same-user process → defence-in-depth.

## Folded HIGH / MEDIUM fixes
- **H-2** pid/port/token files written *after* bind, *before* warmup; readiness = files present **and** `ping` succeeds.
- **H-3** graceful shutdown: stop accepting (close listener), drain queue, join worker, remove state files.
- **H-5** per-connection `recv` timeout (30 s) + 1 MB request cap → `proto_error`.
- **M-4** protocol is versioned; `v != 1` → `unsupported_version`.
- **M-6** preferred port 18764, else ephemeral; the *actual* `getsockname()` port is written (race-free).
- **Auth** `secrets.token_hex(32)`, stored `0600`, compared with `hmac.compare_digest`; bind `127.0.0.1` only.

## Implementation & verification
- New modules: `protocol.py` (versioned JSON-lines codec + validation + framed read), `server.py` (`TranscriptionServer`), `client.py` (daemon-aware CLI with torch-free fast path + one-shot fallback), and `engine.py` (`TranscriberEngine`: load once, transcribe many; lazy load preserves the empty-VAD skip for the one-shot CLI).
- **Tests:** 46 pass (24 engine, 13 protocol, 9 daemon-with-FakeEngine covering auth, allowlist, version, BUSY saturation, shutdown).
- **Live smoke:** model warmed once (~13 s), then two jobs served at ~2.9 s each with **no per-request reload**; clean shutdown + state cleanup.
