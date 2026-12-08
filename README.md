<div align="center">

# 🎙️ Hinglish Transcriber

> **Offline, privacy-preserving speech-to-text for code-mixed Hindi+English audio — entirely on your own machine.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Model License: Apache 2.0](https://img.shields.io/badge/Model%20License-Apache%202.0-green.svg)](https://huggingface.co/Oriserve/Whisper-Hindi2Hinglish-Apex)
![Platform](https://img.shields.io/badge/platform-macOS%20%7C%20Linux%20%7C%20Windows-lightgrey.svg)
[![Model](https://img.shields.io/badge/🤗%20Model-Whisper--Hindi2Hinglish--Apex-orange.svg)](https://huggingface.co/Oriserve/Whisper-Hindi2Hinglish-Apex)

</div>

---

## What is Hinglish?

**Hinglish** is the natural, unstoppable fusion of Hindi and English that hundreds of millions of people in India speak every day. It is *code-mixed*: mid-sentence, mid-clause, sometimes mid-word. Standard ASR tools trained on monolingual data fail badly at it — they either hallucinate English when the speaker switches to Hindi, or force everything into Devanagari script.

This project transcribes Hinglish audio to **Roman-script text** (e.g., *"toh basically humne ek naya service deploy kiya hai"*) using a model specifically fine-tuned for exactly this dialect, running **100% offline on your own hardware**. No cloud API. No audio upload. No data ever leaves the machine.

---

## ✨ Highlights

- **100% offline** — model weights cached locally after first download; no network needed at runtime
- **Privacy-first** — `.gitignore` actively blocks committing audio, transcripts, or logs
- **5-stage pipeline** — ffmpeg normalization → silero-VAD → segment merging → Whisper → fuzzy correction
- **Cross-platform** — auto-detects CUDA (NVIDIA) → MPS (Apple Silicon) → CPU; works on macOS, Linux, Windows
- **Fast** — empirically ~6× faster than real-time on Apple Silicon (fp32/MPS); CUDA fp16 is 2–3× faster still
- **Domain-tunable** — supply your own prompt and phonetic correction dictionary to nail your jargon
- **Multiple launchers** — CLI, bash wrapper, Windows `.bat`, macOS drag-and-drop droplet
- **Daemon mode** — optional resident server loads the model once for fast repeated transcription (see [docs/DAEMON.md](docs/DAEMON.md))
- **Distilled decoder** — the model's 4-layer decoder (vs 32 in full large-v3) gives nearly full accuracy at a fraction of the decoding time
- **VAD-first** — silence is detected and skipped entirely, so a 13m 20s recording with 7m 34s of speech costs only ~74 seconds of GPU/CPU time

---

## 🍎 Install on your Mac — no technical skills needed

1. Download **Install-Hinglish-Transcriber.zip** from the
   [latest release](https://github.com/x-INFiN1TY-x/hinglish-transcriber/releases/latest) and open it.
2. Double-click **Install Hinglish Transcriber**. The first time, macOS blocks apps from outside
   the App Store: click **Done**, then **System Settings → Privacy & Security → Open Anyway**.
3. Follow the installer (≈ 10–15 min, mostly downloads). Then drop recordings into the
   **Hinglish Transcriber** folder — the transcript opens by itself.

Needs an Apple Silicon Mac (M1 or newer). Everything stays on your Mac. The installer is
self-healing: re-running it resumes or repairs, and a daily check fixes anything that broke.
Details for maintainers: [`installer/README.md`](installer/README.md).

---

## ⚡ Quick Start

```bash
# 1. Install PyTorch with the correct wheel for your platform (see Installation for per-platform details)
pip install torch --index-url https://download.pytorch.org/whl/cu126   # Linux/Windows CUDA 12.6
# pip install torch                                                      # macOS (MPS/CPU)

# 2. Install remaining dependencies
pip install -r requirements.txt

# 3. Transcribe an audio file
python transcribe.py path/to/audio.m4a

# 4. Find your transcript next to the audio file (e.g. path/to/audio.txt)
```

> [!NOTE]
> The first run downloads the model (`Oriserve/Whisper-Hindi2Hinglish-Apex`, ~1.62 GB) from HuggingFace and caches it locally — subsequent runs are fully offline.

See the [Installation](#installation) section for detailed, per-platform setup instructions including CUDA version selection and virtual environment setup.

---

## Table of Contents

0. [Quick Start](#-quick-start)
1. [How It Works — The 5-Stage Pipeline](#how-it-works)
2. [Architecture & Flow Diagrams](#architecture--flow)
3. [5W1H — The Big Picture](#5w1h)
4. [Installation](#installation)
   - [macOS (Apple Silicon / Intel)](#macos-apple-silicon--intel)
   - [Linux — CUDA](#linux--cuda)
   - [Linux — CPU-only](#linux--cpu-only)
   - [Windows — CUDA](#windows--cuda)
   - [Windows — CPU-only](#windows--cpu-only)
5. [Usage](#usage)
   - [CLI Examples](#cli-examples)
   - [macOS Droplet](#macos-droplet)
   - [Wrapper Scripts](#wrapper-scripts)
   - [Expected Console Output](#expected-console-output)
6. [Daemon Mode](#daemon-mode-fast-repeated-transcription)
7. [Configuration](#configuration)
7. [Hardware Requirements](#hardware-requirements)
8. [Performance](#performance)
9. [Accuracy & Limitations](#accuracy--limitations)
10. [Roadmap](#roadmap)
11. [Project Structure](#project-structure)
12. [Privacy & Confidentiality](#privacy--confidentiality)
13. [Troubleshooting](#troubleshooting)
14. [FAQ](#faq)
15. [Acknowledgements](#acknowledgements)
16. [License](#license)

---

## How It Works

The pipeline has five stages. Understanding *why* each stage exists is more important than what it does.

### Stage 1 — ffmpeg Preprocessing

**What:** Every input audio file (M4A, MP3, WAV, FLAC, OGG, AAC, WEBM, MP4, WMA) is converted to a clean 16 kHz mono PCM WAV using:

```text
highpass=f=80,loudnorm=I=-16:TP=-1.5:LRA=11
```

**Why:** Whisper was trained on 16 kHz mono audio. Feeding it 44.1 kHz stereo M4A adds nothing and slows everything down. The `highpass` filter at 80 Hz removes low-frequency hum (ceiling fan, AC, road noise) that is common in Indian home/office recordings and confuses the model. `loudnorm` applies EBU R128 loudness normalization so the model sees consistent input volume regardless of whether the speaker was far from the microphone or the recording was made on a phone versus a headset.

**Output:** A temporary `/tmp/*.wav` file (deleted automatically after transcription).
### Stage 2 — Voice Activity Detection (silero-VAD)

**What:** silero-VAD scans the normalized WAV and identifies timestamps where speech is actually present, using these thresholds:

| Parameter | Value | Meaning |
|---|---|---|
| `min_speech_duration_ms` | 250 ms | Ignore speech bursts shorter than a quarter-second |
| `min_silence_duration_ms` | 500 ms | A gap must be at least half a second to count as silence |
| `speech_pad_ms` | 200 ms | Pad each speech region by 200 ms on each side (catches clipped consonants) |
| Max segment length | 20 s | Any single speech region longer than 20 s is split into ~equal chunks |

**Why:** The single biggest speedup in this pipeline is not a faster model — it is *not transcribing silence*. A typical meeting recording is 30–50% silence (pauses, thinking, background noise). VAD cuts that entire portion out before Whisper ever sees the data. silero-VAD is lightweight (~2 MB JIT model, <1 ms per 30 ms chunk on CPU) so its cost is negligible compared to what it saves.

The 20-second split threshold is a safety margin: Whisper's encoder has a 30-second receptive field (hard architectural limit). Passing a 25-second chunk is fine; passing a 35-second chunk will be silently truncated.
### Stage 3 — Segment Merging

**What:** Adjacent speech segments are glued together when:
- The silence gap between them is ≤ 1.5 seconds **AND**
- The combined duration would be ≤ 28 seconds

**Why:** Each call to `model.generate()` has fixed overhead (memory transfer, attention computation startup, token generation). If VAD produces 60 tiny 1-second segments, that is 60 separate model calls. Merging collapses them into fewer, longer segments — more context per call → better accuracy (Whisper attends across the whole segment), fewer invocations → faster overall.

The 28-second cap (not 30) is a deliberate buffer below Whisper's 30-second window. The gap threshold of 1.5 seconds is a judgment call: a 1.5-second pause within a sentence is normal; a longer pause usually indicates a topic change where context reset is fine.
### Stage 4 — Whisper Transcription (per merged segment)

**What:** Each merged segment is transcribed by `Oriserve/Whisper-Hindi2Hinglish-Apex` via HuggingFace `transformers` (`AutoProcessor` + `AutoModelForSpeechSeq2Seq`).

Key decode parameters and their rationale:

| Parameter | Value | Why |
|---|---|---|
| `language` | `'hi'` | Forces Hinglish output (Romanized Hindi+English) rather than letting the model guess |
| `task` | `'transcribe'` | Transcribe as-is (not translate to English) |
| `temperature` | `(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)` | Temperature fallback: start greedy (0.0); if quality metrics fail, retry at increasing randomness |
| `compression_ratio_threshold` | `1.35` | Abort a decode if the output is repetitive (hallucination signal) |
| `logprob_threshold` | `-1.0` | Abort if the model is very uncertain about what it heard |
| `no_speech_threshold` | `0.6` | Treat the segment as silence if Whisper's own no-speech probability exceeds 60% |
| `condition_on_prev_tokens` | `False` | Do NOT carry over the previous segment's tokens as context (avoids error propagation across segments) |
| `return_timestamps` | `True` | Get word-level timestamps (useful for future SRT/VTT output) |
| **Domain prompt** | configurable | A short paragraph of domain-specific text fed as "previous context" — biases Whisper's vocabulary toward your jargon |

**The domain prompt** is the most underrated feature. Whisper's decoder treats it as a prefix, nudging the model to prefer spellings and terms it has "just seen". For a software engineering meeting, priming with terms like "API, deployment, Kubernetes, pull request" dramatically reduces transcription errors for those words. The default prompt is generic; replace it with your own via `--prompt`.

**The temperature fallback** is a cascade: if the first (greedy, temperature=0.0) decode fails quality thresholds, the engine automatically retries at 0.2, then 0.4, and so on. This handles genuinely ambiguous audio without requiring manual intervention.
### Stage 5 — Post-processing

**What:** Two passes of text cleanup:

1. **`clean_text`**: strips stray `'nan'` tokens (a Whisper artifact), collapses 3+ repeated phrases (hallucination artifact), normalizes whitespace.

2. **`fuzzy_correct`**: applies a phonetic correction dictionary in two passes:
   - **Multi-word phrases first** (longest-match, case-insensitive regex): e.g., `"tera form"` → `"Terraform"`
   - **Single words via rapidfuzz**: each word is fuzzy-matched against the dictionary; if the similarity ratio is ≥ 82 (out of 100), it is replaced. Words shorter than 4 characters are skipped to avoid false positives.

**Why:** Even a well-tuned ASR model mishears domain-specific proper nouns. "Lambda" becomes "lamda"; "Kubernetes" becomes "kubernates". The correction dictionary is a lightweight, auditable fix for the long tail of systematic errors in your domain. The 82% ratio threshold allows for one or two character differences (a typical phonetic mishearing) while rejecting unrelated words. Multi-word phrases are matched first to prevent single-word replacements from breaking compound corrections.

---

## Architecture & Flow

### Diagram 1 — High-Level Components

```mermaid
flowchart TD
    subgraph Launchers
        A[CLI transcribe.py]
        B[transcribe-wrapper.sh]
        C[transcribe.bat]
        D[Droplet.app]
        J[client.py]
    end

    subgraph Daemon
        S[server.py]
    end

    subgraph Core
        E[engine.py TranscriberEngine]
    end

    subgraph Dependencies
        F[ffmpeg]
        G[silero-VAD]
        H[Whisper-Hindi2Hinglish-Apex]
        I[rapidfuzz corrections dict]
    end

    OUT[output .txt file]

    A --> E
    B --> A
    C --> A
    D --> B
    J --> S
    S --> E

    E --> F
    E --> G
    E --> H
    E --> I
    E --> OUT
```
### Diagram 2 — End-to-End Data Flow (5 Stages)

```mermaid
flowchart LR
    IN[Audio file\nm4a mp3 wav etc]

    subgraph S1[Stage 1 ffmpeg]
        P1[highpass 80Hz\nloudnorm\n16kHz mono WAV]
    end

    subgraph S2[Stage 2 silero-VAD]
        P2[Speech timestamps\nmin 250ms speech\nmax 20s chunk]
    end

    subgraph S3[Stage 3 Merge]
        P3[Merged segments\ngap le 1.5s\ncap 28s]
    end

    subgraph S4[Stage 4 Whisper]
        P4[HF transformers\ndomain prompt\ntemp fallback]
    end

    subgraph S5[Stage 5 Post-process]
        P5[clean nan\nfuzzy correct\ndict replace]
    end

    OUT2[Transcript .txt]

    IN --> S1 --> S2 --> S3 --> S4 --> S5 --> OUT2
```
### Diagram 3 — macOS Droplet Sequence

```mermaid
sequenceDiagram
    actor User
    participant Droplet as Droplet.app
    participant Wrapper as transcribe-wrapper.sh
    participant Engine as transcribe.py
    participant ffmpeg
    participant VAD as silero-VAD
    participant Whisper as Whisper model
    participant Disk as .txt file

    User->>Droplet: Drop audio file
    Droplet->>Wrapper: shell script with file path
    Wrapper->>Wrapper: check ffmpeg on PATH
    Wrapper->>Engine: python transcribe.py file.m4a
    Engine->>ffmpeg: normalize to 16kHz WAV
    ffmpeg-->>Engine: tmp.wav
    Engine->>VAD: get speech timestamps
    VAD-->>Engine: segments list
    Engine->>Engine: merge segments
    Engine->>Whisper: load model once
    loop each segment
        Engine->>Whisper: generate tokens
        Whisper-->>Engine: raw text
    end
    Engine->>Engine: clean + fuzzy correct
    Engine->>Disk: write transcript.txt
    Wrapper->>User: macOS notification + open .txt
```
### Diagram 4 — VAD and Merge Decision Logic

```mermaid
flowchart TD
    A[Speech region detected by VAD]
    B{Duration gt 20s?}
    C[Split into equal chunks le 20s each]
    D[Keep as single segment]
    E{Next segment exists?}
    F{Gap le 1.5s?}
    G{Combined le 28s?}
    H[Merge into current segment]
    I[Start new segment]
    J[Final segments list]

    A --> B
    B -- Yes --> C --> E
    B -- No --> D --> E
    E -- Yes --> F
    E -- No --> J
    F -- No --> I --> E
    F -- Yes --> G
    G -- Yes --> H --> E
    G -- No --> I --> E
```
### Diagram 5 — Device Auto-Detection

```mermaid
flowchart TD
    START[pick device auto]
    Q1{CUDA available?}
    Q2{MPS available?}
    CUDA[device = cuda\ndtype = fp16]
    MPS[device = mps\ndtype = fp32]
    CPU[device = cpu\ndtype = fp32]
    NOTE1[fp16 halves memory\nTensor Cores active]
    NOTE2[fp16 unstable on MPS\nuse fp32]
    NOTE3[fp16 slow on CPU\nuse fp32]

    START --> Q1
    Q1 -- Yes --> CUDA --> NOTE1
    Q1 -- No --> Q2
    Q2 -- Yes --> MPS --> NOTE2
    Q2 -- No --> CPU --> NOTE3
```
### Diagram 6 — Per-Segment Transcription Loop

```mermaid
flowchart TD
    A[Load model once\nAutoProcessor + AutoModelForSpeechSeq2Seq]
    B[Build prompt_ids\nprocessor.get_prompt_ids]
    C[For each merged segment]
    D[Slice audio numpy array]
    E[processor: audio to input features]
    F[model.generate with temp fallback]
    G{Quality thresholds\nmet at current temp?}
    H[Accept decode]
    I[Retry at next temperature\n0.2 0.4 0.6 0.8 1.0]
    J[Append text to results]
    K[Delete inputs and ids tensors]
    L[All segments done]
    M[Join and post-process]

    A --> B --> C --> D --> E --> F --> G
    G -- Yes --> H --> J --> K --> C
    G -- No --> I --> F
    K -- more segments --> C
    C -- done --> L --> M
```

---

## 5W1H

### What
A command-line tool that converts Hinglish (code-mixed Hindi+English) audio recordings into Roman-script text transcripts, running entirely on your local machine using a specialized fine-tuned Whisper model.

### Why
Standard speech recognition tools (Google, Apple, Azure) either require an internet connection (privacy problem) or are trained predominantly on monolingual data (accuracy problem for Hinglish). This tool solves both: the model is specifically fine-tuned for Hinglish, and it runs offline. The WHY at a personal level: having a searchable, editable text version of spoken Hinglish conversations (meetings, lectures, voice notes) is immensely useful, and no off-the-shelf solution handles the language mix correctly.

### Who
- Software engineers, researchers, and content creators who record Hinglish meetings, interviews, or lectures
- Anyone transcribing voice notes, podcasts, or personal recordings in Hindi/Hinglish
- Developers building Hinglish NLP pipelines who need a transcription stage
- Privacy-conscious users who cannot or will not send audio to cloud APIs

### When
- After a meeting: drop the recording onto the droplet or run the CLI to get a searchable transcript
- Batch-processing a folder of voice memos
- As a preprocessing step for downstream NLP (summarization, keyword extraction, etc.)
- When traveling or offline and needing transcription without a network connection

### Where
| Platform | Acceleration | Status |
|---|---|---|
| macOS Apple Silicon (M1/M2/M3/M4) | MPS (fp32) | ✅ Primary development platform |
| macOS Intel | CPU (fp32) | ✅ Supported |
| Linux | CUDA fp16 or CPU fp32 | ✅ Supported |
| Windows 10/11 | CUDA fp16 or CPU fp32 | ✅ Supported |

### How
Jump to [Installation](#installation) then [Usage](#usage).

---

## Installation

> [!WARNING]
> The #1 setup failure is installing the wrong PyTorch wheel for your platform. PyTorch is installed *first, separately*, because the correct wheel depends on your hardware. Only then do you install `requirements.txt`.

<details>
<summary><b>🍎 macOS (Apple Silicon / Intel)</b></summary>

### macOS (Apple Silicon / Intel)

Apple Silicon (M1/M2/M3/M4) uses the **MPS** backend. Intel Macs fall back to CPU automatically.

```bash
# 1. Verify Python 3.9 or newer
python3 --version   # needs 3.9+; author runs 3.9.6

# 2. Install ffmpeg via Homebrew (https://brew.sh)
brew install ffmpeg

# 3. Clone the repo and enter it
git clone https://github.com/x-INFiN1TY-x/hinglish-transcriber.git
cd hinglish-transcriber

# 4. Create a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 5. Install PyTorch (MPS backend is included in the default macOS wheel)
pip install torch

# 6. Install the rest of the dependencies
pip install -r requirements.txt
```

> [!TIP]
> Intel Mac: The same commands work. Device auto-detection will pick CPU since MPS is not available on Intel. Expect significantly slower transcription — see [Hardware Requirements](#hardware-requirements).

> [!NOTE]
> **First run:** The model (`Oriserve/Whisper-Hindi2Hinglish-Apex`) will be downloaded from HuggingFace on first use (~1.62 GB). It is cached at `~/.cache/huggingface/hub/` and not re-downloaded on subsequent runs.

</details>

<details>
<summary><b>🐧 Linux — CUDA (NVIDIA GPU)</b></summary>

### Linux — CUDA

For NVIDIA GPUs. Check your CUDA version with `nvidia-smi` and pick the matching wheel.

```bash
# 1. Verify Python 3.9+
python3 --version

# 2. Install ffmpeg
sudo apt update && sudo apt install -y ffmpeg
# (Fedora/RHEL: sudo dnf install ffmpeg)

# 3. Clone and enter
git clone https://github.com/x-INFiN1TY-x/hinglish-transcriber.git
cd hinglish-transcriber

# 4. Create venv
python3 -m venv .venv
source .venv/bin/activate

# 5. Install PyTorch with CUDA 12.6 support (recommended for most current GPUs)
pip install torch --index-url https://download.pytorch.org/whl/cu126
# Alternative — CUDA 12.8 (newest drivers):
# pip install torch --index-url https://download.pytorch.org/whl/cu128
# Alternative — CUDA 11.8 (older GPUs, e.g. GTX 10xx series):
# pip install torch --index-url https://download.pytorch.org/whl/cu118

# 6. Install remaining dependencies
pip install -r requirements.txt
```

> [!TIP]
> Verify CUDA is visible: `python3 -c "import torch; print(torch.cuda.is_available())"` should print `True`.

</details>

<details>
<summary><b>🐧 Linux — CPU-only</b></summary>

### Linux — CPU-only

For machines without a supported GPU, or when you want to avoid the large CUDA wheel.

```bash
# Steps 1-4 same as above, then:

# 5. Install CPU-only PyTorch (much smaller download, ~0.8 GB vs ~2.5 GB)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 6. Install remaining dependencies
pip install -r requirements.txt
```

> [!WARNING]
> Expect slow transcription on CPU. A 13-minute recording may take 30–90 minutes depending on your CPU. See [Roadmap](#roadmap) for the faster-whisper/CTranslate2 path that can make CPU viable.

</details>

<details>
<summary><b>🪟 Windows — CUDA (NVIDIA GPU)</b></summary>

### Windows — CUDA

```bat
REM 1. Install Python 3.9+ from https://python.org (check "Add to PATH")
REM 2. Install ffmpeg — choose one:
winget install Gyan.FFmpeg
REM   or:  choco install ffmpeg

REM 3. Clone and enter
git clone https://github.com/x-INFiN1TY-x/hinglish-transcriber.git
cd hinglish-transcriber

REM 4. Create venv
python -m venv .venv
.venv\Scripts\activate

REM 5. Install PyTorch with CUDA 12.6
pip install torch --index-url https://download.pytorch.org/whl/cu126
REM   Alternative CUDA 12.8:
REM   pip install torch --index-url https://download.pytorch.org/whl/cu128

REM 6. Install remaining deps
pip install -r requirements.txt
```

> [!NOTE]
> **Windows disk note:** The full CUDA install (PyTorch + CUDA redistributables + model) can take 7–9.5 GB of disk. See [Hardware Requirements](#hardware-requirements).

</details>

<details>
<summary><b>🪟 Windows — CPU-only</b></summary>

### Windows — CPU-only

```bat
REM Steps 1-4 same as CUDA section, then:

REM 5. Install CPU-only PyTorch
pip install torch --index-url https://download.pytorch.org/whl/cpu

REM 6. Install remaining deps
pip install -r requirements.txt
```

</details>
### Python 3.9 Version Constraints

The verified working versions (what the author runs) are:

| Package | Verified version | Notes |
|---|---|---|
| Python | 3.9.6 | System Python on macOS |
| torch | 2.8.0 | Install via the platform-specific wheel — see [Installation](#installation), not a bare `pip install torch` on Linux/Windows |
| transformers | 4.57.6 | |
| silero-vad | 6.2.1 | |
| numpy | 2.0.2 | numpy 2.0.x is the last 2.x series to support Python 3.9 |
| rapidfuzz | 3.13.0 | Author's installed version on Python 3.9 |
| safetensors | 0.7.0 | |
| accelerate | 1.10.1 | |
| huggingface-hub | 0.36.2 | |

> [!NOTE]
> **Note on numpy:** `numpy>=2.1` dropped Python 3.9 support. `requirements.txt` pins `numpy>=1.26,<2.1` to stay compatible with both 3.9 and newer Pythons. On Python 3.10+, any `numpy>=1.26` works.

---

## Usage

### CLI Examples

```bash
# Activate your virtual environment first
source .venv/bin/activate  # macOS/Linux
# .venv\Scripts\activate   # Windows

# ── Basic usage ──────────────────────────────────────────────────────────────

# Scan current directory for the most recently modified audio file
python transcribe.py

# Transcribe a specific file
python transcribe.py meeting-2026-07-30.m4a

# Scan a specific directory (pick from a list if multiple files found)
python transcribe.py --dir ~/Recordings

# ── Device selection ─────────────────────────────────────────────────────────

# Force CPU (useful when GPU runs out of memory)
python transcribe.py meeting.m4a --device cpu

# Force MPS on Mac (auto-detect would pick this anyway on Apple Silicon)
python transcribe.py meeting.m4a --device mps

# Force CUDA on Linux/Windows
python transcribe.py meeting.m4a --device cuda

# ── Model selection ───────────────────────────────────────────────────────────

# Use a different HuggingFace model (must be Whisper-compatible)
python transcribe.py meeting.m4a --model openai/whisper-large-v3

# ── Domain prompt ────────────────────────────────────────────────────────────

# Inline prompt string
python transcribe.py meeting.m4a --prompt "Medical Hinglish consultation. Terms: diagnosis, prescription, dosage, tablet, injection, blood pressure, sugar level."

# Prompt from a text file
python transcribe.py meeting.m4a --prompt my-domain-prompt.txt

# ── Correction dictionary ────────────────────────────────────────────────────

# Use a custom correction dictionary
cp corrections.example.json corrections.json
# edit corrections.json with your domain terms
python transcribe.py meeting.m4a --corrections corrections.json

# ── Output path ───────────────────────────────────────────────────────────────

# Save transcript to a specific path instead of next to the audio file
python transcribe.py meeting.m4a --output ~/Transcripts/meeting-2026-07-30.txt

# ── Combined example ─────────────────────────────────────────────────────────
python transcribe.py ~/Recordings/standup.m4a \
  --device cuda \
  --corrections corrections.json \
  --prompt prompt.txt \
  --output ~/Transcripts/standup.txt
```

---

### macOS Droplet

The `scripts/hinglish-transcriber-droplet.applescript` lets you drag and drop audio files onto a `.app` icon for one-click transcription.

**Building the droplet:**

1. Open the file in a text editor and set the `WRAPPER` property to the absolute path of `scripts/transcribe-wrapper.sh` in your clone:
   ```applescript
   property WRAPPER : "/Users/yourname/hinglish-transcriber/scripts/transcribe-wrapper.sh"
   ```
2. Open **Script Editor** (built into macOS, find it in Applications → Utilities).
3. Paste the edited script content.
4. Choose **File ▸ Export…**, set File Format to **Application**, and save as `Hinglish Transcriber.app`.

**Using the droplet:**

- **Drag-and-drop:** Drag any audio file onto the `Hinglish Transcriber.app` icon. Transcription runs in the background. A macOS notification appears when done and the `.txt` file opens automatically.
- **Double-click:** Opens a file picker dialog to choose your audio file.
### Wrapper Scripts

**macOS/Linux — `scripts/transcribe-wrapper.sh`:**

```bash
# Scan current directory
scripts/transcribe-wrapper.sh

# Transcribe a specific file
scripts/transcribe-wrapper.sh path/to/audio.m4a

# Pass any CLI flag through to transcribe.py
scripts/transcribe-wrapper.sh audio.m4a --device cpu

# Use a different Python interpreter
PYTHON=python3.11 scripts/transcribe-wrapper.sh audio.m4a
```

The wrapper adds Homebrew's bin directory to `PATH`, checks for ffmpeg, runs the engine, and on macOS sends a notification and opens the output `.txt` when done.

> [!WARNING]
> ffmpeg must be on your `PATH` for the wrapper and droplet to work. Run `which ffmpeg` to verify. If not found, install it via `brew install ffmpeg` (macOS) or your system package manager.

**Windows — `scripts\transcribe.bat`:**

```bat
scripts\transcribe.bat
scripts\transcribe.bat path\to\audio.m4a
scripts\transcribe.bat audio.m4a --device cuda
```

---

### Expected Console Output

```text
╔══════════════════════════════════════════════════╗
║        🎙️  HINGLISH TRANSCRIBER  🎙️               ║
║  VAD + Merge + Preprocess + Prompt + FuzzyDict   ║
╚══════════════════════════════════════════════════╝
  device: mps · dtype: float32

  File:   standup-2026-07-30.m4a
  Size:   24.3 MB

  ⏳ Preprocessing (highpass + loudnorm)...
  ✓ Preprocessed (12s)

  ⏳ VAD segmentation (silero-vad)...
  ✓ 25 speech segments (7m 34s speech / 13m 20s total)

  ⏳ Loading Whisper-Hindi2Hinglish-Apex...
  ✓ Model loaded (8s)

  ⏳ Transcribing 25 segments...
  [████████████████████████░] 100%
  ✓ Done! (1m 14s)

──────────────────────────────────────────────────
Toh basically humne ek naya service deploy kiya hai aur uska config bhi
update kar diya. Pull request merge ho gaya tha kal raat ko...
──────────────────────────────────────────────────

  💾 Saved to: standup-2026-07-30.txt

  Audio: 13m 20s | Speech: 7m 34s | Segments: 25 | Time: 1m 14s
```

---

## Daemon Mode (fast repeated transcription)

A one-shot `transcribe.py` run reloads the model (~10 s) every time. For batch or
repeated transcription, run the **daemon** — it loads the model once and serves
jobs over a token-authenticated, loopback-only (`127.0.0.1`) socket. Full guide:
[docs/DAEMON.md](docs/DAEMON.md).

```bash
# Start the daemon (loads the model once, stays resident)
python client.py serve            # optional: --device cpu  --allow-dir ~/recordings

# Transcribe as many files as you like — each reuses the resident model:
python client.py transcribe ~/recordings/meeting1.m4a
python client.py transcribe ~/recordings/meeting2.m4a

# Health / stop
python client.py status
python client.py stop
```

`client.py transcribe` auto-detects a running daemon and falls back to in-process
one-shot if none is running (force one-shot with `--no-daemon`).

---

## Configuration

### Domain Prompt

The domain prompt is the most impactful configuration you can make. It is passed to Whisper as "previous context", biasing the model toward terms and spellings it has just "seen". The effect is particularly strong for proper nouns (product names, company jargon, technical terms) that the base model has rarely encountered.

**How to use:**

Option 1 — Inline on CLI:
```bash
python transcribe.py audio.m4a --prompt "Legal Hinglish consultation. Terms: contract, clause, affidavit, Supreme Court, High Court, bail, jurisdiction, FIR."
```

Option 2 — Prompt file (recommended for long prompts):
```bash
echo "Your domain prompt here..." > prompt.txt
python transcribe.py audio.m4a --prompt prompt.txt
```

**Tips for writing a good prompt:**
- Include a one-sentence description of the domain ("Technical Hinglish meeting about cloud infrastructure")
- List 10–20 domain-specific terms that the model tends to mishear
- Include one or two example Hinglish sentences in the style you expect
- Keep it under ~200 words (Whisper's prompt token budget is limited)

> [!CAUTION]
> **Privacy:** Do NOT put confidential project names, client names, or internal jargon in a `prompt.txt` file if you intend to share or publish your fork.
### Correction Dictionary

The fuzzy correction dictionary patches systematic ASR errors for your domain. Copy the example, edit it, and pass it via `--corrections`.

```bash
cp corrections.example.json corrections.json
# edit corrections.json
python transcribe.py audio.m4a --corrections corrections.json
```

**Format:**
```json
{
  "multi word phrase": "Corrected Form",
  "singleword": "CorrectedWord"
}
```

**Rules:**
- Keys are in **lowercase** (matching is case-insensitive)
- Multi-word keys (with spaces) are applied via exact regex match, **longest first**
- Single-word keys are applied via fuzzy match (rapidfuzz ratio ≥ 82)
- Words shorter than 4 characters are never fuzzy-matched (too many false positives)
- Keep the dictionary small and specific — a long generic dictionary causes false corrections

**Example entry types:**
```json
{
  "_note": "Remove this comment key before use",
  "tera form": "Terraform",
  "pull rekwest": "pull request",
  "lamda": "Lambda",
  "kubernates": "Kubernetes"
}
```

> [!CAUTION]
> **Privacy:** `corrections.json` and `corrections.local.json` are in `.gitignore` and will NOT be committed. Do not rename them to something not covered by `.gitignore` if they contain confidential terms.

---

### Supported Audio Formats

The tool accepts any format that ffmpeg can decode:

`m4a` · `mp3` · `wav` · `flac` · `ogg` · `aac` · `webm` · `mp4` · `wma`

Both lowercase and UPPERCASE extensions are recognized when scanning a directory.

---

### Output formats

By default a `.txt` transcript is written next to the audio. Request more formats
with `--format` (comma-separated: `txt`, `srt`, `vtt`, `json`):

```bash
python transcribe.py meeting.m4a --format txt,srt,vtt,json
```

- **srt / vtt** — subtitles with per-segment timestamps
- **json** — `{text, segments:[{start,end,text}], timing, ...}` for programmatic use

---

## Hardware Requirements

### Memory Math Basis

The model (`Oriserve/Whisper-Hindi2Hinglish-Apex`) has **808,878,080 parameters (~809M)**. It is stored on disk in BF16 format (1.62 GB). In-memory requirements depend on the precision used at runtime:

| Precision | Weight size | Peak process RAM (weights + activations + framework overhead) | When used |
|---|---|---|---|
| fp32 | 3.24 GB | **4.5 – 6.0 GB** | Default on MPS and CPU |
| fp16 / bf16 | 1.62 GB | **2.5 – 3.5 GB** | Default on CUDA |
| int8 | 0.81 GB | **1.5 – 2.0 GB** | Requires bitsandbytes or CTranslate2 (not yet implemented) |

KV cache for the 4-layer distilled decoder is < 20 MB — negligible. Activation memory per 30s segment (encoder) is ~50–80 MB — also negligible compared to weight size.

**Empirical RTF anchor:** On the author's Apple Silicon Mac (assumed M1 Pro/M2 class), a 13m 20s recording with 7m 34s of detected speech processed to 25 merged segments achieved: preprocess 12s, model load 8s, transcription 74s → **real-time factor ≈ 0.16 on speech** (~6× faster than real-time). This is a single measured data point, not a guarantee.
### macOS Apple Silicon — Unified Memory Tiers

*fp32 / MPS. Unified memory means RAM and VRAM are the same pool.*

| Tier | Unified RAM | Free Disk | CPU Cores | Expected RTF | Throughput |
|---|---|---|---|---|---|
| MINIMUM | 8 GB | 3 GB | 4+ | 0.25 – 0.5 | 2–4× realtime |
| RECOMMENDED | 16 GB | 5 GB | 8+ | 0.13 – 0.20 | ~6× realtime (empirical anchor) |
| OPTIMAL | 32 GB | 5 GB | 10+ | 0.08 – 0.14 | 7–12× realtime |

> **8 GB warning:** fp32 peak of 4.5–6 GB leaves only 2–3.5 GB for the OS and other apps. Memory pressure and swap are likely on long recordings. Switching to fp16 on MPS (once stability improves) would halve the footprint.
### Linux + NVIDIA CUDA

*fp16 recommended. VRAM is separate from system RAM.*

| Tier | VRAM | System RAM | Free Disk | Representative GPU | Expected RTF (fp16) | Throughput |
|---|---|---|---|---|---|---|
| MINIMUM | 4 GB | 8 GB | 5 GB | GTX 1650 / T4 | 0.08 – 0.15 | 7–12× realtime |
| RECOMMENDED | 6 GB | 16 GB | 8 GB | RTX 2060 / 3060 6GB | 0.05 – 0.08 | 12–20× realtime |
| OPTIMAL | 8 GB+ | 16 GB | 8 GB | RTX 3070 / 4060 8GB+ | 0.03 – 0.06 | 17–33× realtime |
| High-end | 12 GB | 32 GB | 10 GB | RTX 3060 12GB / 4070 | 0.02 – 0.05 | 20–50× realtime |

> **4 GB VRAM:** fp16 weights (1.62 GB) + CUDA context (~0.8 GB) + activations ≈ 2.5–3.0 GB; feasible but long segments risk OOM. Use `--device cpu` if you see OOM errors.
### Windows + NVIDIA CUDA

*Same VRAM/RAM profile as Linux. Windows adds ~0.5–1 GB base overhead.*

| Tier | VRAM | System RAM | Free Disk | Expected RTF (fp16) | Throughput |
|---|---|---|---|---|---|
| MINIMUM | 4 GB | 10 GB | 8 GB | 0.10 – 0.18 | 6–10× realtime |
| RECOMMENDED | 6 GB | 16 GB | 10 GB | 0.06 – 0.10 | 10–17× realtime |
| OPTIMAL | 8 GB+ | 16 GB | 12 GB | 0.04 – 0.07 | 14–25× realtime |
### Linux — CPU-only

| Tier | RAM | Free Disk | CPU Cores | Expected RTF | Throughput |
|---|---|---|---|---|---|
| MINIMUM | 8 GB | 5 GB | 4 (AVX2) | 5 – 10 | 0.1–0.2× realtime |
| RECOMMENDED | 16 GB | 8 GB | 8 (AVX2) | 2.5 – 5 | 0.2–0.4× realtime |
| OPTIMAL | 32 GB | 8 GB | 16+ (AVX512) | 1.5 – 3 | 0.3–0.7× realtime |
### Windows — CPU-only

| Tier | RAM | Free Disk | CPU Cores | Expected RTF | Throughput |
|---|---|---|---|---|---|
| MINIMUM | 10 GB | 8 GB | 4 (AVX2) | 6 – 12 | 0.08–0.17× realtime |
| RECOMMENDED | 16 GB | 10 GB | 8 (AVX2) | 3 – 6 | 0.17–0.33× realtime |
| OPTIMAL | 32 GB | 12 GB | 12+ (AVX512) | 1.5 – 3 | 0.33–0.67× realtime |
### Disk Space Breakdown

| Component | Size (approx) |
|---|---|
| Python env + core libs | 0.5 – 1.0 GB |
| PyTorch (CPU wheel) | 0.8 – 1.5 GB |
| PyTorch (CUDA 12.x wheel) | 2.5 – 3.5 GB |
| PyTorch (macOS MPS wheel) | 0.8 – 1.5 GB |
| transformers + tokenizers | 0.3 – 0.5 GB |
| silero-VAD | 0.3 – 0.5 GB |
| ffmpeg binary | 0.05 – 0.1 GB |
| **Model weights (BF16)** | **1.62 GB** |
| HF cache (tokenizer/config) | 0.05 – 0.1 GB |
| **Total (macOS/CPU)** | **~3.5 – 5.5 GB** |
| **Total (Linux + CUDA)** | **~6.0 – 8.5 GB** |
| **Total (Windows + CUDA)** | **~7.0 – 9.5 GB** |

---

## Performance

### Empirical Benchmark

This is a real measured run on the author's Apple Silicon Mac, logged from the console output:

| Metric | Value |
|---|---|
| Audio duration | 13 minutes 20 seconds |
| Speech detected by VAD | 7 minutes 34 seconds (57% of total) |
| Silence skipped | 5 minutes 46 seconds (43% of total) |
| Merged segments | 25 |
| Preprocessing time | 12 seconds |
| Model load time | 8 seconds |
| Transcription time | 74 seconds |
| **Real-time factor (on speech)** | **~0.16** (~6× faster than real-time) |

Device: Apple Silicon (M1 Pro/M2 class assumed), fp32/MPS.

### What Drives the Speed

**1. The distilled decoder.** The model has the full Whisper large-v3 encoder (32 layers, d_model=1280) but only **4 decoder layers** (vs 32 in the original). Autoregressive decoding — where each token is generated one at a time, attending to all previous tokens — is the bottleneck in standard Whisper. With 4 decoder layers instead of 32, each decoding step is ~8× cheaper. The model card claims up to 8× faster inference; the distilled decoder is the mechanism.

**2. VAD skipping silence.** 43% of the audio in the benchmark run was silence. That 43% costs zero model compute. On recordings with more filler (long pauses, music, background noise), the savings are even larger.

**3. Segment merging.** By merging short adjacent segments up to 28 seconds, the number of `model.generate()` calls is minimized, reducing per-call overhead (memory allocation, attention setup, token initialization).

### Tuning Tips

> [!TIP]
> - **Low memory / slow machine:** Add `--device cpu` to avoid GPU OOM. On CPU, the transcription will be slower but will always complete.
> - **Speed on CUDA:** fp16 is used automatically on CUDA. Ensure your CUDA drivers are current — older drivers miss kernel optimizations worth 5–15% throughput.
> - **Speed on Apple Silicon:** The current code uses fp32 on MPS. fp16 on MPS has known stability issues with Whisper, but switching to fp16 would halve memory pressure and give a 1.5–2× speedup (see [Roadmap](#roadmap)).
> - **Batch runs:** For many files, use [Daemon Mode](#daemon-mode-fast-repeated-transcription) — start the daemon once and it keeps the model resident, so every file after the first skips the model-load cost.
> - **Model reload cost:** A one-shot run loads the model (~8 s) each time. For many short files this fixed overhead dominates — run the [daemon](#daemon-mode-fast-repeated-transcription) to pay it only once.

---

## Accuracy & Limitations

### Self-Reported WER

The model authors (Oriserve) report the following Word Error Rates against **Hinglish-transliterated reference transcripts** (i.e., the ground truth is Roman-script Hinglish, not Devanagari). **These figures are self-reported by the model authors and have not been independently verified.**

| Dataset | Whisper Large-v3 (baseline) | This model (Apex) | Improvement |
|---|---|---|---|
| Common Voice 20 | 61.94% | **35.96%** | -42% |
| FLEURS | 50.84% | **29.79%** | -41% |
| IndicVoices | 82.56% | **47.64%** | -42% |

Lower WER is better. A WER of 35.96% means roughly 1 in 3 words differs from the reference — which sounds bad but is actually competitive for a highly code-mixed, noisy dataset where even human transcribers disagree.

### Hinglish-Specific Challenges

- **Script consistency:** The model outputs Roman script. If your reference or downstream system expects Devanagari, you will need a transliteration step.
- **Name romanization:** Hindi names and places can be romanized multiple ways ("Rahul" vs "Raahul"). The model picks one spelling consistently but it may differ from your preference.
- **Code-switch points:** The model handles mid-sentence code-switching well but can occasionally guess wrong whether a phoneme is the English word or the Hindi cognate.
- **Accents:** The training data emphasizes Indian-accented Hindi. Very heavy regional accents (Bhojpuri-inflected, South Indian Hindi) may see higher WER.

### Hallucination Risk

Whisper models can hallucinate — generate plausible-sounding but wrong text — on noisy or low-energy audio segments. The pipeline mitigates this with:

- `no_speech_threshold=0.6`: segments Whisper itself considers likely silence are skipped
- `compression_ratio_threshold=1.35`: highly repetitive outputs (a hallucination signature) trigger a retry or rejection
- `logprob_threshold=-1.0`: very low-confidence decodes are abandoned

Despite these guards, long silences passed through VAD, faint background music, and very heavily accented speech can still produce hallucinated output. **Always review transcripts of important recordings.**

### The Fuzzy Correction Dictionary is Domain-Specific

The default correction dictionary in `transcribe.py` contains generic software engineering terms. It will not help (and may harm) transcription of medical, legal, or other domain recordings. Supply your own dictionary via `--corrections corrections.json` for best results.

---

## Roadmap

Contributions welcome — see [CONTRIBUTING.md](CONTRIBUTING.md). Items are roughly prioritized by impact-to-effort ratio.

| Priority | Item | Effort | Benefit |
|---|---|---|---|
| 🔴 High | **fp16/int8 quantization flag** (`--dtype fp16\|int8`) | Low | fp16 on CUDA is viable; portable int8 depends on the CTranslate2 backend (⛔ blocked, see note) |
| 🔴 High | **Batched multi-segment inference** (process N segments per `generate()` call) | Medium | 2–4× throughput improvement, especially on CUDA with padding |
| ⛔ Blocked | **faster-whisper / CTranslate2 CPU backend** — *attempted; see note below* | Medium | Would speed up CPU, but this specific model is incompatible |
| ✅ Done | **Persistent server/daemon mode** — loads the model once, serves jobs over a token-auth loopback socket (see [docs/DAEMON.md](docs/DAEMON.md)) | Medium | Eliminates the ~10 s model reload for batch/repeated use |
| ✅ Done | **SRT/VTT subtitle export + JSON timestamped output** — `--format txt,srt,vtt,json` | Low | Per-segment timestamps written as subtitles/JSON |
| 🟡 Med | **Whole-directory batch mode** (transcribe all audio files in a folder unattended) | Low | Useful for bulk processing of recordings archives |
| 🟡 Med | **Language auto-detect toggle** (currently hardcoded `language='hi'`) | Low | Lets the model handle purely English or other Indian language recordings |
| 🟡 Med | **Structured logging + robust error handling** (per-segment error recovery, log file) | Medium | Currently a single crash aborts the run; better to skip bad segments and continue |
| 🟡 Med | **Resume/checkpoint for very long files** | Medium | Long recordings (1h+) can be interrupted; saving progress per-segment would allow resume |
| 🟡 Med | **WER evaluation harness** (compare output against reference transcripts) | Medium | Enables systematic accuracy measurement and regression testing |
| 🟢 Low | **Speaker diarization** (who said what) | High | Requires pyannote or similar; adds significant complexity and a separate model |
| 🟢 Low | **GUI / Gradio web UI** | Medium | Lowers barrier for non-technical users |
| 🟢 Low | **pip packaging + console entry point + Dockerfile** | Medium | `pip install hinglish-transcriber` and `hinglish-transcribe audio.m4a` |
| ✅ Done | **Unit tests + GitHub Actions CI** — 46 pytest tests + cross-platform CI matrix | Medium | Automated regression safety |
| 🟢 Low | **Streaming / real-time mode** (transcribe microphone input live) | High | Requires VAD-in-loop architecture; significant redesign |
| 🟢 Low | **Config file support** (TOML/YAML instead of CLI flags) | Low | Convenience for users with a fixed setup |

---

> **Note on the faster-whisper / CTranslate2 backend (⛔ blocked):** This was
> attempted (it would speed up CPU transcription and unlock portable int8).
> CTranslate2 *conversion* of `Whisper-Hindi2Hinglish-Apex` succeeds, but
> transcription through faster-whisper produces **garbage output** — Devanagari
> gibberish instead of Roman Hinglish, plus NaN warnings in the feature
> extractor — in **both int8 and float32**. The model's distilled decoder +
> Roman-output fine-tuning does not transfer to the CTranslate2 decoding path.
> The Hugging Face `transformers` backend remains the supported, quality path.

---

## Project Structure

```text
hinglish-transcriber/
├── transcribe.py                  # One-shot CLI (thin wrapper over engine.py)
├── engine.py                      # Reusable pipeline + model-resident TranscriberEngine
├── protocol.py                    # Daemon wire protocol (JSON-lines codec + validation)
├── server.py                      # Persistent transcription daemon
├── client.py                      # Daemon-aware CLI (serve / transcribe / status / stop)
├── formats.py                     # SRT / VTT / JSON / TXT output formatters
├── requirements.txt               # Runtime dependencies (install PyTorch separately first)
├── requirements-dev.txt           # Dev/test dependencies (pytest, black)
├── corrections.example.json       # Example phonetic correction dictionary (copy → corrections.json)
├── .gitignore                     # Blocks committing audio, transcripts, logs, model weights
├── LICENSE                        # MIT license for this code
├── CONTRIBUTING.md                # Contribution guidelines and ground rules
├── CHANGELOG.md                   # Notable changes
├── scripts/
│   ├── transcribe-wrapper.sh      # macOS/Linux convenience launcher (notification + auto-open)
│   ├── transcribe.bat             # Windows convenience launcher
│   └── hinglish-transcriber-droplet.applescript  # macOS drag-and-drop droplet source
├── tests/                         # pytest suite (engine + protocol + daemon + formats)
│   ├── test_transcribe.py
│   ├── test_protocol.py
│   ├── test_server.py
│   ├── test_formats.py
│   └── test_properties.py
├── docs/
│   ├── DAEMON.md                  # Daemon mode guide
│   ├── TESTING.md                 # Testing strategy
│   ├── CODE-REVIEW.md             # Code-review report
│   └── LLD-daemon-backends-quantization-batching.md  # Low-level design
└── .github/workflows/ci.yml       # CI: cross-platform tests + black lint
```

**Files NOT in the repo (by design):**

| File | Why absent |
|---|---|
| `corrections.json` | Personal/domain-specific; in `.gitignore`; copy from `corrections.example.json` |
| `prompt.txt` | May contain private jargon; in `.gitignore` |
| `*.m4a`, `*.mp3`, `*.wav`, etc. | Audio is private; blocked by `.gitignore` |
| `*.txt` (except `requirements.txt`) | Transcripts are private; blocked by `.gitignore` |
| `transcriber-log.txt` | Logs blocked by `.gitignore` |
| `.venv/` | Virtual environment; create locally per [Installation](#installation) |
| `~/.cache/huggingface/` | Model weights; downloaded on first run (~1.62 GB); not in repo |

---

## Privacy & Confidentiality

> [!IMPORTANT]
> This tool runs entirely on your machine. No audio, transcripts, or text are ever sent to any server. The `.gitignore` is your privacy guard — review it before forking and publishing.

This tool was built for privacy. Here is what that means concretely:

**Audio never leaves your machine.** The entire pipeline — ffmpeg, silero-VAD, Whisper inference — runs locally. No audio bytes are sent to any server. The model weights are downloaded from HuggingFace once (at first run) and cached locally; subsequent runs are fully offline.

**Transcripts never leave your machine.** The output `.txt` is written next to the audio file (or to `--output`). Nothing is uploaded anywhere.

**`.gitignore` is your privacy guard.** The `.gitignore` file explicitly blocks:
- All common audio formats (`*.m4a`, `*.mp3`, `*.wav`, `*.flac`, `*.ogg`, `*.aac`, `*.webm`, `*.mp4`, `*.wma`)
- All `.txt` files (except `requirements.txt`)
- Log files (`transcriber-log.txt`)
- `corrections.json` and `corrections.local.json`
- `prompt.txt`
- Model weight files (`*.safetensors`, `*.bin`)

**Before forking and publishing:** Review your `corrections.json` and any `prompt.txt` files. They may contain internal codenames, product names, or organizational jargon that should not be public. The example files in this repo contain only generic software engineering terms.

**Temporary WAV file:** The preprocessed WAV is written to `/tmp` (or the OS temp directory) and is deleted automatically in the `finally` block even if transcription fails. It is never written to the project directory.

---

## Troubleshooting

<details>
<summary><b>`ffmpeg: command not found`</b></summary>

### `ffmpeg: command not found`

ffmpeg is not on your `PATH`.

```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt update && sudo apt install ffmpeg

# Windows
winget install Gyan.FFmpeg
# or
choco install ffmpeg
```

After installing, open a new terminal (the old one won't see the updated PATH).

</details>

<details>
<summary><b>CUDA Out of Memory (OOM)</b></summary>

### CUDA Out of Memory (OOM)

```text
RuntimeError: CUDA out of memory. Tried to allocate ...
```

You don't have enough VRAM for fp16 inference (needs ~2.5–3.0 GB peak).

```bash
# Option 1: fall back to CPU (slower but always works)
python transcribe.py audio.m4a --device cpu

# Option 2: close other GPU applications and retry

# Option 3: wait for the --dtype int8 flag (see Roadmap)
```

</details>

<details>
<summary><b>MPS Issues on Apple Silicon</b></summary>

### MPS Issues on Apple Silicon

Symptoms: `NotImplementedError`, `RuntimeError: MPS backend out of memory`, or corrupted/garbled output.

The MPS backend matures with each PyTorch release. The code already uses fp32 (the safe default for MPS) rather than fp16. If you still see MPS errors:

```bash
# Force CPU mode
python transcribe.py audio.m4a --device cpu
```

Alternatively, upgrade PyTorch: `pip install --upgrade torch`

</details>

<details>
<summary><b>Model Download Is Very Slow or Fails</b></summary>

### Model Download Is Very Slow or Fails

The model is ~1.62 GB hosted on HuggingFace. On a slow connection or behind a proxy this can time out.

```bash
# Set a longer timeout via environment variable
export HF_HUB_DOWNLOAD_TIMEOUT=300  # 5 minutes

# If behind a proxy, set:
export HTTPS_PROXY=http://your.proxy:port

# If the download is interrupted, re-run the same command — HuggingFace Hub
# resumes partial downloads automatically.
```

</details>

<details>
<summary><b>Wrong PyTorch Wheel (CPU build on a CUDA machine, or vice versa)</b></summary>

### Wrong PyTorch Wheel (CPU build on a CUDA machine, or vice versa)

If `torch.cuda.is_available()` returns `False` on a CUDA machine, or if you get errors like `Torch not compiled with CUDA enabled`, you installed the CPU-only wheel.

```bash
# Check what you have
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"

# Uninstall and reinstall the correct wheel
pip uninstall torch -y
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

</details>

<details>
<summary><b>`ModuleNotFoundError: No module named 'transformers'` (or any other package)</b></summary>

### `ModuleNotFoundError: No module named 'transformers'` (or any other package)

You are running Python outside the virtual environment.

```bash
source .venv/bin/activate    # macOS/Linux
.venv\Scripts\activate       # Windows
```

</details>

<details>
<summary><b>Transcript is Empty or Contains Only "nan"</b></summary>

### Transcript is Empty or Contains Only "nan"

This usually means VAD found no speech (the audio is silent, very quiet, or in a format ffmpeg had trouble decoding). Check:

1. Can you hear audio when you play the file normally?
2. Run `ffprobe yourfile.m4a` to confirm ffmpeg can read it.
3. Check file size — a 0-byte or corrupt file will produce empty output.

</details>

---

## FAQ

<details>
<summary><b>Does it work with Hindi-only audio (no English mixing)?</b></summary>

Yes. The model outputs Romanized text for Hindi speech as well. For primarily Hindi audio you may get better results by adjusting the domain prompt to be purely Hindi-domain. Pure Hindi with Devanagari output is not currently supported.

</details>

<details>
<summary><b>Does it work with English-only audio?</b></summary>

It will produce output but accuracy will be lower than a model trained on English. Use `openai/whisper-large-v3` via `--model` for English-only audio.

</details>

<details>
<summary><b>How long can the audio file be?</b></summary>

There is no hard limit. Very long files (1h+) work but the entire model stays in memory for the duration of transcription. A checkpoint/resume feature is on the roadmap for very long files.

</details>

<details>
<summary><b>The transcript has the right words but wrong capitalization or punctuation.</b></summary>

Whisper's punctuation is heuristic for Hinglish (it is primarily trained for monolingual punctuation). Post-processing with a punctuation restoration model is a potential future enhancement. For now, minor manual cleanup is expected.

</details>

<details>
<summary><b>Can I run this on a cloud VM / Colab?</b></summary>

Yes. On a CUDA cloud VM (e.g., Google Colab, AWS EC2 g4dn), set `--device cuda`. The tool itself has no internet restriction — the only network access is the first-time model download.

</details>

<details>
<summary><b>My corrections.json is not taking effect.</b></summary>

Make sure you are passing `--corrections corrections.json` on the command line. The corrections file is not loaded automatically — you must specify it explicitly. Also check that your keys are in lowercase (matching is case-insensitive but keys must be lowercase).

</details>

<details>
<summary><b>Can I use a different Whisper model?</b></summary>

Yes, via `--model`. Any HuggingFace model compatible with `AutoModelForSpeechSeq2Seq` and `AutoProcessor` should work (e.g., `openai/whisper-large-v3`, `openai/whisper-medium`). Non-Hinglish models will produce Hinglish-format output less reliably.

</details>

---

## Acknowledgements

This project stands on the shoulders of excellent open-source work:

- **[OpenAI Whisper](https://github.com/openai/whisper)** — the foundational speech recognition architecture that makes this possible. The encoder design (32 layers, d_model=1280, 128 mel bins) is unchanged from Whisper large-v3.

- **[Oriserve — Whisper-Hindi2Hinglish-Apex](https://huggingface.co/Oriserve/Whisper-Hindi2Hinglish-Apex)** — the fine-tuned model with a distilled 4-layer decoder trained on ~700 hours of Indian-accented Hindi/Hinglish audio. Without this model, none of the Hinglish-specific accuracy would be possible.

- **[silero-VAD](https://github.com/snakers4/silero-vad)** — the lightweight, fast voice activity detector (~2 MB model, <1 ms per chunk) that makes silence-skipping practical and efficient.

- **[HuggingFace Transformers](https://github.com/huggingface/transformers)** — the `AutoProcessor`, `AutoModelForSpeechSeq2Seq`, and `generate()` infrastructure that makes it straightforward to run and customize Whisper inference.

- **[rapidfuzz](https://github.com/rapidfuzz/RapidFuzz)** — the fast fuzzy string matching library powering the phonetic correction dictionary.

- **[FFmpeg](https://ffmpeg.org/)** — the universal audio/video processing tool handling format conversion, normalization, and resampling.

- **[PyTorch](https://pytorch.org/)** — the underlying deep learning framework, including the MPS backend for Apple Silicon.

---

## License

**This project's code** is released under the **MIT License** — see [LICENSE](LICENSE) for the full text. You are free to use, modify, distribute, and build on this code commercially or personally, with attribution.

**The speech model** (`Oriserve/Whisper-Hindi2Hinglish-Apex`) is distributed under the **Apache License 2.0** by Oriserve. This project downloads the model weights at runtime from HuggingFace and does not redistribute them. The Apache 2.0 license permits commercial use with attribution. See the [model card](https://huggingface.co/Oriserve/Whisper-Hindi2Hinglish-Apex) for details.

**Third-party dependencies** (silero-VAD, PyTorch, Transformers, rapidfuzz, etc.) retain their respective licenses (MIT, BSD-style). See each package's repository for details.

---

*Built with care for future-me and everyone who speaks in two languages at once.*
