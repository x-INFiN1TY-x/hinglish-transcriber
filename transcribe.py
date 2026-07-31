#!/usr/bin/env python3
"""
Hinglish Transcriber  (v5 — portable)
=====================================

Offline, privacy-preserving speech-to-text for **Hinglish** (code-mixed
Hindi + English) audio. Runs entirely on your own machine — no audio ever
leaves the device.

Pipeline (see README.md for the full explanation + diagrams):

    audio ─▶ 1. ffmpeg preprocess ─▶ 2. silero-VAD segmentation ─▶
    3. merge short segments ─▶ 4. Whisper transcription (per segment) ─▶
    5. text cleanup + fuzzy-dictionary correction ─▶ .txt

This is the portable evolution of the original macOS-only `transcribe.py`.
The ONLY behavioural change from v4 is portability + configurability:

  * Device is auto-detected  (CUDA ▸ MPS ▸ CPU) instead of hard-coded to MPS.
  * dtype is chosen per device (fp16 on CUDA, fp32 on MPS/CPU).
  * Input source, model id, domain prompt and the correction dictionary are
    all configurable via CLI flags / external files instead of being baked in.

Everything else (ffmpeg filters, VAD thresholds, segment merging, Whisper
decode parameters, temperature fallback, post-processing) is preserved
exactly as in the original, well-tuned v4 engine.

License: MIT (this code).  Model: Apache-2.0 (Oriserve/Whisper-Hindi2Hinglish-Apex).
"""

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import warnings

# Silence the noisy (and harmless) transformers / torch startup warnings so the
# pretty CLI output stays readable. Remove these two lines if you are debugging.
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch
from rapidfuzz import fuzz
from silero_vad import get_speech_timestamps, load_silero_vad, read_audio
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

# ─────────────────────────────────────────────────────────────────────────────
# Terminal colours (ANSI). Purely cosmetic.
# ─────────────────────────────────────────────────────────────────────────────
B, DIM, R = "\033[1m", "\033[2m", "\033[0m"
G, Y, C, M, RED = "\033[92m", "\033[93m", "\033[96m", "\033[95m", "\033[91m"

# ─────────────────────────────────────────────────────────────────────────────
# Defaults / configuration
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_MODEL_ID = "Oriserve/Whisper-Hindi2Hinglish-Apex"
AUDIO_EXTS = ("m4a", "mp3", "wav", "flac", "ogg", "aac", "webm", "mp4", "wma")

# The domain prompt biases Whisper toward your vocabulary. Whisper reads this as
# "previous context", so it nudges spelling/word-choice toward these terms.
# This default is intentionally GENERIC — replace it with your own domain via
# --prompt or a prompt file so the model is primed for *your* jargon.
DEFAULT_DOMAIN_PROMPT = (
    "Technical Hinglish discussion about software engineering and cloud "
    "infrastructure. Terms: API, database, deployment, server, function, "
    "config, service, container, network, repository, pull request, pipeline. "
    "Toh basically humne ek naya service deploy kiya hai aur uska config bhi update kar diya."
)

# Phonetic correction dictionary. Keys = misheard forms (lowercase),
# values = the correct spelling. These are GENERIC examples that show the
# mechanism. Supply your own via `--corrections corrections.json`
# (see corrections.example.json). Keeping this list short and domain-specific
# avoids false positives.
DEFAULT_CORRECTIONS = {
    # multi-word phrases (matched first, case-insensitive, longest-first)
    "tera form": "Terraform",
    "clod formation": "CloudFormation",
    "pull rekwest": "pull request",
    "end to end test": "end-to-end test",
    # single words (fuzzy-matched)
    "lamda": "Lambda",
    "lamba": "Lambda",
    "teraform": "Terraform",
    "kubernates": "Kubernetes",
    "postgres": "PostgreSQL",
}


# ─────────────────────────────────────────────────────────────────────────────
# Device / dtype selection  (the key portability change vs v4)
# ─────────────────────────────────────────────────────────────────────────────
def pick_device(requested="auto"):
    """Resolve the compute device and matching dtype.

    Preference order for "auto":  CUDA (NVIDIA GPU) ▸ MPS (Apple Silicon) ▸ CPU.

    Returns (device_str, torch_dtype).
      * CUDA  -> float16  (fast, well-supported, halves memory)
      * MPS   -> float32  (fp16 on MPS has known stability issues with Whisper)
      * CPU   -> float32  (fp16 on CPU is slow / unsupported for many ops)
    """
    if requested not in ("auto", "cuda", "mps", "cpu"):
        print(f"{RED}✗ Unknown device '{requested}'. Use auto|cuda|mps|cpu.{R}")
        sys.exit(1)

    if requested == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif (
            getattr(torch.backends, "mps", None) is not None
            and torch.backends.mps.is_available()
        ):
            device = "mps"
        else:
            device = "cpu"
    else:
        device = requested

    dtype = torch.float16 if device == "cuda" else torch.float32
    return device, dtype


# ─────────────────────────────────────────────────────────────────────────────
# Correction dictionary loading + pre-splitting
# ─────────────────────────────────────────────────────────────────────────────
def load_corrections(path=None):
    """Load the correction dict from JSON if given, else use the defaults."""
    corrections = dict(DEFAULT_CORRECTIONS)
    if path:
        with open(path, "r", encoding="utf-8") as fh:
            corrections = json.load(fh)
    # Pre-split so we don't rebuild these on every fuzzy_correct() call.
    multi_word = sorted(
        ((k, v) for k, v in corrections.items() if " " in k),
        key=lambda x: len(x[0]),
        reverse=True,
    )
    single_word = {k: v for k, v in corrections.items() if " " not in k}
    return multi_word, single_word, list(single_word.keys())


# ─────────────────────────────────────────────────────────────────────────────
# Input selection
# ─────────────────────────────────────────────────────────────────────────────
def pick_file(explicit_path=None, search_dir=None):
    """Choose the audio file to transcribe.

    Resolution order:
      1. An explicit file path (CLI positional arg).
      2. If a directory is given (or the default search dir), pick the most
         recently modified audio file in it; if several, prompt interactively.
    """
    if explicit_path:
        path = explicit_path.strip().strip("'\"")
        if os.path.isfile(path):
            return path
        # allow passing a directory as the positional arg
        if os.path.isdir(path):
            search_dir = path
        else:
            print(f"{RED}✗ File not found: {path}{R}")
            sys.exit(1)

    search_dir = os.path.expanduser(search_dir or os.getcwd())
    files = []
    for ext in AUDIO_EXTS:
        files.extend(glob.glob(os.path.join(search_dir, f"*.{ext}")))
        files.extend(glob.glob(os.path.join(search_dir, f"*.{ext.upper()}")))
    files = sorted(set(files), key=os.path.getmtime, reverse=True)

    if not files:
        print(f"{RED}✗ No audio files found in {search_dir}.{R}")
        sys.exit(1)
    if len(files) == 1:
        return files[0]

    print(f"{Y}{B}📂 Audio files in {search_dir}:{R}\n")
    for i, f in enumerate(files):
        name = os.path.basename(f)
        size = os.path.getsize(f) / (1024 * 1024)
        mtime = time.strftime("%b %d %H:%M", time.localtime(os.path.getmtime(f)))
        tag = f" {G}← latest{R}" if i == 0 else ""
        print(f"  {C}{B}[{i + 1}]{R}  {name}  {DIM}({size:.1f} MB · {mtime}){R}{tag}")
    print(f"\n{DIM}  Press Enter for latest, or type a number:{R}")
    try:
        choice = input(f"  {M}▸ {R}").strip()
    except (KeyboardInterrupt, EOFError):
        sys.exit(0)
    if choice == "":
        return files[0]
    try:
        return files[int(choice) - 1]
    except (ValueError, IndexError):
        print(f"{RED}✗ Invalid choice.{R}")
        sys.exit(1)


def fmt(secs):
    """Human-friendly duration formatter: 75 -> '1m 15s', 40 -> '40s'."""
    m, s = divmod(int(secs), 60)
    return f"{m}m {s}s" if m else f"{s}s"


def banner(device, dtype):
    print(
        f"""
{C}{B}╔══════════════════════════════════════════════════╗
║        🎙️  HINGLISH TRANSCRIBER  🎙️               ║
║  VAD + Merge + Preprocess + Prompt + FuzzyDict   ║
╚══════════════════════════════════════════════════╝{R}
  {DIM}device: {device} · dtype: {str(dtype).replace('torch.', '')}{R}
"""
    )


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — ffmpeg preprocessing
# ─────────────────────────────────────────────────────────────────────────────
def preprocess_audio(path):
    """Normalise arbitrary audio to what Whisper expects.

    highpass @80Hz  -> removes low-frequency rumble / hum
    loudnorm        -> EBU R128 loudness normalisation (consistent volume)
    -ar 16000 -ac 1 -> 16 kHz mono  (Whisper's native input rate)
    pcm_s16le       -> uncompressed 16-bit WAV

    Returns the path to a temporary WAV (caller is responsible for deleting it).
    """
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                path,
                "-af",
                "highpass=f=80,loudnorm=I=-16:TP=-1.5:LRA=11",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                tmp,
            ],
            capture_output=True,
            check=True,
        )
    except subprocess.CalledProcessError:
        os.unlink(tmp)
        raise
    return tmp


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Voice Activity Detection (silero-vad)
# ─────────────────────────────────────────────────────────────────────────────
def vad_segment(wav_path, max_seg_s=20):
    """Find speech regions and return (audio_as_numpy, [(start, end), ...]).

    We only transcribe speech, so long silences are skipped entirely — this is
    where most of the speed-up over "transcribe the whole file" comes from.
    Any speech region longer than `max_seg_s` is split into ~equal chunks so no
    single Whisper call is too long.
    """
    vad = load_silero_vad()
    wav = read_audio(wav_path, sampling_rate=16000)
    stamps = get_speech_timestamps(
        wav,
        vad,
        sampling_rate=16000,
        min_speech_duration_ms=250,
        min_silence_duration_ms=500,
        speech_pad_ms=200,
    )
    segments = []
    for s in stamps:
        start, end = s["start"], s["end"]
        dur = (end - start) / 16000
        if dur <= max_seg_s:
            segments.append((start, end))
        else:
            n = int(np.ceil(dur / max_seg_s))
            chunk_len = (end - start) // n
            for i in range(n):
                cs = start + i * chunk_len
                ce = min(start + (i + 1) * chunk_len, end)
                segments.append((cs, ce))
    return wav.numpy(), segments


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — Merge short adjacent segments
# ─────────────────────────────────────────────────────────────────────────────
def merge_segments(segments, sr=16000, max_gap_s=1.5, max_dur_s=28.0):
    """Glue neighbouring segments together when the silence gap is small.

    Fewer, longer segments -> more context per Whisper call -> better accuracy
    and fewer model invocations. Hard-capped at `max_dur_s` so we never exceed
    Whisper's 30-second receptive field.
    """
    if not segments:
        return segments
    merged = [list(segments[0])]
    for start, end in segments[1:]:
        gap = (start - merged[-1][1]) / sr
        combined_dur = (end - merged[-1][0]) / sr
        if gap <= max_gap_s and combined_dur <= max_dur_s:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return [tuple(s) for s in merged]


# ─────────────────────────────────────────────────────────────────────────────
# Step 5 — Post-processing
# ─────────────────────────────────────────────────────────────────────────────
def fuzzy_correct(text, multi_word, single_word, single_keys, threshold=82):
    """Fix known misheard words using a phonetic fuzzy-match dictionary.

    Pass 1: multi-word phrase replacement (regex, longest match first).
    Pass 2: per-word fuzzy match — a word is replaced by a dictionary entry if
            their rapidfuzz similarity ratio is >= `threshold` (0-100).
            Words shorter than 4 chars are skipped to avoid false positives.
    """
    for wrong, right in multi_word:
        text = re.sub(re.escape(wrong), right, text, flags=re.IGNORECASE)
    if not single_keys:
        return text
    result = []
    for w in text.split():
        if len(w) < 4:
            result.append(w)
            continue
        best_key, best_score = None, 0
        for k in single_keys:
            score = fuzz.ratio(w.lower(), k)
            if score > best_score:
                best_score, best_key = score, k
        result.append(single_word[best_key] if best_score >= threshold else w)
    return " ".join(result)


def clean_text(text):
    """Strip transcription artifacts: stray 'nan', 3+ repeated phrases, extra ws."""
    text = re.sub(r"\bnan\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(\w+(?:\s+\w+){0,2}?)(?:\s+\1){2,}\b", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ─────────────────────────────────────────────────────────────────────────────
# Main orchestration
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Offline Hinglish (Hindi+English) speech-to-text transcriber."
    )
    parser.add_argument(
        "audio",
        nargs="?",
        help="Audio file OR directory to scan. "
        "If omitted, scans --dir (default: current directory).",
    )
    parser.add_argument(
        "--dir",
        default=None,
        help="Directory to scan for audio when no file is given "
        "(default: current working directory).",
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL_ID, help="HuggingFace model id."
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="Compute device (default: auto-detect).",
    )
    parser.add_argument(
        "--corrections",
        default=None,
        help="Path to a JSON correction dictionary (see corrections.example.json).",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Domain prompt string, or path to a .txt file containing it.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output .txt path (default: alongside the audio file).",
    )
    args = parser.parse_args()

    device, dtype = pick_device(args.device)
    banner(device, dtype)

    # Resolve domain prompt (inline string or path to a .txt file).
    prompt = DEFAULT_DOMAIN_PROMPT
    if args.prompt:
        if os.path.isfile(args.prompt):
            with open(args.prompt, encoding="utf-8") as fh:
                prompt = fh.read().strip()
        else:
            prompt = args.prompt

    multi_word, single_word, single_keys = load_corrections(args.corrections)

    audio_path = pick_file(args.audio, args.dir)
    name = os.path.basename(audio_path)
    size = os.path.getsize(audio_path) / (1024 * 1024)
    print(f"  {B}File:{R}   {name}")
    print(f"  {B}Size:{R}   {size:.1f} MB\n")

    # ── Step 1: preprocess ──  (temp WAV created here; always cleaned up in finally)
    wav_path = None
    try:
        print(f"  {Y}⏳ Preprocessing (highpass + loudnorm)...{R}")
        t0 = time.time()
        wav_path = preprocess_audio(audio_path)
        print(f"  {G}✓ Preprocessed{R} {DIM}({fmt(time.time() - t0)}){R}\n")

        # ── Steps 2-3: VAD segmentation + merge ──
        print(f"  {Y}⏳ VAD segmentation (silero-vad)...{R}")
        t0 = time.time()
        audio_np, segments = vad_segment(wav_path)
        segments = merge_segments(segments)
        total_dur = len(audio_np) / 16000
        speech_dur = sum((e - s) for s, e in segments) / 16000
        print(
            f"  {G}✓ {len(segments)} speech segments{R} "
            f"{DIM}({fmt(speech_dur)} speech / {fmt(total_dur)} total){R}\n"
        )

        # No speech detected → write an empty transcript and skip the costly model load.
        if not segments:
            out = args.output or (os.path.splitext(audio_path)[0] + ".txt")
            with open(out, "w", encoding="utf-8") as f:
                f.write("")
            print(f"  {Y}⚠ No speech detected by VAD — nothing to transcribe.{R}")
            print(f"  {G}💾 Wrote empty transcript to:{R} {out}\n")
            return

        # ── Step 4: load model ──
        print(f"  {Y}⏳ Loading {args.model.split('/')[-1]}...{R}")
        t0 = time.time()
        try:
            processor = AutoProcessor.from_pretrained(args.model)
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                args.model,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
                use_safetensors=True,
            ).to(device)
        except (OSError, EnvironmentError) as e:
            print(f"{RED}✗ Failed to load model '{args.model}': {e}{R}")
            print(f"{DIM}  Check the model id and your network / HuggingFace cache.{R}")
            sys.exit(1)
        model.eval()  # inference only: disable dropout / training-time behaviour
        print(f"  {G}✓ Model loaded{R} {DIM}({fmt(time.time() - t0)}){R}\n")

        # ── Step 5: transcribe each segment ──
        prompt_ids = processor.get_prompt_ids(prompt, return_tensors="pt").to(device)
        print(f"  {Y}⏳ Transcribing {len(segments)} segments...{R}")
        t0 = time.time()
        results = []
        # inference_mode() disables autograd → lower memory + faster than plain no_grad.
        with torch.inference_mode():
            for i, (start, end) in enumerate(segments):
                chunk = audio_np[start:end]
                inputs = processor(
                    chunk,
                    sampling_rate=16000,
                    return_tensors="pt",
                    truncation=False,
                    padding="longest",
                    return_attention_mask=True,
                ).to(device)
                # Cast ONLY the float mel features to the compute dtype. attention_mask
                # / token ids must stay integer — casting them to fp16 (on CUDA) would
                # silently corrupt generation.
                inputs["input_features"] = inputs["input_features"].to(dtype)

                ids = model.generate(
                    **inputs,
                    return_timestamps=True,
                    condition_on_prev_tokens=False,
                    compression_ratio_threshold=1.35,
                    logprob_threshold=-1.0,
                    no_speech_threshold=0.6,
                    temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
                    language="hi",
                    task="transcribe",
                    prompt_ids=prompt_ids,
                )
                text = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
                del inputs, ids
                if text and text.lower() != "nan":
                    results.append(text)

                pct = (i + 1) / len(segments) * 100
                bar = "█" * int(pct // 4) + "░" * (25 - int(pct // 4))
                print(f"\r  {C}[{bar}] {pct:.0f}%{R}", end="", flush=True)

        elapsed = time.time() - t0
        print(f"\n  {G}✓ Done!{R} {DIM}({fmt(elapsed)}){R}\n")

        # ── Step 6: post-process ──
        text = clean_text(" ".join(results))
        text = fuzzy_correct(text, multi_word, single_word, single_keys)

        # ── output ──
        print(f"{C}{'─' * 50}{R}")
        print(f"{B}{text}{R}")
        print(f"{C}{'─' * 50}{R}\n")

        out = args.output or (os.path.splitext(audio_path)[0] + ".txt")
        with open(out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"  {G}💾 Saved to:{R} {out}\n")
        print(
            f"  {DIM}Audio: {fmt(total_dur)} | Speech: {fmt(speech_dur)} | "
            f"Segments: {len(segments)} | Time: {fmt(elapsed)}{R}\n"
        )
    finally:
        if wav_path and os.path.exists(wav_path):
            os.unlink(wav_path)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as e:  # friendly one-line error instead of a raw traceback
        print(f"{RED}✗ Error: {e}{R}")
        sys.exit(1)
