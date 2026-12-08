#!/usr/bin/env python3
"""
Hinglish Transcriber — one-shot command-line interface.

Offline, privacy-preserving speech-to-text for Hinglish (code-mixed Hindi +
English) audio. This file is the thin CLI; the actual pipeline and the
model-resident core live in ``engine.py`` and are shared with the persistent
daemon (``server.py``).

    audio ─▶ ffmpeg preprocess ─▶ silero-VAD ─▶ merge ─▶ Whisper ─▶ cleanup ─▶ .txt

Usage:
    python3 transcribe.py path/to/audio.m4a
    python3 transcribe.py --dir ~/recordings --device cpu

License: MIT (this code).  Model: Apache-2.0 (Oriserve/Whisper-Hindi2Hinglish-Apex).
"""

import argparse
import glob
import os
import sys
import time

import torch  # noqa: F401  (re-exported so `transcribe.torch` stays available to tests)

import formats

# Re-export the engine's public helpers + constants so that `import transcribe`
# continues to expose them (backward compatibility for tests and any importers).
from engine import (  # noqa: F401
    AUDIO_EXTS,
    DEFAULT_CORRECTIONS,
    DEFAULT_DOMAIN_PROMPT,
    DEFAULT_MODEL_ID,
    ModelLoadError,
    PipelineOptions,
    TranscriberEngine,
    B,
    C,
    DIM,
    G,
    M,
    R,
    RED,
    Y,
    clean_text,
    fmt,
    fuzzy_correct,
    load_corrections,
    merge_segments,
    pick_device,
    preprocess_audio,
    vad_segment,
)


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


def pick_file(explicit_path=None, search_dir=None):
    """Choose the audio file to transcribe (explicit path, or newest in a dir)."""
    if explicit_path:
        path = explicit_path.strip().strip("'\"")
        if os.path.isfile(path):
            return path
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


def _make_emitter(state):
    """Return an `emit` callback that renders engine stage-events as CLI output."""

    def emit(event, **kw):
        if event == "preprocessed":
            print(f"  {G}✓ Preprocessed{R} {DIM}({fmt(kw['secs'])}){R}\n")
        elif event == "segmented":
            state["n"] = kw["n"]
            print(
                f"  {G}✓ {kw['n']} speech segments{R} "
                f"{DIM}({fmt(kw['speech'])} speech / {fmt(kw['total'])} total){R}\n"
            )
        elif event == "no_speech":
            print(f"  {Y}⚠ No speech detected by VAD — nothing to transcribe.{R}")
            print(f"  {G}💾 Wrote empty transcript to:{R} {kw['output']}\n")
        elif event == "model_loaded":
            print(f"  {G}✓ Model loaded{R} {DIM}({fmt(kw['secs'])}){R}\n")
            print(f"  {Y}⏳ Transcribing {state.get('n', '?')} segments...{R}")

    return emit


def _progress(done, total):
    pct = done / total * 100
    bar = "█" * int(pct // 4) + "░" * (25 - int(pct // 4))
    print(f"\r  {C}[{bar}] {pct:.0f}%{R}", end="", flush=True)
    if done == total:
        print()


def main():
    parser = argparse.ArgumentParser(
        description="Offline Hinglish (Hindi+English) speech-to-text transcriber."
    )
    parser.add_argument(
        "audio",
        nargs="?",
        help="Audio file OR directory to scan. If omitted, scans --dir "
        "(default: current directory).",
    )
    parser.add_argument("--dir", default=None, help="Directory to scan for audio.")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_ID,
        help="HuggingFace model id. For non-Oriserve (stock) Whisper models also "
        "pass --option language=hi.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="Compute device (default: auto-detect).",
    )
    parser.add_argument(
        "--corrections", default=None, help="Path to a JSON correction dictionary."
    )
    parser.add_argument(
        "--prompt", default=None, help="Domain prompt string, or path to a .txt file."
    )
    parser.add_argument(
        "--option",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Pipeline option (repeatable), e.g. --option num_beams=5. "
        "See engine.PipelineOptions for the available keys.",
    )
    parser.add_argument("--output", default=None, help="Output .txt path.")
    parser.add_argument(
        "--format",
        default="txt",
        help="Comma-separated output formats: txt,srt,vtt,json (default: txt).",
    )
    args = parser.parse_args()

    try:
        output_formats = formats.parse_formats(args.format)
    except ValueError as e:
        print(f"{RED}✗ {e}{R}")
        sys.exit(1)

    # Resolve the domain prompt (inline string or path to a .txt file).
    prompt = None
    if args.prompt:
        if os.path.isfile(args.prompt):
            with open(args.prompt, encoding="utf-8") as fh:
                prompt = fh.read().strip()
        else:
            prompt = args.prompt

    try:
        options = PipelineOptions.from_cli(args.option)
    except (ValueError, TypeError) as e:
        print(f"{RED}✗ {e}{R}")
        sys.exit(2)

    engine = TranscriberEngine(
        model_id=args.model,
        device=args.device,
        prompt=prompt,
        corrections_path=args.corrections,
        options=options,
    )
    banner(engine.device, engine.dtype)

    audio_path = pick_file(args.audio, args.dir)
    print(f"  {B}File:{R}   {os.path.basename(audio_path)}")
    print(f"  {B}Size:{R}   {os.path.getsize(audio_path) / (1024 * 1024):.1f} MB\n")

    state = {}
    try:
        result = engine.transcribe(
            audio_path,
            output=args.output,
            emit=_make_emitter(state),
            progress_cb=_progress,
            output_formats=output_formats,
        )
    except ModelLoadError as e:
        print(f"{RED}✗ {e}{R}")
        print(f"{DIM}  Check the model id and your network / HuggingFace cache.{R}")
        sys.exit(1)

    if result["n_segments"] == 0:
        return  # empty transcript already reported by the emitter

    t = result["timing"]
    print(f"  {G}✓ Done!{R} {DIM}({fmt(t['infer'])}){R}\n")
    print(f"{C}{'─' * 50}{R}")
    print(f"{B}{result['text']}{R}")
    print(f"{C}{'─' * 50}{R}\n")
    saved = result.get("output_paths") or [result.get("output_path")]
    print(f"  {G}💾 Saved to:{R} {', '.join(p for p in saved if p)}\n")
    print(
        f"  {DIM}Audio: {fmt(result['audio_dur'])} | Speech: {fmt(result['speech_dur'])} | "
        f"Segments: {result['n_segments']} | Time: {fmt(t['total'])}{R}\n"
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as e:  # friendly one-line error instead of a raw traceback
        print(f"{RED}✗ Error: {e}{R}")
        sys.exit(1)
