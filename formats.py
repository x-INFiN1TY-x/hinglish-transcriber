#!/usr/bin/env python3
"""
formats.py — output formatters for the Hinglish Transcriber.

Turns the engine's result dict (which already carries per-segment
``{"start", "end", "text"}`` in seconds) into any of:

  * txt  — plain transcript text
  * srt  — SubRip subtitles      (HH:MM:SS,mmm)
  * vtt  — WebVTT captions       (HH:MM:SS.mmm)
  * json — machine-readable {text, segments, timing, durations}

Pure and dependency-free (stdlib only) so it is trivially unit-, property-,
snapshot-, and fuzz-testable without the Whisper model.
"""

import json
import math
import os

VALID_FORMATS = ("txt", "srt", "vtt", "json")


def parse_formats(spec):
    """Parse a comma-separated --format spec into a validated, de-duped list.

    Raises ValueError on any unknown format. Empty/None → ['txt'].
    """
    if not spec:
        return ["txt"]
    fmts = [f.strip().lower() for f in str(spec).split(",") if f.strip()]
    bad = [f for f in fmts if f not in VALID_FORMATS]
    if bad:
        raise ValueError(
            f"unknown format(s): {', '.join(bad)}; valid: {', '.join(VALID_FORMATS)}"
        )
    out = []
    for f in fmts:
        if f not in out:
            out.append(f)
    return out or ["txt"]


def _clean_seg(text):
    """Strip whitespace and drop the stray 'nan' artifact Whisper sometimes emits."""
    t = (text or "").strip()
    return "" if t.lower() == "nan" else t


_MAX_TIMESTAMP_S = 359_999.999  # 99:59:59.999


def format_timestamp(seconds, sep=","):
    """Format seconds as HH:MM:SS<sep>mmm (sep=',' for SRT, '.' for VTT)."""
    try:
        seconds = float(seconds)
    except (TypeError, ValueError):
        seconds = 0.0
    if not math.isfinite(seconds) or seconds < 0:
        seconds = 0.0
    seconds = min(seconds, _MAX_TIMESTAMP_S)  # huge-but-finite would overflow int()
    ms_total = int(round(seconds * 1000))
    h, ms_total = divmod(ms_total, 3_600_000)
    m, ms_total = divmod(ms_total, 60_000)
    s, ms = divmod(ms_total, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def to_txt(result):
    """Plain transcript text (newline-terminated)."""
    return (result.get("text", "") or "") + "\n"


def to_srt(segments):
    """Render SubRip subtitles. Empty/nan segments are skipped."""
    blocks, idx = [], 1
    for seg in segments or []:
        text = _clean_seg(seg.get("text"))
        if not text:
            continue
        start = format_timestamp(seg.get("start"), ",")
        end = format_timestamp(seg.get("end"), ",")
        blocks.append(f"{idx}\n{start} --> {end}\n{text}\n")
        idx += 1
    return "\n".join(blocks)


def to_vtt(segments):
    """Render WebVTT captions. Always starts with the WEBVTT header."""
    blocks = ["WEBVTT\n"]
    for seg in segments or []:
        text = _clean_seg(seg.get("text"))
        if not text:
            continue
        start = format_timestamp(seg.get("start"), ".")
        end = format_timestamp(seg.get("end"), ".")
        blocks.append(f"{start} --> {end}\n{text}\n")
    return "\n".join(blocks)


def to_json(result):
    """Machine-readable JSON with text, segments, durations, and timing."""
    payload = {
        "text": result.get("text", ""),
        "segments": result.get("segments", []),
        "n_segments": result.get("n_segments"),
        "audio_dur": result.get("audio_dur"),
        "speech_dur": result.get("speech_dur"),
        "timing": result.get("timing", {}),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def render(result, fmt):
    """Render the result in a single format → string."""
    if fmt == "txt":
        return to_txt(result)
    if fmt == "srt":
        return to_srt(result.get("segments", []))
    if fmt == "vtt":
        return to_vtt(result.get("segments", []))
    if fmt == "json":
        return to_json(result)
    raise ValueError(f"unknown format: {fmt}")


def output_path_for(audio_path, fmt, txt_output=None):
    """Where a given format is written. txt honors an explicit --output override."""
    if fmt == "txt" and txt_output:
        return txt_output
    return os.path.splitext(audio_path)[0] + "." + fmt


def write_outputs(result, audio_path, output_formats=("txt",), txt_output=None):
    """Write every requested format to disk; return the list of written paths.

    The first path (primary output) is returned first.
    """
    written = []
    for fmt in output_formats:
        path = output_path_for(audio_path, fmt, txt_output)
        with open(path, "w", encoding="utf-8") as f:
            f.write(render(result, fmt))
        written.append(path)
    return written
