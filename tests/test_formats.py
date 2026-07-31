"""
Tests for formats.py — demonstrates four methodologies on one module:
  * unit            — parse_formats, timestamp, write_outputs
  * golden/snapshot — exact SRT/VTT strings
  * property        — timestamps are always well-formed (Hypothesis)
  * fuzz            — renderers never crash on arbitrary/garbage segments
"""

import json
import os
import re

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import formats as F

SEGS = [
    {"start": 0.0, "end": 1.5, "text": "hello world"},
    {"start": 1.5, "end": 3.25, "text": "dusra segment"},
]


# ── unit: parse_formats ──────────────────────────────────────────────────────
def test_parse_formats_default():
    assert F.parse_formats(None) == ["txt"]
    assert F.parse_formats("") == ["txt"]


def test_parse_formats_dedupe_and_order():
    assert F.parse_formats("srt, json ,srt,txt") == ["srt", "json", "txt"]


def test_parse_formats_invalid_raises():
    with pytest.raises(ValueError):
        F.parse_formats("txt,pdf")


# ── unit: timestamps ─────────────────────────────────────────────────────────
def test_timestamp_srt_and_vtt():
    assert F.format_timestamp(3661.5, ",") == "01:01:01,500"
    assert F.format_timestamp(3661.5, ".") == "01:01:01.500"


def test_timestamp_negative_and_nonfinite_clamped():
    assert F.format_timestamp(-5, ",") == "00:00:00,000"
    assert F.format_timestamp(float("nan"), ",") == "00:00:00,000"
    assert F.format_timestamp(float("inf"), ".") == "00:00:00.000"


# ── golden / snapshot ────────────────────────────────────────────────────────
def test_to_srt_golden():
    expected = (
        "1\n00:00:00,000 --> 00:00:01,500\nhello world\n\n"
        "2\n00:00:01,500 --> 00:00:03,250\ndusra segment\n"
    )
    assert F.to_srt(SEGS) == expected


def test_to_vtt_golden():
    expected = (
        "WEBVTT\n\n"
        "00:00:00.000 --> 00:00:01.500\nhello world\n\n"
        "00:00:01.500 --> 00:00:03.250\ndusra segment\n"
    )
    assert F.to_vtt(SEGS) == expected


def test_srt_skips_empty_and_nan_and_renumbers():
    segs = [
        {"start": 0, "end": 1, "text": "nan"},
        {"start": 1, "end": 2, "text": "  "},
        {"start": 2, "end": 3, "text": "real line"},
    ]
    out = F.to_srt(segs)
    assert "real line" in out
    assert "nan" not in out
    assert out.startswith("1\n")  # renumbered from 1 after skips


def test_to_json_is_valid_and_complete():
    result = {
        "text": "hi",
        "segments": SEGS,
        "n_segments": 2,
        "audio_dur": 3.25,
        "speech_dur": 3.25,
        "timing": {"total": 0.1},
    }
    parsed = json.loads(F.to_json(result))
    assert parsed["text"] == "hi"
    assert len(parsed["segments"]) == 2
    assert parsed["n_segments"] == 2


# ── unit: path derivation + writing ──────────────────────────────────────────
def test_output_path_for():
    assert F.output_path_for("/x/a.m4a", "srt") == "/x/a.srt"
    assert F.output_path_for("/x/a.m4a", "vtt") == "/x/a.vtt"
    assert F.output_path_for("/x/a.m4a", "txt", txt_output="/y/o.txt") == "/y/o.txt"


def test_write_outputs_writes_all(tmp_path):
    aud = str(tmp_path / "a.m4a")
    result = {
        "text": "hi",
        "segments": SEGS,
        "n_segments": 2,
        "audio_dur": 3.25,
        "speech_dur": 3.25,
        "timing": {},
    }
    written = F.write_outputs(result, aud, ["txt", "srt", "vtt", "json"])
    assert [p.rsplit(".", 1)[-1] for p in written] == ["txt", "srt", "vtt", "json"]
    for p in written:
        assert os.path.exists(p)


# ── property: timestamps always well-formed ──────────────────────────────────
_TS = re.compile(r"^\d{2,}:[0-5]\d:[0-5]\d[.,]\d{3}$")


@given(st.floats(min_value=0, max_value=360000, allow_nan=False, allow_infinity=False))
def test_timestamp_always_wellformed(sec):
    assert _TS.match(F.format_timestamp(sec, ","))
    assert _TS.match(F.format_timestamp(sec, "."))


# ── fuzz: renderers never crash on garbage segments ──────────────────────────
_seg = st.fixed_dictionaries(
    {
        "start": st.one_of(
            st.none(), st.integers(), st.floats(allow_nan=True, allow_infinity=True)
        ),
        "end": st.one_of(
            st.none(), st.integers(), st.floats(allow_nan=True, allow_infinity=True)
        ),
        "text": st.one_of(st.none(), st.text()),
    }
)


@settings(
    max_examples=50,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
@given(st.lists(_seg, max_size=25))
def test_renderers_never_crash_on_garbage(segs):
    F.to_srt(segs)
    F.to_vtt(segs)
    F.to_json({"segments": segs, "text": ""})
