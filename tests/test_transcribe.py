"""
Unit tests for the Hinglish Transcriber engine (transcribe.py).

These cover the pure / logic functions that do NOT require the Whisper model:
device/dtype resolution, VAD segment merging, fuzzy correction, text cleanup,
and correction-dictionary loading. The model-dependent transcription path is
exercised separately by the end-to-end smoke test (see tests/README or CI).

Run with:  python3 -m pytest -q
"""

import json

import pytest

import transcribe as t


# ─────────────────────────────────────────────────────────────────────────────
# pick_device — device + dtype resolution
# ─────────────────────────────────────────────────────────────────────────────
def _force_cuda(monkeypatch, available):
    monkeypatch.setattr(t.torch.cuda, "is_available", lambda: available)


def _force_mps(monkeypatch, available):
    # torch.backends.mps exists on torch>=1.12 on all platforms; is_available()
    # returns False off Apple Silicon. Guard in case the submodule is absent.
    if hasattr(t.torch.backends, "mps"):
        monkeypatch.setattr(t.torch.backends.mps, "is_available", lambda: available)


def test_pick_device_auto_cpu(monkeypatch):
    _force_cuda(monkeypatch, False)
    _force_mps(monkeypatch, False)
    device, dtype = t.pick_device("auto")
    assert device == "cpu"
    assert dtype == t.torch.float32


def test_pick_device_auto_cuda(monkeypatch):
    _force_cuda(monkeypatch, True)
    device, dtype = t.pick_device("auto")
    assert device == "cuda"
    assert dtype == t.torch.float16  # fp16 on CUDA


def test_pick_device_auto_mps(monkeypatch):
    if not hasattr(t.torch.backends, "mps"):
        pytest.skip("torch.backends.mps not present")
    _force_cuda(monkeypatch, False)
    _force_mps(monkeypatch, True)
    device, dtype = t.pick_device("auto")
    assert device == "mps"
    assert dtype == t.torch.float32  # fp32 on MPS (fp16 unstable for Whisper)


def test_pick_device_explicit_cpu():
    assert t.pick_device("cpu") == ("cpu", t.torch.float32)


def test_pick_device_explicit_cuda():
    assert t.pick_device("cuda") == ("cuda", t.torch.float16)


def test_pick_device_invalid_exits():
    with pytest.raises(SystemExit):
        t.pick_device("tpu")


# ─────────────────────────────────────────────────────────────────────────────
# merge_segments — gap / duration-cap logic (sr = 16000)
# ─────────────────────────────────────────────────────────────────────────────
def test_merge_empty():
    assert t.merge_segments([]) == []


def test_merge_close_segments_are_joined():
    # gap = 0.25s (<=1.5), combined = 2.25s (<=28) -> merge
    assert t.merge_segments([(0, 16000), (20000, 36000)]) == [(0, 36000)]


def test_merge_large_gap_kept_separate():
    # gap = 1.875s (>1.5) -> keep separate
    assert t.merge_segments([(0, 16000), (46000, 62000)]) == [
        (0, 16000),
        (46000, 62000),
    ]


def test_merge_duration_cap_kept_separate():
    # seg1 = 20s, gap = 0.5s, seg2 = 15s -> combined 35.5s (>28) -> keep separate
    s1 = (0, 16000 * 20)
    s2 = (16000 * 20 + 8000, 16000 * 20 + 8000 + 16000 * 15)
    assert t.merge_segments([s1, s2]) == [s1, s2]


def test_merge_single_segment_passthrough():
    assert t.merge_segments([(100, 200)]) == [(100, 200)]


# ─────────────────────────────────────────────────────────────────────────────
# fuzzy_correct — multi-word then single-word fuzzy replacement
# ─────────────────────────────────────────────────────────────────────────────
def _corr():
    return t.load_corrections(None)  # (multi_word, single_word, single_keys)


def test_fuzzy_multiword_replacement_case_insensitive():
    mw, sw, sk = _corr()
    out = t.fuzzy_correct("we use Tera Form here", mw, sw, sk)
    assert "Terraform" in out
    assert "tera form" not in out.lower()


def test_fuzzy_singleword_exact_key():
    mw, sw, sk = _corr()
    assert t.fuzzy_correct("lamda", mw, sw, sk) == "Lambda"


def test_fuzzy_short_words_are_skipped():
    mw, sw, sk = _corr()
    # words < 4 chars are never fuzzy-matched (avoids false positives)
    assert t.fuzzy_correct("abc", mw, sw, sk) == "abc"


def test_fuzzy_unrelated_word_unchanged():
    mw, sw, sk = _corr()
    assert t.fuzzy_correct("elephant", mw, sw, sk) == "elephant"


# ─────────────────────────────────────────────────────────────────────────────
# clean_text — artifact stripping
# ─────────────────────────────────────────────────────────────────────────────
def test_clean_strips_standalone_nan():
    assert t.clean_text("nan hello nan world") == "hello world"


def test_clean_collapses_repeats():
    assert t.clean_text("ha ha ha ha") == "ha"


def test_clean_collapses_whitespace():
    assert t.clean_text("a\n\n   b\t c") == "a b c"


def test_clean_empty_string():
    assert t.clean_text("") == ""


# ─────────────────────────────────────────────────────────────────────────────
# load_corrections — defaults + external JSON
# ─────────────────────────────────────────────────────────────────────────────
def test_load_corrections_defaults_sorted_and_split():
    mw, sw, sk = t.load_corrections(None)
    # multi-word entries sorted longest-first (avoids partial-match shadowing)
    lengths = [len(k) for k, _ in mw]
    assert lengths == sorted(lengths, reverse=True)
    # single-word map excludes anything containing a space
    assert all(" " not in k for k in sk)
    assert "lamda" in sw


def test_load_corrections_from_json(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"foo bar": "FooBar", "baz": "Baz"}), encoding="utf-8")
    mw, sw, sk = t.load_corrections(str(p))
    assert ("foo bar", "FooBar") in mw
    assert sw["baz"] == "Baz"
    assert "baz" in sk


# ─────────────────────────────────────────────────────────────────────────────
# fmt — duration formatting
# ─────────────────────────────────────────────────────────────────────────────
def test_fmt_seconds_only():
    assert t.fmt(40) == "40s"


def test_fmt_minutes_and_seconds():
    assert t.fmt(75) == "1m 15s"


# ─────────────────────────────────────────────────────────────────────────────
# smoke — public callables exist
# ─────────────────────────────────────────────────────────────────────────────
def test_public_functions_exist():
    for fn in (
        "pick_device",
        "preprocess_audio",
        "vad_segment",
        "merge_segments",
        "fuzzy_correct",
        "clean_text",
        "load_corrections",
        "pick_file",
        "main",
    ):
        assert callable(getattr(t, fn))
