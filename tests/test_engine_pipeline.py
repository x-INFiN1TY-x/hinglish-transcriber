"""Pipeline-loop tests for engine.TranscriberEngine with the model stubbed out.

The Whisper model, ffmpeg and silero-VAD are replaced by fakes so the
orchestration (seeding, nan handling, empty-output guard, options plumbing)
can be tested quickly and deterministically.
"""

import numpy as np
import pytest

import engine

SR = 16000


@pytest.fixture
def fake_engine(monkeypatch, tmp_path):
    """Engine whose model/ffmpeg/VAD are fakes; returns (engine, state)."""
    wav = tmp_path / "pre.wav"
    wav.write_bytes(b"")
    state = {"segments": [(0, 5 * SR), (8 * SR, 14 * SR)], "texts": [], "seeds": []}

    monkeypatch.setattr(engine, "preprocess_audio", lambda p: str(wav))
    monkeypatch.setattr(
        engine,
        "vad_segment",
        lambda p, **kw: (np.zeros(20 * SR, dtype=np.float32), list(state["segments"])),
    )
    eng = engine.TranscriberEngine(device="cpu")
    monkeypatch.setattr(eng, "load", lambda: None)
    monkeypatch.setattr(eng, "_prompt_ids_for", lambda prompt: None)

    def fake_decode(chunk, prompt_ids, *a, **kw):
        state["seeds"].append(engine.torch.initial_seed())
        return state["texts"].pop(0)

    monkeypatch.setattr(eng, "_decode", fake_decode)
    return eng, state


def test_options_defaults_and_from_dict():
    assert engine.PipelineOptions() == engine.PipelineOptions.from_dict({})
    assert engine.PipelineOptions.from_dict({"seed": 7}).seed == 7
    with pytest.raises(ValueError, match="unknown"):
        engine.PipelineOptions.from_dict({"beams": 5, "bogus": 1})


@pytest.mark.parametrize("t", ["nan", "NaN.", " nan . ", "nan."])
def test_is_nan_artifact_true(t):
    assert engine.is_nan_artifact(t)


@pytest.mark.parametrize("t", ["nana", "nan bhai", "banana", ""])
def test_is_nan_artifact_false(t):
    assert not engine.is_nan_artifact(t)


def test_segments_seeded_per_index(fake_engine, tmp_path):
    eng, state = fake_engine
    state["texts"] = ["pehla", "doosra"]
    eng.transcribe(str(tmp_path / "a.m4a"), output=str(tmp_path / "a.txt"))
    assert state["seeds"] == [0, 1]
    state["texts"] = ["pehla", "doosra"]
    eng.transcribe(
        str(tmp_path / "a.m4a"),
        output=str(tmp_path / "a.txt"),
        options=engine.PipelineOptions(seed=10),
    )
    assert state["seeds"][-2:] == [10, 11]


def test_nan_segments_are_dropped_but_kept_raw(fake_engine, tmp_path):
    eng, state = fake_engine
    state["texts"] = ["nan.", "theek hai"]
    r = eng.transcribe(str(tmp_path / "a.m4a"), output=str(tmp_path / "a.txt"))
    assert r["text"] == "theek hai"
    assert r["segments"][0]["text"] == "" and r["segments"][0]["raw_text"] == "nan."


def test_empty_output_with_real_speech_raises(fake_engine, tmp_path):
    eng, state = fake_engine
    state["texts"] = ["nan", ""]  # 11 s of speech (gap > merge gap), nothing decoded
    out = tmp_path / "a.txt"
    with pytest.raises(engine.EmptyTranscriptError):
        eng.transcribe(str(tmp_path / "a.m4a"), output=str(out))
    assert not out.exists()  # never write a silent empty transcript


def test_empty_output_with_little_speech_is_allowed(fake_engine, tmp_path):
    eng, state = fake_engine
    state["segments"] = [(0, 2 * SR)]
    state["texts"] = ["nan"]
    r = eng.transcribe(str(tmp_path / "a.m4a"), output=str(tmp_path / "a.txt"))
    assert r["text"] == ""


def test_options_from_cli_coerces_types():
    o = engine.PipelineOptions.from_cli(["seed=7"])
    assert o.seed == 7 and isinstance(o.seed, int)
    assert engine.PipelineOptions.from_cli([]) == engine.PipelineOptions()


@pytest.mark.parametrize("bad", ["seed", "nope=1", "seed=abc"])
def test_options_from_cli_rejects_bad_input(bad):
    with pytest.raises((ValueError, TypeError)):
        engine.PipelineOptions.from_cli([bad])


@pytest.mark.parametrize("bad", [{"seed": "5"}, {"seed": -1}, {"seed": True}])
def test_options_validated_on_construction(bad):
    with pytest.raises((TypeError, ValueError)):
        engine.PipelineOptions(**bad)


@pytest.mark.parametrize("lang", ["en", "hi"])
def test_language_option_reaches_generate(lang):
    torch = engine.torch
    seen = {}

    class Feats(dict):
        def to(self, *_):
            return self

    class Model:
        def generate(self, **kw):
            seen.update(kw)
            return torch.tensor([[1, 2]])

    class Proc:
        def __call__(self, chunk, **kw):
            return Feats(input_features=torch.zeros(1, 128, 10))

        def batch_decode(self, ids, skip_special_tokens=True):
            return ["theek hai"]

    eng = engine.TranscriberEngine(device="cpu")
    eng._processor, eng._model = Proc(), Model()
    opts = engine.PipelineOptions(language=lang)
    assert eng._decode(np.zeros(SR, dtype=np.float32), None, opts) == "theek hai"
    assert seen["language"] == lang


def test_default_language_is_en_and_hi_is_selectable():
    assert engine.PipelineOptions().language == "en"
    assert engine.PipelineOptions.from_cli(["language=hi"]).language == "hi"
    with pytest.raises(ValueError):
        engine.PipelineOptions(language="auto")


def test_en_default_warns_for_non_hinglish_models():
    with pytest.warns(RuntimeWarning, match="TRANSLATE"):
        engine.TranscriberEngine(model_id="openai/whisper-large-v3", device="cpu")
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        engine.TranscriberEngine(device="cpu")  # default Oriserve model: no warning
        engine.TranscriberEngine(
            model_id="openai/whisper-large-v3",
            device="cpu",
            options=engine.PipelineOptions(language="hi"),
        )


# ── portability: ffmpeg resolution and native WAV reading ─────────────────────
def test_ffmpeg_exe_prefers_env_then_path(monkeypatch, tmp_path):
    monkeypatch.setenv("HT_FFMPEG", "/custom/ffmpeg")
    assert engine.ffmpeg_exe() == "/custom/ffmpeg"
    monkeypatch.delenv("HT_FFMPEG")
    monkeypatch.setattr(engine.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    assert engine.ffmpeg_exe() == "/usr/bin/ffmpeg"


def test_ffmpeg_exe_falls_back_to_imageio(monkeypatch):
    import sys
    import types

    monkeypatch.delenv("HT_FFMPEG", raising=False)
    monkeypatch.setattr(engine.shutil, "which", lambda name: None)
    fake = types.SimpleNamespace(get_ffmpeg_exe=lambda: "/bundled/ffmpeg")
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", fake)
    assert engine.ffmpeg_exe() == "/bundled/ffmpeg"
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)  # import fails
    with pytest.raises(FileNotFoundError, match="ffmpeg not found"):
        engine.ffmpeg_exe()


def test_read_wav_16k_mono_roundtrip(tmp_path):
    import wave

    samples = (np.sin(np.linspace(0, 20, 1600)) * 16000).astype("<i2")
    p = tmp_path / "a.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(samples.tobytes())
    t = engine.read_wav_16k_mono(str(p))
    assert t.dtype == engine.torch.float32 and t.shape == (1600,)
    assert np.allclose(t.numpy(), samples / 32768.0)


def test_read_wav_rejects_wrong_format(tmp_path):
    import wave

    p = tmp_path / "b.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(44100)
        w.writeframes(b"\x00\x00" * 8)
    with pytest.raises(ValueError, match="16 kHz mono"):
        engine.read_wav_16k_mono(str(p))
