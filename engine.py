#!/usr/bin/env python3
"""
engine.py — the reusable transcription core for Hinglish Transcriber.

This module contains the actual pipeline (ffmpeg preprocess ▸ silero-VAD ▸
segment merge ▸ Whisper ▸ post-process) plus a model-resident
``TranscriberEngine`` class that loads the model **once** and can transcribe
many files. Both the one-shot CLI (`transcribe.py`) and the persistent daemon
(`server.py`) build on this single implementation — there is no duplicated
orchestration.

Design notes:
  * Model loading is LAZY and idempotent (`_ensure_loaded`). The one-shot CLI
    therefore still skips the (costly) model load when VAD finds no speech,
    while the daemon pre-warms the model at startup via ``load()``.
  * The engine itself does no printing. Callers pass an optional ``emit``
    callback (stage events) and ``progress_cb`` (per-segment progress) so the
    CLI can render pretty output while the daemon stays silent.

License: MIT (this code).  Model: Apache-2.0 (Oriserve/Whisper-Hindi2Hinglish-Apex).
"""

import dataclasses
import json
import os
import re
import shutil
import subprocess
import tempfile
import wave
import time
import warnings
from dataclasses import dataclass, field

# Silence noisy (harmless) transformers / torch startup warnings.
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch
from rapidfuzz import fuzz
from silero_vad import get_speech_timestamps, load_silero_vad
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

import formats  # local module (pure, stdlib-only)

# ─────────────────────────────────────────────────────────────────────────────
# Terminal colours (ANSI). Used only by the small error message in pick_device;
# all rich output is produced by callers.
# ─────────────────────────────────────────────────────────────────────────────
B, DIM, R = "\033[1m", "\033[2m", "\033[0m"
G, Y, C, M, RED = "\033[92m", "\033[93m", "\033[96m", "\033[95m", "\033[91m"

# ─────────────────────────────────────────────────────────────────────────────
# Defaults / configuration
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_MODEL_ID = "Oriserve/Whisper-Hindi2Hinglish-Apex"
# Pinned, tested revision of the default model (the installer downloads exactly
# this one, and offline loading needs an explicit revision). Other models load
# their default branch.
DEFAULT_MODEL_REVISION = "f3214eed20b4e4d4144e739982d911f87b9cb223"
HINGLISH_MODEL_PREFIX = "Oriserve/Whisper-Hindi2Hinglish"  # trained with <|en|>
AUDIO_EXTS = ("m4a", "mp3", "wav", "flac", "ogg", "aac", "webm", "mp4", "wma")

DEFAULT_DOMAIN_PROMPT = (
    "Technical Hinglish discussion about software engineering and cloud "
    "infrastructure. Terms: API, database, deployment, server, function, "
    "config, service, container, network, repository, pull request, pipeline. "
    "Toh basically humne ek naya service deploy kiya hai aur uska config bhi update kar diya."
)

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


class ModelLoadError(RuntimeError):
    """Raised when the Whisper model/processor cannot be loaded."""


class EmptyTranscriptError(RuntimeError):
    """Raised when VAD found real speech but the decoder produced no text.

    Writing an empty transcript in that case hides a failure (seen in the wild
    as 0-byte .txt files), so the engine fails loudly instead.
    """


# Below this much detected speech, an empty transcript is plausible (a cough,
# a click) and is written normally rather than treated as a failure.
EMPTY_GUARD_MIN_SPEECH_S = 10.0


@dataclass(frozen=True)
class PipelineOptions:
    """Tunable decoding / post-processing knobs.

    Defaults reproduce the original (v1) pipeline, except `language`, which
    now defaults to "en" (set language="hi" for exact v1 behaviour). Each
    option can be switched on in isolation and measured (docs/ACCURACY.md).
    """

    # RNG seed. Seeded per segment (seed + index) so a temperature-fallback
    # sample in one segment never perturbs another; makes runs reproducible.
    seed: int = field(default=0, metadata={"min": 0})
    # Decoder language token. The Oriserve Hinglish fine-tunes were trained
    # with <|en|> for romanised Hinglish: the model detects "en" with p≈1.0 on
    # Hinglish speech and its model card decodes with language="en". Forcing
    # "hi" (v1) silently dropped whole segments: on a 12-min dev set, empty
    # segments fell from 10/40 to 5/40 with "en". (Silver-reference WER also
    # improved, but the arbiters decode with "en" too, so that is supporting
    # evidence only — docs/ACCURACY.md.) "hi" is kept as an escape hatch, and
    # is the right choice for stock multilingual Whisper models.
    language: str = field(default="en", metadata={"choices": ("en", "hi")})

    def __post_init__(self):
        # Fail fast on typos/wrong types: a mistyped value that silently ran the
        # default would mislabel an experiment. Each field declares its own
        # constraints in metadata, so any subset of options validates itself.
        for f in dataclasses.fields(self):
            v, typ = getattr(self, f.name), f.type
            typ = typ if isinstance(typ, type) else eval_type(typ)
            int_as_float = typ is float and type(v) is int
            if (not isinstance(v, typ) and not int_as_float) or (
                typ is int and isinstance(v, bool)
            ):
                raise TypeError(f"option {f.name}={v!r} must be {typ.__name__}")
            choices, lo = f.metadata.get("choices"), f.metadata.get("min")
            if choices is not None and v not in choices:
                raise ValueError(f"option {f.name}={v!r}; use one of {choices}")
            if lo is not None and v < lo:
                raise ValueError(f"option {f.name} must be >= {lo}")

    def replace(self, **changes):
        return dataclasses.replace(self, **changes)

    @classmethod
    def from_cli(cls, pairs):
        """Parse ["key=value", ...] (e.g. from --option), coercing to field types."""
        types = {f.name: f.type for f in dataclasses.fields(cls)}
        out = {}
        for pair in pairs or []:
            key, sep, raw = pair.partition("=")
            key = key.strip().replace("-", "_")
            if not sep or key not in types:
                raise ValueError(f"bad --option {pair!r}; known: {sorted(types)}")
            typ = types[key] if isinstance(types[key], type) else eval_type(types[key])
            out[key] = (
                typ(raw) if typ is not bool else raw.lower() in ("1", "true", "yes")
            )
        return cls(**out)

    @classmethod
    def from_dict(cls, d):
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d or {}) - known
        if unknown:
            raise ValueError(f"unknown pipeline option(s): {sorted(unknown)}")
        return cls(**(d or {}))


def eval_type(name):
    """Resolve a dataclass field annotation given as a string ('int', 'str'...)."""
    return {"int": int, "float": float, "str": str, "bool": bool}[name]


def is_nan_artifact(text):
    """True for the literal 'nan' this model emits for uncertain audio."""
    return text.strip().strip(".").strip().lower() == "nan"


# ─────────────────────────────────────────────────────────────────────────────
# Device / dtype selection
# ─────────────────────────────────────────────────────────────────────────────
def pick_device(requested="auto"):
    """Resolve the compute device and matching dtype.

    Preference order for "auto":  CUDA (NVIDIA GPU) ▸ MPS (Apple Silicon) ▸ CPU.
    Returns (device_str, torch_dtype): CUDA→float16, MPS/CPU→float32.
    """
    if requested not in ("auto", "cuda", "mps", "cpu"):
        raise SystemExit(
            f"{RED}✗ Unknown device '{requested}'. Use auto|cuda|mps|cpu.{R}"
        )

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
    """Load the correction dict from JSON if given, else use the defaults.

    Returns (multi_word[list of (k,v) longest-first], single_word[dict], keys[list]).
    """
    corrections = dict(DEFAULT_CORRECTIONS)
    if path:
        with open(path, "r", encoding="utf-8") as fh:
            corrections = json.load(fh)
    multi_word = sorted(
        ((k, v) for k, v in corrections.items() if " " in k),
        key=lambda x: len(x[0]),
        reverse=True,
    )
    single_word = {k: v for k, v in corrections.items() if " " not in k}
    return multi_word, single_word, list(single_word.keys())


def fmt(secs):
    """Human-friendly duration formatter: 75 -> '1m 15s', 40 -> '40s'."""
    m, s = divmod(int(secs), 60)
    return f"{m}m {s}s" if m else f"{s}s"


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — ffmpeg preprocessing
# ─────────────────────────────────────────────────────────────────────────────
def preprocess_audio(path):
    """Normalise arbitrary audio to 16 kHz mono PCM WAV (Whisper's native input).

    highpass @80Hz removes rumble; loudnorm applies EBU R128 loudness norm.
    Returns the path to a temporary WAV (caller must delete it).
    """
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    try:
        subprocess.run(
            [
                ffmpeg_exe(),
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


def ffmpeg_exe():
    """Path to an ffmpeg binary: $HT_FFMPEG, then PATH, then imageio-ffmpeg.

    The one-step macOS installer ships ffmpeg via the imageio-ffmpeg wheel, so a
    fresh Mac needs no Homebrew.
    """
    exe = os.environ.get("HT_FFMPEG") or shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:  # noqa: BLE001 — any failure means "not available"
        raise FileNotFoundError(
            "ffmpeg not found: install ffmpeg (e.g. brew install ffmpeg) or the "
            "imageio-ffmpeg Python package"
        ) from e


def read_wav_16k_mono(path):
    """Read the preprocessed 16 kHz mono s16le WAV as a float32 torch tensor.

    Uses the stdlib ``wave`` module instead of torchaudio, whose audio backends
    differ per install (torchaudio >= 2.9 needs torchcodec + system ffmpeg
    libraries) — our own ffmpeg step guarantees this exact format.
    """
    with wave.open(path, "rb") as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, 16000):
            raise ValueError(f"{path}: expected 16 kHz mono 16-bit PCM WAV")
        frames = w.readframes(w.getnframes())
    pcm = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    return torch.from_numpy(pcm)


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Voice Activity Detection (silero-vad)
# ─────────────────────────────────────────────────────────────────────────────
def vad_segment(wav_path, max_seg_s=20):
    """Find speech regions; return (audio_as_numpy, [(start, end), ...]).

    Long silences are skipped; any region longer than max_seg_s is split into
    ~equal chunks so no single Whisper call exceeds the receptive field.
    """
    vad = load_silero_vad()
    wav = read_wav_16k_mono(wav_path)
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
    """Glue neighbouring segments when the silence gap is small (cap 28 s)."""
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
    """Fix known misheard words via a phonetic fuzzy-match dictionary.

    Pass 1: multi-word phrase replacement (regex, longest first).
    Pass 2: per-word fuzzy match (rapidfuzz ratio >= threshold); words < 4 chars
            are skipped to avoid false positives.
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


def _noop(*_args, **_kwargs):
    """Default no-op callback."""
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Model-resident engine
# ─────────────────────────────────────────────────────────────────────────────
class TranscriberEngine:
    """Loads the Whisper model once and transcribes many files.

    Typical use:
        eng = TranscriberEngine(device="auto")
        eng.load()                       # optional pre-warm (daemon does this)
        result = eng.transcribe("a.m4a") # {text, timing, segments, ...}
    """

    def __init__(
        self,
        model_id=DEFAULT_MODEL_ID,
        device="auto",
        prompt=None,
        corrections_path=None,
        options=None,
    ):
        self.model_id = model_id
        self.options = options or PipelineOptions()
        if self.options.language == "en" and not model_id.startswith(
            HINGLISH_MODEL_PREFIX
        ):
            warnings.warn(
                f"language='en' is tuned for {HINGLISH_MODEL_PREFIX}* models; stock "
                "Whisper may TRANSLATE Hindi speech to English — use "
                "--option language=hi for other models",
                RuntimeWarning,  # UserWarning is silenced module-wide
                stacklevel=2,
            )
        self.device, self.dtype = pick_device(device)
        self.prompt = prompt if prompt is not None else DEFAULT_DOMAIN_PROMPT
        self.corrections = load_corrections(corrections_path)
        self._processor = None
        self._model = None
        self._prompt_ids = None

    @property
    def loaded(self):
        return self._model is not None

    def load(self):
        """Load model + processor (idempotent). Safe to call at startup to warm."""
        if self.loaded:
            return
        try:
            # nosec B615: model id is user-configurable via --model; a fixed
            # revision pin is intentionally not applied so users can pick models.
            rev = DEFAULT_MODEL_REVISION if self.model_id == DEFAULT_MODEL_ID else None
            self._processor = AutoProcessor.from_pretrained(  # nosec B615
                self.model_id, revision=rev
            )
            self._model = AutoModelForSpeechSeq2Seq.from_pretrained(  # nosec B615
                self.model_id,
                revision=rev,
                dtype=self.dtype,
                low_cpu_mem_usage=True,
                use_safetensors=True,
            ).to(self.device)
        except (OSError, EnvironmentError) as e:
            raise ModelLoadError(f"Failed to load model '{self.model_id}': {e}") from e
        self._model.eval()
        self._prompt_ids = self._processor.get_prompt_ids(
            self.prompt, return_tensors="pt"
        ).to(self.device)

    def _prompt_ids_for(self, prompt):
        if prompt is None or prompt == self.prompt:
            return self._prompt_ids
        return self._processor.get_prompt_ids(prompt, return_tensors="pt").to(
            self.device
        )

    def _decode(self, chunk, prompt_ids, opts=None):
        """Run Whisper on one ≤30 s chunk and return the decoded text."""
        inputs = self._processor(
            chunk,
            sampling_rate=16000,
            return_tensors="pt",
            truncation=False,
            padding="longest",
            return_attention_mask=True,
        ).to(self.device)
        # Cast ONLY the float mel features; attention_mask/ids stay int.
        inputs["input_features"] = inputs["input_features"].to(self.dtype)
        ids = self._model.generate(
            **inputs,
            return_timestamps=True,
            condition_on_prev_tokens=False,
            compression_ratio_threshold=1.35,
            logprob_threshold=-1.0,
            no_speech_threshold=0.6,
            temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
            language=(opts or self.options).language,
            task="transcribe",
            prompt_ids=prompt_ids,
        )
        return self._processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

    def transcribe(
        self,
        audio_path,
        output=None,
        prompt=None,
        emit=None,
        progress_cb=None,
        output_formats=("txt",),
        options=None,
    ):
        """Transcribe a single audio file. Returns a result dict.

        The model is loaded lazily (only if speech is found), so transcribing a
        silent file never pays the model-load cost.
        """
        emit = emit or _noop
        progress_cb = progress_cb or _noop
        opts = options or self.options
        multi_word, single_word, single_keys = self.corrections
        timing = {}
        t_all = time.time()

        wav_path = None
        try:
            # Step 1 — preprocess
            t0 = time.time()
            wav_path = preprocess_audio(audio_path)
            timing["preprocess"] = time.time() - t0
            emit("preprocessed", secs=timing["preprocess"])

            # Steps 2-3 — VAD + merge
            t0 = time.time()
            audio_np, segments = vad_segment(wav_path)
            segments = merge_segments(segments)
            timing["vad"] = time.time() - t0
            total_dur = len(audio_np) / 16000
            speech_dur = sum((e - s) for s, e in segments) / 16000
            emit("segmented", n=len(segments), speech=speech_dur, total=total_dur)

            # No speech → write empty transcript(s), skip model load entirely.
            if not segments:
                timing["total"] = time.time() - t_all
                result = {
                    "text": "",
                    "segments": [],
                    "n_segments": 0,
                    "audio_dur": total_dur,
                    "speech_dur": 0.0,
                    "timing": timing,
                }
                written = formats.write_outputs(
                    result, audio_path, output_formats, txt_output=output
                )
                result["output_path"] = written[0] if written else None
                result["output_paths"] = written
                emit("no_speech", output=result["output_path"])
                return result

            # Step 4 — lazy model load (idempotent; a warmed daemon skips this)
            t0 = time.time()
            was_loaded = self.loaded
            self.load()
            timing["model_load"] = 0.0 if was_loaded else (time.time() - t0)
            if not was_loaded:
                emit("model_loaded", secs=timing["model_load"])

            prompt_ids = self._prompt_ids_for(prompt)

            # Step 5 — transcribe each segment
            t0 = time.time()
            results, seg_out = [], []
            with torch.inference_mode():
                for i, (start, end) in enumerate(segments):
                    torch.manual_seed(opts.seed + i)
                    seg_text = self._decode(audio_np[start:end], prompt_ids, opts)
                    kept = bool(seg_text) and not is_nan_artifact(seg_text)
                    if kept:
                        results.append(seg_text)
                    seg_out.append(
                        {
                            "start": start / 16000,
                            "end": end / 16000,
                            "text": seg_text if kept else "",
                            "raw_text": seg_text,
                        }
                    )
                    progress_cb(i + 1, len(segments))
            timing["infer"] = time.time() - t0
            emit("transcribed", secs=timing["infer"])

            if not results and speech_dur >= EMPTY_GUARD_MIN_SPEECH_S:
                raise EmptyTranscriptError(
                    f"decoder produced no text for {speech_dur:.0f}s of detected "
                    f"speech in {len(segments)} segments; refusing to write an "
                    "empty transcript"
                )

            # Step 6 — post-process
            text = clean_text(" ".join(results))
            text = fuzzy_correct(text, multi_word, single_word, single_keys)

            timing["total"] = time.time() - t_all
            result = {
                "text": text,
                "segments": seg_out,
                "n_segments": len(segments),
                "audio_dur": total_dur,
                "speech_dur": speech_dur,
                "timing": timing,
            }
            written = formats.write_outputs(
                result, audio_path, output_formats, txt_output=output
            )
            result["output_path"] = written[0] if written else None
            result["output_paths"] = written
            emit("result", text=text, output=result["output_path"])
            return result
        finally:
            if wav_path and os.path.exists(wav_path):
                os.unlink(wav_path)
