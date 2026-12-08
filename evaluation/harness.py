#!/usr/bin/env python3
"""
evaluation/harness.py — reproducible accuracy experiments for the transcriber.

Data lives OUTSIDE the public repo (default: ~/.config/hinglish-transcriber):

    eval/manifest.json        [{"id", "source", "start", "duration"}, ...]
    eval/clips/<id>.flac      cut from the source recordings (regenerable)
    eval/drafts/<id>.txt      machine drafts for a human to correct
    eval/refs/<id>.txt        human-corrected references ("[mm:ss] text" lines)
    eval/runs/<name>/         hypotheses + metrics for one experiment config
    experiments/<name>.json   {"prompt_file"?, "glossary_file"?,
                               "corrections_file"?, "options": {...}}
    glossary.txt              domain terms for the prompt, one per line
    eval/terms.txt            FROZEN term list used for term recall scoring

Subcommands:
    clips    cut clips listed in the manifest (snapped to silence)
    run      transcribe every clip with an experiment config
    draft    write reference drafts from a run
    score    score a run against the references
    compare  paired-bootstrap A/B of two runs + pre-registered keep/reject rule

Decision rule (see compare()). Fixed before any reference was reviewed or any
run was scored; amended once, still before any reference was reviewed or any
run scored (2026-11-25, code review), to add the per-clip consistency condition:
    keep B over A  iff  speed_ok  and  ( WER_loose significantly better
                                         or ( WER non-inferior and term-F1 +5 pts ) )
    significantly better = bootstrap 95% CI < 0  and  B worse on <= 1/4 of clips
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation import metrics  # noqa: E402

DEFAULT_HOME = os.path.expanduser("~/.config/hinglish-transcriber")

# Pre-registered decision thresholds.
NONINFERIOR_MARGIN = 0.005  # +0.5 pt absolute WER
TERM_F1_GAIN = 0.05  # +5 pts
MAX_SLOWDOWN = 2.0  # inference time may at most double
SILVER_MARK = "# SILVER"  # machine reference from an independent arbiter model
_SILVER_RE = re.compile(r"^silver/[A-Za-z0-9_.-]+$")


def check_refs(refs):
    """Reference set spec: "refs" (human-reviewed) or "silver/<name>" (arbiter)."""
    if refs != "refs" and not _SILVER_RE.match(refs):
        raise ValueError(f"bad reference set {refs!r}: use 'refs' or 'silver/<name>'")
    return refs


def is_silver(refs):
    return check_refs(refs) != "refs"


REVIEWED_MARK = "# REVIEWED: yes"  # a human must flip this in each reference
_REVIEWED_RE = re.compile(r"^#\s*reviewed:\s*yes\b", re.IGNORECASE)
MIN_CUT_GAP_S = 0.3  # clips are only cut inside pauses at least this long


# ─────────────────────────────────────────────────────────────────────────────
# Paths / IO helpers
# ─────────────────────────────────────────────────────────────────────────────
def eval_dir(home):
    return os.path.join(home, "eval")


def load_manifest(home):
    with open(os.path.join(eval_dir(home), "manifest.json"), encoding="utf-8") as f:
        return json.load(f)


def clip_path(home, clip_id):
    return os.path.join(eval_dir(home), "clips", f"{clip_id}.flac")


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [ln.rstrip("\n") for ln in f]


def load_terms(path):
    """Glossary file → list of terms (blank lines and '#' comments ignored)."""
    if not path or not os.path.exists(path):
        return []
    terms = []
    for ln in read_lines(path):
        ln = ln.split("#", 1)[0].strip()
        if ln:
            terms.append(ln)
    return terms


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _code_version():
    """git commit (+ '-dirty') of the code that produced a run, for provenance."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        rev = subprocess.run(
            ["git", "-C", repo, "describe", "--always", "--dirty"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        rev = "unknown"
    return rev


def _mmss(secs):
    m, s = divmod(int(secs), 60)
    return f"[{m:02d}:{s:02d}]"


# ─────────────────────────────────────────────────────────────────────────────
# clips
# ─────────────────────────────────────────────────────────────────────────────
def _snap_to_silence(gaps, t):
    """Move time t to the midpoint of the nearest non-speech gap."""
    if not gaps:
        return t
    return min((0.5 * (a + b) for a, b in gaps), key=lambda m: abs(m - t))


def make_clips(home):
    """Cut each manifest clip from its source, snapping edges to silence."""
    from engine import preprocess_audio, vad_segment  # heavy import, lazily

    out_dir = os.path.join(eval_dir(home), "clips")
    os.makedirs(out_dir, exist_ok=True)
    manifest = load_manifest(home)
    for clip in manifest:
        wav = preprocess_audio(clip["source"])
        try:
            audio, segs = vad_segment(wav)
        finally:
            os.unlink(wav)
        sr, total = 16000, len(audio) / 16000
        edges = [0.0] + [x / sr for s in segs for x in s] + [total]
        gaps = [(edges[i], edges[i + 1]) for i in range(0, len(edges) - 1, 2)]
        # vad_segment splits long speech into touching chunks (zero-length
        # "gaps" inside speech) — only real pauses are valid cut points.
        gaps = [(a, b) for a, b in gaps if b - a >= MIN_CUT_GAP_S]
        start = _snap_to_silence(gaps, clip["start"])
        end = _snap_to_silence(gaps, clip["start"] + clip["duration"])
        clip["cut"] = {"start": round(start, 2), "end": round(end, 2)}
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.2f}", "-to", f"{end:.2f}",
             "-i", clip["source"], "-ac", "1", "-ar", "16000",
             clip_path(home, clip["id"])],
            check=True,
        )  # fmt: skip
        print(f"  {clip['id']}: {start:.1f}–{end:.1f}s ({end - start:.0f}s)")
    _write_json(os.path.join(eval_dir(home), "manifest.json"), manifest)


# ─────────────────────────────────────────────────────────────────────────────
# run
# ─────────────────────────────────────────────────────────────────────────────
def load_experiment(home, name):
    """Resolve an experiment config into TranscriberEngine kwargs."""
    from engine import PipelineOptions

    path = os.path.join(home, "experiments", f"{name}.json")
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)

    def resolve(key):
        v = cfg.get(key)
        return os.path.join(home, v) if v else None

    prompt = None
    if resolve("prompt_file"):
        with open(resolve("prompt_file"), encoding="utf-8") as f:
            prompt = f.read().strip()
    glossary = load_terms(resolve("glossary_file"))
    if cfg.get("no_prompt") and glossary:
        raise ValueError(f"{name}: no_prompt and glossary_file are mutually exclusive")
    if glossary:
        from engine import build_prompt  # added by the glossary experiment

        prompt = build_prompt(glossary, template=prompt)
    if cfg.get("no_prompt"):
        prompt = ""  # explicit: decode without any prompt
    kwargs = {
        "prompt": prompt,
        "corrections_path": resolve("corrections_file"),
        "options": PipelineOptions.from_dict(cfg.get("options")),
    }
    if cfg.get("model_id"):
        kwargs["model_id"] = cfg["model_id"]
    return kwargs, cfg


def run(home, name):
    """Transcribe all clips with experiment `name`; write hyps + timing.

    Writes into a temporary directory that replaces runs/<name> only once every
    clip is done, so a crashed or interrupted run can never be scored as a mix
    of new and stale hypotheses. A clip whose decode yields nothing at all
    (EmptyTranscriptError) is recorded as an empty hypothesis — scored as all
    deletions — instead of aborting the run.
    """
    from engine import EmptyTranscriptError, TranscriberEngine

    kwargs, cfg = load_experiment(home, name)
    runs_dir = os.path.join(eval_dir(home), "runs")
    os.makedirs(runs_dir, exist_ok=True)
    final = os.path.join(runs_dir, name)
    tmp = tempfile.mkdtemp(prefix=f".{name}.", dir=runs_dir)
    try:
        eng = TranscriberEngine(**kwargs)
        t0 = time.time()
        eng.load()
        summary = {
            "name": name,
            "config": cfg,
            "prompt": eng.prompt,
            "code_version": _code_version(),
            "model_load_s": time.time() - t0,
            "clips": {},
        }
        for clip in load_manifest(home):
            cid = clip["id"]
            txt = os.path.join(tmp, f"{cid}.txt")
            t0 = time.time()
            try:
                r = eng.transcribe(
                    clip_path(home, cid), output=txt, output_formats=("txt",)
                )
            except EmptyTranscriptError as e:
                with open(txt, "w", encoding="utf-8") as f:
                    f.write("\n")
                r = {"text": "", "segments": [], "n_segments": 0, "audio_dur": None,
                     "timing": {"infer": time.time() - t0}, "error": str(e)}  # fmt: skip
            _write_json(os.path.join(tmp, f"{cid}.json"), r)
            summary["clips"][cid] = {
                "audio_dur": r["audio_dur"],
                "infer_s": r["timing"].get("infer", 0.0),
                "n_segments": r["n_segments"],
                "dropped_segments": sum(1 for s in r["segments"] if not s["text"]),
                "error": r.get("error"),
            }
            c = summary["clips"][cid]
            print(
                f"  {cid}: {c['infer_s']:.1f}s infer, "
                f"{c['dropped_segments']}/{c['n_segments']} segments empty"
                + (f"  ERROR: {c['error']}" if c["error"] else "")
            )
        summary["complete"] = True
        _write_json(os.path.join(tmp, "summary.json"), summary)
        old = None
        if os.path.exists(final):
            old = tempfile.mkdtemp(prefix=f".{name}.old.", dir=runs_dir)
            os.replace(final, os.path.join(old, "run"))
        try:
            os.replace(tmp, final)
        except BaseException:
            if old:  # put the previous run back rather than losing it
                os.replace(os.path.join(old, "run"), final)
                shutil.rmtree(old, ignore_errors=True)
            raise
        if old:
            shutil.rmtree(old, ignore_errors=True)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return summary


# ─────────────────────────────────────────────────────────────────────────────
# draft
# ─────────────────────────────────────────────────────────────────────────────
def make_drafts(home, run_name):
    """Turn a run into editable '[mm:ss] text' drafts (one line per segment)."""
    from engine import clean_text, fuzzy_correct, load_corrections

    _, cfg = load_experiment(home, run_name)
    corr = cfg.get("corrections_file")
    mw, sw, keys = load_corrections(os.path.join(home, corr) if corr else None)
    out_dir = os.path.join(eval_dir(home), "drafts")
    os.makedirs(out_dir, exist_ok=True)
    for clip in load_manifest(home):
        path = os.path.join(eval_dir(home), "runs", run_name, f"{clip['id']}.json")
        with open(path, encoding="utf-8") as f:
            r = json.load(f)
        lines = [
            "# REVIEWED: no   <- change to 'yes' when this file is fully corrected",
            "# One line per speech segment. Fix words; keep the model's spelling style.",
        ]
        for seg in r["segments"]:
            text = fuzzy_correct(clean_text(seg["text"]), mw, sw, keys)
            lines.append(
                f"{_mmss(seg['start'])} {text or '<<MODEL SKIPPED — LISTEN>>'}"
            )
        with open(
            os.path.join(out_dir, f"{clip['id']}.txt"), "w", encoding="utf-8"
        ) as f:
            f.write("\n".join(lines) + "\n")
        print(f"  draft: {clip['id']}.txt ({len(lines)} lines)")


def make_silver(home, run_name, name):
    """Write silver references eval/silver/<name>/ from an arbiter model's run.

    Silver references are NOT ground truth: they let candidates be compared on
    the words where they disagree with each other, using a different model as
    the tie-breaker. They never mix with eval/refs/. Clips the arbiter failed on
    are skipped (an empty silver file would score every word as an insertion).
    """
    with open(
        os.path.join(eval_dir(home), "runs", run_name, "summary.json"), encoding="utf-8"
    ) as f:
        summary = json.load(f)
    if not summary.get("complete"):
        raise ValueError(f"run {run_name!r} is incomplete")
    model = summary["config"].get("model_id", "default model")
    refs = check_refs(f"silver/{name}")
    out_dir = os.path.join(eval_dir(home), refs)
    os.makedirs(out_dir, exist_ok=True)
    for clip in load_manifest(home):
        cid = clip["id"]
        target = os.path.join(out_dir, f"{cid}.txt")
        err = summary["clips"].get(cid, {}).get("error")
        if err:
            if os.path.exists(target):
                os.remove(target)  # never keep a stale silver ref for a failed clip
            print(f"  silver: {cid} SKIPPED (arbiter failed: {err})")
            continue
        with open(
            os.path.join(eval_dir(home), "runs", run_name, f"{cid}.json"),
            encoding="utf-8",
        ) as f:
            r = json.load(f)
        lines = [f"{SILVER_MARK}: run {run_name} ({model}); NOT human-reviewed"]
        lines += [
            f"{_mmss(x['start'])} {x['text']}" for x in r["segments"] if x["text"]
        ]
        with open(target, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"  silver: {cid}.txt ({len(lines) - 1} lines)")
    _write_json(os.path.join(out_dir, "SOURCE.json"),
                {"run": run_name, "model": model, "config": summary["config"],
                 "code_version": summary.get("code_version")})  # fmt: skip


# ─────────────────────────────────────────────────────────────────────────────
# score / compare
# ─────────────────────────────────────────────────────────────────────────────
def _hyp_text(home, run_name, clip_id):
    path = os.path.join(eval_dir(home), "runs", run_name, f"{clip_id}.txt")
    with open(path, encoding="utf-8") as f:
        return f.read()


def _ref_lines(home, clip_id, refs="refs"):
    path = os.path.join(eval_dir(home), check_refs(refs), f"{clip_id}.txt")
    lines = read_lines(path)
    if is_silver(refs):
        if not lines or not lines[0].startswith(SILVER_MARK):
            raise ValueError(
                f"{path}: not a silver reference (missing '{SILVER_MARK}')"
            )
        return [ln for ln in lines if not ln.lstrip().startswith("#")]
    if not any(_REVIEWED_RE.match(ln.strip()) for ln in lines):
        raise ValueError(f"{path}: not marked '{REVIEWED_MARK}' — finish reviewing it")
    if any("<<MODEL SKIPPED" in ln for ln in lines):
        raise ValueError(
            f"{path}: still contains un-reviewed '<<MODEL SKIPPED>>' lines"
        )
    return [ln for ln in lines if not ln.lstrip().startswith("#")]


def _refs_source(home, refs):
    path = os.path.join(eval_dir(home), check_refs(refs), "SOURCE.json")
    if not os.path.exists(path):
        return "unknown" if is_silver(refs) else "human-reviewed"
    with open(path, encoding="utf-8") as f:
        return json.load(f).get("run")


def _f1(p, r):
    if p is None or r is None or p + r == 0:
        return None
    return 2 * p * r / (p + r)


def score_run(home, run_name, refs="refs"):
    """Aggregate WER/CER/term metrics of a run over all referenced clips."""
    # A FROZEN measurement list, separate from the (editable) prompt glossary,
    # so changing the glossary never changes how runs are scored.
    # Term metrics need human spellings: an arbiter without the glossary prompt
    # cannot produce them, so they are disabled against silver references.
    terms = (
        [] if is_silver(refs) else load_terms(os.path.join(eval_dir(home), "terms.txt"))
    )
    with open(
        os.path.join(eval_dir(home), "runs", run_name, "summary.json"), encoding="utf-8"
    ) as f:
        summary = json.load(f)
    if not summary.get("complete"):
        raise ValueError(f"run {run_name!r} is incomplete — re-run it")
    tot = {
        m: {"n_ref": 0, "err": 0, "sub": 0, "del": 0, "ins": 0}
        for m in ("loose", "strict")
    }
    term_tot = {"ref_mentions": 0, "hyp_mentions": 0, "matched": 0}
    blocks, per_clip, infer_s = {"loose": [], "strict": []}, {}, 0.0
    for clip in load_manifest(home):
        cid = clip["id"]
        if not os.path.exists(os.path.join(eval_dir(home), refs, f"{cid}.txt")):
            continue
        ref_lines, hyp = _ref_lines(home, cid, refs), _hyp_text(home, run_name, cid)
        ref_text = " ".join(ref_lines)
        per_clip[cid] = {}
        for mode in ("loose", "strict"):
            s = metrics.score(ref_text, hyp, mode)
            per_clip[cid][f"wer_{mode}"] = round(s["wer"], 4)
            for k in ("n_ref", "sub", "del", "ins"):
                tot[mode][k] += s[k]
            tot[mode]["err"] += s["sub"] + s["del"] + s["ins"]
            blocks[mode].extend(metrics.ref_blocks(ref_lines, hyp, mode))
        ts = metrics.term_stats(ref_text, hyp, terms)
        for k in term_tot:
            term_tot[k] += ts[k]
        per_clip[cid]["terms"] = ts["per_term"]
        infer_s += summary["clips"][cid]["infer_s"]
    if not per_clip:
        raise SystemExit("no references found in eval/refs/ — correct the drafts first")
    rec = (
        term_tot["matched"] / term_tot["ref_mentions"]
        if term_tot["ref_mentions"]
        else None
    )
    prec = (
        term_tot["matched"] / term_tot["hyp_mentions"]
        if term_tot["hyp_mentions"]
        else None
    )
    res = {
        "run": run_name,
        "code_version": summary.get("code_version", "unknown"),
        "clips": sorted(per_clip),
        "wer_loose": tot["loose"]["err"] / tot["loose"]["n_ref"],
        "wer_strict": tot["strict"]["err"] / tot["strict"]["n_ref"],
        "sub_del_ins_loose": [tot["loose"][k] for k in ("sub", "del", "ins")],
        "n_ref_words": tot["loose"]["n_ref"],
        "term_recall": rec,
        "term_precision": prec,
        "term_f1": _f1(prec, rec),
        "term_mentions": term_tot,
        "infer_s": infer_s,
        "per_clip": per_clip,
        "_blocks": blocks,
    }
    return res


def compare(home, run_a, run_b, seed=0, refs="refs"):
    """A/B two runs with a paired block bootstrap and the pre-registered rule."""
    a, b = score_run(home, run_a, refs), score_run(home, run_b, refs)
    if a["clips"] != b["clips"]:
        raise SystemExit(f"runs cover different clips: {a['clips']} vs {b['clips']}")
    boot = {m: metrics.paired_bootstrap(a["_blocks"][m], b["_blocks"][m], seed=seed)
            for m in ("loose", "strict")}  # fmt: skip
    hi = boot["loose"]["ci95"][1]
    f1a, f1b = a["term_f1"] or 0.0, b["term_f1"] or 0.0
    # Lines within a clip share speaker/acoustics, so the line-level CI is
    # optimistic. Also require the gain not to come from a single clip: the
    # candidate may be worse on at most a quarter of the clips.
    per_clip = {
        c: round(b["per_clip"][c]["wer_loose"] - a["per_clip"][c]["wer_loose"], 4)
        for c in a["clips"]
    }
    n_worse = sum(1 for d in per_clip.values() if d > 0)
    checks = {
        "wer_significantly_better": hi < 0 and n_worse <= len(per_clip) // 4,
        "wer_noninferior": hi < NONINFERIOR_MARGIN,
        "term_f1_gain": (not is_silver(refs)) and (f1b - f1a) >= TERM_F1_GAIN,
        "speed_ok": b["infer_s"] <= MAX_SLOWDOWN * a["infer_s"],
    }
    passed = checks["speed_ok"] and (
        checks["wer_significantly_better"]
        or (checks["wer_noninferior"] and checks["term_f1_gain"])
    )
    strip = lambda r: {
        k: v for k, v in r.items() if not k.startswith("_")
    }  # noqa: E731
    return {
        "pass": bool(passed),
        "score": round(1.0 - b["wer_loose"], 4),
        "baseline": strip(a),
        "candidate": strip(b),
        "bootstrap": boot,
        "refs": refs,
        "refs_source": _refs_source(home, refs),
        "per_clip_delta_wer_loose": per_clip,
        "checks": checks,
        "dirty_code": [
            r["run"] for r in (a, b) if "dirty" in r.get("code_version", "")
        ],
        "rule": "speed_ok and (wer_significantly_better or "
        "(wer_noninferior and term_f1_gain)); wer_significantly_better = "
        "CI95_hi < 0 and worse on <= 1/4 of clips",
    }


# ─────────────────────────────────────────────────────────────────────────────
# select — greedy forward selection
# ─────────────────────────────────────────────────────────────────────────────
_CONFIG_KEYS = (
    "prompt_file",
    "glossary_file",
    "corrections_file",
    "model_id",
    "no_prompt",
)


def _read_cfg(home, name):
    with open(os.path.join(home, "experiments", f"{name}.json"), encoding="utf-8") as f:
        return json.load(f)


def config_delta(base, cand):
    """What a candidate config changes relative to the baseline config."""
    delta = {k: cand.get(k) for k in _CONFIG_KEYS if cand.get(k) != base.get(k)}
    bo, co = base.get("options") or {}, cand.get("options") or {}
    opts = {k: v for k, v in co.items() if bo.get(k) != v}
    if opts:
        delta["options"] = opts
    return delta


def apply_delta(cfg, delta):
    out = {k: v for k, v in cfg.items() if k != "description"}
    out.update({k: v for k, v in delta.items() if k != "options"})
    out["options"] = {**(cfg.get("options") or {}), **(delta.get("options") or {})}
    return out


def select(home, baseline, candidates, refs=("refs",), log_path=None, dry_run=False):
    """Greedy forward selection: add each candidate's change to the current
    best config; keep it only if compare() passes against EVERY reference set
    in `refs` (e.g. two differently-configured arbiters). Returns the decisions.

    The baseline is run fresh first, and each step's combined config is written
    to experiments/sel-<k>-<cand>.json and run right after the previous best, so
    timings are comparable and every decision is reproducible and logged.
    """
    refs = [check_refs(r) for r in ([refs] if isinstance(refs, str) else refs)]
    base_cfg = _read_cfg(home, baseline)
    best_name, best_cfg, decisions = baseline, base_cfg, []
    if not dry_run:
        run(home, baseline)
    for k, cand in enumerate(candidates, 1):
        delta = config_delta(base_cfg, _read_cfg(home, cand))
        if not delta:
            decisions.append({"candidate": cand, "skipped": "no change vs baseline"})
            continue
        name = f"sel-{k:02d}-{cand}"
        cfg = apply_delta(best_cfg, delta)
        cfg["description"] = f"greedy step {k}: {best_name} + {cand}"
        _write_json(os.path.join(home, "experiments", f"{name}.json"), cfg)
        if dry_run:
            decisions.append({"candidate": cand, "config": name, "delta": delta})
            continue
        run(home, name)
        results = {r: compare(home, best_name, name, refs=r) for r in refs}
        for c in results.values():
            print_comparison(c)
        passed = all(c["pass"] for c in results.values())
        d = {"candidate": cand, "config": name, "vs": best_name, "pass": passed,
             "per_refs": {r: {"pass": c["pass"],
                              "delta_wer_loose": c["bootstrap"]["loose"]["delta"],
                              "ci95": c["bootstrap"]["loose"]["ci95"],
                              "checks": c["checks"],
                              "per_clip": c["per_clip_delta_wer_loose"],
                              "infer_s": [c["baseline"]["infer_s"], c["candidate"]["infer_s"]]}
                          for r, c in results.items()}}  # fmt: skip
        decisions.append(d)
        if log_path:
            _write_json(os.path.join(log_path, f"iteration-{k:04d}.json"),
                        {"decision": d, "comparisons": results})  # fmt: skip
        if passed:
            best_name, best_cfg = name, cfg
    summary = {"baseline": baseline, "best": best_name, "best_config": best_cfg,
               "refs": refs, "decisions": decisions}  # fmt: skip
    if log_path:
        _write_json(os.path.join(log_path, "selection.json"), summary)
    return summary


def _fmt_pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def print_comparison(c):
    a, b, bl = c["baseline"], c["candidate"], c["bootstrap"]["loose"]
    kind = (
        f" vs {c['refs']} (from {c.get('refs_source')})" if is_silver(c["refs"]) else ""
    )
    print(f"\n  {a['run']}  →  {b['run']}   ({b['n_ref_words']} ref words{kind})")
    print(f"  WER loose : {_fmt_pct(a['wer_loose'])} → {_fmt_pct(b['wer_loose'])}"
          f"   Δ {100 * bl['delta']:+.2f} pt  95% CI [{100 * bl['ci95'][0]:+.2f}, "
          f"{100 * bl['ci95'][1]:+.2f}]")  # fmt: skip
    print(f"  WER strict: {_fmt_pct(a['wer_strict'])} → {_fmt_pct(b['wer_strict'])}")
    print(f"  S/D/I     : {a['sub_del_ins_loose']} → {b['sub_del_ins_loose']}")
    print(f"  Term F1   : {_fmt_pct(a['term_f1'])} → {_fmt_pct(b['term_f1'])}"
          f"  (recall {_fmt_pct(a['term_recall'])} → {_fmt_pct(b['term_recall'])})")  # fmt: skip
    print(f"  Infer time: {a['infer_s']:.0f}s → {b['infer_s']:.0f}s")
    deltas = ", ".join(
        f"{k} {100 * v:+.1f}" for k, v in c["per_clip_delta_wer_loose"].items()
    )
    print(f"  Per clip  : {deltas} pt")
    if c["dirty_code"]:
        print(f"  WARNING   : produced by uncommitted code: {c['dirty_code']}")
    print(f"  Verdict   : {'KEEP' if c['pass'] else 'REJECT'}  {c['checks']}\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--home", default=DEFAULT_HOME, help="private data dir")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("clips")
    p = sub.add_parser("run")
    p.add_argument("name")
    p = sub.add_parser("draft")
    p.add_argument("run_name")
    p = sub.add_parser("select")
    p.add_argument("baseline")
    p.add_argument("candidates", nargs="+", help="experiment names, in order")
    p.add_argument("--refs", action="append", default=None,
                   help="reference set (repeatable; must pass ALL): refs | silver/<name>")  # fmt: skip
    p.add_argument("--log-dir", help="write per-iteration JSON + selection.json here")
    p = sub.add_parser("silver")
    p.add_argument("run_name")
    p.add_argument("name", help="silver set name → eval/silver/<name>/")
    p = sub.add_parser("score")
    p.add_argument("run_name")
    p.add_argument("--refs", default="refs", type=check_refs)
    p = sub.add_parser("compare")
    p.add_argument("run_a")
    p.add_argument("run_b")
    p.add_argument("--json-out", help="write the evaluation JSON here")
    p.add_argument("--refs", default="refs", type=check_refs)
    args = ap.parse_args(argv)

    if args.cmd == "clips":
        make_clips(args.home)
    elif args.cmd == "run":
        run(args.home, args.name)
    elif args.cmd == "draft":
        make_drafts(args.home, args.run_name)
    elif args.cmd == "select":
        res = select(args.home, args.baseline, args.candidates,
                     args.refs or ["refs"], args.log_dir)  # fmt: skip
        print(f"\n  best: {res['best']}  options={res['best_config'].get('options')}")
        for d in res["decisions"]:
            verdict = d.get("skipped") or ("KEEP" if d["pass"] else "reject")
            print(f"    {d['candidate']:22s} {verdict}")
    elif args.cmd == "silver":
        make_silver(args.home, args.run_name, args.name)
    elif args.cmd == "score":
        r = score_run(args.home, args.run_name, args.refs)
        print(
            json.dumps({k: v for k, v in r.items() if not k.startswith("_")}, indent=2)
        )
    elif args.cmd == "compare":
        c = compare(args.home, args.run_a, args.run_b, refs=args.refs)
        print_comparison(c)
        if args.json_out:
            _write_json(args.json_out, c)


if __name__ == "__main__":
    main()
