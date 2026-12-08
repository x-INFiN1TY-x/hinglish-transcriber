"""Tests for evaluation/harness.py scoring + decision logic (no model)."""

import json
import os

import pytest

from evaluation import harness as h

REF = [
    f"[00:{i:02d}] Kubernetes cluster mein memory leak hai line {i}" for i in range(40)
]


def _home(tmp_path, runs):
    """Build a fake private data dir with one clip, refs, and given runs."""
    ev = tmp_path / "eval"
    (ev / "refs").mkdir(parents=True)
    (ev / "manifest.json").write_text(json.dumps([{"id": "c1"}]), encoding="utf-8")
    (ev / "refs" / "c1.txt").write_text(
        "# REVIEWED: yes\n" + "\n".join(REF) + "\n", encoding="utf-8"
    )
    (ev / "terms.txt").write_text(
        "# terms\nKubernetes cluster\nmemory leak\n", encoding="utf-8"
    )
    for name, (lines, infer_s) in runs.items():
        d = ev / "runs" / name
        d.mkdir(parents=True)
        (d / "c1.txt").write_text(" ".join(lines), encoding="utf-8")
        (d / "summary.json").write_text(
            json.dumps({"complete": True, "clips": {"c1": {"infer_s": infer_s}}}),
            encoding="utf-8",
        )
    return str(tmp_path)


def _bad(lines, every=1):
    """Corrupt 'memory leak' → 'memory leek' on every n-th line."""
    return [
        ln.replace("leak", "leek") if i % every == 0 else ln
        for i, ln in enumerate(lines)
    ]


def test_load_terms_skips_comments_and_blanks(tmp_path):
    p = tmp_path / "g.txt"
    p.write_text("# header\nAPI\n\n load balancer  # inline\n", encoding="utf-8")
    assert h.load_terms(str(p)) == ["API", "load balancer"]
    assert h.load_terms(str(tmp_path / "missing.txt")) == []


def test_snap_to_silence_picks_nearest_gap_midpoint():
    gaps = [(0.0, 1.0), (10.0, 12.0), (30.0, 31.0)]
    assert h._snap_to_silence(gaps, 13.0) == 11.0
    assert h._snap_to_silence([], 13.0) == 13.0


def test_score_run_counts_errors_and_terms(tmp_path):
    home = _home(tmp_path, {"a": (_bad(REF, every=2), 10.0)})
    r = h.score_run(home, "a")
    assert r["sub_del_ins_loose"] == [20, 0, 0]
    assert r["term_recall"] == pytest.approx(60 / 80)


def test_compare_keeps_clear_improvement(tmp_path):
    home = _home(tmp_path, {"a": (_bad(REF), 10.0), "b": (REF, 12.0)})
    c = h.compare(home, "a", "b")
    assert c["pass"] and c["checks"]["wer_significantly_better"]
    assert c["score"] == 1.0


def test_compare_rejects_no_change(tmp_path):
    home = _home(tmp_path, {"a": (REF, 10.0), "b": (REF, 10.0)})
    assert not h.compare(home, "a", "b")["pass"]


def test_compare_rejects_too_slow(tmp_path):
    home = _home(tmp_path, {"a": (_bad(REF), 10.0), "b": (REF, 25.0)})
    c = h.compare(home, "a", "b")
    assert not c["pass"] and not c["checks"]["speed_ok"]


def test_unreviewed_reference_is_refused(tmp_path):
    home = _home(tmp_path, {"a": (REF, 1.0)})
    with open(f"{home}/eval/refs/c1.txt", "a", encoding="utf-8") as f:
        f.write("[01:00] <<MODEL SKIPPED — LISTEN>>\n")
    with pytest.raises(ValueError, match="un-reviewed"):
        h.score_run(home, "a")


def test_reference_without_review_mark_is_refused(tmp_path):
    home = _home(tmp_path, {"a": (REF, 1.0)})
    with open(f"{home}/eval/refs/c1.txt", "w", encoding="utf-8") as f:
        f.write("# REVIEWED: no\n" + "\n".join(REF))
    with pytest.raises(ValueError, match="not marked"):
        h.score_run(home, "a")


def test_review_mark_tolerates_trailing_text(tmp_path):
    home = _home(tmp_path, {"a": (REF, 1.0)})
    with open(f"{home}/eval/refs/c1.txt", "w", encoding="utf-8") as f:
        f.write("# REVIEWED: yes   <- change to 'yes' when done\n" + "\n".join(REF))
    assert h.score_run(home, "a")["wer_loose"] == 0


def test_incomplete_run_is_refused(tmp_path):
    home = _home(tmp_path, {"a": (REF, 1.0)})
    (tmp_path / "eval" / "runs" / "a" / "summary.json").write_text(
        '{"clips": {}}', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="incomplete"):
        h.score_run(home, "a")


def _multi_clip_home(tmp_path, n_clips, bad_a, bad_b):
    """n clips; bad_x = set of clip indices where run x has errors."""
    ev = tmp_path / "eval"
    (ev / "refs").mkdir(parents=True)
    (ev / "terms.txt").write_text("", encoding="utf-8")
    ids = [f"c{i}" for i in range(n_clips)]
    (ev / "manifest.json").write_text(
        json.dumps([{"id": c} for c in ids]), encoding="utf-8"
    )
    for c in ids:
        (ev / "refs" / f"{c}.txt").write_text(
            "# REVIEWED: yes\n" + "\n".join(REF), encoding="utf-8"
        )
    for run, bad in (("a", bad_a), ("b", bad_b)):
        d = ev / "runs" / run
        d.mkdir(parents=True)
        for i, c in enumerate(ids):
            (d / f"{c}.txt").write_text(
                " ".join(_bad(REF) if i in bad else REF), encoding="utf-8"
            )
        clips = {c: {"infer_s": 1.0} for c in ids}
        (d / "summary.json").write_text(
            json.dumps({"complete": True, "clips": clips}), encoding="utf-8"
        )
    return str(tmp_path)


def test_gain_concentrated_in_one_clip_is_not_significant(tmp_path):
    # 1st: b fixes clip 0 and changes nothing else → consistent gain.
    # 2nd: b fixes clips 0,3 but breaks 1,2 → worse on 2 of 4 clips → not significant.
    home = _multi_clip_home(tmp_path, 4, bad_a={0}, bad_b=set())
    assert h.compare(home, "a", "b")["checks"]["wer_significantly_better"]
    home2 = _multi_clip_home(tmp_path / "x", 4, bad_a={0, 3}, bad_b={1, 2})
    c = h.compare(home2, "a", "b")
    assert not c["checks"]["wer_significantly_better"]
    assert c["per_clip_delta_wer_loose"]["c1"] > 0


class _FakeEngine:
    """Engine stand-in for harness.run(): clip 'boom' raises mid-run."""

    calls = []

    def __init__(self, **kw):
        self.prompt = kw.get("prompt") or "default prompt"

    def load(self):
        pass

    def transcribe(self, path, output=None, output_formats=None):
        import engine

        name = os.path.basename(path)
        if name.startswith("empty"):
            raise engine.EmptyTranscriptError("nothing decoded")
        if name.startswith("boom"):
            raise RuntimeError("crash")
        with open(output, "w", encoding="utf-8") as f:
            f.write("hello")
        return {"text": "hello", "segments": [{"start": 0.0, "end": 1.0, "text": "hello"}], "n_segments": 1,
                "audio_dur": 1.0, "timing": {"infer": 0.1}}  # fmt: skip


def _run_home(tmp_path, clip_ids):
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "x.json").write_text(
        '{"options": {}}', encoding="utf-8"
    )
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "manifest.json").write_text(
        json.dumps([{"id": c} for c in clip_ids]), encoding="utf-8"
    )
    return str(tmp_path)


def test_run_records_empty_transcript_and_completes(tmp_path, monkeypatch):
    import engine

    monkeypatch.setattr(engine, "TranscriberEngine", _FakeEngine)
    home = _run_home(tmp_path, ["ok1", "empty2"])
    s = h.run(home, "x")
    assert s["complete"] and s["prompt"] == "default prompt"
    assert s["clips"]["empty2"]["error"] == "nothing decoded"
    run_dir = tmp_path / "eval" / "runs" / "x"
    assert (run_dir / "empty2.txt").read_text(encoding="utf-8").strip() == ""


def test_crashed_run_leaves_previous_results_intact(tmp_path, monkeypatch):
    import engine

    monkeypatch.setattr(engine, "TranscriberEngine", _FakeEngine)
    home = _run_home(tmp_path, ["ok1"])
    h.run(home, "x")
    (tmp_path / "eval" / "manifest.json").write_text(
        json.dumps([{"id": "ok1"}, {"id": "boom"}]), encoding="utf-8"
    )
    with pytest.raises(RuntimeError):
        h.run(home, "x")
    runs = tmp_path / "eval" / "runs"
    assert json.loads((runs / "x" / "summary.json").read_text(encoding="utf-8"))[
        "complete"
    ]
    assert sorted(p.name for p in runs.iterdir()) == ["x"]  # temp dirs cleaned up


def test_failed_final_swap_restores_previous_run(tmp_path, monkeypatch):
    import engine

    monkeypatch.setattr(engine, "TranscriberEngine", _FakeEngine)
    home = _run_home(tmp_path, ["ok1"])
    h.run(home, "x")
    real_replace, calls = os.replace, []

    def flaky_replace(src, dst):
        calls.append((src, dst))
        if len(calls) == 2:  # the tmp → final swap
            raise OSError("disk full")
        return real_replace(src, dst)

    monkeypatch.setattr(h.os, "replace", flaky_replace)
    with pytest.raises(OSError):
        h.run(home, "x")
    runs = tmp_path / "eval" / "runs"
    assert json.loads((runs / "x" / "summary.json").read_text(encoding="utf-8"))[
        "complete"
    ]
    assert sorted(p.name for p in runs.iterdir()) == ["x"]


def test_silver_refs_are_separate_and_marked(tmp_path, monkeypatch):
    import engine

    monkeypatch.setattr(engine, "TranscriberEngine", _FakeEngine)
    home = _run_home(tmp_path, ["ok1"])
    (tmp_path / "experiments" / "arb.json").write_text(
        '{"model_id": "other/model", "no_prompt": true, "options": {}}',
        encoding="utf-8",
    )
    kwargs, _ = h.load_experiment(home, "arb")
    assert kwargs["model_id"] == "other/model" and kwargs["prompt"] == ""
    h.run(home, "arb")
    run_json = tmp_path / "eval" / "runs" / "arb" / "ok1.json"
    r = json.loads(run_json.read_text(encoding="utf-8"))
    r["segments"] = [{"start": 0.0, "end": 1.0, "text": "hello"}]
    run_json.write_text(json.dumps(r), encoding="utf-8")
    h.make_silver(home, "arb", "a")
    silver = (tmp_path / "eval" / "silver" / "a" / "ok1.txt").read_text(
        encoding="utf-8"
    )
    assert silver.startswith("# SILVER") and "NOT human-reviewed" in silver
    assert (
        json.loads(
            (tmp_path / "eval" / "silver" / "a" / "SOURCE.json").read_text(
                encoding="utf-8"
            )
        )["run"]
        == "arb"
    )
    assert not (tmp_path / "eval" / "refs").exists()  # never mixed with human refs
    r = h.score_run(home, "arb", refs="silver/a")
    assert r["wer_loose"] == 0 and r["term_f1"] is None  # terms disabled on silver
    with pytest.raises(SystemExit):  # no human refs exist
        h.score_run(home, "arb")


def test_config_delta_and_apply():
    base = {"prompt_file": "p.txt", "options": {"seed": 0}}
    cand = {
        "prompt_file": "g.txt",
        "glossary_file": "gl.txt",
        "options": {"seed": 0, "num_beams": 5},
    }
    d = h.config_delta(base, cand)
    assert d == {
        "prompt_file": "g.txt",
        "glossary_file": "gl.txt",
        "options": {"num_beams": 5},
    }
    best = {"prompt_file": "p.txt", "options": {"language": "en"}, "description": "x"}
    merged = h.apply_delta(best, d)
    assert merged["options"] == {"language": "en", "num_beams": 5}
    assert merged["glossary_file"] == "gl.txt" and "description" not in merged


def test_select_dry_run_stacks_deltas(tmp_path):
    ex = tmp_path / "experiments"
    ex.mkdir()
    (ex / "base.json").write_text(
        '{"prompt_file": "p.txt", "options": {}}', encoding="utf-8"
    )
    (ex / "a.json").write_text(
        '{"prompt_file": "p.txt", "options": {"language": "en"}}', encoding="utf-8"
    )
    (ex / "same.json").write_text(
        '{"prompt_file": "p.txt", "options": {}}', encoding="utf-8"
    )
    res = h.select(str(tmp_path), "base", ["a", "same"], dry_run=True)
    assert res["decisions"][0]["delta"] == {"options": {"language": "en"}}
    assert res["decisions"][1]["skipped"]
    cfg = json.loads((ex / "sel-01-a.json").read_text(encoding="utf-8"))
    assert (
        cfg["options"] == {"language": "en"} and "greedy step 1" in cfg["description"]
    )


@pytest.mark.parametrize("bad", ["silver", "silver/../refs", "gold", "silver/a/b"])
def test_check_refs_rejects_bad_specs(bad):
    with pytest.raises(ValueError):
        h.check_refs(bad)


def test_failed_arbiter_clip_is_skipped_and_stale_silver_removed(tmp_path, monkeypatch):
    import engine

    monkeypatch.setattr(engine, "TranscriberEngine", _FakeEngine)
    home = _run_home(tmp_path, ["ok1", "empty2"])
    stale = tmp_path / "eval" / "silver" / "a" / "empty2.txt"
    stale.parent.mkdir(parents=True)
    stale.write_text("# SILVER: old\n[00:00] stale words\n", encoding="utf-8")
    h.run(home, "x")
    h.make_silver(home, "x", "a")
    assert not stale.exists()
    assert (tmp_path / "eval" / "silver" / "a" / "ok1.txt").exists()


def test_no_prompt_with_glossary_is_rejected(tmp_path):
    (tmp_path / "experiments").mkdir()
    (tmp_path / "g.txt").write_text("term\n", encoding="utf-8")
    (tmp_path / "experiments" / "x.json").write_text(
        '{"no_prompt": true, "glossary_file": "g.txt", "options": {}}', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        h.load_experiment(str(tmp_path), "x")


def test_select_keeps_only_if_every_reference_set_passes(tmp_path, monkeypatch):
    ex = tmp_path / "experiments"
    ex.mkdir()
    (ex / "base.json").write_text('{"options": {}}', encoding="utf-8")
    (ex / "a.json").write_text('{"options": {"seed": 1}}', encoding="utf-8")
    (ex / "b.json").write_text('{"options": {"seed": 2}}', encoding="utf-8")
    runs = []
    monkeypatch.setattr(h, "run", lambda home, name: runs.append(name))
    verdicts = {("sel-01-a", "silver/x"): True, ("sel-01-a", "silver/y"): False,
                ("sel-02-b", "silver/x"): True, ("sel-02-b", "silver/y"): True}  # fmt: skip

    def fake_compare(home, a, b, refs="refs"):
        return {"pass": verdicts[(b, refs)], "bootstrap": {"loose": {"delta": 0, "ci95": [0, 0]}},
                "checks": {}, "per_clip_delta_wer_loose": {},
                "baseline": {"infer_s": 1, "run": a, "n_ref_words": 1},
                "candidate": {"infer_s": 1, "run": b}, "refs": refs}  # fmt: skip

    monkeypatch.setattr(h, "compare", fake_compare)
    monkeypatch.setattr(h, "print_comparison", lambda c: None)
    res = h.select(str(tmp_path), "base", ["a", "b"], refs=["silver/x", "silver/y"])
    assert runs[0] == "base"  # baseline re-run fresh first
    assert [d["pass"] for d in res["decisions"]] == [False, True]
    assert res["best"] == "sel-02-b"
    assert res["decisions"][1]["vs"] == "base"  # a was rejected, b compared to base


def test_config_delta_handles_missing_file_keys():
    assert h.config_delta({"corrections_file": "c.json"}, {}) == {
        "corrections_file": None
    }
