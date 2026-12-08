"""Tests for evaluation/metrics.py (pure; no model)."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from evaluation import metrics as m


# ── normalisation ─────────────────────────────────────────────────────────────
def test_normalize_strips_tags_punct_case_and_maps_numbers():
    text = "[01:23] Haan, so ONE thing — it's [?] 25% done!"
    assert m.normalize_tokens(text) == ["haan", "so", "1", "thing", "its", "25", "done"]


def test_normalize_splits_hyphens():
    assert m.normalize_tokens("end-to-end test") == ["end", "to", "end", "test"]


@pytest.mark.parametrize(
    "a,b",
    [
        ("nahin", "nahi"),
        ("achchha", "acha"),
        ("zaroorat", "jarurat"),
        ("mein", "men"),
        ("wala", "vala"),
        ("zyaada", "zyada"),
        ("hain", "hai"),
    ],
)
def test_loose_folds_romanization_variants(a, b):
    assert m.normalize_tokens(a, "loose") == m.normalize_tokens(b, "loose")


@pytest.mark.parametrize("a,b", [("then", "the"), ("in", "i"), ("on", "o")])
def test_loose_does_not_merge_distinct_english_words(a, b):
    assert m.normalize_tokens(a, "loose") != m.normalize_tokens(b, "loose")


def test_normalize_rejects_unknown_mode():
    with pytest.raises(ValueError):
        m.normalize_tokens("x", "fuzzy")


# ── WER / alignment ───────────────────────────────────────────────────────────
def test_score_perfect():
    r = m.score("toh basically deploy kiya", "Toh, basically deploy kiya.")
    assert r["wer"] == 0.0 and r["n_ref"] == 4


def test_score_counts_sub_del_ins():
    r = m.score("a b c d", "a x c d e", mode="strict")
    assert (r["sub"], r["del"], r["ins"]) == (1, 0, 1)
    assert r["wer"] == pytest.approx(2 / 4)
    r = m.score("a b c d", "a d", mode="strict")
    assert r["del"] == 2 and r["wer"] == pytest.approx(0.5)


def test_score_loose_forgives_spelling_only():
    ref, hyp = "nahin yaar achchha hai", "nahi yaar acha hain"
    assert m.score(ref, hyp, "strict")["wer"] > 0
    assert m.score(ref, hyp, "loose")["wer"] == 0


def test_score_empty_reference():
    assert m.score("", "")["wer"] == 0.0
    assert m.score("", "hello")["wer"] == 1.0


def test_align_errors_total_matches_edit_distance():
    ref, hyp = list("abcdef"), list("axcdzzf")
    errs, s, d, i = m.align_errors(ref, hyp)
    assert errs.sum() == s + d + i == 3
    assert len(errs) == len(ref)


@given(
    st.lists(st.sampled_from(list("abcde")), max_size=30),
    st.lists(st.sampled_from(list("abcde")), max_size=30),
)
def test_align_errors_property(ref, hyp):
    errs, s, d, i = m.align_errors(ref, hyp)
    assert len(ref) - d + i == len(hyp)  # alignment is consistent
    if ref:  # with an empty reference there is no word to charge errors to
        assert errs.sum() == s + d + i


# ── blocks + bootstrap ────────────────────────────────────────────────────────
def test_ref_blocks_partition_errors_by_line():
    lines = ["[00:00] a b c", "", "[00:05] d e"]
    blocks = m.ref_blocks(lines, "a b x d e f", mode="strict")
    assert blocks == [(1, 3), (1, 2)]  # sub in line 1, trailing insert in line 2


def test_paired_bootstrap_detects_clear_improvement():
    a = [(5, 20)] * 60
    b = [(1, 20)] * 60
    r = m.paired_bootstrap(a, b, n_resamples=2000)
    assert r["delta"] == pytest.approx(-0.2)
    assert r["ci95"][1] < 0 and r["p_not_better"] == 0.0


def test_paired_bootstrap_no_difference_is_not_significant():
    a = [(i % 4, 20) for i in range(80)]
    r = m.paired_bootstrap(a, list(a), n_resamples=2000)
    assert r["delta"] == 0 and r["p_not_better"] == 1.0


def test_paired_bootstrap_rejects_mismatched_blocks():
    with pytest.raises(ValueError):
        m.paired_bootstrap([(1, 10)], [(1, 11)])
    with pytest.raises(ValueError):
        m.paired_bootstrap([], [])


# ── glossary term stats ───────────────────────────────────────────────────────
def test_term_stats_recall_and_precision():
    ref = "load balancer mein memory leak hai, load balancer dekho"
    hyp = "load balancer mein memory leek hai, load balancer dekho API"
    r = m.term_stats(ref, hyp, ["load balancer", "memory leak", "API"])
    assert r["ref_mentions"] == 3 and r["matched"] == 2
    assert r["recall"] == pytest.approx(2 / 3)
    assert r["precision"] == pytest.approx(2 / 3)  # API never said → leakage
    assert r["per_term"]["API"] == {"ref": 0, "hyp": 1}


def test_term_stats_no_mentions():
    r = m.term_stats("hello", "hello", ["API"])
    assert r["recall"] is None and r["precision"] is None


# ── review fixes ──────────────────────────────────────────────────────────────
@pytest.mark.parametrize("a,b", [("100", "10"), ("1000", "10"), ("11", "1")])
def test_loose_keeps_numbers_distinct(a, b):
    assert m.normalize_tokens(a, "loose") != m.normalize_tokens(b, "loose")


def test_devanagari_vowel_signs_survive():
    assert m.normalize_tokens("नहीं है") == ["नहीं", "है"]
    assert m.normalize_tokens("है") != m.normalize_tokens("हो")


def test_ref_blocks_silent_reference_counts_insertions():
    assert m.ref_blocks(["[00:00]", ""], "thanks for watching") == [(3, 0)]
    r = m.paired_bootstrap([(0, 0)], [(3, 0)], n_resamples=10)
    assert r["delta"] == 3.0  # finite, no division by zero


def test_devanagari_danda_is_punctuation():
    assert m.normalize_tokens("है।") == m.normalize_tokens("है") == ["है"]
