"""
evaluation/metrics.py — accuracy metrics for Hinglish ASR (pure, model-free).

Provides:
  * normalize_tokens()  — text → comparable word tokens ("strict" or "loose")
  * align_errors()      — per-reference-word error counts via Levenshtein alignment
  * score()             — WER / CER / S-D-I breakdown for one (ref, hyp) pair
  * term_stats()        — glossary-term recall / precision (count based)
  * paired_bootstrap()  — significance of a WER difference between two systems

Why two normalisations?  Hinglish has no standard romanisation: "nahin"/"nahi",
"achchha"/"acha", "mein"/"men" are the *same word*. A decoding change (e.g. a
new prompt) can shift spelling style without changing what was recognised, which
would swamp strict WER. "loose" folds common romanisation variants on BOTH sides
so the metric tracks recognition, not spelling. "strict" is reported alongside.
"""

import re

import numpy as np
from rapidfuzz.distance import Levenshtein

# Tags such as "[01:23]", "[?]", "[inaudible]" are annotations, never words.
_TAG = re.compile(r"\[[^\]]*\]")
_APOSTROPHES = re.compile(r"['’‘`]")
# Keep Devanagari vowel signs/viramas (category Mn/Mc, so not \w): stripping
# them would turn "नहीं" into "नह" and merge है/हो/ही.
_NON_WORD = re.compile(r"[^\w\s\u0900-\u0963\u0966-\u097F]", re.UNICODE)  # not ।॥

# English number words → digits, so "one" and "1" compare equal (the model
# emits both). Hindi numerals are left alone (rare, and ambiguous with words).
_NUM_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
    "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18",
    "nineteen": "19", "twenty": "20", "thirty": "30", "forty": "40",
    "fifty": "50", "hundred": "100", "thousand": "1000",
}  # fmt: skip

_REPEAT = re.compile(r"([a-z])\1+")  # letters only: "100" must not become "10"

# Hindi words whose final nasal is written inconsistently (nahin/nahi). An
# explicit map — a generic "drop final n" rule would wrongly merge English
# pairs like then/the and in/I. Keys are in already-folded form.
_NASAL_VARIANTS = {
    "nahin": "nahi", "hain": "hai", "men": "me", "main": "mai", "hun": "hu",
    "kahin": "kahi", "yahan": "yaha", "vahan": "vaha", "jahan": "jaha",
    "kyon": "kyu", "kyun": "kyu", "tumhen": "tumhe", "unhen": "unhe",
    "inhen": "inhe", "hamen": "hame", "humen": "hame", "usmen": "usme",
    "ismen": "isme", "jismen": "jisme", "inmen": "inme", "unmen": "unme",
    "kabhin": "kabhi", "abhin": "abhi",
}  # fmt: skip


def fold_romanization(tok):
    """Collapse common Hinglish romanisation variants to one key.

    nahin/nahi → nahi · achchha/acha → acha · zaroorat/jarurat → jarurat ·
    mein/men → me · wala/vala → vala. Applied to BOTH ref and hyp, so English
    words are folded consistently too (both sides change identically). This is a
    deliberately lenient view; the "strict" metric is always reported alongside.
    """
    if any(ch.isdigit() for ch in tok):
        return tok  # numbers are compared exactly
    t = tok.replace("ee", "i").replace("oo", "u")
    t = t.replace("w", "v").replace("z", "j").replace("ph", "f").replace("q", "k")
    t = t.replace("ei", "e")
    t = _REPEAT.sub(r"\1", t)  # aa→a, ss→s, chh→ch
    t = t.replace("chch", "ch")  # achchha → (collapse) achcha → acha
    return _NASAL_VARIANTS.get(t, t)


def normalize_tokens(text, mode="strict"):
    """Lower-case, drop tags/punctuation, map number words; optionally fold."""
    if mode not in ("strict", "loose"):
        raise ValueError(f"unknown normalisation mode: {mode!r}")
    text = _TAG.sub(" ", text.lower())
    text = _APOSTROPHES.sub("", text)
    text = _NON_WORD.sub(" ", text).replace("_", " ")
    toks = [_NUM_WORDS.get(t, t) for t in text.split()]
    if mode == "loose":
        toks = [fold_romanization(t) for t in toks]
    return toks


def align_errors(ref_toks, hyp_toks):
    """Return (per_ref_word_errors[np.int64], S, D, I).

    Substitutions/deletions are charged to the reference word they affect;
    an insertion is charged to the reference word it precedes (or the last
    word, if appended). With an empty reference the per-word array is empty
    (nothing to charge); the S/D/I counts are still exact. This lets errors be grouped into reference blocks for a
    paired bootstrap without re-aligning.
    """
    n = len(ref_toks)
    errs = np.zeros(max(n, 1), dtype=np.int64)
    s = d = i = 0
    for op in Levenshtein.editops(ref_toks, hyp_toks):
        if op.tag == "replace":
            s += 1
            errs[op.src_pos] += 1
        elif op.tag == "delete":
            d += 1
            errs[op.src_pos] += 1
        else:  # insert
            i += 1
            errs[min(op.src_pos, max(n - 1, 0))] += 1
    return errs[:n] if n else errs[:0], s, d, i


def score(ref_text, hyp_text, mode="loose"):
    """WER/CER and S/D/I for a single reference/hypothesis pair."""
    ref, hyp = normalize_tokens(ref_text, mode), normalize_tokens(hyp_text, mode)
    _, s, d, i = align_errors(ref, hyp)
    n = len(ref)
    ref_c, hyp_c = " ".join(ref), " ".join(hyp)
    return {
        "n_ref": n,
        "n_hyp": len(hyp),
        "sub": s,
        "del": d,
        "ins": i,
        "wer": (s + d + i) / n if n else float(len(hyp) > 0),
        "cer": Levenshtein.distance(ref_c, hyp_c) / len(ref_c) if ref_c else 0.0,
    }


def _count_seq(toks, seq):
    """Non-overlapping occurrences of token sequence `seq` in `toks`."""
    k, count, j = len(seq), 0, 0
    if not k:
        return 0
    while j <= len(toks) - k:
        if toks[j : j + k] == seq:
            count += 1
            j += k
        else:
            j += 1
    return count


def term_stats(ref_text, hyp_text, terms):
    """Glossary-term recall/precision (counts, strict normalisation).

    For each term: matched = min(count_in_hyp, count_in_ref). Recall shows
    whether real mentions are recognised; precision exposes prompt "leakage"
    (the model hallucinating glossary words that were never said).
    """
    ref = normalize_tokens(ref_text, "strict")
    hyp = normalize_tokens(hyp_text, "strict")
    per_term, n_ref, n_hyp, matched = {}, 0, 0, 0
    for term in terms:
        seq = normalize_tokens(term, "strict")
        r, h = _count_seq(ref, seq), _count_seq(hyp, seq)
        if r or h:
            per_term[term] = {"ref": r, "hyp": h}
        n_ref, n_hyp, matched = n_ref + r, n_hyp + h, matched + min(r, h)
    recall = matched / n_ref if n_ref else None
    precision = matched / n_hyp if n_hyp else None
    return {
        "ref_mentions": n_ref,
        "hyp_mentions": n_hyp,
        "matched": matched,
        "recall": recall,
        "precision": precision,
        "per_term": per_term,
    }


def ref_blocks(ref_lines, hyp_text, mode="loose"):
    """Score a hypothesis against a multi-line reference, grouping errors by line.

    Returns a list of (errors, n_ref_words) per non-empty reference line. Lines
    (≈ one VAD segment, 5–28 s) are the resampling unit for the bootstrap.
    """
    line_toks = [normalize_tokens(line, mode) for line in ref_lines]
    line_toks = [t for t in line_toks if t]
    hyp = normalize_tokens(hyp_text, mode)
    if not line_toks:  # silent clip: every hypothesis word is an insertion
        return [(len(hyp), 0)]
    ref = [tok for toks in line_toks for tok in toks]
    errs, *_ = align_errors(ref, hyp)
    blocks, pos = [], 0
    for toks in line_toks:
        blocks.append((int(errs[pos : pos + len(toks)].sum()), len(toks)))
        pos += len(toks)
    return blocks


def paired_bootstrap(blocks_a, blocks_b, n_resamples=10000, seed=0):
    """Paired block bootstrap of ΔWER = WER(b) − WER(a).

    `blocks_a`/`blocks_b` are aligned lists of (errors, n_ref) for the SAME
    reference blocks. Returns mean delta, 95% CI, and P(delta >= 0) — i.e. the
    probability that b is NOT better than a.
    """
    if len(blocks_a) != len(blocks_b) or not blocks_a:
        raise ValueError("block lists must be non-empty and the same length")
    ea = np.array([e for e, _ in blocks_a], dtype=np.float64)
    eb = np.array([e for e, _ in blocks_b], dtype=np.float64)
    nr = np.array([n for _, n in blocks_a], dtype=np.float64)
    if not np.array_equal(nr, [n for _, n in blocks_b]):
        raise ValueError("blocks must come from the same reference")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(nr), size=(n_resamples, len(nr)))
    n_ref = np.maximum(nr[idx].sum(1), 1)  # a resample of only silent blocks
    deltas = (eb[idx].sum(1) - ea[idx].sum(1)) / n_ref
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {
        "delta": float((eb.sum() - ea.sum()) / max(nr.sum(), 1)),
        "ci95": [float(lo), float(hi)],
        "p_not_better": float((deltas >= 0).mean()),
    }
