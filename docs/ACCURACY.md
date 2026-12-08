# Measuring accuracy

Changes to decoding or post-processing are only worth keeping if they measurably
reduce errors **on your own recordings**. `evaluation/harness.py` makes that a
repeatable A/B test.

## Data layout (kept outside the repo)

Everything personal — audio, reference transcripts, glossary — lives in a private
directory (default `~/.config/hinglish-transcriber`, override with `--home`).
Nothing in it should ever be committed to this repository.

```
eval/manifest.json      [{"id": "e1", "source": "/path/rec.m4a", "start": 120, "duration": 180}, …]
eval/clips/<id>.flac    cut from the sources (regenerable: `harness.py clips`)
eval/drafts/<id>.txt    machine drafts to correct
eval/refs/<id>.txt      corrected references — first line must be `# REVIEWED: yes`
eval/terms.txt          frozen term list for term recall (do not edit mid-study)
eval/runs/<name>/       hypotheses + timing per experiment
experiments/<name>.json {"prompt_file"?, "glossary_file"?, "corrections_file"?, "options": {…}}
```

`options` are `engine.PipelineOptions` fields (also settable on the CLI with
`--option key=value`). Every default reproduces the original pipeline.

## Workflow

```bash
H=evaluation/harness.py
python3 $H clips                      # cut clips (edges snapped to pauses)
python3 $H run baseline               # transcribe all clips with a config
python3 $H draft baseline             # write editable drafts → copy to eval/refs/ and correct
python3 $H run my-candidate
python3 $H compare baseline my-candidate --json-out result.json
```

Use `caffeinate -i` (macOS) for long runs, and compare runs made back to back on
the same power source — sleep and Low Power Mode distort timings.

## Metrics

- **WER (loose)** — primary. Lower-cased, punctuation-free, number words → digits,
  and common Hinglish romanisation variants folded (`nahin/nahi`, `achchha/acha`,
  `mein/men`), so a change in spelling style is not counted as a recognition error.
- **WER (strict)** — same without romanisation folding.
- **Term F1** — recall/precision of `terms.txt` mentions; precision exposes prompt
  "leakage" (glossary words the model invents).
- **S/D/I** — substitutions, deletions (e.g. skipped segments), insertions
  (e.g. hallucinations).

## Decision rule

Fixed before any results are seen:

```
keep  iff  speed_ok  and  ( significantly_better  or  ( non_inferior and term_F1 ≥ +5 pt ) )
```

- *significantly_better*: 95% CI of ΔWER(loose) from a paired block bootstrap
  over reference lines is entirely below 0, **and** the candidate is worse on at
  most a quarter of the clips (lines within a clip are not independent).
- *non_inferior*: CI upper bound < +0.5 pt.
- *speed_ok*: inference time ≤ 2× the current best.

## Writing good references

Listen and fix what was actually said, keep the draft's spelling style, type out
anything the model skipped (`<<MODEL SKIPPED — LISTEN>>` lines), delete lines that
were only noise, then set `# REVIEWED: yes`. References corrected from one
system's drafts are slightly biased toward it, which makes the rule conservative.

## Results so far (maintainer's dev set, 2026-11)

No human references were available, so candidates were scored against **silver**
references from two configurations of an independent arbiter model
(`Oriserve/Whisper-Hindi2Hinglish-Prime`; A = beam 5 + equal VAD split,
B = greedy + pause split). A change was kept only if it passed against both.
This measures agreement with an independent model, not true accuracy.

| Change | vs arbiter A | vs arbiter B | Kept |
|---|---|---|---|
| `language="en"` (was `"hi"`) | WER −2.5 pt, deletions 115→76 | WER −2.4 pt, deletions 92→52 | **yes — now the default**¹ |
| `mel_padding="audio"` | +1.4 pt | +1.6 pt | no |
| `vad_split="pause"` | +0.8 pt | ±0 | no |
| `num_beams=5` / `3` | n.s., 2.0× / 1.3× slower | n.s. | no |
| `halluc_filter="drop"` | never triggered | never triggered | no |
| `context_tokens=64` | +0.4 pt (n.s.) | +0.5 pt (n.s.) | no |

¹ The primary evidence for `language="en"` is reference-free: the model detects
`<|en|>` with p≈1.0 on Hinglish speech, its model card decodes with `"en"`, and
segments decoded to nothing fell from 10/40 to 5/40. The silver WER gain is
consistent with this but not independent — both arbiters also decode with `"en"`.

Not evaluable against silver references (need human spellings): glossary
prompt, correction dictionary changes, post-processing v2. Re-run with human
references (`eval/refs/`) to decide those.
