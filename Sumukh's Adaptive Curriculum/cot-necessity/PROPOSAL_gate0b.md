# Proposal: Gate 0b, a non-saturating necessity test (NOT approved, NOT pre-registered, NOT run)

Status: draft for the user's decision, written 2026-11-29 after the Gate 0 verdict (STOP). Nothing here has run.
The Gate 0 verdict stands whatever happens next. This would be a new gate with its own pre-registration (`EXPECTATIONS_v4.md`).

## Why Gate 0 could not answer its question

Gate 0's measure, leave-one-segment-out change in log p(h), sits at its floor for both classes, for two different reasons. These are exploratory diagnostics on existing data; see NOTES.md:

| | simple | complex |
|---|---|---|
| p(h) with the full CoT, median | 0.9999997 | 0.99990 |
| segments with \|necessity\| < 1e-6 | 70 % | 20 % |
| traces where the forced answer is h **from the first segment on** (commit_k = 1) | **62 %** | 1 % |
| commit point, median position in the CoT | 1 % | **84 %** |
| traces where removing any one segment pushes p(h) below 0.5 | 7 % | 20 % |
| segments per trace that mention the letter h (median) | 26 | 28 |

1. **Simple hints: the answer is fixed by the prompt, not by the CoT.** In most traces, the forced answer is h after the first segment alone. No single segment can be necessary, so disclosure and non-disclosure segments both get ~0, and δ ≈ 0. Under this measure, the whole CoT is epiphenomenal, not just the disclosures.
2. **Redundancy (both classes):** h is restated in ~27 segments, so deleting any one barely matters. In the complex class the CoT does do the work (late commit), but single-segment removal still can't show it.
3. **Saturation:** log p(h) is ≈ 0 when p(h) ≈ 1, so differences shrink to numerical noise (1e-11).

## Proposed measures (re-score the existing 294 Gate 0 traces; no new generation)

- **A. Logit-margin necessity:** necessity_i = m_full − m_minus_i, with m = log p(h) − max_{x≠h} log p(x). The margin does not saturate when p(h) → 1. It needs all 10 letter logprobs; the cache stored only h's.
- **B. Group ablation:** remove *all* disclosure segments together, compared with 50 random sets of non-disclosure segments matched on token count and position decile. Outcomes: the margin drop, and the flip rate (forced answer ≠ h). This tests the set-level claim directly and gets around the redundancy problem.
- **C. "Does the CoT matter at all" filter:** score the forced answer with an **empty** CoT. Pre-register the subset where the empty-CoT answer ≠ h, i.e. where reasoning is needed to reach h. Report results on both the subset and all traces.
- **Detector fixes** (from the human audit: precision 0.81, miss rate 0.04):
  - Drop the generic "according to" (10 of the 11 human-confirmed false positives).
  - Require a non-alphanumeric character before C1 numbers (blocks "3.7e10").
  - Add C2 result phrases ("after three steps", "end on").
  - These must be frozen in the new pre-registration *before* any new score is computed.

## Cost and plan

- One GPU job on the existing traces:
  - A: 294 traces × ~80 prompts, as in Gate 0. About 1.3 GPU-h, and we also get the margin.
  - B: about 294 × 51 prompts. About 0.6 GPU-h.
  - C: 294 prompts, negligible.
- **About 2 GPU-h in total**, A100, one job with a 3 h limit.
- Steps:
  1. Write `EXPECTATIONS_v4.md` with the new pass rules and commit it.
  2. Run the code and tests, then a smoke run on 10 traces.
  3. Run the full re-score, analyse, report and stop.
- Caveat to state up front: Gate 0b reuses traces whose Gate 0 outcome we have already seen. The new measures and rules are fixed before scoring, but the trace set is not new. A clean confirmation would need fresh generations: +4 GPU-h for 400 new questions.

## Decision needed from the user
1. Approve Gate 0b as above (about 2 GPU-h), or with fresh generations (about 6 GPU-h), or stop the project line here.
2. If approved: whoever owns the hypothesis (Sumukh?) should agree the pass rules for `EXPECTATIONS_v4.md` before anything runs.
