# C.L.U.E. v3: pilot report (Phases 0–4, stopped at Gate D)

2026-11-29. CIFAR-100, 4-exit ResNet-18, 45k/5k/10k split. **Validation only; the test set has not been touched.**
Pilot scale: 3 seeds, so every interval below is wide and every effect is exploratory.
Pre-registrations: `PREREGISTRATION.md` (Phases 0–1) and `PREREGISTRATION_phase234.md`.
Checker outputs: `results/clue_v3/prereg_check*.txt`.

## What was built
- **Phase 0:** audit of the 24 v2 checkpoints and a cache of all exit outputs. Phase 1: oracle and failure analysis.
- **Phases 2–3:** learned stop gates on frozen backbones, with expected-cost and supervised-oracle objectives, and
  decision, permuted, conventional and reverse curricula plus a cost warmup.
- **Phase 4:** joint backbone + gate training from scratch with an expected-cost term, constant vs warmup λ, uniform
  vs decision curriculum.
- **Real early-exit inference:** active-batch compaction and batch-1 early return, plus a latency harness.
- 23 unit tests, CPU smoke tests and a resume test.

## Results

**Gate A (pipeline): pass.** The v2 numbers reproduce within 0.08 pp. Splits, compute costs, determinism and frozen
BN all check out.

**Gate B (headroom): pass, but only as an upper bound.** At the target (full depth − 1 pp), a label-aware oracle
needs 0.34 of plain ResNet-18 compute, against 0.56–0.61 for the best confidence thresholds (−42%). A router that
only has to match the final exit's answer would save 15–22%. Exit-1 confidence cannot separate fixable errors from
hopeless ones (AUROC 0.50).

**Gate C (frozen learned gate): tie with confidence thresholds.**

| arm (frozen, λ* = 0.3; 3 backbones × 3 gate seeds) | cost@target | vs A, paired, 95% CI |
|---|---|---|
| confidence threshold (R1) | 0.592 | |
| A: uniform, constant λ | 0.584 | gate − confidence −0.009 [−0.074, +0.057] |
| B: decision curriculum | 0.583 | −0.001 [−0.004, +0.002] |
| E: permuted / F: classification difficulty / G: reverse | 0.583–0.584 | ±0.001 |
| C: warmup λ | 0.616 | **+0.033 [+0.007, +0.058] (worse)** |
| C_step: exposure-matched step | 0.616 | +0.032 [+0.008, +0.056], so the cause is less λ exposure, not ordering |
| D: decision + warmup | 0.605 | +0.022 [−0.002, +0.045] |

Ablations:
- Gates on pooled features overfit the 2.5k gate-training set (+0.11 cost).
- Training on CE instead of 0/1 loss is worse (+0.066).
- Agreement history and supervised-oracle BCE make no difference.
- Training on the in-sample train outputs makes no difference either.

The curriculum weights are mild (floor 0.5, ESS ≥ 0.96) and become uniform after mid-training, so the gates converge
to the same solution.

**Joint training (Phase 4, λ* = 1.0, 3 seeds).**

| arm | final-exit val acc (s0/s1/s2) | epochs with > 90% routed to exit 1 | gate frontier area − R0 confidence |
|---|---|---|---|
| R0 (v2 shuffled) | .717 / .728 / .727 | n/a | 0 |
| A: uniform, constant | .722 / .706 / .717 | 29 / 35 / 19 of 40 | −0.65 pp [−2.46, +1.17] |
| B: decision, constant | .713 / .718 / .726 | 28 / 32 / 27 | −0.21 pp [−0.93, +0.52] |
| C: uniform, warmup | .728 / .734 / .733 | **0 / 0 / 0** | −0.65 pp [−1.04, −0.26] |
| D: decision, warmup | .731 / .725 / .727 | **0 / 0 / 0** | −0.67 pp [−1.90, +0.56] |

- **Premature collapse is real.** It is not something the code assumed. With constant λ the gates send every image
  to exit 1 for most of training. At λ ≥ 2 it never recovers (λ pilot: τ = 0.5 accuracy 0.56 vs full depth 0.71).
- **The warmup removes the collapse entirely,** and final-exit accuracy is +1.7 pp vs A (C − A per seed:
  +0.6/+2.8/+1.6; CI [−1.0, +4.3]). The pre-registered H2 rule (lower premature-stop rate at the end on all seeds) is
  still "not supported": s1 0.0192 vs 0.0182.
- **No arm improves the compute/accuracy trade-off.** No joint arm beats simply thresholding the v2 backbone (R0), and
  B − A, C − A and D − A frontier areas are all ≈ 0 with wide CIs. On their own models, joint gates are slightly worse
  than confidence thresholds (−0.25 pp area, consistent across seeds).
- **The absolute target is unreachable for some runs** (A s1, whose full-depth accuracy is below the target), so
  cost@target comparisons have missing values. Frontier area is the usable endpoint for the joint pilot.

**Latency (A100, bf16).** Real routing matches simulated routing (99.3–99.9% same exit, accuracy within 0.1 pp).
- At batch size 1, early exit is *slower* than full depth: 1.87 ms with the gate and 1.75 ms with confidence, against
  1.37 ms. CIFAR ResNet-18 is launch-bound, and every exit decision forces a GPU→CPU sync.
- At batch 500 with compaction, throughput is unchanged (~80k images/s).
- The MAC savings do not turn into wall-clock savings on this GPU.

## Verdict on the hypotheses (pilot)
- **H1** (curriculum improves the frontier): not supported. **H3** (decision margin beats classification
  difficulty): not supported. **H4** (interaction): ≈ 0.
- **H2** (warmup reduces premature stopping): the mechanism is strongly supported in joint training (0 vs 19–35
  collapsed epochs, higher final accuracy). It does not turn into a better frontier, and on frozen gates warmup hurts.
- **Null** (no practical gain over tuned confidence thresholds): supported so far. Learned gates tie or lose against
  confidence thresholds.

## Limitations
- 3 seeds, validation only, the frozen gate trained on 2.5k images, and one backbone budget (40 epochs).
- λ* was chosen from a single seed.
- Training is nondeterministic (cudnn autotune): the identical A config at λ = 1, seed 0, recovered from collapse
  around epoch 12 in the λ pilot but only around epoch 28 in the main pilot.

## Resources
18 GPU jobs (one failed in 18 s on bad node gpu035) and 2 CPU jobs. About 2.5 GPU-h in total: cache 0.2,
λ pilot 0.6, joint pilot 1.7, latency 0.05.

## Gate D: proposed next steps (need approval)
1. **One-time test evaluation, no training:** operating points already chosen on validation for R1, frozen A/B, and
   joint A–D, against R0. This is the only test-set access, done once.
2. **A targeted H2 confirmation where it matters:** constant vs warmup at λ = 2, where constant collapses permanently.
   3 seeds × 2 arms = 6 GPU jobs (~0.9 GPU-h). This exceeds the 20-job allowance.
3. **Optionally, seeds 3–4 for joint A and C** to firm up the +1.7 pp final-accuracy effect: 4 GPU jobs (~0.6 GPU-h).
4. **No large curriculum sweep:** the decision curriculum shows no signal in either setting.
