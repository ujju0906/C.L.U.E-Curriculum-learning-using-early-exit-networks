# C.L.U.E. v3: pre-registration for Phase 0 + Phase 1 (Gate A, Gate B)

Written 2026-11-29, **before** any full-size Phase 0/1 output existed. The only data seen so far was a CPU smoke test on
300 validation images from two adaptive_floor_0.0 e40 checkpoints (not the reference arm).

## Scope and honesty notes
- Backbones: the 24 v2 CIFAR-100 checkpoints (4 arms × seeds 0–2 × {15, 40} epochs). **R0 = e40 `shuffled`, seeds 0–2.**
- All Phase 1 numbers are on the fixed 5k **validation** split (split_seed 0). The 10k test set is cached only so Phase 0
  can re-derive the historical v2 test numbers. No v3 decision uses it. The v2 test plots were already viewed, which
  makes v2 exploratory.
- Routing is **simulated** from cached outputs. That is valid for accuracy and MACs, not for latency.
- Costs are cumulative MACs normalised by the plain single-exit ResNet-18 (555.47 M MACs). The three intermediate heads
  are counted, so C4 = 1.027.
- Target accuracy per run = that run's val final-exit accuracy − 1 pp. This is frozen now.
- Baselines (in-sample on val, like the oracle): global max-softmax θ (≈400 θ values), global θ after per-exit
  temperature scaling, and a per-exit θ grid (23³). As an honesty check, 2-fold cross-fitted numbers are also reported.

## Expectations (checked one by one after the run)

| id | expectation | pass rule | prediction |
|---|---|---|---|
| A1 | checkpoints load, 4 exits × [B,100] | asserted in cache_exits for all 24 | pass |
| A2 | MACs strictly increase | C1<C2<C3<C4 and equal to v2 meta.json (161.2/299.6/435.9/570.2 M) | pass |
| A3 | bf16 replay reproduces historical eval.json | per-exit acc \|Δ\| ≤ 0.1 pp on val and test, all 24 runs | pass (cudnn autotune may give ≤0.05 pp jitter) |
| A4 | fp32 cache close to historical (bf16) | per-exit \|Δ\| ≤ 0.3 pp | pass |
| A5 | deterministic, frozen | second val pass bit-identical; params + BN buffers unchanged | pass |
| A6 | split audit | every run's val/train ID hashes equal the recomputed split_seed-0 split; disjoint | pass |
| A7 | effect sizes | Welch deltas match historical effect_sizes.csv exactly | pass |
| B1 | R0 union accuracy (any exit correct) | report | 0.80 (0.77–0.84) vs final ≈ 0.72 |
| B2 | R0 all-wrong share | report | ≈ 0.20 |
| B3 | R0 rescued (exit 1 wrong, later correct) | report | ≈ 0.30 |
| B4 | R0 overthinking (correct → later wrong) | report | 0.10–0.15; early-correct-final-wrong ≈ 0.07 |
| B5 | oracle headroom vs best threshold baseline at target | relative MAC saving ≥ 5% OR acc gain ≥ 1 pp (spec Gate B) | **pass, saving ≈ 45–55%** (an upper bound) |
| B6 | agree-with-final oracle (label-free, uses future logits) | report saving vs best baseline | 20–40% |
| B7 | best baseline | per-exit grid ≤ global; per-exit beats global by ≤ 5% relative compute | pass |
| B8 | cross-fitted baseline | cross-fitted per-exit cost ≤ in-sample + 0.05 and acc ≥ target − 0.5 pp | pass |
| B9 | confidence separates correct/wrong at exit 1 | AUROC(conf, correct₁) | 0.80–0.88 |
| B10 | **realisability risk:** exit-1 confidence separates *rescuable* from *hopeless* exit-1 errors | AUROC(−conf₁) among exit-1-wrong | ≈ 0.5 (0.45–0.60), so confidence alone does not find the rescuable samples |
| B11 | in-sample bias for gate training on train outputs | train per-exit acc (eval transform) far above val | exits 3–4 ≥ 0.97 on train vs ≈ 0.72 on val |
| L1 | logistics | 1 GPU job, ≤ 30 min, ≤ 0.5 GPU-h | pass |

## Gate B decision rule (from the spec, fixed now)
- On R0 (mean over seeds 0–2): if the label-aware oracle saves < 5% relative MACs **and** gains < 1 pp accuracy at the
  best baseline's cost, the headroom is negligible, so reconsider learned routing.
- Otherwise headroom exists and Phase 2 (frozen-backbone gates) is justified. The oracle is an upper bound only.
  B6 and B10 are the more realistic indicators of how much a gate could capture.
- **Stop at Gate B** either way. Phase 2 needs explicit approval.
