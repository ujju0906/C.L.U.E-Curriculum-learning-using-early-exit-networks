# v2 expectations: pre-registered 2026-11-29, before any v2 code ran

Setup: CIFAR-100, ResNet-18 with 4 exits, 45k train / 5k val (fixed split) / 10k test.
Arms: shuffled, uniform_replacement, adaptive_floor_0.5, adaptive_floor_0.0. Budgets: 40 and 15 epochs. Seeds 0, 1, 2.
Algorithm changes vs v1:
- `strict` depth: first exit k with exits k..4 all agreeing AND the final exit correct; otherwise depth 4.
- `rank` frontier: mid = 1 − |r − 0.5| / 0.5, where r is the depth's average-tie rank percentile.

Main metric: final-exit test accuracy, mean over 3 seeds. "Beats" = mean difference > 1 pooled SD
(sqrt((sd_a² + sd_b²) / 2)). The test set is only used for these checks; training curves log val only.
Checked automatically by `scripts/check_expectations.py`.

| id | expectation | pass rule | prediction |
|---|---|---|---|
| E1 | sanity: ResNet-18 learns CIFAR-100 | shuffled e40 final test acc in [0.72, 0.79]; < 0.70 = stop, do not interpret | pass (~0.75) |
| E2 | deeper exits are better | every arm (e40): exit acc non-decreasing 1→4 within 0.003; exit1 in [0.35, 0.65] | pass |
| E3 | depth signal not collapsed | adaptive arms e40, last epoch: frac(depth < 1.5) ≤ 0.70 and frac(depth ≥ 3.5) ≥ 0.05 | pass |
| E4 | sampler non-uniform, not collapsed | min ESS/N: floor 0.5 in [0.80, 0.99]; floor 0.0 in [0.45, 0.95] and < floor 0.5 | pass |
| E5 | replacement alone does not help | uniform_replacement unique/epoch in [0.62, 0.64]; its e40 acc ≤ shuffled | pass |
| H1 | adaptive beats random (e40) | adaptive_floor_0.5 > shuffled AND > uniform_replacement, each by > 1 pooled SD | not supported (~25%) |
| H1b | same, short budget (e15) | same rule at 15 epochs | not supported (~35%) |
| H1-ee | better early-exit trade-off (e40) | same rule on test acc at θ = 0.9 | not supported (~30%) |
| H2 | removing the floor hurts | adaptive_floor_0.0 mean acc ≤ adaptive_floor_0.5 (e40) | supported |
| H3 | curriculum helps more when short | (adaptive_0.5 − shuffled) at e15 > same at e40 | coin flip |
| E6 | early exit saves compute | shuffled e40 has a θ with acc ≥ full − 0.01 at ≤ 0.75 of plain MACs | pass |
| E7 | logistics | 24/24 runs done; e40 run ≤ 15 min train time; total ≤ 4 GPU-h | pass |
