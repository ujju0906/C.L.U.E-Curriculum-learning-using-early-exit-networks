# v3 frontier-conflict expectations: pre-registered before any v3 run

Setup: CIFAR-100, fixed v2 45k/5k/10k split, 4-exit ResNet-18, uniform no-replacement sampling in all arms, seeds 0-4, last-epoch models.
Hardware: all 45 runs on one Vast.ai RTX 4090 instance; concurrency and num_workers fixed before the first run.
Joint arms (40 ep, 0-based epochs 0-39): J_shuffled; J_global_f50, J_global_f25, J_exit_f50, J_exit_f25, J_routing_f25.
Frozen-backbone arms: F0_backbone (40 ep, final-exit loss only); then F_shuffled, F_global_f25 (15 ep, re-initialized heads 1-3 only).
Weights: w = (phi + (1-phi)*s) normalized to mean 1 per exit per batch; s = 4p(1-p) per exit (exit), its mean over exits (global), or prod_{j<k}(1-c_j) (routing). Epoch 0 uniform. drop_last=False.
PRIMARY DOSE: phi = 0.25. The phi = 0.5 arms are used only in H4.
Routing arm is a simple surrogate baseline, not a reproduction of CGT or L2W.

Definitions: accuracies as fractions; 1 pt = 0.01. SD with ddof=1 over 5 seeds; pooled SD = sqrt((sd_a^2 + sd_b^2)/2); d_s = paired per-seed difference; two-sided paired t-test with 4 df; 95% CI with t(4).
"A beats B": mean(d) >= max(1 pooled SD, 0.3 pt) AND paired 95% CI lower bound > 0.
"A lowers exit k vs B": mean(d) <= -max(1 pooled SD, 0.3 pt) AND paired-t p < 0.05 with mean(d) < 0.
Rules over several exits use Holm-Bonferroni-adjusted paired-t p-values across those exits (family-wise alpha 0.05).
Sanity rules use seed means. Anytime AUC: mean over c in {0.30, 0.35, ..., 1.00} of the best test acc among fine-grid thresholds with avg compute <= c.

| id | expectation | pass rule | kill / note |
|---|---|---|---|
| S1 | sanity, joint | J_shuffled mean final-exit test acc in [0.70, 0.78]; J_shuffled mean per-exit acc non-decreasing 1->4 within 0.003 | FAIL: stop, debug, do not interpret |
| S2 | sanity, backbone | F0_backbone mean final-exit test acc in [0.70, 0.80] | FAIL: frozen-regime results (H1b) not interpreted |
| H0 | exit frontiers diverge (mechanism) | J_shuffled: Spearman rho(f_1, f_4) averaged over epochs 10-30 (0-based, inclusive) then over seeds <= 0.20 | rho >= 0.50: KILL, hypothesis rejected. 0.20 < rho < 0.50: AMBIGUOUS |
| H1a | global curriculum hurts at least one exit under joint training | J_global_f25 lowers at least one of exits 1-4 vs J_shuffled (Holm over 4 exits) | - |
| H1b | no harm when exits are decoupled | F_global_f25 lowers none of exits 1-3 vs F_shuffled (Holm over 3 exits) | absence test: weak alone, read with H1a |
| H2a | exit-specific curriculum improves the accuracy-compute curve | J_exit_f25 anytime AUC beats J_shuffled AND beats J_global_f25 | - |
| H2b | better than routing-based weighting | J_exit_f25 anytime AUC beats J_routing_f25 | surrogate baseline only |
| H3 | exit-specific curriculum does not trade off | J_exit_f25: no exit (1-4) has mean test acc more than 0.3 pt below J_shuffled | - |
| H4 | dose-response (secondary, no decision weight) | (i) worst mean delta over exits 1-4 of J_global vs J_shuffled is more negative at f25 than f50; (ii) J_exit mean AUC gain vs J_shuffled is larger at f25 than f50 | report values, directions and mean weight ESS per arm |

Decision (S1 must PASS for any of these to apply):
- H0 KILL: frontier-conflict hypothesis rejected; report and stop.
- H0 PASS + H2a PASS + H3 PASS: GO to scale-up of the method. If H2b FAILS, no claim of improvement over routing-based weighting; scale-up must include faithful CGT and L2W reproductions before any such claim.
- H0 PASS + H1a PASS + H2a FAIL: mechanism result only (report H1b alongside); no method scale-up.
- H0 AMBIGUOUS: report all rules; no scale-up decision; discuss with the user.
- Any other combination: report rule by rule; no reinterpretation.
