# Pre-registered expectations

Written before each launch. Every item is checked after the run and marked PASS or FAIL. Numbers are my predictions, not targets to tune toward.

## Phase 0: robomimic BC-RNN baseline, Can-MH low-dim (job: see NOTES.md)

| # | Expectation | Pass rule | My prediction |
|---|---|---|---|
| 0.1 | The paper config runs on the v1.5 data with robosuite 1.5.1 | the job finishes 2000 epochs without error | PASS |
| 0.2 | Success is close to the robomimic paper | max over checkpoints ≥ 90% (paper's BC-RNN Can-MH low-dim is about 100%, reported as best checkpoint; **verify the exact table value**) | ~96–100% max; last-3 mean ≥ 85% |
| 0.3 | Wall-clock fits a 24 h limit | elapsed < 24 h | 4–10 h, mostly rollouts |

## Phase 1: shuffled EarlyExitPolicy, Can, seed 0 (timing + sanity run)

| # | Expectation | Pass rule | My prediction |
|---|---|---|---|
| 1.1 | Exit 4 matches the baseline | success at τ=0 (200 rollouts, final ckpt) within 10 points of the BC-RNN last-3 mean | ~80–95%. Risk: an L1 chunk policy with no GMM can lose to BC-RNN-GMM on multi-modal MH data |
| 1.2 | Per-exit success rises with depth | exit 1 ≤ exit 2 ≤ exit 3 ≤ exit 4 + 5pt | exit 1 clearly lower (by 10–40 points) |
| 1.3 | The τ sweep gives a sensible curve | blocks fall monotonically as τ grows, and τ=0 → 4.0 blocks | PASS; at τ = 0.1–0.2 about 2.5–3.2 blocks |
| 1.4 | Training is cheap | training without rollouts < 1 h on L40S/A100 | ~15–40 min; total with rollouts 1–3 h |
| 1.5 | Validation L1 at exit 4 < exit 1 | final val_l1[3] < val_l1[0] | PASS |

## Phase 2: Gate 0 (written now, judged after the phase-1 runs)

Spec criteria, unchanged: near-gripper mean depth ≥ 3 with far mean in [1, 2], and Spearman ρ(depth, final error) ≥ 0.3. My prediction for Can: **PARTIAL**. Depth will rise near gripper events, but less than the spec asks: near ≈ 2.5–3, far ≈ 1.5–2, ρ ≈ 0.2–0.4.

### Verdicts, Phase 0 and Phase 1 Can (checked 2026-11-29, jobs 2393509 and 2393641)

| # | Verdict | Actual |
|---|---|---|
| 0.1 | PASS | 2000 epochs completed, 3h25m on an L40S |
| 0.2 | **PASS** on the paper's metric, but my side prediction failed | Max over checkpoints: **100%** (epoch 550), matching the paper. But the run collapses after ~epoch 800: last-3 mean **55.3%** (I predicted ≥ 85%). Trace: 0, 0, 18, 86, 84, 70, 92, 96, 62, 82, **100** (ep 550), 86, 94, ..., 64 (ep 1000), ..., 50, 52 (ep 2000) |
| 0.3 | PASS | 3h25m < 24 h |
| 1.1 | FAIL as worded (gap > 10 pt), but in the good direction | Ours: **85.5%** at τ=0 (200 rollouts, final checkpoint); last-3 periodic mean 90.7%. That is +30 pt over BC-RNN's final checkpoint (55.3%) and −14.5 pt from BC-RNN's best checkpoint (100%) |
| 1.2 | **FAIL** | Per-exit success is flat: exit 1 **89.5**, exit 2 90.0, exit 3 86.5, exit 4 85.5 (±~5 pt binomial CI each, so indistinguishable) |
| 1.3 | PASS | blocks 4.00 / 3.90 / 3.44 / 2.80 / 2.35 / 2.09 / 1.00 for τ = 0 / .02 / .05 / .1 / .2 / .4 / ∞; success stays at 84–90% at every point |
| 1.4 | PASS | 35.7 min of training (6.1 s/epoch, 78k steps); 50 min total including all rollouts |
| 1.5 | **FAIL** | Final val L1 per exit: 0.107 / 0.113 / 0.116 / 0.116. The deep exits overfit: exit-4 val L1 bottoms at ~0.10 near epoch 10, then rises, while train L1 falls to 0.042 |

## Phase 1, continued: Lift + Square shuffled (gate0 grid) and the Can budget probe

| # | Expectation | Pass rule | My prediction |
|---|---|---|---|
| 1.6 | Lift is easy | τ=0 success ≥ 90% | ~98–100%, per-exit flat (exit 1 also ≥ 90%) |
| 1.7 | Square is where depth matters | exit 4 − exit 1 ≥ 10 pt | ~50–75% at τ=0; exit 1 lower by 10–30 pt. If Square is also flat, the "deep exits help" premise fails on all three tasks |
| 1.8 | A shorter budget reduces deep-exit overfitting on Can | b025 or b010 final val L1 at exit 4 < exit 1 | b010: yes (exit-4 val L1 was lowest near epoch 10–20 of 356); b025: borderline |
| 1.9 | The shorter budget doesn't cost success | b025 τ=0 success ≥ 80% | ~85–90%, same as full |
| 2.1 | Gate 0 on Can (τ_train calibrated) | spec criteria | PARTIAL, as predicted above. With exit 1 ≈ exit 4 in success, ρ(depth, error) may be weak |

## Phase 1, continued: Square budget probe (shuffled, b025 and b010) — written 2026-11-29 before launch

Context at launch: Square full budget τ0 49.5%, per exit 45/49/54.5/49.5; exit-4 val L1 best at ep 19, but periodic success rises 26% (ep 40) → ~48% (ep 165+). Can b010 already done (see 1.8/1.9 verdicts).

| # | Expectation | Pass rule | My prediction |
|---|---|---|---|
| 2.2 | A 10% budget costs Square success | b010 τ0 success < full-budget 49.5% − 5 pt | PASS (i.e. it does cost): ~30–40%. The full run was at 26% at ep 40 with un-annealed LR; annealing helps, but not enough |
| 2.3 | A 25% budget roughly matches full on Square | b025 τ0 within ±8 pt of 49.5% | ~42–55% |
| 2.4 | The shorter budget makes per-exit success rise with depth on Square | b025 exit 4 − exit 1 ≥ 10 pt | Unsure, ~40%: maybe 5–15 pt |
| 2.5 | Can b025 (resubmitted 2399428) matches b010's pattern | b025 τ0 ≥ 90% and exit 4 − exit 1 ≥ 5 pt | τ0 ~90–94%; gap ~3–8 pt (borderline) |

### Verdicts, 1.6–1.9 and 2.1 (checked 2026-11-29, jobs 2398518, 2398519, CPU analysis 2399429)

| # | Verdict | Actual |
|---|---|---|
| 1.6 | PASS | Lift τ0 **99.5%**; per exit 99 / 99.5 / 99.5 / 99.5 (flat, as predicted) |
| 1.7 | **FAIL** | Square τ0 **49.5%** (bottom of my 50–75% range); per exit **45 / 49 / 54.5 / 49.5**, so exit 4 − exit 1 = 4.5 pt < 10. Exit 3 is best (+9.5 over exit 1). With 200 rollouts the binomial SE is ~3.5 pt, so none of these gaps is significant. Last-3 periodic mean 46% |
| 1.8 | PASS (b010); b025 pending | Can b010 final val L1 per exit 0.1013 / 0.0987 / 0.0980 / **0.0975**: exit 4 < exit 1, ordered by depth. All full-budget runs end with exit 1 best: Can 0.107 vs 0.116, Lift 0.0955 vs 0.0977, Square 0.0995 vs 0.1081; their exit-4 minimum is at ep 19–29 on every task |
| 1.9 | pending (b025 died on gpu035, resubmitted as 2399428) | b010 τ0 **96.0%** (> full budget's 85.5%); per exit **87.5 / 92 / 95.5 / 96**, rising with depth. 3.5 min of training |
| 2.1 | PASS (prediction PARTIAL was right) | Can PARTIAL: ρ 0.43 (B passes), near 2.66 vs far 2.43 (A fails). ρ was not weak, contrary to my side note. Lift PARTIAL (τ* 0.05, near 2.34 / far 2.16, ρ 0.48); Square PARTIAL (τ* 0.05, near 2.64 / far 2.54, ρ 0.41); Can b010 PARTIAL (τ* 0.02, near 3.24 / far 2.83, ρ 0.38, d(near,far) 0.47 vs 0.27 at full budget). No pivot anywhere: d(worse,better) ∈ [−0.16, 0.09] |

### Verdicts, 1.8 (b025 part), 1.9, 2.2–2.5 (checked 2026-11-29, jobs 2399428, 2399455, CPU analysis)

| # | Verdict | Actual |
|---|---|---|
| 1.8 | PASS overall (via b010); b025 alone fails, as I hedged ("borderline") | Can b025 final val L1 per exit 0.1022 / 0.1051 / 0.1062 / 0.1061: exit 1 best again (exit-4 minimum at ep 19 of 89) |
| 1.9 | PASS | Can b025 τ0 **89.0%** (≥ 80) |
| 2.2 | **FAIL**, in the good direction | Square b010 τ0 **57.5%**, higher than full budget (49.5%), not lower. I predicted 30–40%. Annealing the LR within 42 epochs matters more than more epochs |
| 2.3 | PASS | Square b025 τ0 51.0% (within ±8 of 49.5) |
| 2.4 | **FAIL** | Square b025 per exit 51.5 / 49.5 / 56 / 51 (exit 4 − exit 1 = −0.5). But Square **b010**: **14.5 / 52.5 / 60 / 57.5**, i.e. +43 pt |
| 2.5 | **FAIL** | Can b025 τ0 89.0% (< 90) and per exit 94.5 / 90 / 86 / 89 (exit 4 − exit 1 = −5.5) |

**Budget summary (shuffled, seed 0, 200 rollouts each):**

| Task | Budget | τ0 success | exit 1 / 2 / 3 / 4 | Final val L1 ordered by depth? | Exit-4 val-L1 minimum at |
|---|---|---|---|---|---|
| Can | ×1.0 (356 ep) | 85.5 | 89.5 / 90 / 86.5 / 85.5 | no | ep 19 |
| Can | ×0.25 (89 ep) | 89.0 | 94.5 / 90 / 86 / 89 | no | ep 19 |
| Can | ×0.10 (36 ep) | **96.0** | 87.5 / 92 / 95.5 / 96 | **yes** | ep 29 (≈ end) |
| Square | ×1.0 (413 ep) | 49.5 | 45 / 49 / 54.5 / 49.5 | no | ep 19 |
| Square | ×0.25 (104 ep) | 51.0 | 51.5 / 49.5 / 56 / 51 | no | ep 39 |
| Square | ×0.10 (42 ep) | **57.5** | **14.5** / 52.5 / 60 / 57.5 | **yes** | ep 41 (= end) |
| Lift | ×1.0 (710 ep) | 99.5 | 99 / 99.5 / 99.5 / 99.5 | no | ep 29 |

## Phase 3: main grid, Can + Square, 5 arms × 3 seeds (written 2026-11-29 before launch)

Frozen recipe (approved by Ujwal at the Phase-2 check-in): budget ×0.10, τ_train 0.05, refresh_every_frac 0.025, all else from base.yaml. Prior from the CIFAR ViT study in the spec: shuffled was best at every exit. Criteria are as encoded in scripts/collect.py (spec Section 2).

| # | Expectation | Pass rule | My prediction |
|---|---|---|---|
| 3.1 | All 30 runs finish | 30 eval.json files (after at most one resubmit for preemption/node failures) | PASS |
| 3.2 | Shuffled reproduces the probe | mean over 3 seeds at τ0: Can ≥ 90%, Square ≥ 50% | Can 93–96%, Square 50–60% |
| 3.3 | Depth matters on Square for shuffled | mean exit 4 − exit 1 ≥ 20 pt | ~25–45 pt; exit 1 varies a lot between seeds |
| 3.4 | Strong win B (adaptive_f05 +5 pt at full compute vs shuffled) | CI lower bound ≥ +5 pt | **FAIL** on both tasks; point difference within ±4 pt |
| 3.5 | Strong win A (≤ 2 pt drop at ≤ 80% blocks vs shuffled full depth) | point estimate | PASS on the point estimate on both tasks, but **not evidence for the curriculum**: shuffled's own τ curve already passes (Square b010: 56% at 76% blocks vs 57.5% at full depth). The fair test is adaptive vs shuffled at matched blocks (fig1) |
| 3.6 | Weak win (beats uniform_wr and fixed_e2h, ties shuffled) | CI version | FAIL on both tasks; point version is a coin flip |
| 3.7 | Concentrated sampling hurts | adaptive_f00 τ0 < shuffled τ0 by ≥ 3 pt (mean over seeds), on Square | PASS, weakly (~3–8 pt lower) |
| 3.8 | fixed_e2h does not beat shuffled | fixed_e2h τ0 ≤ shuffled τ0 + 2 pt on both tasks | PASS |

### Verdicts, Phase 3 (checked 2026-11-29, job 2400009, all 30 COMPLETED)

| # | Verdict | Actual |
|---|---|---|
| 3.1 | PASS | 30/30 eval.json, no resubmits, no tracebacks |
| 3.2 | **FAIL** on Square (Can PASS) | Shuffled τ0: Can 96 / 97 / 98.5 → **97.2%**; Square 60.5 / 41.5 / 40.5 → **47.5%** (< 50). The seed-0 probe (57.5%) was the lucky seed: seeds 1 and 2 are ~20 pt lower |
| 3.3 | PASS | Square shuffled exit 4 − exit 1: 52, 33, 28 → mean **37.7 pt** |
| 3.4 | PASS (predicted FAIL of the criterion; point within ±4) | Strong win B: Can **−1.5** [−3.5, +0.5]; Square **+3.7** [−5.0, +11.2] (paired bootstrap) |
| 3.5 | PASS (as predicted: point PASS, not evidence) | Strong win A point PASS on both, CI FAIL on both. Shuffled alone at τ 0.05 (~75% blocks) is at 97.2% on Can, so this criterion can't separate arms |
| 3.6 | PASS (predicted CI FAIL) | Weak win CI FAIL on both. Point: Can FAIL, Square PASS (+3.2 vs uniform_wr, +4.8 vs fixed_e2h) |
| 3.7 | **FAIL** | Square adaptive_f00 48.3% vs shuffled 47.5% (+0.8, not −3). f00 has the largest seed spread: 64 / 48.5 / 32.5 |
| 3.8 | PASS | fixed_e2h: Can 91.5 vs 97.2; Square 46.3 vs 47.5 |

**Matched-τ paired difference, adaptive_f05 − shuffled (per seed, t-CI over 3 seeds):** Can −1.5 / −1.2 / −1.2 / −1.0 at τ 0 / 0.05 / 0.1 / 0.2 (all CIs span 0). Square +3.7 / **+5.3** / **+5.0** / +1.2 at equal blocks (seeds: τ 0.1 −2, +8, +9), with CIs of ±15–26 pt. That is a positive but non-significant trend on Square, and a small, consistent, non-significant deficit on Can.

## Phase 3b/4b: Lift grid + Square seeds 3–9 (written 2026-11-29 before launch, approved by Ujwal)

Lift: main_grid indices 30–44 (5 arms × 3 seeds), frozen recipe. Square extension: shuffled and adaptive_f05, seeds 3–9 (`configs/square_seeds.yaml`), pooled with seeds 0–2 from results/main → n = 10 paired seeds.

**Pre-registered test (fixed now, not after seeing results):** the per-seed paired difference d = success(adaptive_f05) − success(shuffled), 200 rollouts each, same reset seeds.
- **Primary:** τ_test = 0 (full compute; the spec's strong-win-B comparison). Two-sided paired t-test over 10 seeds, plus a paired bootstrap over seeds and rollouts.
- **Secondary:** τ_test = 0.1 (matched compute, ~2.5 blocks; where the 3-seed trend was seen).
- Holm correction across the two; α = 0.05.
- "Significant" means the Holm-adjusted p < 0.05 **and** the bootstrap 95% CI excludes 0. Strong win B additionally needs the CI lower bound ≥ +5 pt.

| # | Expectation | Pass rule | My prediction |
|---|---|---|---|
| 4.1 | All 29 runs finish | 29 eval.json files | PASS |
| 4.2 | Lift is at ceiling for every arm | every arm's 3-seed mean τ0 ≥ 95% | PASS; all arms 97–100%, no criterion separates them |
| 4.3 | The Square +5 pt trend survives 10 seeds | primary or secondary test significant (rule above) | **FAIL**: the 10-seed mean d is +0 to +4 pt at both τ, CI includes 0. The 3-seed +5 was mostly seed noise (one seed at −2 to −5) |
| 4.4 | Strong win B on Square with 10 seeds | bootstrap CI lower bound ≥ +5 pt at τ0 | FAIL |
| 4.5 | Shuffled Square seed spread is real, not a seed-0 artefact | 10-seed SD of shuffled τ0 ≥ 7 pt | PASS; SD ~8–12 pt, mean ~45–50% |

### Verdict 4.2 (checked 2026-11-29, job 2405192, 15/15 COMPLETED)

| # | Verdict | Actual |
|---|---|---|
| 4.2 | PASS | Lift τ0, 3-seed mean: shuffled 98.7, uniform_wr 97.7, fixed_e2h 98.3, adaptive_f05 98.5, adaptive_f00 98.0. Exit 1 alone is 99–100% in every run, so Lift is solved with 1 block and can't separate arms |

### Verdicts 4.1, 4.3–4.5 (checked 2026-11-29, jobs 2405192 + 2405193, 29/29 COMPLETED; `scripts/seed_test.py` → results/square_seeds/seed_test.json)

| # | Verdict | Actual |
|---|---|---|
| 4.1 | PASS | 29/29 eval.json, no failures |
| 4.3 | PASS (the trend did not survive, as predicted; my range "+0 to +4" was ~1 pt too optimistic) | n = 10 paired seeds. **Primary τ0:** adaptive_f05 39.8% vs shuffled 40.2%, d **−0.4 pt**, t-CI [−6.1, +5.3], p 0.88 (Holm 1.0), bootstrap CI [−5.7, +4.8]. **Secondary τ0.1** (2.52 vs 2.57 blocks): d **−0.6 pt**, t-CI [−5.5, +4.4], p 0.81 (Holm 1.0), bootstrap CI [−5.2, +4.0]. Per-seed d at τ0: −5, +8.5, +7.5, +1, −10.5, −9.5, +2.5, +11, −10, +0.5. Not significant |
| 4.4 | PASS (criterion FAILs, as predicted) | Bootstrap CI lower bound −5.7 < +5 |
| 4.5 | PASS on the SD; the mean was off | Shuffled 10-seed SD **10.2 pt** (≥ 7). Mean 40.2% (I predicted 45–50%): seeds 3–9 average ~37%, so seeds 0–2 were above average |

**Lift in the Section-2 table:** strong win A PASSes even with uncertainty, but trivially: exit 1 alone is 99–100% on Lift for every arm, including shuffled. "fixed_e2h worst or near-worst" FAILs on Lift (98.3%, 3rd of 5); all arms are within 1 pt, so this is ceiling noise.
