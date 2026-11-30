# C.L.U.E. — Curriculum Learning Using Early Exits

COMPSCI 682 (Neural Networks) course project, UMass Amherst, Fall 2026.

Early-exit networks attach small prediction heads partway through a model, so easy inputs can be answered early and save compute. Curriculum learning changes the order or weighting of training data, usually easy before hard. This repo asks one question across several settings:

> Can curriculum learning make early-exit models better at deciding how much computation each input needs?

We tested it on CNNs and ViTs for image classification, on a transformer robot policy, on learned halting gates, and on a looped language model trained with RL. Every experiment was pre-registered, run with at least 3 seeds, and compared against shuffled training and a matched-sampler control.

---

## TL;DR

| Track | Folder | Question | Verdict |
|---|---|---|---|
| Fixed easy-to-hard, across architectures | `Vision Transformer Approach/` | Does easy-to-hard help shallow exits and hurt deep ones, in ResNet-18 and ViT? | Easy-to-hard **hurts deep exits** in both (−1.8 pt ResNet, up to −2.5 pt ViT). Small exit-1 gain only at short budgets. |
| Adaptive exit-depth curriculum (images) | `adaptive_curriculum/` | Does sampling images at the model's current "exit-depth frontier" beat shuffled training? | **No effect** on CIFAR-10 or CIFAR-100. Gaps within seed noise; sampling with replacement costs ~0.6 pt. |
| Adaptive curriculum (robotics) | `Adap curr Transformer Robot/` | Does the same sampler help an early-exit robot policy, where difficulty varies within each episode? | **No effect** on Lift, Can or Square (10-seed Square test: −0.4 pt, CI [−5.7, +4.8]). |
| Curriculum for adaptive computation (C.L.U.E. v3) | `adaptive_curriculum/clue_v3/` | Can curriculum help learned stop gates and joint training? | Oracle shows **42% compute headroom**, but learned gates **tie** confidence thresholds. A compute-cost warmup **removes premature halting collapse**, but does not improve the trade-off. |
| Curriculum RL for looped LMs | `looped-curriculum/` | Does a curriculum stop a looped LM from going "lazy" (always 1 loop) under a loop cost? | Data curriculum **does not** stop collapse. λ warmup does, but the model locks onto a fixed loop count. Loops never rise with difficulty. |
| CoT necessity (side project) | `Sumukh's Adaptive Curriculum/` | Does compression delete chain-of-thought sentences in order of how little the answer depends on them? | Gate 0 **STOP**: H1 and H2 fail. |

The overall finding: across five settings, curriculum on data order or sample weighting did not beat shuffled training. The one robust positive effect is a curriculum on the **objective** (warming up the compute penalty), which prevents premature halting collapse in both the ResNet joint training and the looped LM.

---

## Repository map

```
.
├── README.md                          ← this file
├── DESIGN.md                          design doc for the looped-model track
├── looped-curriculum-brief.md         original brief for the looped-model track
├── UNITY.md                           Unity HPC cluster notes (SSH, partitions, GPUs, Slurm)
│
├── Vision Transformer Approach/       Track 1: fixed easy-to-hard, ResNet-18 vs ViT (CIFAR-10)
│   ├── *.ipynb                        original ResNet-18 notebooks (source of truth for the pipeline)
│   ├── VIt_Approach.md                spec for the cross-architecture study
│   └── clue-xarch/                    code, configs, results, NOTES
│
├── adaptive_curriculum/               Track 2 + Track 4
│   ├── cifar10_early_exit/            multi-exit ResNet-18, adaptive sampler, training, eval
│   ├── configs/ scripts/ slurm/       sweeps, collection, expectation checker, Slurm templates
│   ├── DESIGN.md  implementation_details.md  EXPECTATIONS.md  NOTES.md
│   ├── results/main/                  v1: CIFAR-10
│   ├── results/c100/                  v2: CIFAR-100 (e15, e40, report/)
│   ├── clue_v3/                       Track 4: curriculum-guided adaptive computation
│   └── results/clue_v3/               phase0, phase1, frozen_pilot, joint
│
├── SHamitha's curryculum learning/    CLUE_v3_AGENT_SPEC.md: the spec that clue_v3 implements
│
├── Adap curr Transformer Robot/       Track 3: adaptive curriculum for an early-exit robot policy
│   ├── early-exit-robot-implementation-spec.md
│   └── clue-robo/                     code, configs, results, EXPECTATIONS, NOTES
│
├── looped-curriculum/                 Track 5: curriculum RL for a looped LM (Ouro-1.4B)
│
├── oracle_halting/                    standalone oracle + halting-head scripts (template, not run)
│
└── Sumukh's Adaptive Curriculum/      side project: CoT necessity (Gate 0)
```

Checkpoints, caches and datasets (`*.pt`, `*.npz`, `*.hdf5`, `data/`, `cache/`) are git-ignored. They live on Unity under `/work/pi_bashima_umass_edu/`.

---

## How the tracks connect

```
Original notebooks: ResNet-18, CIFAR-10, fixed easy-to-hard (1 seed)
        │  "helps exit 1, hurts exits 2–4"
        ▼
Track 1: same study, 3 seeds, + ViT and random-pacing control
        │  confirmed: fixed easy-to-hard hurts deep exits
        ▼
Track 2: replace fixed difficulty with a live, adaptive "exit-depth" signal
        │  CIFAR-10 v1 → CIFAR-100 v2: null
        ├──────────────────────────────┐
        ▼                              ▼
Track 3: robot policy             Track 4 (C.L.U.E. v3): curriculum on the
(uneven difficulty): null         stopping decision and the compute penalty
                                       │  warmup prevents collapse
                                       ▼
                                  Track 5: same idea for looped LMs + RL
```

---

## Track 1 — Fixed curriculum across architectures

Folder: [`Vision Transformer Approach/`](<Vision Transformer Approach/>)

**Question.** The original ResNet-18 notebooks (1 seed) found that easy-to-hard training helps exit 1 by ~1 pt and hurts exits 2–4 by 1–3 pt. Is that real, and does it hold for a ViT?

**Setup.** CIFAR-10. 4-exit ResNet-18 (ported unchanged from the notebooks) and a from-scratch early-exit ViT. Difficulty from 2-fold reference-model loss. Arms: `baseline` (random), `curriculum` (easy→hard), `anti` (hard→easy), `random_pacing` (same pacing, random order), `perexit_sigma1` (each exit's loss weighted to a difficulty band). ResNet budgets 6–50 epochs, ViT 25/50/100 epochs, 3 seeds.

**Results** (curriculum − baseline, exit accuracy in pt, mean ± SD over 3 seeds; full table in `clue-xarch/results/figures/2_delta_table.md`):

| Arch | Epochs | Exit 1 | Exit 2 | Exit 3 | Exit 4 |
|---|---|---|---|---|---|
| ResNet-18 | 6 | +1.52 ± 0.72 | −1.62 ± 0.67 | −2.95 ± 0.35 | −2.75 ± 0.18 |
| ResNet-18 | 40 | +0.03 ± 0.33 | −1.14 ± 0.56 | −1.80 ± 0.31 | −1.79 ± 0.25 |
| ViT | 25 | +0.63 ± 0.36 | −0.21 ± 0.33 | −0.32 ± 0.28 | −0.33 ± 0.38 |
| ViT | 100 | −1.37 ± 0.22 | −2.44 ± 0.52 | −2.42 ± 0.49 | −2.49 ± 0.42 |

- The ResNet pattern reproduces (all per-exit numbers within 0.73 pt of the notebooks). The exit-1 gain only survives at very short budgets.
- In the ViT, easy-to-hard gets **worse** with longer training. At 100 epochs it ends with the highest train loss: the hardest data arrives late, when the cosine LR is already low.
- `random_pacing` also loses accuracy, so part of the damage comes from seeing less data early, not from ordering.
- Per-exit loss weighting at σ = 1 is neutral (±0.25 pt).
- At matched compute (30/40/50% of MACs), curriculum is never better except ViT b25 at 30% (+0.33 pt).

Key files: `clue-xarch/README.md`, `clue-xarch/NOTES.md`, `clue-xarch/results/figures/` (`1_headline`, `3_acc_vs_compute_b50`, `4_budget`, `6_exit_agreement_b50`).

---

## Track 2 — Adaptive exit-depth curriculum (CIFAR)

Folder: [`adaptive_curriculum/`](adaptive_curriculum/) · spec: `implementation_details.md` · design: `DESIGN.md` · log: `NOTES.md`

**Idea.** Replace the fixed difficulty score with a live one. Each training image gets an **exit depth**: the first exit whose prediction already agrees with the final exit (EMA-smoothed, updated for free from each forward pass). An adaptive sampler up-weights images at the "frontier" (medium depth, or depth still changing), mixed with a uniform floor.

**Model.** CIFAR ResNet-18 with exits after stages 1–3 (1×1 conv → 128, BN, ReLU, GAP, linear) and the final head. Cumulative cost per exit: 29% / 54% / 78% / 103% of plain ResNet-18 MACs.

**Arms.** `shuffled` (permutation), `uniform_replacement` (adaptive sampler with uniform weights, the fair control), `adaptive_floor_0.5`, `adaptive_floor_0.0`.

### v1: CIFAR-10, 40 epochs, 3 seeds (`results/main/`)

| Arm | Exit 1 | Exit 4 (final) | Acc @ θ=0.9 | MACs @ θ=0.9 |
|---|---|---|---|---|
| shuffled | 0.850 | **0.939 ± 0.003** | 0.933 | 44.5% |
| adaptive_floor_0.5 | 0.847 | 0.937 ± 0.003 | 0.932 | 45.2% |
| adaptive_floor_0.0 | 0.850 | 0.936 ± 0.001 | 0.932 | 45.0% |

No effect. The depth signal collapses: by epoch 40, 92–95% of images have depth 1, so the frontier is tiny.

### v2: CIFAR-100, 15 and 40 epochs, 3 seeds (`results/c100/`, pre-registered in `EXPECTATIONS.md`)

v2 fixes the collapse with a `strict` depth (exits k..4 agree and the final exit is correct) and a rank-based frontier, and adds the `uniform_replacement` control.

| Arm | Final acc, 40 ep | Final acc, 15 ep | Min ESS/N | Unique samples/epoch |
|---|---|---|---|---|
| shuffled | **0.7345 ± 0.0026** | **0.6818 ± 0.0027** | 1.00 | 1.00 |
| uniform_replacement | 0.7286 ± 0.0018 | 0.6712 ± 0.0048 | 1.00 | 0.63 |
| adaptive_floor_0.5 | 0.7322 ± 0.0042 | 0.6778 ± 0.0062 | 0.91 | 0.62 |
| adaptive_floor_0.0 | 0.7261 ± 0.0016 | 0.6720 ± 0.0024 | 0.71 | 0.57 |

- H1 (adaptive beats random), H1b (short budget) and H1-ee (early-exit trade-off): **not supported**, as pre-registered.
- Sampling with replacement costs accuracy: uniform_replacement − shuffled = −0.59 pt (40 ep, p = 0.038).
- The frontier weighting recovers part of that cost (+0.36 pt vs its control, p = 0.27) but not all of it.
- Removing the floor hurts: floor 0.0 is reliably worse than shuffled (−0.84 pt, p = 0.014).
- Feedback loop: hard samples get down-weighted, are seen less, and their depth goes stale.
- Accuracy-vs-compute curves overlap at every θ. Early exit itself works: shuffled stays within 1 pt of full accuracy at ~69% of MACs.

Key files: `results/c100/report/` (`1_convergence`, `2_effect_sizes`, `3_accuracy_vs_compute`, `4_sampler_behaviour`, `effect_sizes.csv`), `scripts/check_expectations.py`.

---

## Track 3 — Adaptive curriculum for an early-exit robot policy

Folder: [`Adap curr Transformer Robot/`](<Adap curr Transformer Robot/>) · spec: `early-exit-robot-implementation-spec.md` · code: `clue-robo/`

**Why robotics.** CIFAR difficulty may be too uniform for the sampler to matter. In robot demos, most steps are easy (free-space motion) and a few are hard (grasping, insertion), so difficulty varies sharply within each episode.

**Setup.** robomimic multi-human (MH) low-dim datasets: Lift, Can, Square. Early-exit transformer policy (4 pre-LN blocks, d = 256, action head per block, action chunks). Exit depth = first block whose action agrees with the final block within τ. Arms: `shuffled`, `uniform_wr`, `fixed_e2h`, `adaptive_f05`, `adaptive_f00`. 3 seeds, 200 rollouts per evaluation, training budget ×0.10 of robomimic's. A BC-RNN baseline (`results/baseline/`) checks the data pipeline.

**Results** (success rate at full depth, mean ± SD over 3 seeds; `clue-robo/results/main/`):

| Task | shuffled | uniform_wr | fixed_e2h | adaptive_f05 | adaptive_f00 |
|---|---|---|---|---|---|
| Lift | 98.7 ± 1.2 | 97.7 ± 0.8 | 98.3 ± 1.3 | 98.5 ± 0.9 | 98.0 ± 0.9 |
| Can | 97.2 ± 1.3 | 95.8 ± 3.3 | 91.5 ± 5.6 | 95.7 ± 2.5 | 96.0 ± 1.7 |
| Square | 47.5 ± 11.3 | 48.0 ± 5.1 | 46.3 ± 5.3 | 51.2 ± 3.9 | 48.3 ± 15.8 |

- **Gate 0 passes:** exit depth really does spike right before the gripper event (Square: 2.0 → 3.35), so the signal is meaningful.
- Every pre-registered "win" criterion **fails** once uncertainty is included (`results/main/criteria.md`).
- The 3-seed +3.7 pt on Square was noise: a pre-registered **10-seed** test gives adaptive_f05 − shuffled = −0.4 pt (CI [−5.7, +4.8]).
- The sampler barely changes the data mix: ESS/N ≈ 0.89, near-grasp share 12.3% → ~14% on Can.

Key files: `clue-robo/results/main/figures/` (`fig1_success_vs_compute`, `fig2_per_exit_success`, `fig3_gate0_*`, `fig4_ess_and_near_grasp_share`), `clue-robo/EXPECTATIONS.md`.

---

## Track 4 — C.L.U.E. v3: curriculum-guided adaptive computation

Folder: [`adaptive_curriculum/clue_v3/`](adaptive_curriculum/clue_v3/) · spec: `CLUE_v3_AGENT_SPEC.md` (also in `SHamitha's curryculum learning/`) · report: `REPORT_pilot.md` · pre-registrations: `PREREGISTRATION.md`, `PREREGISTRATION_phase234.md`

**Idea.** Tracks 2–3 used curriculum to choose which samples to train on. v3 uses curriculum to teach the **stopping decision** instead: a learned gate decides stop/continue at each exit under an explicit compute penalty, and the curriculum orders stopping decisions by difficulty or ramps up the penalty. Reuses the 24 CIFAR-100 v2 checkpoints. Validation set only; the test set was never touched.

The work ran in gated phases:

| Phase | What | Result |
|---|---|---|
| 0 — Audit (Gate A) | Reproduce v2 from cached exit outputs; check MACs, splits, determinism | **Pass.** Reproduces within 0.08 pp. |
| 1 — Oracle (Gate B) | How much could a perfect exit rule save? | **Headroom exists.** Oracle needs 0.34 of plain compute vs 0.56–0.61 for the best confidence thresholds (−42%). An oracle that only has to match the final answer saves 15–22%. |
| 2–3 — Frozen gates (Gate C) | Learned gates on frozen backbones; decision, permuted, conventional and reverse curricula; cost warmup | **Tie** with confidence thresholds. Curricula ±0.001. Warmup is worse on frozen gates (+0.033 cost). |
| 4 — Joint training | Backbone + gates from scratch; constant vs warmup λ; uniform vs decision curriculum | Warmup **removes premature collapse** (0 vs 19–35 collapsed epochs) and adds +1.7 pp final accuracy, but **no arm beats** thresholding the v2 backbone. |

**Phase 1 failure taxonomy** (CIFAR-100 validation, 40 epochs, mean of 3 seeds; `results/clue_v3/phase1/summary.csv`):

| Arm | Final acc | Correct at any exit | Never correct | Rescued by depth | Overthinking | Oracle cost | Best threshold cost |
|---|---|---|---|---|---|---|---|
| shuffled | 0.724 | 0.811 | 18.9% | 29.5% | 11.5% | 0.341 | 0.594 |
| uniform_replacement | 0.722 | 0.809 | 19.1% | 29.3% | 11.9% | 0.341 | 0.595 |
| adaptive_floor_0.5 | 0.720 | 0.802 | 19.8% | 28.2% | 10.8% | 0.339 | 0.590 |
| adaptive_floor_0.0 | 0.722 | 0.797 | 20.3% | 26.6% | 10.1% | 0.338 | 0.615 |

The groups are nearly identical across arms: the curriculum did not change how the network uses its exits, which explains the overlapping curves in Track 2. The headroom is real (~9–10 pp more accuracy at the same cost for the oracle), but exit-1 confidence cannot tell fixable errors from hopeless ones (AUROC ≈ 0.50), so a deployable gate can't reach it.

**Joint training** (`results/clue_v3/joint/pilot/`, λ = 1.0, 3 seeds):

| Arm | Final val acc (s0/s1/s2) | Epochs with > 90% routed to exit 1 | Frontier area vs R0 confidence |
|---|---|---|---|
| A: uniform, constant λ | .722 / .706 / .717 | 29 / 35 / 19 of 40 | −0.65 pp |
| B: decision curriculum, constant λ | .713 / .718 / .726 | 28 / 32 / 27 | −0.21 pp |
| C: uniform, λ warmup | .728 / .734 / .733 | **0 / 0 / 0** | −0.65 pp |
| D: decision curriculum, λ warmup | .731 / .725 / .727 | **0 / 0 / 0** | −0.67 pp |

**Latency (A100, bf16).** Real early exit matches simulated routing (99.3–99.9% same exit). At batch size 1 it is *slower* than full depth (1.87 vs 1.37 ms) because each exit decision forces a GPU→CPU sync. At batch 500, throughput is unchanged. MAC savings do not become wall-clock savings for a model this small.

**Verdicts.** H1 (curriculum improves the frontier): not supported. H2 (warmup reduces premature stopping): mechanism strongly supported in joint training, no frontier gain. H3 (decision difficulty beats classification difficulty): not supported. Null (no practical gain over tuned thresholds): supported. Stopped at Gate D; proposed next steps are in `REPORT_pilot.md`.

Key files: `results/clue_v3/phase1/figures/` (`1_frontier_oracle_vs_thresholds`, `2_failure_taxonomy`, `3_cost_at_target`), `results/clue_v3/prereg_check*.txt`, `results/clue_v3/frozen_pilot/`.

---

## Track 5 — Curriculum RL for looped language models

Folder: [`looped-curriculum/`](looped-curriculum/) · design: root `DESIGN.md`, `looped-curriculum-brief.md` · results: `results/verdict.md`

**Idea.** A looped model reuses one block k times. With RL reward `correct − λ·k`, the policy can go "lazy" and pick k = 1 for everything. Does an easy-to-hard curriculum prevent that?

**Setup.** Ouro-1.4B with a learned loop head, GRPO, K_max = 4. A zero-shot probe chose **arithmetic** (levels 1–4 = number of operators) over Countdown, because on Countdown extra loops barely helped. λ_max = 0.05, chosen on validation before training. Arms: `baseline`, `data_curr`, `lam_warmup`, `curriculum_full` (both). 3 seeds, 500 test problems per level. Score S = accuracy − 0.05 × mean loops.

| Arm | Accuracy | Mean loops | Collapsed seeds (k = 1) | S |
|---|---|---|---|---|
| untrained, best fixed k = 3 | 0.537 | 3 | — | 0.387 |
| baseline | 0.458 ± 0.009 | 1.00 | 3/3 | 0.408 ± 0.009 |
| data_curr | 0.452 ± 0.007 | 1.00 | 3/3 | 0.403 ± 0.007 |
| lam_warmup | 0.597 ± 0.001 | 3.33 | 0/3 | 0.430 ± 0.029 |
| curriculum_full | 0.588 ± 0.022 | 3.67 | 0/3 | 0.405 ± 0.014 |

- The **data curriculum does not stop lazy collapse**. The **λ warmup does**, raising accuracy by +14 pt.
- But the loop head commits to one global k within ~10–20 steps and never explores again. **Loops never rise with difficulty** in any arm (k(L4) − k(L1) = 0).
- About 85% of GRPO groups are "dead" (all rollouts tie), so the learning signal is sparse. A fair test needs a loop head that keeps exploring (v2, not run).

Figures: `results/figures/` (`1_acc_vs_loops`, `2_loops_vs_difficulty`, `3_training_curves`, `5_forced_k_by_level`).

---

## Side project — CoT necessity (Gate 0)

Folder: [`Sumukh's Adaptive Curriculum/`](<Sumukh's Adaptive Curriculum/>) · brief: `GATE0_BRIEF.md` · code and log: `cot-necessity/`

A separate question, not about curriculum: when reasoning models are trained to be brief, do they first delete the chain-of-thought sentences the answer depends on least (for example, sentences disclosing a hint)?

**Setup.** Qwen3-4B (thinking), 400 MMLU-Pro STEM questions, simple and complex hints. Necessity of a sentence = drop in log p(hinted answer) when that sentence is removed. Pre-registered in `EXPECTATIONS_v3.md`.

**Result: STOP.** H1 fails (simple-hint disclosures are not lower-necessity: δ = 0.042, CI [−0.020, 0.104]). H2 fails (necessity-ranked pruning does not erase disclosures: −1.6 pt). Exploratory diagnostics show the measure saturates: in 62% of simple-hint traces the answer is fixed from the first sentence. A non-saturating follow-up is drafted in `PROPOSAL_gate0b.md` (not run).

---

## Other folders

- **`SHamitha's curryculum learning/`** holds `CLUE_v3_AGENT_SPEC.md`, the research spec for Track 4. The implementation and results are in `adaptive_curriculum/clue_v3/`.
- **`oracle_halting/`** is a standalone, model-agnostic version of the oracle diagnostic and a frozen halting head (MLP on confidence features). It is a template: `adapter.py` and `checkpoints.txt` are not filled in, and it has not been run. Track 4 Phase 1 already ran a fuller version of this analysis on the real checkpoints.
- **`UNITY.md`** has cluster notes: SSH config, GPU partitions, storage paths, Slurm templates.

---

## Conventions

Every track follows the same workflow:

- **Pre-registration.** Expectations and pass/fail rules are written before any run (`EXPECTATIONS*.md`, `PREREGISTRATION*.md`) and checked by script afterwards. Failures are reported, not redefined.
- **Running logs.** Each track's `NOTES.md` records what ran, Slurm job IDs, numbers, bugs and deviations.
- **Controls.** Shuffled training, a matched sampler with uniform weights (to separate weighting from sampling with replacement), and random pacing.
- **Seeds and statistics.** 3 seeds minimum, mean ± SD, Welch or paired bootstrap CIs. Short-budget and single-seed effects are treated as exploratory.
- **Results layout.** `results/<sweep>/<arm>/s<seed>/` with `config.json`, `eval.json` (done marker), training logs and, on Unity, checkpoints. Runs skip themselves if `eval.json` exists and resume from checkpoints.
- **Compute.** Unity HPC (L40S / A100 / H100). Each track's `README.md` has exact reproduce commands.

## Main takeaways

1. **Fixed easy-to-hard ordering hurts deep exits** in both CNNs and ViTs, and the damage grows with training length in ViTs.
2. **Adaptive curricula based on exit depth have nothing to act on.** They barely change the data mix (ESS ≥ 0.89) and the network uses its exits the same way afterwards. This holds for images and for robot policies, where difficulty is very uneven.
3. **The headroom is in the exit rule, not the training order.** A perfect router would save ~42% compute, but neither confidence thresholds nor learned gates can identify which errors more depth would fix.
4. **Curriculum on the objective works where curriculum on data does not.** Warming up the compute penalty prevents premature halting collapse in both early-exit ResNets and looped LMs. It improves accuracy, but has not yet produced a better accuracy–compute trade-off.
5. **MAC savings are not latency savings** for small models on GPUs.
