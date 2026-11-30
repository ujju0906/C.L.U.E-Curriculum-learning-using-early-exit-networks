# C.L.U.E. v3: NOTES (audit + running log)

Spec: `clue_v3/CLUE_v3_AGENT_SPEC.md` (copied from `SHamitha's curryculum learning/CLUE_v3_AGENT_SPEC.md`).
Pre-registration: `clue_v3/PREREGISTRATION.md`. Unity: `/work/pi_bashima_umass_edu/ukonanurvina_umass_edu/adaptive_curriculum`.

## 1. Repository audit (spec §3.1, done 2026-11-29)

| item | finding |
|---|---|
| git commit | none: the enclosing git repo is `$HOME`, not this project. Runs record `code_sha1` (sha1 over `clue_v3/**/*.py` + `cifar10_early_exit/*.py`) instead |
| dependencies | Unity venv `venvs/clue`: python 3.12.3, torch 2.14.1+cu126, torchvision 0.29.1. Mac (CPU smoke only): torch 2.1.1, numpy 1.26.4, scipy 1.16.3 |
| hardware | v2 trained on Unity A100-80GB / L40S (bf16 autocast, channels_last, cudnn.benchmark) |
| data | CIFAR-100 (`data/cifar-100-python`), official 50k train → **fixed 45k train / 5k val** by `split_indices(50000, 5000, split_seed=0)`; 10k official test |
| split hashes | val ids sha1 `af768d8677c394fa`, train ids sha1 `8e4594bc7c4c98f9` (sha1 of int64 sorted ids, first 16 hex) |
| model | `cifar10_early_exit/model.py`: CIFAR ResNet-18 (3×3 stem, no maxpool), 4 stages of 2 BasicBlocks (64/128/256/512). Exits 1–3 after stages 1–3: 1×1 conv→128, BN, ReLU, GAP, Linear(128,100). Exit 4: GAP + Linear(512,100) |
| MACs (cum.) | 161.17 M / 299.59 M / 435.92 M / 570.19 M; plain ResNet-18 = 555.47 M → normalised 0.290 / 0.539 / 0.785 / 1.027 |
| preprocessing | train: RandomCrop(32, pad 4) + HFlip + normalise; eval: ToTensor + normalise (CIFAR-100 mean/std) |
| schedule | SGD 0.1 nesterov, momentum 0.9, wd 5e-4, cosine, batch 128, 15 or 40 epochs, sum of 4 CE losses, bf16 autocast |
| checkpoints | `results/c100/{e40,e15}/<arm>/s{0,1,2}/final.pt` on Unity, all 24 present. Local Mac has final.pt for e40 only. **No per-epoch checkpoints** (ckpt.pt deleted at the end of each run), so the spec's learning-dynamics/forgetting analysis can't be done from existing artifacts. `history.jsonl` only has val per-exit acc every 5 epochs |
| v2 evidence | `EXPECTATIONS.md`, `NOTES.md`, `results/c100/report/{effect_sizes,convergence}.csv`, figures 1–4 |
| earlier work | `../Vision Transformer Approach/*.ipynb` (curriculum_early_exit_exp_2-2, per-exit-sampling-cl, sigma_sweep) are separate earlier experiments; do not assume shared architecture. `../DESIGN.md`, `../looped-curriculum-brief.md` = looped-model track (§12), not started |
| missing | original project proposal (not found); per-epoch checkpoints; latency harness (Phase 2+) |
| code drift | the Mac `cifar10_early_exit/{data,train}.py` contains an unsynced, never-run "v3 sampler" (SystematicSampler, depth refresh, `configs/sweeps/c100_v3.yaml`). Unity has exactly the v2 code that produced the checkpoints. v3 only imports functions identical in both (IndexedCIFAR10, transforms_for, split_indices, STATS, cumulative_flops, _heads_macs, exit_depth, eval). Unity's v2 code was left untouched |

### Naming
The repo already uses "v3" for that sampler sweep, so this project lives in `clue_v3/` (spec: `v3/`), with results
in `results/clue_v3/` (spec: `results/v3/`). Historical results and checkpoints are only read, never written.

## 2. Layout (Phase 0/1 so far)
```
clue_v3/
  common.py                 paths, code/ckpt/split hashing, run metadata, checkpoint loading
  data/cache_exits.py       frozen-backbone exit cache (fp32 deterministic) + bf16 replay of v2 eval + BN-frozen check
  analysis/phase0.py        Gate A audit: reproduction, MACs, splits, Welch vs paired effect sizes
  analysis/oracle.py        lambda-oracle, exact budget frontier, cheapest-correct, agree-with-final oracle
  analysis/phase1.py        failure taxonomy, depth signals, calibration, baselines, oracle gap, Gate B
  evaluation/routing.py     global / temperature / per-exit threshold routing, Pareto, cross-fitting
  evaluation/metrics.py     taxonomy, strict depth, ECE/Brier, AUROC
  evaluation/plots.py       Phase 1 figures
  tests/test_phase01.py     13 unit tests (run locally: PYTHONPATH=. python3 -m pytest clue_v3/tests)
slurm/clue_v3_phase01.sbatch
results/clue_v3/{cache,phase0,phase1}/
```
Not yet built (needs Gate B approval): models/halting.py, training/{objectives,curriculum,train_gate,train_joint}.py,
scripts/run_grid.py.

## 3. Log
### 2026-11-29
- Unit tests 13/13 pass locally (oracle ties/all-wrong/overthinking, exact budget frontier vs lambda sweep, final exit
  forced, per-exit grid = brute force, strict depth = v2 implementation, MACs hand-checked, split determinism, frozen
  BN + feature/logit consistency + determinism in caching, phase1 refuses test split).
- CPU smoke (`results/clue_v3_smoke/`, 2 e40 runs × 300 images/split): cache → phase0 → phase1 → plots OK;
  skip-if-exists OK; Welch effect sizes reproduce historical `effect_sizes.csv` exactly (40/40 rows).
- Submitted Phase 0/1 job **2394258** (1 GPU, 24 checkpoints).
- Job 2394258 COMPLETED on gpu044 (A100) in 11.5 min (~0.2 GPU-h): cache (3.5 GB on Unity), phase0, phase1, plots.
- Bug: the cross-fit used the full-split target, so 53/72 cells were empty (a 2.5k half's full-depth accuracy can be
  > 1 pp below the full split's). Fixed to a fold-relative target and reran phase1 locally from the pulled val.npz
  (0 empty). Checker output: `results/clue_v3/prereg_check.txt`.

### Gate A: PASS (A1–A7)
bf16 replay ≤ 0.08 pp of historical; fp32 ≤ 0.24 pp; deterministic; backbone and BN unchanged; split hashes match;
Welch effect sizes reproduce effect_sizes.csv exactly (paired: 8/40 CIs exclude 0 vs Welch 9/40, uncorrected).

### Gate B: headroom exists (R0 = e40 shuffled, val, seeds 0–2)
| | s0 | s1 | s2 |
|---|---|---|---|
| final / union acc | 0.717 / 0.812 | 0.728 / 0.810 | 0.727 / 0.810 |
| cost@target: oracle / agree-oracle / per-exit θ / global θ | .338/.480/.564/.624 | .342/.474/.608/.643 | .344/.477/.609/.656 |
| oracle saving vs best baseline | 40.0% | 43.8% | 43.6% |
| agree-oracle saving | 14.9% | 22.1% | 21.7% |
Other arms/budgets are similar (oracle saving 40–51%). Prediction misses: B7 (per-exit beats global by up to 9.7%,
predicted ≤ 5%; temperature scaling hurts), B8 (marginal: cross-fit s1 −1.58 pp vs −1.5 limit), B9 (AUROC 0.79 vs
0.80–0.88). Key risk B10: exit-1 confidence cannot separate rescuable from hopeless errors (AUROC ≈ 0.50), and train-set
outputs are in-sample (exits 3–4 at 99%), so Phase 2 needs pooled features and a held-out gate-training split.
**Stopped at Gate B; Phase 2 awaits approval.**

## Phases 2–4 (approved by the user 2026-11-29: "go ahead with the rest of the implementation")
- New code: models/halting.py (GateSet, stop_probs, HaltingResNet with real early exit + active-batch compaction),
  training/{objectives,curriculum,train_gate,train_joint}.py, evaluation/{aggregate,latency}.py,
  scripts/{frozen_pilot,run_grid}.py. Tests: 23/23 (adds: p sums to 1 + extremes, hand-computed objective, decision
  gain/oracle targets/masks, curriculum endpoints + mean-one + permuted keeps distribution, schedules with equal
  integrals, backbone_forward = model(x), no future info in gates, simulated = real routing, train_gate never opens test.npz).
- Dev findings on V, seed 0 (exploratory, disclosed in PREREGISTRATION_phase234.md): feature gates overfit the 2.5k
  gate-train half (G acc 0.78 vs V 0.65–0.70); confidence-only gate ≈ confidence threshold (0.538/0.608/0.606 vs
  0.577/0.600/0.600 cost@target, seeds 0–2); agreement history doesn't help. Soft curriculum weights (floor 0.5) are
  mild (ESS 0.96–0.99) and uniform after mid-training, so frozen gates converge to near-identical solutions.
- Joint CPU smoke (512 imgs, 3 epochs, arms A and D) OK; kill-and-resume reproduces the uninterrupted loss bit-exactly.
- Submitted: frozen pilot CPU job **2398554**; joint λ pilot (A, λ ∈ {0.5,1,2,4}, seed 0) GPU array **2398555**.
- Frozen pilot 2398554 cancelled: 8 torch threads on an oversubscribed CPU node (load 212) made one 8-s run take > 4 min. Resubmitted with 8 single-threaded worker processes.
- gpu035 (L40S) failed the CUDA preamble ("busy or unavailable"); excluded, task 0 rerun as 2398597.
- Frozen pilot **2398604** done in 1.9 min (153 runs, 8 single-thread workers). λ* (frozen) = 0.3.
  F2 (3 backbones × 3 gate seeds): A 0.584, B 0.583, E/F/G 0.583–0.584, B_ce 0.583, C 0.616, C_step 0.616, D 0.605;
  confidence 0.592. B−A −0.001 [−0.004, +0.002]; C−A +0.033 [+0.007, +0.058]; C_step ≈ C, so the warmup penalty on
  frozen gates comes from reduced λ exposure, not ordering. A_bce is identical for every λ ≤ 0.5 (with 0/1 loss the
  oracle label = cheapest-correct exit for all λ < 1/(C4−C1) ≈ 1.36). A_trainsrc ≈ A (in-sample training didn't hurt
  the logits-only gate).
- Joint λ pilot (A, seed 0): λ* = 1.0. **Early collapse in joint training:** all routing to exit 1 for the first
  epochs at every λ; recovers by epoch ~10 (λ 0.5) / ~12 (λ 1); permanent at λ 2 and 4 (τ0.5 acc 0.56 vs full 0.71 at
  epoch 39). The pre-registered collapse flag therefore fires for every λ (J3 fails as defined; reported, not redefined).
- Launched joint pilot **2398699** (A/B/C/D × seeds 0–2 at λ 1.0) + latency **2398700** (afterok). GPU jobs so far: 18.
- Joint pilot 2398699 (12/12 COMPLETED, 7.5–8.5 min each on L40S/A100) + latency 2398700 COMPLETED.
  Checker: results/clue_v3/prereg_check_phase234.txt. Summary + Gate D proposal: clue_v3/REPORT_pilot.md.
  Constant λ = 1 (A, B): > 90% exit-1 routing for 19–35 of 40 epochs; warmup (C, D): 0 epochs; C − A final-exit acc
  +1.7 pp [−1.0, +4.3]. No arm beats R0 + confidence thresholds on frontier area; joint gates ≈ −0.25 pp area vs own
  confidence. Batch-1 GPU latency: early exit slower than full depth (1.87 vs 1.37 ms); batch-500 throughput unchanged.
- **Stopped at Gate D.** Total ≈ 2.5 GPU-h, 18 GPU jobs.
