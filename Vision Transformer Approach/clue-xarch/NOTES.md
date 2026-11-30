# NOTES.md — running log

Locations
- Local: `~/Downloads/682 Neural Network Project/Vision Transformer Approach/clue-xarch/`
- Unity: `/work/pi_bashima_umass_edu/ukonanurvina_umass_edu/clue-xarch/` (code, data/, cache/, results/, logs/)
- Unity venv: `/work/pi_bashima_umass_edu/ukonanurvina_umass_edu/venvs/clue` (python/3.12.3 module,
  torch 2.14.1+cu126, torchvision 0.29.1, fvcore). Built by CPU job 2315774.
- Not a git repo of its own (the enclosing repo is $HOME, intentionally not used). Each eval.json logs
  `code_sha` = sha1 of all `src/**/*.py` instead of a git hash, plus package versions, host, GPU, Slurm ids.

## 2026-11-26 — setup

### Friend's notebooks (source of truth) vs spec
- Files received: `curriculum_early_exit_exp_2-2.ipynb` (= spec's exp1), `sigma_sweep.ipynb`,
  `per-exit-sampling-cl.ipynb`. **`sigma_sweep.ipynb` and `per-exit-sampling-cl.ipynb` have identical
  source code**; `per-exit-sampling-cl` is the executed copy (with outputs), `sigma_sweep` has none.
  The friend's "experiment 2" (σ=0.30 per-exit weighting, results2/) is not among the files; only its
  numbers are quoted in the sigma-sweep markdown (exit 1 −1.77 at 6 ep, −5.09 at 12 ep).
- exp1 code matches spec 3.1–3.8 line by line (model, data, scoring, pace, sampler, loss, evaluate, MACs).
  Details the spec leaves implicit, all taken from the notebook:
  - OneCycleLR uses PyTorch defaults (pct_start 0.3, cos anneal, cycle_momentum=True 0.85–0.95,
    div_factor 25, final_div 1e4). Reference scorer: `total_steps = epochs * len(loader)` on the half set.
  - `set_seed(seed)` is called again inside each fold's `train_reference`, so both fold models start
    from the same init. Difficulty is scored **once, with seed 0**, and reused for every training seed
    (QUICK=False also uses only `compute_difficulty(seed=0)`). Kept: `score_seed: 0` in configs.
  - AMP fp16 + GradScaler on GPU; scoring CE is computed in fp32 on fp16 logits.
  - Full runs (QUICK=False) use REF_EPOCHS=6, quick runs 4.
- Friend's exp1 printed results (seed 0, T4, torch 2.14.1+cu130), per-exit top-1 %:

| budget | arm | e1 | e2 | e3 | e4 |
|---|---|---|---|---|---|
| 6 | baseline | 69.20 | 80.71 | 85.74 | 86.43 |
| 6 | curriculum | 70.24 | 79.70 | 83.04 | 83.34 |
| 6 | anti | 65.51 | 79.90 | 85.75 | 86.85 |
| 12 | baseline | 75.76 | 87.34 | 90.06 | 90.46 |
| 12 | curriculum | 76.05 | 85.96 | 88.12 | 88.36 |
| 12 | anti | 73.86 | 87.23 | 90.28 | 90.81 |
| 24 | baseline | 79.38 | 90.64 | 92.47 | 92.55 |
| 24 | curriculum | 79.44 | 89.14 | 90.38 | 90.69 |
| 24 | anti | 79.56 | 90.17 | 92.54 | 92.58 |

  Friend's scorer (ref4, seed 0): percentiles {1: 0.0002, 10: 0.0035, 25: 0.0269, 50: 0.2215,
  75: 0.9706, 90: 2.1877, 99: 4.9039}; 16.7% of samples have loss < 0.01; folds ~55 s on a T4.
  Sigma sweep (2 seeds, 6 ep) baseline: 68.57 / 80.49 / 85.71 / 86.29; σ=1.0: 69.31 / 80.49 / 85.64 / 86.14.
  Friend's exit MACs: 152.8 / 287.0 / 421.2 / 555.4 MMac (27.5 / 51.7 / 75.8 / 100%).

### Implementation choices (not specified by the spec; flag if you disagree)
- **One DataLoader per run with persistent workers**, sampler swapped each epoch (`SwappableSampler`),
  instead of the notebook's new DataLoader per epoch. Same sampler objects and distributions; saves
  worker start-up. The exact RNG stream differs from the notebook anyway (different GPU / workers).
- Training always uses `IndexedDataset` (x, y, idx), so the per-exit-weighting arm shares the loop.
- `random_pacing` order = `np.random.default_rng(10000 + seed).permutation(N)` (own RNG, so the global
  RNG stream for model init / sampling is the same as for the other arms).
- ViT: Conv2d patch embed (4x4, stride 4), trunc-normal(0.02) init for Linear and pos-embed,
  explicit qkv/proj Linears + `F.scaled_dot_product_attention` (switchable to explicit matmuls for
  FLOP counting). AdamW without weight decay on norms, biases and pos-embed (standard ViT practice).
  bf16 autocast (no GradScaler) for ViT; ResNet keeps the friend's fp16 + GradScaler.
  LR schedule: linear warmup for `min(5, max(1, epochs//5))` epochs then cosine to 0, stepped per
  iteration. That is exactly 5 warmup epochs for every main ViT budget (25/50/100); the short
  reference-scorer runs get proportionally shorter warmup.
- MACs: friend's hook counts a Linear as in*out, correct only for a Linear on a pooled vector. ViT
  Linears act on 64 tokens, so the hook counts `(out.numel()/out_features)*in*out` (identical for the
  ResNet heads). Attention matmuls added as 2·T²·D per block. LayerNorm/softmax/GELU not counted
  (the friend doesn't count BN/ReLU either).
- Scorer cache also stores per-exit held-out correctness (`_exitcorrect.npy`), prediction depth
  (`_pd.npy`, 1..4, 5 = final exit wrong) and `_meta.json` (percentiles, held-out acc, timings).

### MACs (cumulative, incl. earlier heads)
- resnet18: 152.8 / 287.0 / 421.2 / 555.4 MMac (27.5 / 51.7 / 75.8 / 100%) — identical to the friend.
- vit_small: 72.1 / 143.4 / 214.7 / 286.0 MMac (25.2 / 50.1 / 75.1 / 100%).
  One block by hand: qkv 64·256·768 = 12.583M, proj 64·256·256 = 4.194M, MLP 2·64·256·512 = 16.777M,
  attention 2·64²·256 = 2.097M, total 35.652M. Hooks 33.554M + attention 2.097M = 35.652M.
  fvcore (explicit-matmul attention): linear 33.554M + matmul 2.097M (+ layer_norm 0.164M) = 35.815M.
  Patch embed 0.786M; each head 2.56k.

### Smoke test (CPU, Mac, torch 2.1.1): subset 1024 train / 256 test, budget 2, ref_epochs 1
- Found and fixed: `torch.amp.GradScaler` doesn't exist on torch 2.1 -> fallback to torch.cuda.amp.
- All 5 resnet18 arms (baseline, curriculum, anti, random_pacing, perexit_sigma1) and vit_small
  curriculum ran end to end: pace = [0.25, 1.0] for paced arms, [1, 1] otherwise; 8 steps/epoch in every
  arm; scorer cache + meta + prediction depth written (prediction_depth unit-tested); re-launch prints
  SKIP for an existing eval.json. fvcore cross-check run on Unity login node (FLOP count only).

## Unity jobs
- 2315774 (cpu): venv build — COMPLETED.
- 2315890 [0-1]: step1 scoring resnet18 ref4, ref6. 2315891 [0-2]: step1 ResNet QUICK training
  (afterok:2315890), 3 tasks = budgets 24 / 12 / 6, each running baseline/curriculum/anti.
  Results root `results/repro_quick_ref4/` (kept apart from the full grid, which uses ref6 and the same
  b<budget>_s<seed> paths).
- 2315996 [0-4]: ViT scorer, ref_epochs 5/10/20/30/50. 2315997 [0]: ViT baseline b100 s0.
- Queue: gpu-highvram had ~1440 pending jobs; our priority ~5300 (fair-share factor low, account
  shared with another project's lc-grpo array of 8 L40S jobs).

## 2026-11-26/27 — Step 1: ResNet-18 QUICK reproduction (seed 0, ref4) — MATCHES

Jobs: scoring 2316240_0 (ref4, A100-80GB gpu024, folds 21 s + 18 s); training 2316295_[0-2] (b24 on umd-cscdr-gpu002 A100-80GB, b12 on uri-gpu003 A100-80GB, b6 on an A100-PCIE-40GB). Results: results/repro_quick_ref4/.

Scorer ref4 percentiles {1: 0.0002, 10: 0.0039, 25: 0.0286, 50: 0.2226, 75: 0.9846, 90: 2.2006, 99: 4.9324}, 15.9% < 0.01 (friend: 0.0002/0.0035/0.0269/0.2215/0.9706/2.1877/4.9039, 16.7%). Held-out per-exit acc 56.6/68.4/73.3/74.5.

| budget | arm | source | exit1 | exit2 | exit3 | exit4 |
|---|---|---|---|---|---|---|
| 6 | baseline | friend | 69.20 | 80.71 | 85.74 | 86.43 |
| 6 | baseline | ours | 69.17 | 80.90 | 85.56 | 86.23 |
| 6 | baseline | ours-friend | -0.03 | +0.19 | -0.18 | -0.20 |
| 6 | curriculum | friend | 70.24 | 79.70 | 83.04 | 83.34 |
| 6 | curriculum | ours | 70.14 | 79.41 | 82.66 | 83.13 |
| 6 | curriculum | ours-friend | -0.10 | -0.29 | -0.38 | -0.21 |
| 6 | anti | friend | 65.51 | 79.90 | 85.75 | 86.85 |
| 6 | anti | ours | 66.23 | 80.10 | 86.04 | 86.52 |
| 6 | anti | ours-friend | +0.72 | +0.20 | +0.29 | -0.33 |
| 12 | baseline | friend | 75.76 | 87.34 | 90.06 | 90.46 |
| 12 | baseline | ours | 76.08 | 87.42 | 90.00 | 90.37 |
| 12 | baseline | ours-friend | +0.32 | +0.08 | -0.06 | -0.09 |
| 12 | curriculum | friend | 76.05 | 85.96 | 88.12 | 88.36 |
| 12 | curriculum | ours | 75.73 | 86.03 | 87.64 | 87.85 |
| 12 | curriculum | ours-friend | -0.32 | +0.07 | -0.48 | -0.51 |
| 12 | anti | friend | 73.86 | 87.23 | 90.28 | 90.81 |
| 12 | anti | ours | 73.40 | 87.63 | 90.26 | 90.70 |
| 12 | anti | ours-friend | -0.46 | +0.40 | -0.02 | -0.11 |
| 24 | baseline | friend | 79.38 | 90.64 | 92.47 | 92.55 |
| 24 | baseline | ours | 80.11 | 90.70 | 92.45 | 92.58 |
| 24 | baseline | ours-friend | +0.73 | +0.06 | -0.02 | +0.03 |
| 24 | curriculum | friend | 79.44 | 89.14 | 90.38 | 90.69 |
| 24 | curriculum | ours | 79.88 | 89.16 | 90.43 | 90.52 |
| 24 | curriculum | ours-friend | +0.44 | +0.02 | +0.05 | -0.17 |
| 24 | anti | friend | 79.56 | 90.17 | 92.54 | 92.58 |
| 24 | anti | ours | 78.98 | 90.60 | 92.81 | 93.01 |
| 24 | anti | ours-friend | -0.58 | +0.43 | +0.27 | +0.43 |

| budget | contrast | source | exit1 | exit2 | exit3 | exit4 |
|---|---|---|---|---|---|---|
| 6 | curriculum-baseline | friend | +1.04 | -1.01 | -2.70 | -3.09 |
| 6 | curriculum-baseline | ours | +0.97 | -1.49 | -2.90 | -3.10 |
| 6 | anti-baseline | friend | -3.69 | -0.81 | +0.01 | +0.42 |
| 6 | anti-baseline | ours | -2.94 | -0.80 | +0.48 | +0.29 |
| 12 | curriculum-baseline | friend | +0.29 | -1.38 | -1.94 | -2.10 |
| 12 | curriculum-baseline | ours | -0.35 | -1.39 | -2.36 | -2.52 |
| 12 | anti-baseline | friend | -1.90 | -0.11 | +0.22 | +0.35 |
| 12 | anti-baseline | ours | -2.68 | +0.21 | +0.26 | +0.33 |
| 24 | curriculum-baseline | friend | +0.06 | -1.50 | -2.09 | -1.86 |
| 24 | curriculum-baseline | ours | -0.23 | -1.54 | -2.02 | -2.06 |
| 24 | anti-baseline | friend | +0.18 | -0.47 | +0.07 | +0.03 |
| 24 | anti-baseline | ours | -1.13 | -0.10 | +0.36 | +0.43 |

mean |ours-friend| per exit: 0.41 0.19 0.19 0.23  (max 0.73)

Verdict: every per-exit number within 0.73 pts of the friend's (mean |diff| 0.41/0.19/0.19/0.23 by exit; final exit within 0.51). The curriculum-baseline pattern reproduces (b6: +0.97/-1.49/-2.90/-3.10 vs friend +1.04/-1.01/-2.70/-3.09). The friend's small exit-1 gains at b12/b24 (+0.29, +0.06) come out as -0.35/-0.23 here: within single-seed noise (run-to-run diffs up to ~0.7 pts at exit 1), so the 'helps exit 1' claim beyond b6 is not robust with 1 seed. Epoch times 4.8-5.8 s (A100) on two nodes, 12.3 s on uri-gpu003 (data-loader / CPU bound, see timing).

### Job ID corrections (2026-11-27)
The first submissions (2315890/91, 2315996/97, pinned to gpu:l40s:1 on gpu-highvram) sat ~1 h in
"Priority" (every L40S/A100 in gpu-highvram allocated, ~1440 pending). `scontrol update` could not change
the gres type, so they were cancelled before running and resubmitted on
`-p gpu-highvram,gpu-preempt-highvram --gres=gpu:1 --constraint=l40s|a40|a100|h100`; they started at once.
- 2316240_[0-1] scoring ref4 (ok) / ref6 (FAILED on gpu010), 2316242_[0-4] ViT scorer (ref5/10/30 ok;
  ref20/50 FAILED on gpu010), 2316243_0 ViT baseline b100 (ok, gpu024).
- **gpu010 is broken**: `torch.AcceleratorError: CUDA error: CUDA-capable device(s) is/are busy or
  unavailable` at `model.to("cuda")` (torch.cuda.is_available() still True). All sweeps now
  `--exclude=gpu010`, and the sbatch preamble runs `torch.zeros(1).cuda()`.
- Afterok train array 2316241 could never start (scoring array had a failed task) -> cancelled;
  resubmitted as 2316295_[0-2] without dependency (ref4 cache existed). Re-runs: 2316296_1 (ref6),
  2316297_[2,4] (ViT ref20/50). All COMPLETED.
- GPU time used in this run: 1.28 GPU-h allocated, 15 GPU jobs actually started (4 of them died in
  seconds on gpu010 / at cancel).

## Step 3 (sanity only): ViT baseline + ViT scorer

ViT baseline b100 s0 (A100-SXM4-80GB, gpu024; 14.1 s/epoch, 1413 s train):
per-exit acc **81.96 / 83.89 / 83.85 / 83.94** (target >= 75-80% final exit: MET).
agree_with_final 0.879 / 0.972 / 0.991 / 1. tau=0.7 keeps full accuracy (83.96%) at 37.5% of full MACs.
**Observation:** ViT exits are nearly flat (exit 2 = exit 4 within 0.1 pt; ResNet b24 spreads
80.1 -> 92.6). The deep half of this ViT adds ~0 accuracy, so there is little room for a
"helps shallow / hurts deep" trade-off. Not a reason to stop, but it weakens the cross-arch comparison.

Scorer sweep (2-fold CV, seed 0; `scripts/scorer_report.py`):

| scorer | p1 | p10 | p25 | p50 | p75 | p90 | p99 | <0.01 | <0.1 | held-out e1/e2/e3/e4 | rho vs RN ref4 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| resnet18 ref4 | 0.0002 | 0.0039 | 0.0286 | 0.2226 | 0.9846 | 2.2006 | 4.9324 | 15.9% | 39.0% | 56.6/68.4/73.3/74.5 | 1 |
| resnet18 ref6 | 0.0000 | 0.0012 | 0.0110 | 0.1133 | 0.7085 | 1.9874 | 4.8341 | 24.2% | 48.5% | 61.7/72.9/77.7/78.8 | 0.923 |
| vit ref5 | 0.0803 | 0.2185 | 0.4749 | 0.9945 | 1.7722 | 2.6818 | 4.2042 | 0% | 2.2% | 53.6/55.1/55.4/55.5 | 0.559 |
| vit ref10 | 0.0406 | 0.0884 | 0.2070 | 0.6183 | 1.4553 | 2.5208 | 4.1993 | 0% | 12.1% | 62.9/65.0/65.5/65.6 | 0.682 |
| vit ref20 | 0.0247 | 0.0453 | 0.0849 | 0.3077 | 1.1248 | 2.3989 | 4.3731 | 0% | 28.3% | 69.9/72.4/72.7/72.8 | 0.719 |
| **vit ref30** | 0.0197 | 0.0376 | 0.0593 | 0.1974 | 0.9327 | 2.3550 | 4.6024 | 0.2% | 37.6% | 72.9/75.3/75.5/75.6 | 0.692 |
| vit ref50 | 0.0194 | 0.0341 | 0.0497 | 0.1069 | 0.7293 | 2.5509 | 5.0350 | 0% | 48.7% | 75.0/77.6/77.7/77.7 | 0.598 |

**Chosen ViT ref_epochs = 30.** The spec's "p25 ~ 0" test cannot fire for this scorer: it is trained
with label smoothing 0.1, whose per-sample optimum is p(true)=0.91 (CE 0.094), so held-out losses pile up
around 0.02-0.1 instead of 0. I therefore matched the ViT scorer to the friend's validated ResNet ref4
scorer on (a) held-out final-exit accuracy 75.6 vs 74.5, (b) median loss 0.197 vs 0.223, and (c) share
of near-floor losses (<0.1) 37.6% vs 39.0%. ref50 mirrors ResNet ref6 instead (48.7% vs 48.5% < 0.1) and
its rank correlation with the other scorers drops (0.598 vs RN ref4, 0.81 vs ViT ref30), the usual sign
of saturation. Prediction depth vs loss Spearman 0.79 (ViT ref30), 0.79 (RN ref4).
Scorer agreement (spec section 6): Spearman(ResNet ref4, ViT ref30) = 0.69.

## Step 4: timing and GPU-hour estimate

Per-epoch train time is set by the NODE (CPU / data loader / kernel launch), not the model: the 8-worker
PIL augmentation pipeline at batch 128 can't feed an A100. Measured (full 50k epoch):
- resnet18: 4.8-5.8 s (umd-cscdr-gpu002 A100-80GB AMD 7763; ece-gpu002 A100-40GB), 12.2-12.3 s
  (uri-gpu003, A100-80GB Intel 8352Y). Ref fold (25k) 4.0-4.3 s/epoch on gpu024.
- vit_small: 14.1 s (gpu024, A100-80GB Intel 8480); ref folds (25k): 2.6 s (gpu017), 4.3 s (ece-gpu002),
  9.2 s (umd-cscdr-gpu001), ~10 s (uri-gpu003) -> 5-20 s per full epoch.
- per-run overhead outside training ~12 s (data load, workers, eval).

| sweep | runs | epochs | typical (RN 6 s, ViT 14 s) | slow nodes (RN 12.5 s, ViT 20 s) | array tasks |
|---|---|---|---|---|---|
| grid_resnet18 (4 arms x {6,12,24,40} x 3 seeds, ref6) | 48 | 984 | 1.8 GPU-h | 3.4 GPU-h | 7 (<=160 ep) |
| grid_vit (4 arms x {25,50,100} x 3 seeds, ref30) | 36 (35 new) | 2000 new | 7.9 GPU-h | 11.7 GPU-h | 21 (<=100 ep) |
| shared_b50 (resnet18, 4 arms x 3 seeds; ViT b50 is in grid_vit) | 12 | 600 | 1.1 GPU-h | 2.1 GPU-h | 4 (<=150 ep) |
| **total** | 95 new | 3584 | **~11 GPU-h** | **~17 GPU-h** | 32 |

Scoring: none needed (resnet18 ref4/ref6 and vit ref30 already cached). With 12 tasks in parallel,
wall-clock is ~1.5-2 h once jobs start; queue wait is the unknown (low fair-share, shared account).

## Ready-to-run (NOT launched; needs user approval, > 20 GPU jobs)
```bash
ssh unity
cd /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/clue-xarch
bash configs/generated/grid_resnet18/launch.sh   # sbatch --array=0-6%12  configs/generated/grid_resnet18/train.sbatch
bash configs/generated/grid_vit/launch.sh        # sbatch --array=0-20%12 configs/generated/grid_vit/train.sbatch
bash configs/generated/shared_b50/launch.sh      # sbatch --array=0-3%12  configs/generated/shared_b50/train.sbatch
```
Each task: `-p gpu-highvram,gpu-preempt-highvram --gres=gpu:1 --constraint=l40s|a40|a100|h100
--exclude=gpu010 -c 8 --mem=32G -t 01:00:00 -A pi_bashima_umass_edu`. Preemption requeues a task;
finished runs skip, so a requeue only redoes the interrupted run.
Then: `python scripts/collect.py && python scripts/plots.py`.

## Spec issues found (proposals, not silently applied)
1. Notebook names differ from the spec; `sigma_sweep.ipynb` == `per-exit-sampling-cl.ipynb` (same code,
   the latter has outputs). Experiment 2 (sigma 0.3) is not included.
2. MACs for ViT: the friend's Linear hook (in*out) undercounts token-wise Linears 64x. Fixed in flops.py
   (identical numbers for ResNet).
3. Saturation check (3.4) does not transfer to a label-smoothed ViT scorer (see above). Proposal:
   choose ref_epochs by matched held-out accuracy / near-floor fraction against the ResNet scorer.
4. The spec's own saturation rule flags its "full-run" ResNet scorer: ref6 has p25 = 0.011 and 24% of
   losses < 0.01 (ref4: 0.029, 16%). Proposal: use ref4 for the full ResNet grid as well (then it also
   pairs with ViT ref30, and the 9 step-1 seed-0 runs could be reused). The grid YAML currently follows
   the spec/notebook (ref6); switching is a one-line change (`ref_epochs: 4`). **User decision.**
5. Difficulty is scored once with seed 0 and reused for all training seeds (notebook behaviour), though
   the spec's cache name has seed<s>. Kept the notebook's behaviour (`score_seed: 0`).
6. ViT exits are nearly flat in accuracy (see step 3), so the ViT may not show any shallow/deep trade-off.
   Options: exits after blocks 1/2/4/8, or CIFAR-100 for the ViT. Not changed.
7. Throughput: every run is data-loader/CPU bound. Doing the same RandomCrop(32, pad 4) + flip on GPU
   uint8 tensors (pad in pixel space before Normalize, so it's the same augmentation) would probably make
   runs 2-3x faster. Not done: it changes the friend's pipeline implementation.
8. Runs land on mixed GPU types (L40S/A40/A100/H100) for queue speed. Accuracy is unaffected; wall-clock
   numbers are not comparable across runs. Pin one type if needed.

## 2026-11-27 — ViT full grid LAUNCHED (user approved)
- 2318488 [0-20]%12: grid_vit, 4 arms x {25,50,100} x seeds {0,1,2}, ref_epochs 30 (b100_s0 baseline skips).
  Est. ~8 GPU-h typical / ~12 slow. Pending (Priority) at submit.
- 2318488: all 21 tasks COMPLETED, 36 ViT runs (3 seeds each). Deltas vs baseline (mean ± sd over seeds), exits 1-4:
  - b25: curriculum +0.63/-0.21/-0.32/-0.33 (±0.36/0.33/0.28/0.38); anti -1.79/-2.40/-2.22/-2.33; random_pacing -0.25/-0.12/-0.21/-0.17
  - b50: curriculum -0.14/-1.07/-1.15/-1.09 (±0.32/0.31/0.24/0.23); anti -2.02/-1.72/-1.57/-1.63; random_pacing -0.05/-0.08/-0.14/-0.15
  - b100: curriculum -1.37/-2.44/-2.42/-2.49 (±0.22/0.52/0.49/0.42); anti -1.34/-1.09/-1.09/-1.20; random_pacing -0.96/-1.06/-1.06/-1.16
  - baseline final exit: 80.85 / 83.26 / 84.33 at b25/50/100. Curriculum raises agree_with_final at exits 1-2 (e.g. b100 0.892/0.987 vs 0.879/0.971).

## 2026-11-28 — ViT grid checks
- Integrity: 36/36 runs, same code_sha bc0fb666e189, 390 steps/epoch in every arm, ref30 ViT scorer (b100_s0 baseline has ref None: sanity run, no scorer needed). GPUs mixed (A100 x22, L40S x11, H100 x3).
- b100 train loss (label-smoothed, mean of 3 seeds) at epochs 5/50/100: baseline 1.39/0.80/0.59; random_pacing 1.40/0.75/0.59; curriculum 0.80/0.89/0.64; anti 1.88/0.89/0.61. Curriculum ends with the highest train loss -> under-fits the full set (not memorisation); loss jumps when the hardest data enters (~ep 45-50) while the cosine LR is already at half.
- Acc at matched compute (30/40/50% of full MACs): curriculum is never better than baseline except b25 at 30% (+0.33); at b100 it is ~2.4 pts worse at every compute level.

## 2026-11-28 — remaining grids LAUNCHED (user: "whatever is required ... ASAP")
- ResNet scorer ref_epochs switched 6 -> 4 (spec-issue 4). Step-1 repro runs stay under results/repro_quick_ref4/.
- 2377249 grid_resnet18: 5 arms (incl. perexit_sigma1) x {6,12,24,40} x 3 seeds = 60 runs, 15 tasks.
- 2377250 shared_b50: ResNet-18 4 arms x b50 x 3 seeds = 12 runs, 6 tasks.
- 2377251 vit_resnet_scorer: ViT curriculum/anti with the ResNet ref4 ranking x {25,50,100} x 3 seeds = 18 runs (spec 6.2).
- 2377252 vit_perexit: ViT perexit_sigma1 (ref30 ViT ranking) x {25,50,100} x 3 seeds = 9 runs.
- 2377250_1 (shared_b50) TIMEOUT at 42 min on uri-gpu006 (slow node); resubmitted with -t 1:30.
- ViT sweeps done (2026-11-28). ViT with ResNet ref4 ranking, curriculum − baseline: b25 +0.74/-0.09/-0.10/-0.08; b50 +0.17/-0.54/-0.74/-0.72; b100 -0.16/-1.12/-1.08/-1.10 (less harmful than own ViT ranking, same shallow>deep shape). ViT perexit_sigma1: within ±0.25 of baseline at every budget/exit (neutral, as for the friend's ResNet at sigma 1).
