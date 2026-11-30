# NOTES: v3 frontier-conflict Gate 0 (Vast.ai RTX 4090)

Brief: `FRONTIER_GATE0_VAST.md` (copied into this repo). Scope: Gate 0 only (45 runs + smoke + timing).

## 2026-11-29: setup

### Repo
- Mac repo: `~/Documents/multiexit_frontier_v3` (new; git identity set repo-locally).
- Instance path: `/workspace/multiexit_frontier_v3`. SSH host alias `vast4090` (instance IP/port redacted; root, key-only auth).

### Instance checks (brief 2.2)
```
nvidia-smi: NVIDIA GeForce RTX 4090, 24564 MiB, driver 610.57.04   (exactly 1 GPU)
nproc: 48        cgroup cpu.max: 1152000 100000  (= 11.52 CPUs actually available)
free -g: total 251, used 71, free 88, available 180
df -h /workspace: overlay 16G, 131M used, 16G avail
PY=/venv/main/bin/python  (plain `python` not on PATH for non-interactive ssh)
torch 2.14.1+cu132, CUDA 13.2, cuda.is_available True, bf16 True
torchvision 0.29.1+cu132, numpy 2.5.5, pyyaml 6.0.3
tmux /usr/bin/tmux, rsync /usr/bin/rsync
missing before install: scipy, pandas, matplotlib, pytest
/workspace is NOT a persistent volume on this instance (container filesystem): results must be pulled to the Mac.
```

## DEVIATIONS (all logged before any training run, smoke or timing)

- **DEVIATION D1: v2 code and v2 split unavailable; v3 written from scratch, with a new fixed split.**
  What: the brief assumes an existing `cifar10_early_exit/` package (v2) plus the v2 45k/5k/10k split. Neither exists on the Mac (searched the home directory). The user asked (2026-11-29) for the code to be written from scratch.
  v3 split: official CIFAR-100 test set (10k) as test; the 50k official train set is split by `np.random.default_rng(20261129).permutation(50000)`: first 5000 = val, rest = train (both sorted). File: `data/splits/cifar100_split_v3.npz`.
  Checksums (SHA-256 of sorted int64 index bytes):
  train `ce62bc1986da520db8ba544f0383dd40e6df8dc36b6458c5916206bde551a673`,
  val `0736f450b2c6531e22d01ec805f71ef0a821c0f27f07446037131fce19061483`,
  test `9e1c19b3fdc185411bd1a987deb6a9fda2531116aac060a84c4d878854d1c099`.
  Consequence: all Gate 0 rules compare v3 arms with each other on this one split, so they are unaffected. Any comparison with v2 numbers (shuffled accuracy, v2 ESS) is cross-codebase and exploratory only.
  When: 2026-11-29, before any run.

- **DEVIATION D2: model, augmentation, MAC table and coarse θ grid reconstructed (not v2 code).**
  Model: CIFAR ResNet-18 (3x3 stem, no max-pool, stages 64/128/256/512, BasicBlocks [2,2,2,2]). Exits 1-3 after stages 1-3: conv1x1(C→128)-BN-ReLU-GAP-Linear(128→100); exit 4: GAP-Linear(512→100). Kaiming-normal convs, BN (1,0), default Linear.
  MAC table (conv+linear MACs, fraction of plain ResNet-18 = 555.47M MACs): cumulative cost of exiting at exit 1/2/3/4 = 0.290 / 0.539 / 0.784 / 1.027 (exit k pays stages 1..k + heads 1..k). Matches the brief's ~0.29 and ~1.03.
  Augmentation: random crop 32 with zero padding 4 + horizontal flip, CIFAR-100 mean/std normalization.
  Coarse θ grid (tables only): {0, .5, .6, .7, .8, .9, .95, .99, 1.01}. Pre-registered AUC uses the fine grid as specified.
  When: 2026-11-29, before any run.

- **DEVIATION D3: GPU-resident data pipeline, num_workers = 0 for every run.**
  What: instead of a DataLoader with RandomSampler + worker_init_fn, the train/val/test uint8 tensors live on the GPU. Each epoch's permutation (uniform, without replacement, drop_last=False) and each sample's crop offset and flip are pure functions of (run seed, epoch, sample index), via torch.Generator seeded from SHA-256(seed|epoch|stream).
  Why: (a) `nproc`=48 but the container's CPU quota is 11.52 CPUs, so the brief's formula `max(2, floor(nproc/max_parallel)-1)` would oversubscribe the CPU (47 workers at max_parallel=1). (b) This gives exact seed-by-seed pairing (same batches, same augmented tensors in every arm) that does not depend on worker count or concurrency and survives checkpoint/resume exactly. That is stronger than the brief's guarantee.
  Effect on the plan: the concurrency search (6.3) varies max_parallel ∈ {1,2,3} only; num_workers is 0 and frozen for all 45 runs.
  When: 2026-11-29, before any run.

- **DEVIATION D4: p/c/seen buffers stored on the GPU (brief says CPU).** Values, update order and EMA rule are identical; only the storage device differs (avoids a host sync per step). Dumped to CPU float16 each epoch.

- **Definitions fixed before any run (where the brief left them open):**
  - Cosine LR schedule stepped per iteration, from 0.1 to 0 over all steps of the run (40 or 15 epochs).
  - Per-exit train loss logged = unweighted mean CE; train accuracy from the training-mode forward pass.
  - "Mean weight ESS per exit" in summary.csv = mean over epochs ≥ 1 of the per-epoch mean per-batch ESS (epoch 0 is uniform by design); only for exits that carry loss.
  - F0_backbone: exits 1-3 are computed in the forward pass (their BN running stats update) but get no gradient; they are re-initialized in F1 anyway.
  - F1: optimizer holds only exit-head 1-3 parameters; weight decay applies to them only. Runtime check: SHA-256 of all frozen params + backbone BN buffers must be unchanged at the end of F1, or the run aborts.
  - `ckpt.pt` (resume checkpoint, every 5 epochs) is deleted after `eval.json` is written, to save disk (16 GB); `final.pt` is kept.
  - Test-set evaluation happens once, after the last epoch, in `train.py` (no checkpoint selection).

## Log

### Pre-registration
- `EXPECTATIONS_v3_frontier.md` committed: **fbddc700da99f216638e9dc79cd1d61f4ffcd33b** at 2026-11-29T18:55:15-05:00 (copied verbatim from brief section 9; before any training, smoke or timing run). Note: its "fixed v2 45k/5k/10k split" wording is superseded by DEVIATION D1 (v3 split, checksums above).

### Code pushed
- Phase "tests": code commit 1ceafea8d12779aa8bf2a47ea88b74b5b16703aa pushed; pip install scipy 1.18.1, pandas 3.1.1, matplotlib 3.11.2, pytest 9.2.0 into /venv/main (torch untouched, still 2.14.1+cu132). pytest on instance (CPU): **50 passed** in 6.8 s.
- Instance: Vast.ai container ID 63231368 (C.63231368), 1x RTX 4090.

### Data + split check (brief 2.2 step 7, 2.3)
- CIFAR-100 downloaded once to /workspace/data (339 MB; slow mirror, ~13 min). All training uses download=False.
- Split checksums computed on the instance from `data/splits/cifar100_split_v3.npz`: **MATCH** the Mac values above (train/val disjoint, sizes 45000/5000/10000).

### Smoke test (brief 7 step 4), code 32774f8, 2026-11-30 00:05-00:07 UTC
- All 9 arm types, seed 0, 2 epochs, 2000 train images, results/smoke/ (F1 used the 2-epoch smoke F0). All rc=0, no Traceback/FATAL/WARNING.
- Checks: no NaN; max/mean <= 1/phi in every arm (shuffled exactly 1); per-batch ESS in (0,1]; p dumps exist, 2 per run, shape (2000,4); unseen-after-epoch-0 count 0; cum cost fractions [0.290, 0.539, 0.785, 1.026]; collect.py + check_expectations_v3.py ran (rules needing >=2 seeds -> INSUFFICIENT_DATA as designed). Pipeline works.
- Resume test: J_exit_f25 smoke config, 3 epochs, ckpt_every 1, killed after first ckpt, rerun -> "[resume] from epoch 1", completed rc=0, history epochs [0,1,2], LR ended at 0, ckpt.pt removed after eval.json.

### Timing (brief 7 step 5), J_exit_f25, full train set, 2 epochs, results/timing/ (timings only)
```
mp=1 wall_s=36 epoch1_seconds_per_copy=[7.6]          ->  7.9 epochs/min
mp=2 wall_s=36 epoch1_seconds_per_copy=[7.4 6.9]      -> 16.8 epochs/min
mp=3 wall_s=37 epoch1_seconds_per_copy=[8.6 8.2 7.5]  -> 22.2 epochs/min
```
- Per-run fixed overhead (startup, data to GPU, cudnn autotune, final eval) ~20 s.
- Projection: 30x40 + 5x40 + 10x15x0.5 = 1475 joint-epoch equivalents / 22.2 per min = 66 min, + 45 runs x 20 s / 3 = 5 min => **~1.3 h wall clock**.
- Cost: $/hr not available from instance metadata; at 1.3 h the $15 cap is exceeded only above ~$11/hr (implausible for 1x 4090). Budget rule (<= $15, <= 8 h) satisfied. Actual rate to be confirmed by the user for the report.

### FROZEN for all 45 runs (decided before Phase 1)
- **max_parallel = 3, num_workers = 0** (GPU-resident pipeline, DEVIATION D3).
- 2026-11-30: user confirmed instance rate **$0.45/hr** (balance $5). Projected Gate 0 cost: 1.3 h x $0.45 = ~$0.59 (well within the $15 / 8 h rule). User asked to speed up without harmful trade-offs: decided **no mid-sweep changes** (see chat): concurrency and numerics stay frozen so all 45 runs are produced under identical settings.

## 2026-11-30: Gate 0 run and results

### Run log
- Phase 1 + Phase 2 launched in tmux `gate0` at 00:11:35 UTC from code commit **13e5b98** (expectations commit **fbddc70**). Phase 2 auto-started after Phase 1 finished and all 5 F0 eval.json existed (F0_COUNT_OK).
- Finished 01:23:23 UTC: **45/45 runs rc=0, 0 failures, 0 reruns, 0 resumes**, no WARNING/Traceback/FATAL in any run log. Wall clock 71.8 min (1.20 h), sum of run times 204 min. Cost of the Gate 0 runs ≈ 1.20 h × $0.45 = **$0.54**.
- Disk peak 4.0 GB of 16 GB. Progress checks at 00:42 (15/45) and 01:12 (30/45).
- On instance: collect.py (45 runs) → check_expectations_v3.py → make_figures.py. Pulled results/frontier_v3/ (2.5 GB, 1744 files; file count and summary.csv SHA-256 identical on Mac and instance) and logs/ to the Mac.

### Pre-registered rules (accuracies in pt; d = paired mean difference over 5 seeds)
| rule | value | pooled SD | CI95 / Holm p | verdict |
|---|---|---|---|---|
| S1 | J_shuffled per-exit 51.67 / 67.92 / 73.11 / **73.52**; non-decreasing | | | **PASS** |
| S2 | F0_backbone final 74.33 | | | **PASS** |
| H0 | Spearman ρ(f1,f4), epochs 10-30, mean of seeds = **−0.107** (per seed −0.110, −0.083, −0.097, −0.110, −0.137) | | | **PASS** |
| H1a | J_global_f25 − J_shuffled: exit1 −0.20, exit2 −0.48, exit3 −0.45, exit4 −0.62 | 0.59 / 0.29 / 0.52 / 0.44 | Holm p 0.458 / **0.056** / 0.458 / 0.326 | **FAIL** (no exit "lowered") |
| H1b | F_global_f25 − F_shuffled: exit1 +0.29, exit2 −0.56, exit3 −0.48 | 0.65 / 0.60 / 0.48 | Holm p 0.042 / 0.003 / 0.007 | **PASS** (none "lowered"; exit 3: d = −0.476 vs threshold 0.478, missed by 0.002 pt) |
| H2a | AUC J_exit_f25 67.77 vs J_shuffled 68.88: d −1.11, CI [−1.47, −0.74]; vs J_global_f25 68.31: d −0.53, CI [−0.92, −0.15] | 0.26 / 0.25 | | **FAIL** |
| H2b | AUC J_exit_f25 vs J_routing_f25 68.74: d −0.96, CI [−1.47, −0.45] | 0.22 | | **FAIL** |
| H3 | J_exit_f25 − J_shuffled: −1.07 / −0.94 / −0.83 / −1.15 (all > 0.3 pt below) | 0.34 / 0.28 / 0.38 / 0.42 | | **FAIL** |
| H4 | (i) worst Δ global: f25 −0.62 vs f50 −0.21 → f25 more negative (yes); (ii) J_exit AUC gain: f25 −1.11 vs f50 −0.37 → f25 larger (no) | | | report only |

Mean per-batch weight ESS (exits 1-4): J_global_f50 0.975; J_global_f25 0.914; J_exit_f50 0.954-0.957; J_exit_f25 0.850-0.867; J_routing_f25 1.000/0.959/0.918/0.938; F_global_f25 0.926 (exits 1-3); shuffled arms 1.0. (v2 sampler ESS/N: ~0.91 at floor 0.5, ~0.71 at floor 0.0; different quantity, D1 applies.)

**DECISION (pre-registered): "Any other combination: report rule by rule; no reinterpretation."** S1 PASS, H0 PASS, H1a FAIL, H2a FAIL, H3 FAIL → no GO and no mechanism-only result; no method scale-up.

### Exploratory (not pre-registered; does not change any verdict)
- Frontiers do diverge strongly (ρ(f1,f4) falls from ~0.8 at epoch 0 to ~−0.3 at epoch 29; top-30% Jaccard 0.131 vs chance 0.176), but exit-specific weighting toward them lowered every exit's accuracy.
- The global curriculum's deltas were all negative (−0.2 to −0.6 pt), i.e. a uniform small loss rather than the v2-style trade-off between exits.
- Across joint weighted arms, AUC loss vs J_shuffled tracks weight dispersion: ESS 0.975 → −0.10, ~0.95 → −0.14 (routing) / −0.37 (exit f50), 0.914 → −0.57, ~0.86 → −1.11. Consistent with the weighting acting mostly as an effective-sample-size penalty at this dose; untested.
- In the frozen regime, global weighting raised exit 1 (+0.29) and lowered exits 2-3 (−0.56, −0.48; Holm p 0.003/0.007) by amounts just under the pooled-SD threshold, so H1b's "no harm" pass is marginal.
- v2 ran on L40S/A100 with different code and split (D1/D2); shuffled-arm accuracies are not directly comparable across versions.

### Possible follow-ups (proposals only, not approved, not run)
- Dose-matched comparison: arms at equal ESS (e.g. tune φ per score to a common ESS) to separate "which samples" from "how much dispersion".
- Weighting via the sampler (as in v2) instead of loss weights, at matched ESS.
- Floor 0.0 / J_routing_f50 / F_global_f50 arms the brief excluded from this gate.

Results are on the Mac (`results/frontier_v3/`, `logs/`); the instance can be destroyed by the user.

### Hardware and software record (queried 2026-11-30 after the runs, same container)
- GPU: NVIDIA GeForce RTX 4090, 24564 MiB (23.54 GiB usable), compute capability 8.9, 128 SMs, driver 610.57.04, VBIOS 95.02.18.C0.A7, PCIe Gen4 x16 (max link), power limit **350 W** set by host (max 520 W; stock 4090 board power 450 W), max clocks SM 3165 MHz / mem 10501 MHz.
- CPU: AMD EPYC 7402 24-core (48 threads visible), L3 128 MiB; container CPU quota 11.52 CPUs (cgroup cpu.max 1152000/100000).
- RAM: host 251 GB; container memory limit 129653276672 B (120.7 GiB).
- Disk: 16 GB overlay (container, not persistent). OS Ubuntu 24.04.5 LTS, kernel 6.8.0-138-generic.
- Python 3.12.16; torch 2.14.1+cu132 (CUDA 13.2, cuDNN 9.24.0); torchvision 0.29.1+cu132; numpy 2.5.5; scipy 1.18.1; pandas 3.1.1; matplotlib 3.11.2; pytest 9.2.0.
- `logs/pip_freeze.txt` (87 packages) captured 2026-11-30 after the runs (brief 2.2 step 5 asked for it before Phase 1; this was missed and is recorded late; the environment was not modified between).
- Epoch time (3 concurrent runs): joint median 7.8-8.0 s; F0 6.8 s; F1 3.2 s; first epochs up to ~23 s (cuDNN autotuning). GPU memory ~6.7 GiB total for 3 concurrent runs.

### 2026-11-30: v2 code located after Gate 0 (affects DEVIATION D1)
- While preparing the push to the team repo (ujju0906/C.L.U.E-Curriculum-learning-using-early-exit-networks), the v2 codebase was found there at `adaptive_curriculum/cifar10_early_exit/`. It was not on the Mac when the run started, so D1 was declared; it was recoverable from the team repo.
- v2 split rule (from its `data.py` and configs): `torch.randperm(50000, generator=manual_seed(0))`, val = first 5000, train = rest (sorted). The v3 split (numpy seed 20261129) therefore differs from v2.
- Effect: none on the Gate 0 verdicts (all rules compare v3 arms on the one v3 split). Cross-version comparisons with v2 remain exploratory. Any follow-up gate should use the v2 split and reuse/align with the v2 code.
