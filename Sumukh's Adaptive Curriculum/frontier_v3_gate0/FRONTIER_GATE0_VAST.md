# Brief for Claude Code: Gate 0 "Frontier conflict" in multi-exit curricula, on a Vast.ai RTX 4090

**Self-contained version for Vast.ai.** This file replaces `FRONTIER_GATE0_BRIEF.md` and `VAST_ADDENDUM.md`. Ignore `UNITY.md` for this run; nothing in this brief uses Unity or Slurm.

Read this whole file before doing anything. Also read `DESIGN.md` (the existing multi-exit codebase) and `EXPECTATIONS.md` (the v2 pre-registration) in this repo. Work in small verified steps. Log everything in `NOTES.md`: what ran, commands, timings, numbers, what broke.

**Scope: Gate 0 only.** This brief approves exactly the 45 training runs in section 6, plus the smoke and timing runs in section 7. Stop after Gate 0 and report. Do not launch anything else without explicit approval from the user, including:
- MSDNet, ViT or ImageNet runs
- L2W, BoostNet or CGT reproductions
- extra arms, doses or seeds

---

## 0. The idea in one paragraph

Our v2 study (CIFAR-100, 4-exit ResNet-18) found that a global adaptive curriculum did not beat shuffled training. Post hoc, the strongest curriculum (v2 sampler floor 0.0) moved accuracy *between* exits: exit 1 +0.93 pt, exit 2 −1.60, exit 3 −1.02, final −0.84. The v2 floor 0.5 arm showed no significant change at any exit.

The v2 "floor" was the uniform-mixing fraction of a with-replacement *sampler*. The v3 floor φ (section 3.3) is the minimum *loss weight*. They are different quantities. To compare dose across versions, use effective sample size (ESS). The v2 sampler's lowest ESS/N was about 0.91 (floor 0.5) and about 0.71 (floor 0.0).

Our hypothesis is **frontier conflict**. In a jointly trained multi-exit network, each exit has its own learning frontier: the samples it is currently close to learning. Exit 1's frontier is moderately easy images; exit 4's is hard ones. A single global curriculum can only push toward one frontier at a time, so a strong enough global curriculum trades accuracy between exits.

This predicts three things:
- **(a)** The exits' frontiers diverge during training.
- **(b)** A global curriculum produces a trade-off under joint training, but not when the backbone is frozen (exits share no trainable parameters, as in Bakhtiarnia et al. 2021).
- **(c)** Giving **each exit its own curriculum** (weighting each exit's loss by that exit's own frontier) improves the accuracy-vs-compute curve without hurting any exit.

Exit-specific frontier weighting differs from routing-based weighting (L2W-DEN, Confidence-Gated Training), which emphasizes the samples an exit will *handle* at inference rather than the samples it is *uncertain* on. We include a routing-based baseline. **It is a simple surrogate, not a reproduction of CGT or L2W**, and results against it must be described that way.

---

## 1. Ground rules (non-negotiable)

1. **Pre-register first.** Before any training run (including smoke and timing runs), create `EXPECTATIONS_v3_frontier.md` with the exact content of section 9. Commit it on the Mac, and record the commit hash and timestamp in `NOTES.md`. Pass rules may not change after that commit.
2. **No outcome-driven changes.** After seeing any accuracy number from the full run, do not change score definitions, the weight formula, floors, the EMA rate, epochs, learning rates, seeds, the AUC definition, thresholds, arms, `max_parallel` or `num_workers`. Any deviation must be logged in `NOTES.md` as `DEVIATION: <what, why, when>`, and every result it touches must be labeled **exploratory**.
3. **A FAIL is a valid result.** Report it plainly. Never present exploratory or post-hoc analysis as confirming a hypothesis.
4. **Test-set discipline.** Training curves and monitoring use **val** (the fixed 5k split) only. The test set is touched once, in final evaluation, and the hypotheses are checked only by `check_expectations_v3.py`. Always use the last-epoch model; no checkpoint selection.
5. **Instance etiquette:**
   - Never stop, restart or destroy the Vast.ai instance; only the user does that.
   - Keep everything under `/workspace/`.
   - Check free disk space (`df -h /workspace`) before each phase.
6. **Budget.** Expected about 3–4 hours of wall-clock time with 3 concurrent runs, at roughly $0.4–0.7/hr, so a few dollars. After the timing step (section 7, step 5), project **total wall-clock hours × the instance's $/hr**. Continue only if the projection is ≤ **$15** and ≤ **8 wall-clock hours**. Otherwise stop and report.
7. **Git.** Commits happen on the Mac only. Do not add `Co-Authored-By` trailers to commits.
8. **Reuse, don't rewrite.** Extend the existing `cifar10_early_exit/` package (model, training loop, checkpoint and resume, θ-sweep evaluation, `make_sweep.py`, `collect.py`). Keep v2 behavior reachable through its existing configs. Don't overwrite v2 results or configs.

---

## 2. Where things run, and the environment

### 2.1 Machines
- **Claude Code runs on the user's Mac,** in the local repo. Git lives there.
- **The Vast.ai instance only executes.** It's the SSH host `vast4090` in the user's `~/.ssh/config`. Run remote commands as `ssh -o BatchMode=yes vast4090 '<cmd>'`.
- **Push code:**
  ```
  rsync -avP --exclude results/ --exclude .git/ --exclude logs/ ./ vast4090:/workspace/<repo-name>/
  ```
  `<repo-name>` is this repo's folder name.
- **Pull results:**
  ```
  rsync -avP vast4090:/workspace/<repo-name>/results/frontier_v3/ ./results/frontier_v3/
  ```
  Pull `logs/` the same way.
- **Record in `NOTES.md` the Mac git commit hash that was pushed before each phase.** Never edit code on the instance directly. Edit on the Mac, commit, push.

### 2.2 Instance checks (log all output in `NOTES.md`)
1. `nvidia-smi` must show exactly 1× NVIDIA GeForce RTX 4090.
2. `nproc`, `free -g`, `df -h /workspace`.
3. **Find the right Python.** Non-interactive `ssh vast4090 '<cmd>'` may not activate the template's Python environment. Find the interpreter that has PyTorch: `ssh vast4090 'bash -lc "which python; python -c \"import torch\""'`. Then use **that absolute path** (call it `$PY`) in every remote command, in `run_local.sh` and in the task lists. Log it.
4. `$PY -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.is_bf16_supported())"` must print a version, then `True`, `True`.
   - Use the template's preinstalled PyTorch environment. If CUDA or bf16 isn't available, stop and report; don't reinstall PyTorch without asking.
5. Install the repo's other requirements into that same environment (`$PY -m pip install ...`). Log all package versions (`$PY -m pip freeze > /workspace/<repo-name>/logs/pip_freeze.txt`, then pull it).
6. `tmux` and `rsync` must be available on the instance. If either is missing, `apt-get update && apt-get install -y tmux rsync`. All long-running work runs inside a tmux session named `gate0`.
7. Dataset cache: `/workspace/data/`. **Download CIFAR-100 there once, before any training run.** All training code must then load it with `download=False`. Concurrent runs must never try to download at the same moment.

### 2.3 The data split must be identical to v2
Use the v2 45k/5k/10k split exactly.
- **On the Mac, first:** compute checksums (e.g. SHA-256 of the sorted index arrays as int64 bytes) of the v2 train, val and test indices, using the v2 code or the stored split file. Record them in `NOTES.md`.
- **On the instance:** compute the same checksums from the split the v3 code will use. They must match.
- **If they don't match, or the v2 split can't be recovered, stop and ask the user.**

---

## 3. Per-exit loss weighting (the only thing that differs between joint arms)

### 3.0 Fixed training setup (identical to v2 unless stated)
- **Data:** CIFAR-100 with the v2 split (section 2.3) and the same augmentation as v2.
- **Model:** `MultiExitResNet18` with 4 exits, as in v2.
- **Optimizer:** SGD, lr 0.1, momentum 0.9, Nesterov, weight decay 5e-4. Cosine schedule over 40 epochs, batch 128, bf16 autocast, channels-last.
- **Sampling: uniform, without replacement** (`RandomSampler`, a fresh permutation each epoch) in **every** arm, with **`drop_last=False`** so every training sample is visited exactly once per epoch. No weighted or with-replacement sampler anywhere in v3.
- **Pairing across arms:** for a given seed, all arms must use the same model initialization and the same per-epoch permutation and augmentation sequence.
  - Seed the sampler generator, model init and augmentation workers (`worker_init_fn`) from the run seed only, never from the arm name.
  - Weight computation must not consume any random numbers.
  - `num_workers` must be the same in every run (section 6.3).
- **Seeds:** 0, 1, 2, 3, 4.

### 3.1 The loss
Training loss for a batch B:

```
L = Σ_{k=1..4}  (1/|B|) Σ_{i∈B}  w_k(i) · CE_k(i)
```

with equal exit weights, as in v2. The weights `w_k(i)` are **detached**: no gradient flows through them.

### 3.2 Per-sample, per-exit tracking (all arms, including shuffled)
- **Buffers on CPU:**
  - `p[N, 4]`: moving average of each exit's softmax probability **on the true label**
  - `c[N, 4]`: moving average of each exit's **max softmax probability** (confidence)
  - `seen[N]`: boolean
- **Order within a training step:**
  1. Compute this batch's weights from the **stored** `p` and `c` (values from the sample's previous visit).
  2. Forward, loss, backward, step.
  3. Update `p` and `c` from this step's logits. Compute softmax in fp32 from the logits.
- **Update rule:**
  - If `seen[i]` is False: `p[i,k] ← p_now`, `c[i,k] ← c_now`, then set `seen[i] = True` (first visit, no averaging).
  - Otherwise: `p[i,k] ← 0.5 · p_now + 0.5 · p[i,k]`, and the same for `c`.
- Each sample is visited once per epoch, so stored values are at most one epoch old.

### 3.3 Scores and weights
- **Exit-specific frontier score:** `f_k(i) = 4 · p[i,k] · (1 − p[i,k])`, in [0, 1]. It is 1 when exit k is at 50/50 on the sample's true label, and 0 when the sample is fully learned or fully unlearned by that exit.
- **Global frontier score:** `g(i) = mean over exits of f_k(i)`. The same value is used for every exit. Use exits 1–4 in joint arms and exits 1–3 in frozen arms.
- **Routing (reach) score:** `r_1(i) = 1`, and for k ≥ 2, `r_k(i) = Π_{j<k} (1 − c[i,j])`. This is the soft probability that sample i reaches exit k under confidence-based exiting.

For an arm with score `s_k(i)` and floor `φ` ∈ {0.5, 0.25}:

```
raw_k(i) = φ + (1 − φ) · s_k(i)                 # in [φ, 1]
w_k(i)   = raw_k(i) / mean_{i∈B} raw_k(i)        # per exit, per batch: mean 1
```

- By construction, `max_i w_k(i) / mean_i w_k(i) ≤ 1/φ`: at most 2× for φ = 0.5 and 4× for φ = 0.25.
- **Epoch 0:** all weights = 1 in every arm (warm-up, since nothing has been seen yet).
- **Safety rule:** any sample with `seen[i] == False` after epoch 0 gets `raw_k(i) = 1` for every exit. With `drop_last=False` this shouldn't happen. Log a warning with the count if it does.

### 3.4 Arms

| arm | regime | score `s_k(i)` | floor φ |
|---|---|---|---|
| `J_shuffled` | joint | none (all `w = 1`) | — |
| `J_global_f50` / `J_global_f25` | joint | `g(i)` for every exit | 0.5 / 0.25 |
| `J_exit_f50` / `J_exit_f25` | joint | `f_k(i)`, each exit its own | 0.5 / 0.25 |
| `J_routing_f25` | joint | `r_k(i)` | 0.25 |
| `F0_backbone` | backbone pre-training | final-exit loss only (see section 4) | — |
| `F_shuffled` | frozen backbone | none (all `w = 1`) | — |
| `F_global_f25` | frozen backbone | `g(i)` over exits 1–3 | 0.25 |

That's 6 joint arms, 1 backbone arm and 2 frozen arms. **Primary dose: φ = 0.25.** The two φ = 0.5 arms (`J_global_f50`, `J_exit_f50`) exist only for the dose-response check (H4).

---

## 4. Frozen-backbone regime (decoupled exits)

- **Stage F0 (`F0_backbone`, one per seed):**
  - Train with **only the final-exit loss**: exits 1–3 are present but have loss weight 0, so their parameters get no gradient.
  - Use the 40-epoch setup from section 3.0. Save `final.pt` and `eval.json`.
- **Stage F1 (arms `F_shuffled`, `F_global_f25`):**
  1. Load `final.pt` from F0 of the same seed. If it doesn't exist, fail immediately with a clear error.
  2. **Re-initialize exit heads 1–3** with the model's standard head init, seeded from the run seed.
  3. Freeze the stem, all four stages and the final head (`requires_grad=False`).
  4. **BatchNorm modes:** put the frozen backbone and final head in eval mode; keep **exit heads 1–3 in train mode**, since their BatchNorm layers must learn. Implement a custom `set_train_mode()` that does this. Don't rely on a bare `model.train()`.
  5. Train exit heads 1–3 for **15 epochs**: SGD lr 0.1, momentum 0.9, Nesterov, wd 5e-4, cosine over 15 epochs, batch 128, same augmentation and no-replacement sampling. The loss is the section-3 loss over exits 1–3. Exit 4 has no loss; it is still evaluated.

---

## 5. Logging and evaluation

- **Every epoch:**
  - per-exit train loss and accuracy
  - per-exit **val** accuracy
  - weight diagnostics per exit: mean, std, max/mean, and effective sample size per batch (`(Σw)² / (|B| · Σw²)`), averaged over the epoch
- **Every epoch, as float16:** the `p[N,4]` array, about 360 KB per epoch. Required for H0. Dump it after the epoch's updates, as `p_epoch{t:02d}.npy`, where t is the **0-based** epoch index (0–39 for 40-epoch runs).
- **Final evaluation** (reuse v2 `eval.py`, run once on the last-epoch model):
  - per-exit test accuracy
  - average compute as a fraction of plain ResNet-18 MACs, using the v2 cumulative MAC table
  - θ sweep on the v2 grid, for plots
- **Anytime AUC (pre-defined):**
  - Collect the softmax outputs of all exits once. Replay a **fine θ grid** offline: {0.00, 0.01, …, 1.00} ∪ {1.01}.
  - For each θ, record (average compute fraction, test accuracy).
  - For each c in the compute grid `C = {0.30, 0.35, …, 1.00}` (15 points), `acc*(c)` = the highest accuracy among θ values whose average compute is ≤ c. Exit-1-only (θ = 0) costs about 0.29, so every c has at least one candidate. If not, the code must raise an error rather than fill in a value.
  - `AUC = mean_{c∈C} acc*(c)`. Budgets above 1.00 (full depth plus head overhead, about 1.03) are deliberately outside the grid. The final exit is tracked separately by H3.
- `eval.json` is the done marker, written last, via an atomic rename. For F arms, exit 4 comes from the frozen F0 backbone.
- **Resumability:** checkpoint every 5 epochs (atomic write). A run with `eval.json` is skipped; a run with a checkpoint resumes from it.

---

## 6. Job list and how to run it

### 6.1 Runs (exactly 45)

| group | arms × seeds | epochs | count |
|---|---|---|---|
| joint | 6 joint arms (section 3.4) × seeds 0–4 | 40 | 30 |
| backbone | `F0_backbone` × seeds 0–4 | 40 | 5 |
| frozen | `F_shuffled`, `F_global_f25` × seeds 0–4 | 15 (heads only) | 10 |

- **Sweep config:** `configs/sweeps/frontier_v3.yaml`, expanded by `scripts/make_sweep.py` into `configs/generated/frontier_v3/`.
- **Two task lists:**
  - `tasks_phase1.txt`: the 5 `F0_backbone` runs, then the 30 joint runs in seed-major order (35 lines).
  - `tasks_phase2.txt`: the 10 frozen runs.
- **Results** go to `/workspace/<repo-name>/results/frontier_v3/<arm>/s<seed>/`.

### 6.2 Runner (no Slurm)
- `scripts/run_local.sh <tasklist> <max_parallel>`:
  - runs each line's training command with `xargs -P <max_parallel>`
  - writes each run's stdout and stderr to `logs/<arm>_s<seed>.log`
  - skips runs whose `eval.json` exists
  - exits non-zero if any run failed

  Rerunning it is therefore safe and resumes unfinished work.
- **Phase 1:** `tmux new -d -s gate0 'bash scripts/run_local.sh tasks_phase1.txt <max_parallel>'`.
- **Phase 2:** start only after all 5 `F0_backbone/s*/eval.json` files exist **and** Phase 1 has fully finished. Run it in the same tmux session.
- **If the instance reboots or a run crashes,** rerun the same phase command. Investigate any run that fails twice before retrying again, and log it.

### 6.3 Concurrency (decide once, then freeze)
- Candidates: `max_parallel` ∈ {1, 2, 3}, each with `num_workers = max(2, floor(nproc / max_parallel) − 1)`.
- The timing step (section 7, step 5) picks the setting with the most total epochs per minute.
- **Then freeze `max_parallel` and `num_workers` for all 45 runs,** and record them in `NOTES.md` **before Phase 1 starts**. `num_workers` changes how seeded augmentation randomness is split across workers, so every run must use the same value for the seed-by-seed pairing of arms to hold.
- **All 45 runs on this one RTX 4090 instance.** If the instance dies and the work would have to move to a different machine, stop and ask the user.

---

## 7. Run order

1. **Instance checks** (section 2.2) and **split checksum match** (section 2.3). Stop if either fails.
2. **Code** (on the Mac):
   - `cifar10_early_exit/weights.py`: scores, weights, `p`, `c` and `seen` buffers
   - changes in `train.py`: per-exit weighted loss, F0 and F1 modes, `set_train_mode()`, per-epoch `p` dump, weight diagnostics, atomic checkpoint and `eval.json`
   - fine-grid AUC in `eval.py`
   - `scripts/check_expectations_v3.py`, `scripts/run_local.sh`
   - the sweep YAML and the two task lists

   **Tests (pytest, run on the Mac or the instance, no GPU needed):**
   - weight normalization: mean 1 per exit per batch
   - `max/mean ≤ 1/φ`
   - `f_k` is in [0, 1] and equals 1 at p = 0.5
   - `g` is the mean of the `f_k`
   - `r_1 = 1` and `r_k` is non-increasing in k
   - weights all 1 for shuffled arms and in epoch 0 for every arm
   - first-visit update sets `p = p_now` exactly
   - with `drop_last=False`, every sample index appears exactly once per epoch
   - two arms with the same seed (same `num_workers`) produce identical batch index sequences **and** identical augmented tensors for the first batch
   - frozen-parameter and frozen-BN-buffer checksum unchanged by F1 training
   - after `set_train_mode()`: exit-head BN `training == True`, backbone BN `training == False`
   - AUC on a toy curve with a known answer
   - `check_expectations_v3.py` on a synthetic `summary.csv` with known verdicts
   - the runner skips a run whose `eval.json` exists

   Commit.
3. **Commit `EXPECTATIONS_v3_frontier.md`** (section 9) on the Mac. Log the hash and time. Push the code to the instance.
4. **Smoke test** on the instance:
   - 2 epochs on 2,000 training images, every arm type, seed 0. F1 uses a 2-epoch F0, so this exercises the dependency path.
   - Write to `results/smoke/`, **never** to `results/frontier_v3/`.
   - Run through `eval.json` and `check_expectations_v3.py`.
   - Check: no NaN; `max/mean ≤ 1/φ`; effective sample size in (0, 1]; the `p` dumps exist with shape (2000, 4).

   Do not record or report accuracy numbers from the smoke test beyond "pipeline works".
5. **Timing:**
   - Using the full training set for 2 epochs, time the `J_exit_f25` configuration at `max_parallel` = 1, 2 and 3 (that many copies at once, with the matching `num_workers`). Write to `results/timing/`.
   - Pick the setting with the most total epochs per minute.
   - Project total wall-clock hours and cost for all 45 runs. **F1 epochs are cheaper than joint epochs; count them as 0.5 joint epochs in the projection.**
   - Apply the budget rule (section 1, rule 6). Freeze the concurrency setting (section 6.3). Log timings only. **Don't look at, record or report accuracy from the timing runs.**
6. **Phase 1, then Phase 2** (section 6.2). Check progress at most every 30 minutes by counting `eval.json` files, tailing logs and running `nvidia-smi`. Report to the user only at phase boundaries.
7. **Collect and check** on the instance: `collect.py` → `summary.csv`, then `check_expectations_v3.py` → `verdict_v3.json`, then the figures. Pull `results/frontier_v3/` and `logs/` to the Mac.
   - **Verify the copy:** exactly 45 `eval.json` files, plus `summary.csv`, `verdict_v3.json` and the `p` dumps for `J_shuffled`.
   - Then write the report and stop.
   - Tell the user that results are safely on the Mac and that **they** can destroy the instance.

---

## 8. Analysis definitions (used by `check_expectations_v3.py`)

- **SD:** sample standard deviation (ddof = 1) over the 5 seeds of an arm. Pooled SD = `sqrt((sd_a² + sd_b²) / 2)`.
- **Paired difference:** for each seed s, `d_s = metric(arm A, seed s) − metric(arm B, seed s)`. The paired t-test is two-sided with 4 degrees of freedom. The 95% CI uses t(4).
- **"A beats B"** (one comparison) means both hold:
  - `mean(d) ≥ max(1 × pooled SD, 0.3 pt)`
  - the paired 95% CI lower bound > 0
- **"A lowers exit k vs B"** means both hold:
  - `mean(d) ≤ −max(1 × pooled SD, 0.3 pt)`
  - a paired-t p-value < 0.05, with mean(d) < 0
- **Rules over several exits** ("at least one of" / "none of"): compute the paired-t p-values for all exits in the rule, apply Holm–Bonferroni at family-wise α = 0.05 across those exits, and use the Holm-adjusted p-values in the "lowers" test.
- **Sanity rules (S1, S2):** use the mean over the 5 seeds. "Non-decreasing 1→4 within 0.003" means `mean_acc(k+1) ≥ mean_acc(k) − 0.003` for k = 1, 2, 3.
- **H0 mechanism** (from the `J_shuffled` runs):
  - For each 0-based epoch index t in 10–30 inclusive (21 dumps) and each seed, compute the Spearman correlation between `f_1` and `f_4` over all 45k training samples, using `f` from `p_epoch{t}`.
  - Average over epochs, then over seeds.
  - Also report, but don't use for pass/fail: Spearman for the pairs (1,2), (2,3), (3,4), and the Jaccard overlap of the top-30% sets of `f_1` and `f_4`, against the chance level of about 0.18.
- **Accuracy units:** accuracies are fractions in [0, 1]. "0.3 pt" means 0.003 in fraction units. Use one unit consistently in code, and state it in `verdict_v3.json`.

---

## 9. `EXPECTATIONS_v3_frontier.md` (copy exactly, commit before any training run)

```markdown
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
```

---

## 10. Outputs and final report

**Files** (on the Mac after the pull):
- `results/frontier_v3/summary.csv` (per run: per-exit test accuracy, AUC, final val accuracy, mean weight effective sample size per exit, wall-clock minutes)
- `verdict_v3.json` (every rule: inputs, pooled SD, paired CI or Holm-adjusted p, verdict)
- `NOTES.md` entry

**Figures** (PNG + PDF, each with its CSV):
1. Spearman correlations between exit frontier scores over epochs (pairs (1,4), (1,2), (2,3), (3,4)), mean ± SD over seeds, from `J_shuffled`
2. Per-exit Δ accuracy vs. the matching shuffled arm, for every weighted arm, joint and frozen side by side, with pooled-SD bars
3. Accuracy vs. compute curves (fine θ grid) for `J_shuffled` and the φ = 0.25 joint arms, mean over seeds
4. Weight diagnostics over epochs (max/mean, effective sample size) per arm and exit

**Report to the user** (paste in chat and `NOTES.md`):
1. Run counts, failures and reruns. Instance ID, GPU model, `max_parallel`, `num_workers`, total wall-clock hours, estimated cost. Code commit hash(es) pushed, expectations commit hash.
2. A table of S1, S2, H0–H4: value, pooled SD, paired CI or Holm-adjusted p, rule, verdict. Include each weighted arm's mean weight ESS, next to v2's sampler ESS/N (about 0.91 at v2 floor 0.5, about 0.71 at v2 floor 0.0), so the dose can be compared across versions.
3. The decision line from section 9.
4. Any `DEVIATION` entries.
5. Anything else under a heading **Exploratory**, clearly separated. Note that v2 ran on L40S/A100 and v3 on an RTX 4090, so shuffled-arm accuracy can differ slightly between versions.
6. A line telling the user the results are safely on the Mac and the instance can be destroyed.

---

## 11. What not to do

- Don't use weighted or with-replacement sampling in any v3 arm.
- Don't tune floors, the EMA rate, score definitions, frozen-stage learning rate, epochs, `max_parallel` or `num_workers` after seeing results.
- Don't evaluate on test during training or select checkpoints.
- Don't add arms (e.g. floor 0.0, `J_routing_f50`, `F_global_f50`, L2W, BoostNet, the mixed training regime) in this gate. Propose them in the report instead.
- Don't describe `J_routing` results as a comparison with CGT or L2W.
- Don't overwrite v2 results or configs. Don't write smoke or timing outputs into `results/frontier_v3/`.
- Don't stop, restart or destroy the instance, and don't edit code directly on it.
