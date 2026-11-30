# Implementation spec: adaptive exit-depth curriculum for an early-exit robot policy

**Project:** C.L.U.E. (Curriculum Learning Using Early Exits), UMass 682 course project, team of 5.
**Status:** spec written 2026-11-29. Nothing implemented yet.
**For the implementing agent:** this file is meant to be self-contained. Read it all before you write code. Keep a running log in `NOTES.md` covering what you ran, the numbers, and what broke. Verify every library API and every path against the installed code. Paths and flags marked **(verify)** come from memory.

Related files in this folder:
- `conversation-summary.md`: why we chose this direction.
- `early-exit-robot-brief.md`: a shorter earlier brief.
- `CLAUDE.md`: the old CIFAR cross-architecture plan, with the friend's 2-fold difficulty scoring and pacing code, reused here for one arm.

---

## 1. Problem statement

Robot policies run on small onboard computers, and most control steps are easy (moving through free space). Only a few are hard (grasp, insertion). An **early-exit policy** has an action head after every block. At test time it stops at the first block where the action has settled, which saves compute on easy steps. Existing early-exit robot policies train every exit on every sample, in random order, with **no curriculum**. Examples are DeeR-VLA (arXiv 2411.02359), DySL-VLA (2602.22896) and LightDP (2508.00697).

**Hypothesis.** The policy's own **exit depth** works as a free, live difficulty signal. Exit depth is the earliest exit whose action agrees with the final exit. It needs no teacher model, and it updates as the model learns. An **adaptive sampler** that favours samples at the policy's current learning edge, while always keeping a **uniform floor**, gives a better success-vs-compute trade-off than shuffled training. It also beats the fixed easy-to-hard curricula that hurt deep exits in our image experiments.

**What we know so far:**

| Experiment | Result |
| --- | --- |
| ResNet-18, CIFAR-10, fixed easy-to-hard (friend, 1 seed) | Exit 1 +1 point, exits 2–4 −1 to −3 points |
| ViT, CIFAR-10, 3 seeds, 25/50/100 epochs | Shuffled is best at every exit by 50–100 epochs. Easy-to-hard is worst at 100 epochs (about 81.9 vs 84.3). Random order with the same pacing also drops, so seeing less data early costs accuracy on its own. |
| ResNet, CIFAR-100, adaptive sampler | Null. Floor 0.5 ties shuffled. Floor 0.0 hurts exits 2–4 by about 1 point (significant). Floor 0.5 beats uniform-with-replacement by 0.3–1 point (exit 1 +1.0, p = 0.05). ESS stays at 92%, so the sampler barely changed the mix. |

**Interpretation:** CIFAR difficulty is too uniform for the sampler to have anything to act on. Robot demos are the real test, because difficulty there is very uneven within each episode.

---

## 2. Success criteria (decide these before running; pass/fail)

Report each criterion as PASS or FAIL. Use all 3 seeds and give 95% confidence intervals. Lift is a sanity check only; the claims rest on **Can and Square**.

### Gate 0: is exit depth a real difficulty signal? (run before any curriculum)
Train the shuffled arm, then measure per-timestep exit depth on the training demos.

- **PASS** if both hold:
  - Depth is higher near gripper events: mean depth is 3 or more within ±5 steps of a gripper close or open, versus 1 to 2 away from them.
  - Spearman ρ ≥ 0.3 between exit depth and the final per-step action error.
- **PIVOT** if depth mostly tracks "worse" operators instead: the signal is detecting noise. Switch the project to **demo filtering**, comparing dropping high-depth demos with dropping randomly chosen demos.
- **FAIL** if neither holds: depth is not a usable signal. Report it and stop the curriculum arms.

### Main result (Can and Square)
- **Strong win:**
  - success drops by ≤ 2 points while using ≥ 20% less compute (fewer average blocks), or
  - success improves by +5 points at the same compute.
  Both are relative to the shuffled arm at full depth.
- **Weak win:** the adaptive arm (floor 0.5) beats uniform-with-replacement and fixed easy-to-hard, and ties shuffled.
- **Fail:** the adaptive arm is worse than shuffled, or indistinguishable from it.

### Must also hold (consistency checks)
- Floor 0.5 ≥ no-floor on the deep exits (3–4).
- Fixed easy-to-hard is the worst or near-worst arm, as on CIFAR.
- The episode depth plot rises at the grasp.

If a check fails, report it. Do not tune until it passes.

---

## 3. Design

### 3.1 Data
- **robomimic** low-dim datasets, **multi-human (MH)** variants for Lift, Can and Square. Each MH demo has an operator-quality label, exposed as hdf5 filter keys such as `better`, `okay`, `worse` **(verify the key names)**. Use proficient-human (PH) only as a fallback.
- **Download:** `python robomimic/scripts/download_datasets.py --tasks lift can square --dataset_types mh --hdf5_types low_dim --download_dir /work/<pi_dir>/clue/data` **(verify flags)**.
- **Observation keys:** `robot0_eef_pos`, `robot0_eef_quat`, `robot0_gripper_qpos`, `object` **(verify)**.
- **Actions:** 7-D (6 OSC pose deltas plus gripper). The gripper is the last dimension, with the sign giving open or closed **(verify)**. Normalize each action dimension to [-1, 1] using training-set min and max.
- **Sample unit:** one (demo, timestep) pair. Input is the last `T_obs = 2` observations; target is the next `H = 8` actions (an action chunk). Give every sample an integer `idx`, and store `(demo_id, t, operator_label, near_gripper_event)` for analysis.
- **Validation split:** 10% of demos held out, used only for loss curves. Success comes from simulator rollouts.

### 3.2 Model: `EarlyExitPolicy`
- Input projection: Linear(obs_dim → d), with d = 256. Add a learned positional embedding over the `T_obs` tokens plus `H` learned action-query tokens.
- **4 transformer blocks** (pre-LN, 8 heads, MLP 4d, dropout 0.1). This is about 3.2M parameters in the blocks. Going to d = 384 gives roughly 7M; anything from 5 to 10M is fine.
- **Exit head after each block:** LayerNorm, then MLP(d → d → 7) applied to each of the H action-query tokens. Output shape: (B, H, 7).
- `forward(obs)` returns a **list of 4 action-chunk predictions, shallowest first**. All other code depends on this.
- `forward_until(obs, k)` runs only the first k blocks and returns heads 1..k. Test-time early exit uses it.

### 3.3 Loss
- `loss = Σ_k w_k · L1(pred_k, target)`, with w_k = 1 for every exit. Use L1, as in the robomimic BC defaults; also log MSE.
- Optimizer: AdamW, lr 1e-4, weight decay 1e-4, cosine schedule with 1k warm-up steps, batch size 256 **(tune once on the shuffled arm, then freeze for every arm)**.
- Epoch budget: fixed and identical across arms, counted in gradient steps rather than epochs, since weighted samplers change what an epoch means. Start at 2000 epochs for Lift and Can and 3000 for Square in robomimic's sense **(verify against robomimic's BC-RNN configs and scale down if it is too slow)**.

### 3.4 Exit depth (the difficulty signal)
For a sample with exit predictions a_1..a_4, both normalized:

```
depth = min { k in 1..4 : mean_over_chunk || a_k - a_4 ||_2 < τ_train }
```

so depth is always ≤ 4. Use τ_train = 0.1 in normalized action units **(calibrate it in Gate 0 so the depth histogram is not degenerate)**.

- **Logging:** depth is computed **on the fly from the training forward pass**, in a `no_grad` block on the detached outputs, and written to `depth[idx]`. This costs nothing extra. It is stale for samples not drawn this epoch, which is acceptable; also log how many epochs old each entry is.
- **Every 50 epochs:** do one full no-grad pass over the training set to refresh all depths without augmentation.

### 3.5 Adaptive sampler (the curriculum)
- **Warm-up:** the first 10% of training uses uniform sampling, so depths stabilize.
- **Weights per sample:**

```
edge  = 1 - |depth - 2.5| / 1.5                  # 1 at mid-depth (2-3), 0 at depth 1 or 4
moved = |depth - depth_prev_refresh| / 3          # depth changed recently
w_raw = edge + moved + 1e-3
p     = floor / N + (1 - floor) * w_raw / sum(w_raw)
```

- The next epoch's sampler is `WeightedRandomSampler(p, num_samples=N, replacement=True)`.
- **Log every epoch:**
  - ESS = 1 / Σ p², reported as a fraction of N;
  - the depth histogram;
  - the share of sampled batches within ±5 steps of a gripper event;
  - the share drawn from `worse` operators.
- **Alternative to test only if Gate 0 passes and time allows:** learnability p(1−p), where p is the fraction of recent visits on which exit 1 was within τ.

### 3.6 Test-time early exit (DeeR-style)
- At each control step, run block 1 and head 1. Then for k = 2, 3, 4, run block k and head k, and stop as soon as `|| a_k - a_{k-1} || < τ_test`.
- Execute the first `n_act = 4` actions of the chunk, then replan.
- **Compute per step:** the number of blocks run. The headline metric is **mean blocks per control step ÷ 4**. Also report FLOPs measured with `fvcore` or `thop`.
- **Threshold sweep:** τ_test ∈ {0, 0.02, 0.05, 0.1, 0.2, 0.4, ∞}, where 0 means always use 4 blocks and ∞ means always use 1. Each τ gives one point on the success-vs-compute curve.

---

## 4. Arms

All arms share the model, optimizer, step budget, evaluation, and seeds {0, 1, 2}.

| Arm | Sampler |
| --- | --- |
| `shuffled` | Standard shuffled epochs without replacement. This is the main baseline. |
| `uniform_wr` | Uniform with replacement. It isolates the effect of with-replacement sampling. |
| `fixed_e2h` | The friend's 2-fold teacher-loss score: train the reference policy on half the demos, score the other half, then swap. Root pacing from the easiest 25%, reaching full data at 50% of training. |
| `adaptive_f05` | Section 3.5 with floor = 0.5. |
| `adaptive_f00` | Section 3.5 with floor = 0.0. This is the no-floor ablation. |

That gives 5 arms × 3 seeds × 3 tasks = **45 training jobs**. If the budget is tight, run Can and Square first (30 jobs) and add Lift later.

---

## 5. Metrics and evaluation

- **Periodic sim eval:** every 10% of training, 50 rollouts at τ_test = 0, with a horizon of 400 steps for Lift and Can and 500 for Square **(verify against robomimic)**. Rollouts run on CPU; see section 7.
- **Final eval:** 200 rollouts per τ_test in the sweep, on the **final checkpoint**. Also report the mean of the last 3 periodic evals. Do not report the best checkpoint, because that inflates results.
- **Per run, save these to `eval.json`:**
  - success at each τ_test;
  - mean blocks per step at each τ_test;
  - per-exit success (forcing exit k, for k = 1..4);
  - the ESS trace;
  - the depth histogram trace.
- **Statistics:**
  - mean over 3 seeds, 95% CI from the t-distribution;
  - for the pairwise arm comparison at matched compute, a paired bootstrap over seeds and rollouts;
  - with only 3 seeds, state clearly when a difference is not significant.

---

## 6. Figures

1. **Main:** success vs mean blocks per step, one curve per arm with CI bands, for Can and Square.
2. Per-exit success (exits 1–4) for each arm, the same layout as the CIFAR plot, for comparison.
3. **Gate 0:** depth vs time within 3 example episodes, with gripper events marked; depth histogram split by operator label; scatter of depth vs final action error with Spearman ρ.
4. ESS and the near-grasp sampling share over training, for the adaptive arms.
5. *(Optional)* A rollout video with each frame coloured by the exit used.

---

## 7. Compute and environment: UMass Unity (Slurm, A100)

- **Storage:** `/work/<pi_dir>/clue/{data,runs,cache}`. Do not keep data in `$HOME` **(verify the Unity paths)**.
- **Environment:**

```bash
module load conda/latest            # (verify module name on Unity)
conda create -n clue-robo python=3.10 -y && conda activate clue-robo
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install mujoco robosuite==1.4.1 robomimic   # (verify robosuite version robomimic expects)
pip install h5py numpy scipy pandas matplotlib fvcore wandb
export MUJOCO_GL=egl                 # headless rendering; low-dim runs barely need it
```

- **Rollouts are CPU-bound.** Request about 8 CPUs per job and run rollouts in a `multiprocessing` pool of envs, or as a separate CPU-only eval job array that loads saved checkpoints. Training a 5M model is light on an A100; consider packing 2–4 runs on one GPU.
- **sbatch template** (`scripts/train_array.sbatch`):

```bash
#!/bin/bash
#SBATCH -J clue-ee
#SBATCH -p gpu                       # (verify partition)
#SBATCH --gpus=1
#SBATCH --constraint=a100            # (verify)
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 12:00:00
#SBATCH --array=0-44%10
#SBATCH -o /work/<pi_dir>/clue/runs/slurm/%A_%a.out
module load conda/latest && conda activate clue-robo
export MUJOCO_GL=egl
python scripts/launch_grid.py --index $SLURM_ARRAY_TASK_ID --grid configs/main_grid.yaml
```

- `launch_grid.py` maps the index to (task, arm, seed), with 3 × 5 × 3 = 45 combinations. A run skips itself if its `eval.json` exists, so the array can be resubmitted safely.

---

## 8. Repository layout

```
clue-robo/
  NOTES.md  README.md  requirements.txt
  configs/  base.yaml  main_grid.yaml  gate0.yaml
  src/cluerobo/
    data.py        # robomimic hdf5 -> IndexedDataset (idx, obs, action_chunk, meta)
    model.py       # EarlyExitPolicy (section 3.2)
    depth.py       # exit-depth computation + refresh pass (3.4)
    samplers.py    # shuffled, uniform_wr, fixed_e2h, adaptive (3.5); ESS logging
    scoring.py     # friend's 2-fold teacher-loss scoring, ported for fixed_e2h
    train.py       # one run: (task, arm, seed) -> checkpoints + logs
    rollout.py     # robomimic env creation, early-exit control loop (3.6), parallel envs
    evaluate.py    # tau sweep, per-exit success, eval.json
    analysis.py    # Gate 0 statistics, CIs, bootstrap
  scripts/ launch_grid.py  train_array.sbatch  eval_array.sbatch  collect.py  plots.py
  runs/<task>/<arm>/s<seed>/{ckpt_*.pt, train_log.jsonl, eval.json}
```

---

## 9. Phased plan

| Phase | Work | Exit condition |
| --- | --- | --- |
| 0. Setup | Unity env, download the MH datasets, run an off-the-shelf robomimic BC baseline on Can-MH | Baseline success is close to the robomimic paper number |
| 1. Model | EarlyExitPolicy, shuffled arm on Lift then Can, τ sweep | Exit 4 matches the baseline within a few points; the τ sweep produces a sensible curve |
| 2. Gate 0 | Depth logging, calibrate τ_train, figure 3 | PASS, PIVOT or FAIL decided by section 2 |
| 3. Main grid | All 5 arms × 3 seeds on Can and Square, then Lift | All 45 `eval.json` files exist |
| 4. Analysis | Figures 1–4, pass/fail table for section 2 | Every criterion labelled PASS or FAIL |
| 5. Stretch | SmolVLA (arXiv 2506.01844) on LIBERO with 4 exits on the language-model backbone, shuffled vs adaptive_f05, via LeRobot | Only if phases 0–4 are done; the A100 makes it feasible |

Check in with Ujwal after phases 0, 2 and 4.

---

## 10. Rules
- Report negative results honestly. A null result on robots, alongside the CIFAR null, is still a finding.
- Never choose the checkpoint, τ_train, or the sampler formula using test rollouts of the arm being compared. Tune only on the shuffled arm, then freeze.
- Keep one config per run. Log the git hash, package versions and seed.
- If robomimic or robosuite versions conflict, stop and tell Ujwal before switching benchmark (the fallback is ManiSkill3 demos).

## 11. Open questions for Ujwal
- What is the deadline? It sets whether Square and the SmolVLA stretch fit.
- How should the 5 people split the work? Suggested: 1 on setup and data, 2 on the model, training and samplers, 1 on rollouts and evaluation, 1 on Gate 0 analysis and figures.
- What is the Unity PI directory name, and is there a GPU-hour quota?

## 12. References
- DeeR-VLA, arXiv 2411.02359: early exit on action agreement between consecutive exits; no curriculum.
- DySL-VLA 2602.22896; DeeAD 2511.20720; LightDP 2508.00697: dynamic or reduced compute in robot policies; no curriculum.
- DA-SIP 2511.20906: compute per control step on robomimic, using a separate difficulty classifier.
- Bakhtiarnia et al. 2104.10461: early-exit curriculum on CIFAR.
- Baldock et al., NeurIPS 2021: prediction depth as example difficulty.
- Learning to Reason at the Frontier of Learnability 2502.12272: the learnability-sampling idea.
- robomimic (Mandlekar et al., CoRL 2021): datasets and baselines.
- SmolVLA 2506.01844: the stretch model.
