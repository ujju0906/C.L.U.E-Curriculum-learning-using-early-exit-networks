# NOTES: C.L.U.E. early-exit robot policy

Running log: what ran, the numbers, what broke. Spec: `../early-exit-robot-implementation-spec.md`.

- Local: `~/Downloads/682 Neural Network Project/Adap curr Transformer Robot/clue-robo/`
- Unity: `/work/pi_bashima_umass_edu/ukonanurvina_umass_edu/clue-robo/`, venv `/work/pi_bashima_umass_edu/ukonanurvina_umass_edu/venvs/clue-robo`
- The project is not its own git repo (the enclosing repo is `$HOME`), so runs log `code_sha1` (a sha1 of `src/cluerobo/*.py`) instead of a git hash. Nothing has been committed.

## 2026-11-28: setup (phase 0) and implementation

### Verified against installed code and data (the spec's "(verify)" items)

| Spec said | Verified | Action |
|---|---|---|
| `robosuite==1.4.1` | The robomimic datasets are now the **v1.5** files (`env_version` "1.5.1" in `env_args`). robomimic v0.4+ supports only those. PyPI robomimic stops at 0.3.0, so v0.5.0 comes from GitHub. | robomimic **v0.5.0** (GitHub tarball, `--no-deps` to skip the `egl_probe` cmake build) + robosuite **1.5.1** |
| (mujoco unspecified) | mujoco 4.0.1 (the latest) fails in robosuite 1.5.1 with an `AssertionError` in `get_joint_qpos_addr` | pin **mujoco 3.3.0** |
| `download_datasets.py ...` flags | Flags are correct, but the files are on HF: `amandlek/robomimic` now redirects to `robomimic/robomimic_datasets`, at `v1.5/<task>/mh/low_dim_v15.hdf5` | Downloaded directly with curl. Sizes: Lift 51 MB, Can 113 MB, Square 123 MB. sha256 is identical on the Mac and Unity |
| Filter keys `better/okay/worse` | Present (100 demos each), plus `<q>_operator_{1,2}` (50 each), `train` / `valid` (270/30), and `20_percent`/`50_percent` variants | `valid` is the spec's 10% hold-out |
| Obs keys | `robot0_eef_pos` (3), `robot0_eef_quat` (4), `robot0_gripper_qpos` (2), `object` (Lift 10, Can 14, Square 14) | obs_dim 19 / 23 / 23 |
| Actions 7-D, gripper last | Gripper is exactly ±1 (−1 open, +1 close); dims 0–5 are OSC_POSE deltas; dims 3–5 do not span [−1, 1] | min-max to [−1, 1] on the train split |
| Horizon 400 (Lift/Can), 500 (Square) | robomimic `DATASET_REGISTRY` gives **500 for all MH tasks** (400 is the PH horizon) | 500 for all three |
| "2000 epochs" | robomimic low-dim epoch = 100 gradient steps at batch 100 = 10k samples (`generate_paper_configs.py`) | budget = robomimic_epochs × 10k samples, identical for every arm. At batch 256: Can ≈ 78k steps, Square ≈ 117k, Lift ≈ 78k |
| Env replay | Open-loop replay of demos 1–3 (Lift and Can) from saved states: obs match exactly, and all succeed. Local step cost is 5–8 ms | rollout semantics confirmed |
| Demo sizes | Lift: 300 demos, 31k steps (41–313 per demo). Can: 63k (98–1050). Square: 81k (123–1051) | |

### Implementation choices (not fixed by the spec)

- **Obs normalization:** z-score using the train split, std floored at 1e-2 (the spec only says to normalize actions).
- **Padding:** obs windows are left-padded by repeating frame 0; action chunks are right-padded by repeating the last action.
- **"Epoch":** one epoch is N_train draws from the arm's sampler. The number of epochs is ceil(budget / N_train), so every arm gets identical steps. The refresh interval (every 50 epochs), the 10% adaptive warm-up and the 10% periodic evals all count these epochs.
- **`moved`:** |live depth − depth at the *previous* refresh|. At each refresh, `depth_prev_refresh` becomes the previous refresh's fresh depths (at the first refresh it is the fresh depths themselves, so moved = 0). One extra refresh runs at the end of the adaptive warm-up, in every arm, so the logs are comparable.
- **On-the-fly depth:** computed from the training forward pass, so dropout is on, as the spec says. The clean refresh pass has dropout off, so the live depth is noisier than the refreshed depth.
- **Adaptive warm-up:** uniform with replacement, the same draws as `uniform_wr`.
- **fixed_e2h:** the 2-fold split is by demo, not by sample, because samples within a demo are correlated. Each reference policy gets 25% of the main budget on its half (`e2h.ref_frac`) and scores the other half by final-exit L1 in eval mode. Pacing is root pacing, λ0 = 0.25, full data at 50%. Each epoch makes N uniform draws from the easiest k, matching the friend's WeightedRandomSampler.
- **Test-time early exit:** the spec's rule ("stop at the first k ≥ 2 with ‖a_k − a_{k−1}‖ < τ") can never use 1 block for finite τ, so **τ = ∞ is a forced exit 1**. For finite τ, blocks ∈ {2, 3, 4} and the executed action is a_k. Distance = mean over the chunk of per-step L2, the same metric as depth. All K blocks are computed for the batch, and the exit is then selected per sample. `scripts/selftest.py` checks that this gives the same actions and block counts as true sequential early exit.
- **Compute:** mean blocks per policy call (one call per n_act = 4 env steps) ÷ 4. Analytic MACs per exit are logged in `meta.json`, and fvcore FLOPs when fvcore is installed. Cost is linear in k, so the mean cost is exact.
- **Rollout seeds:** rollout r always resets with seed 100000 + r (`np.random.seed` + `env.rng`), so every arm and seed sees the same initial states. That is what makes the paired bootstrap over rollouts valid. Periodic evals use seeds 150000+.
- **Per-exit success:** exit 1 is the τ = ∞ run and exit 4 is the τ = 0 run; exits 2–3 are run separately. That makes 9 conditions × 200 rollouts per run.
- **GPU:** `l40s|a100` on gpu-highvram (this follows the cluster notes: A100-only waits longer, and the compute metric is blocks, not wall-clock). Pin `a100` if wall-clock latency must be comparable.
- **Gate 0 operationalized** (`analysis.py` docstring): PASS = A and B; PIVOT = Cohen's d(worse vs better) > max(d(near vs far), 0.2); PARTIAL = only one of A or B (the spec doesn't cover this case); FAIL otherwise. τ_train is calibrated on the shuffled run as the candidate with the highest normalized depth-histogram entropy.

### Local CPU smoke tests (Mac, torch 2.1.1, venv in the session scratchpad)

- `scripts/selftest.py`: all pass. Batched early exit equals sequential; exit-depth definition; adaptive probabilities (sum to 1, floor respected, degenerate depth gives uniform); sampler sizes; fixed_e2h ESS of 0.25 at epoch 0; data window padding.
- `configs/smoke.yaml` (12 Lift demos, d = 64): all 5 arms ran train → refresh → periodic eval → τ sweep → eval.json. Killing a run at 14 s and rerunning resumed from epoch 10 with no duplicate log lines; a third run skipped (eval.json exists). With τ_train = 0.6 the adaptive arm's ESS moves between 0.77 and 1.0 (at τ = 0.1 the tiny model has depth 4 everywhere, so the sampler is uniform).
- `analysis gate0`, `scripts/collect.py` and `scripts/plots.py` all run on the smoke results (figures in `results/smoke/figures`).

### Unity

- Datasets: `clue-robo/data/{lift,can,square}/mh/low_dim_v15.hdf5`, downloaded on the login node.
- venv builds: 2393286 (cancelled; mujoco 4), 2393337 (FAILED: robomimic needs torchvision), **2393454 OK**: torch 2.14.1+cu126, robosuite 1.5.1, robomimic 0.5.0, mujoco 3.3.0. All three envs build from dataset metadata on a CPU node.
- GPU smoke array (5 arms, real Can data, ~1% budget): **2393501**
- GPU smoke 2393501 (array 0–4, L40S, ~3 min each): **all 5 arms COMPLETED**: train (bf16) → refresh → periodic eval → τ sweep → eval.json, plus e2h scoring on real Can (fold held-out L1 0.128 / 0.116 at 1% budget). Success is 0% at 1% budget, as expected. The τ sweep already gives monotone blocks (4.0 → 3.9 → 2.7 → 2.3 → 2.2 → 2.0 → 1.0).
- **Rollout speed fix.** The smoke rollouts ran at ~70 ms per lockstep step, against ~7 ms of physics. Causes: (a) env resets were synchronous and stalled the pool; (b) robosuite's default `hard_reset=True` recompiles the MuJoCo model on every reset (~0.5 s). Fixes: an event-driven loop (`multiprocessing.connection.wait`), soft resets, and one BLAS thread per worker. `scripts/check_rollout.py` on a Unity CPU node (8 cores): soft and hard resets give **identical** initial obs for the same seeds (max abs diff 0.0); seeds are reproducible; 1 env = 7.06 ms/env-step, **8 envs = 1.58 ms/env-step**. A full final eval (9 conditions × 200 rollouts) is now ~15–20 min.
- **Phase 0 baseline** 2393509: robomimic BC-RNN paper config, Can-MH low-dim, `render_video` off, L40S. 1.6 s per robomimic epoch → ~53 min of training for 2000 epochs, plus 40 rollout evals of 50 episodes (≤6 s per episode). Epoch 50: 0% (normal this early). Parse with `python3 scripts/baseline_summary.py logs/clue-bcrnn-2393509.out`.
- **Phase 1 timing run** 2393641 (gate0 grid index 1 = Can, shuffled, s0, full budget): the one timing/sanity run needed for the GPU-hour estimate. No other phase-1/2 runs launched (spec: check in after phase 0).

## 2026-11-29: Phase 0 result, Phase 1 Can, Gate 0 Can

- **Baseline 2393509** (BC-RNN, Can-MH, 3h25m): max **100%** (epoch 550, the paper's metric); last-3 mean **55.3%**. It peaks at epochs 350–800 (92–100%) and decays to 44–66% by epochs 1400–2000. This matches the robomimic paper's practice of reporting the best checkpoint; at the final checkpoint the 2000-epoch recipe over-trains on MH data.
- **Shuffled EarlyExitPolicy, Can s0, 2393641** (50 min; 35.7 min training, 78,320 steps; 3.44M params, 3.16M in blocks; 8.45M → 33.8M fvcore FLOPs for exits 1 → 4):
  - final τ=0: **85.5%**; last-3 periodic: 90.7% (periodic: 86, 88, 64, 90, 88, 88, 86, 88, 94, 90)
  - τ sweep, success @ blocks: 85.5@4.00, 85.5@3.90, 83.5@3.44, 88.0@2.80, 87.5@2.35, 89.5@2.09, 89.5@1.00
  - per-exit: **89.5 / 90.0 / 86.5 / 85.5**, flat. On Can, exit 1 alone is enough
  - val L1 per exit at the end: 0.107 / 0.113 / 0.116 / 0.116. The deep exits overfit after ~epoch 10–20 of 356 (exit-4 val L1 ~0.100 at epoch 9), while train L1 keeps falling (0.042)
  - refreshed depth hist at τ_train = 0.1: [22k, 23k, 10.6k, 0.5k] (non-degenerate); refresh `moved` decays 0.44 → 0.006 as training converges
- **This matters for the main comparison.** If exit 1 ≈ exit 4 in success, the shuffled arm itself already meets "≤ 2 pt drop at ≥ 20% less compute" (τ=∞: 25% of compute, +4 pt). Can cannot separate the arms on the compute axis.
- **Gate 0, Can** (CPU srun; τ grid 0.02–0.5): calibrated τ_train = **0.05** (entropy 0.88, hist [8.2k, 18.8k, 24.4k, 4.7k]). **Verdict PARTIAL.**
  - B passes: ρ(depth, final L2 error) = **0.43** (≥ 0.3 for every τ in 0.02–0.2)
  - A fails at every τ: near 2.66 vs far 2.43 (d = 0.27)
  - No pivot: worse operators have slightly *lower* depth (d = −0.16)
  - Event-locked depth: 2.0 at −10 steps, peaking at **3.2 at −1…0**, back to 2.1 at +5, then 2.6 during transport. The grasp spike is real but narrow, and starts ~7 steps before the gripper closes. The far baseline is high because placing/transport is also deep.
  - figure: `results/gate0/figures/fig3_gate0_can.png`
- Launched: gate0 Lift + Square shuffled **2398518** (array 0, 2); Can budget probe (shuffled, budget ×0.25 and ×0.10) **2398519**.

## 2026-11-29: Lift + Square shuffled, Can budget probe, Gate 0 on all three
- **2398518_0 Lift** (41.6 min total, 35.8 min training, 710 epochs): τ0 99.5%; per exit 99 / 99.5 / 99.5 / 99.5; τ sweep 99–100% at every point, blocks 4.00 → 1.00.
- **2398518_2 Square** (1h16m, 52.5 min training, 413 epochs): τ0 49.5%; per exit 45 / 49 / 54.5 / 49.5 (binomial 95% CI ±7 pt, all overlapping); τ sweep 45.5–54.5%; last-3 periodic 46%. Periodic success climbs 26% (ep 40) → ~48% (ep 165) and then plateaus.
- **2398519_1 Can b010** (budget ×0.10 = 36 epochs, 3.5 min training): τ0 **96.0%**; per exit **87.5 / 92 / 95.5 / 96** (rising with depth); val L1 per exit 0.1013 / 0.0987 / 0.0980 / 0.0975 (ordered by depth).
- **2398519_0 Can b025**: FAILED in 20 s on node gpu035 ("CUDA-capable device(s) is/are busy or unavailable"). Added gpu035 to the sbatch exclude list (ials-gpu035 is a different node and works). Resubmitted as **2399428**.
- **Overfitting is universal at the spec budget.** Exit-4 val L1 bottoms at ep 19–29 on every task, then rises; all full-budget runs end with exit 1 having the lowest val L1. This is why per-exit success is flat.
- **But Square success keeps improving long after val L1 bottoms out** (ep 19 vs ep ~165), so val L1 alone can't set the budget for Square.
- **Gate 0 (CPU job 2399429)** gives PARTIAL on every task: B (ρ ≥ 0.3) passes, A (near ≥ 3, far ∈ [1, 2]) fails, and there is no pivot.
  - Lift: τ* 0.05, near 2.34 / far 2.16, ρ 0.48
  - Square: τ* 0.05, near 2.64 / far 2.54, ρ 0.41
  - Can b010: τ* 0.02, near 3.24 / far 2.83, ρ 0.38
  - All three show a sharp depth spike right before the gripper event (Square: 2.0 → 3.35), then a dip, then high depth during transport.
- fig2 now has binomial 95% CIs when there is a single seed, and a y-span of at least 20 pt.
- **Square budget probe 2399455** (b025, b010) launched. Expectations 2.2–2.5 were written before launch.

## 2026-11-29: budget probes finished, fixes, and the proposed frozen recipe
- Can b025 **2399428** (21.6 min): τ0 89.0%, per exit 94.5 / 90 / 86 / 89. Square b025 **2399455_0** (35.9 min): τ0 51.0%, per exit 51.5 / 49.5 / 56 / 51. Square b010 **2399455_1** (26.4 min, 5.3 min training): τ0 **57.5%**, per exit **14.5 / 52.5 / 60 / 57.5**. The table is in EXPECTATIONS.md.
- Gate 0 on the probes gives PARTIAL everywhere: Square b010 τ* 0.05, near 2.17 / far 2.03, ρ 0.36; Square b025 τ* 0.05, ρ 0.36; Can b025 τ* 0.05, ρ 0.33.
- **Bug fixed:** the E2H score cache key lacked budget_scale, so the main grid's Can s0 fixed_e2h would have reused the GPU-smoke reference (56k samples). The key now includes `_b<budget_scale>`. The stale file was moved to `clue-robo/cache_stale_smoke/` on Unity.
- **New option** `depth.refresh_every_frac`: at a 10% budget (36–71 epochs), "refresh every 50 epochs" would mean no refreshes after warm-up. Smoke-tested locally: refreshes at epochs 2/5/8/10 of 11 with frac 0.25. Selftest passes.
- Node gpu035 added to the exclude list (CUDA busy). uri-gpu010 and ials-gpu035 are fine.
- The proposed frozen recipe is written into `configs/main_grid.yaml` (budget ×0.10, τ_train 0.05, refresh_every_frac 0.025). **Awaiting approval at the Phase-2 check-in; not launched.**
- Cost estimate at ×0.10: Can ~16 min/run, Square ~26 min, Lift ~12 min (est.). 45 runs ≈ 14–15 GPU-h (Can + Square only, 30 runs: ≈ 11 GPU-h), vs ≈ 48 GPU-h at ×1.0.

## 2026-11-29: Phase-2 check-in decision and Phase 3 launch
- **Ujwal approved** budget ×0.10 (τ_train 0.05, refresh_every_frac 0.025), Can + Square first; Lift is deferred because it is at ceiling (99.5% at every exit).
- **Main grid launched: 2400009**, array 0–29 (%10 concurrent, -t 2:00:00), `GRID=configs/main_grid.yaml`, results in `results/main`. Expectations 3.1–3.8 were written before launch.
- Merged configs checked: idx 0/3/18 carry budget_scale 0.1, tau_train 0.05, refresh_every_frac 0.025, and the base lr.

## 2026-11-29: Phase 3 (Can + Square) done, Phase 4 analysis
- **2400009**, 30/30 COMPLETED. Wall-clock per run: Can 14–26 min, Square 30–54 min (A100 nodes are slower than L40S for this size). Total ≈ 14 GPU-h (estimate was 11).
- `scripts/collect.py results/main --gate0 results/main` → `results/main/{summary.csv, criteria.json, criteria.md}`. Figures 1–4 are in `results/main/figures/`.
- Gate 0 on the frozen recipe (main shuffled s0): Can PARTIAL (τ* 0.02, near 3.24 / far 2.83, ρ 0.38); Square PARTIAL (τ* 0.05, near 2.19 / far 2.06, ρ 0.35). The main Can s0 shuffled run reproduces the b010 probe's depth histogram to within 1 sample.
- **Section-2 table (with uncertainty):** every win criterion FAILs on both tasks. "Fail (indistinguishable from shuffled)" holds on both. Consistency: floor 0.5 ≥ no-floor FAIL (no difference); fixed_e2h near-worst PASS; depth rises at grasp PASS.
- The adaptive sampler barely moves the data distribution: ESS/N ≈ 0.89 (f05) and 0.68–0.70 (f00); near-gripper share 12.3% → ~14% (Can), 9.4% → ~10% (Square).
- Square seed spread dominates: shuffled 60.5 / 41.5 / 40.5.
- Plot fix: CI bands and error bars are clipped to [0, 100] (3-seed t-CIs overshoot).
- **Not run:** Lift (15 jobs, ≈ 3.5 GPU-h), held back per Ujwal's choice. The spec's Phase-3 exit condition ("all 45 eval.json") is therefore not yet met.

## 2026-11-29: Phase-4 check-in decision and follow-up launch
- **Ujwal approved:** run Lift (completes the spec's 45) and add Square seeds 3–9 for shuffled vs adaptive_f05.
- **Lift: 2405192** (main_grid array 30–44, %8). **Square seeds: 2405193** (`configs/square_seeds.yaml`, array 0–13, %8, results in `results/square_seeds`).
- The pre-registered test and expectations 4.1–4.5 were written before launch.

## 2026-11-29: Lift + Square 10-seed test done (all phases 0–4 complete)
- **2405192 Lift**: 15/15. Every arm 97.7–98.7% at τ0, exit 1 99–100%. All 45 main-grid eval.json now exist (the spec's Phase-3 exit condition is met).
- **2405193 Square seeds 3–9**: 14/14. **Pre-registered 10-seed test:** adaptive_f05 − shuffled = **−0.4 pt** at τ0 (bootstrap CI [−5.7, +4.8]) and **−0.6 pt** at τ0.1 (CI [−5.2, +4.0]); not significant. The 3-seed +5 pt was seed noise. Shuffled Square: 10-seed mean 40.2%, SD 10.2 pt.
- `results/main/criteria.md` regenerated with 45 runs. fig1 now has a minimum 20-pt y-span (Lift panel).
- **Bottom line:** adaptive depth-based curriculum gives no measurable benefit over shuffled on Lift, Can or Square, at full or matched compute. This is consistent with the CIFAR null in the spec.
