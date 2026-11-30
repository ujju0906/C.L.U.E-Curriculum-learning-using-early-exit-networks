# NOTES: adaptive exit-depth curriculum (multi-exit ResNet-18, CIFAR-10)

Spec: `implementation_details.md`. Unity dir: `/work/pi_bashima_umass_edu/ukonanurvina_umass_edu/adaptive_curriculum`
(venv `venvs/clue`, torch 2.14.1+cu126). Local Mac: torch 2.1.1 (CPU smoke tests only).

## Layout
- `cifar10_early_exit/` data.py, model.py, train.py, eval.py, plots.py (as in spec §7)
- `configs/base.yaml` + `configs/sweeps/{smoke,timing,main}.yaml` → `scripts/make_sweep.py` → `configs/generated/<sweep>/`
- results: `results/<sweep>/<arm>/s<seed>/{config,meta,eval}.json, history.jsonl, final.pt, depth.pt`
- `scripts/collect.py results/main` → summary.csv + sweep.csv; `python -m cifar10_early_exit.plots results/main`

## Design choices (spec left these open)
- ResNet-18 (CIFAR stem), exits after stages 1–3: 1x1 conv→128, BN, ReLU, GAP, linear. Final head = GAP + linear.
- 100 epochs, SGD 0.1 nesterov, wd 5e-4, cosine, batch 128, bf16 autocast on GPU. Equal-weight sum of 4 CE losses.
- Depth proxy: `agree` mode (first exit matching final-exit argmax), EMA alpha 0.5, init depth = K = 4.
- Sampler: `moved = |depth − prev_depth| / (K−1)`, beta 1.0, eps 1e-3. Weights swapped in place on a
  WeightedRandomSampler subclass (sampling runs in the main process, so persistent workers keep working).
- FLOPs: MACs from forward hooks; cost of exiting at k counts heads 1..k (all evaluated on the way).
  `macs_frac_of_plain` = avg MACs / plain single-exit ResNet-18 (so it can exceed 1.0 at theta → 1).
- Runs are resumable (ckpt every 5 epochs) and skip if eval.json exists; sbatch has `--requeue`.

## Spec caveats noticed (not changed, flagged)
1. **Replacement confound.** `shuffled` = permutation (every sample once per epoch); the adaptive arms sample
   *with replacement*, so even at uniform weights only ~63% of distinct samples are seen per epoch (smoke: 0.63).
   An adaptive-vs-shuffled gap mixes "frontier weighting" with "with-replacement sampling". A cheap control arm
   would be `uniform_replacement` (adaptive sampler with uniform_frac = 1.0).
2. **Floor 0.0 is not very extreme.** With K=4 the mid score is 0.25 at depth 1 or 4 and 1.0 at depth 2.5, so
   without movement the max/min weight ratio is ~4x. Collapse, if any, will come from the `moved` term.
3. **`agree` measures agreement, not correctness**: a sample the final head gets wrong but all exits agree on gets depth 1.
4. Optional `fixed_easy_to_hard` arm not built (needs a difficulty scorer + dependency array).

## Log
### 2026-11-28
- Local CPU smoke (1k train / 256 test, 2 epochs, all 3 arms incl. `conf` depth mode): all paths OK, collect + plots OK,
  skip-if-exists OK, kill-and-resume from ckpt OK.
- Synced to Unity; CIFAR-10 copied from `clue-xarch/data` (178 MB).
- Timing job **2387776** (3 epochs × {shuffled, adaptive_floor_0.0}, seed 0) submitted.
- Timing 2387776 on L40S gpu036: **9.5 s/epoch** steady state (epoch 0: 40 s incl. warmup). 3-epoch shuffled per-exit
  test acc 0.563 / 0.638 / 0.657 / 0.668. Pipeline verified on GPU.
- User asked for results within 1 h → main grid cut to **40 epochs**, seed-major task order, -t 20 min.
  Hard stop ~01:40 UTC: collect whatever finished, cancel the rest.
- Main grid **2387905** (array 0-8, 3 arms × seeds 0-2) submitted 00:47 UTC.

### 2026-11-29: main grid 2387905 results (9/9 COMPLETED by 01:08 UTC, 40 epochs, ~1 GPU-h total)
Mean ± std over seeds 0–2. Local copy: results/main/{summary.csv, sweep.csv, figures/}.

| arm | exit1 | exit2 | exit3 | exit4 (final) | acc @θ=0.9 | MACs @θ=0.9 | min ESS/N | unique/epoch |
|---|---|---|---|---|---|---|---|---|
| shuffled | 0.850 ± 0.007 | 0.920 ± 0.001 | 0.938 ± 0.003 | **0.939 ± 0.003** | 0.933 | 44.5% | 1.00 | 1.00 |
| adaptive_floor_0.5 | 0.847 ± 0.012 | 0.919 ± 0.005 | 0.936 ± 0.003 | 0.937 ± 0.003 | 0.932 | 45.2% | 0.89 | 0.61 |
| adaptive_floor_0.0 | 0.850 ± 0.001 | 0.918 ± 0.002 | 0.935 ± 0.001 | 0.936 ± 0.001 | 0.932 | 45.0% | 0.68 | 0.54–0.60 |

- **No effect.** Every gap is within ~1 seed-SD; shuffled is nominally best at exits 3–4 (+0.2–0.3 pt).
  Accuracy-vs-MACs curves overlap at every θ.
- Early exit works for all arms: θ=0.9 keeps 93.2–93.3% (vs 93.6–93.9% full) at ~45% of the compute.
- **Why the sampler has little to work with:** with `agree`, mean train depth falls from ~3 to 1.1 by epoch 40;
  ~92–95% of train images end at depth 1 (mid = 0.25 for all of them). The "frontier" is a few thousand images.
- floor 0.0 does reduce diversity (ESS/N 0.68–0.82, 54–60% unique per epoch) but costs <0.5 pt accuracy at 40 epochs.
- train_time_s differs by node (3.8–13 s/epoch: gpu016 vs umd/ece nodes), not by arm. Don't read it as sampler cost.

## v2: CIFAR-100, strict depth + rank frontier (expectations pre-registered in EXPECTATIONS.md)
- Code: `dataset: cifar100`, fixed 45k/5k train/val split (split_seed 0), val logged during training, test only at end;
  `depth_mode: strict` (exits k..4 all agree AND final correct, else 4); `frontier: rank` (rank-percentile mid score);
  new arm `uniform_replacement` (adaptive sampler, uniform_frac 1.0). Unit checks: strict depth on hand-made logits,
  rank percentile with ties, ESS 0.751 / 0.923 for floor 0 / 0.5 on uniform depths (theory 0.75 / 0.92).
- Local smoke_v2 (1k imgs, 2 epochs, 4 arms): all paths OK; check_expectations.py runs end to end.
- 2026-11-29 01:33 UTC submitted **c100_e40 = 2389255** (12 tasks) and **c100_e15 = 2389256** (6 tasks × 2 runs).

### 2026-11-29 01:51 UTC: v2 results (24/24 COMPLETED, 1.5 train GPU-h). Expectation check: scripts/check_expectations.py
| arm | e40 final | e40 acc@θ0.9 (MACs) | e15 final | min ESS/N | unique/ep | e40 depth≥3.5 |
|---|---|---|---|---|---|---|
| shuffled | **0.7345 ± 0.0026** | 0.733 (0.76) | **0.6818 ± 0.0027** | 1.00 | 1.00 | 0.011 |
| uniform_replacement | 0.7286 ± 0.0018 | 0.729 (0.77) | 0.6712 ± 0.0048 | 1.00 | 0.63 | 0.016 |
| adaptive_floor_0.5 | 0.7322 ± 0.0042 | 0.732 (0.75) | 0.6778 ± 0.0062 | 0.91 | 0.62 | 0.048 |
| adaptive_floor_0.0 | 0.7261 ± 0.0016 | 0.723 (0.73) | 0.6720 ± 0.0024 | 0.71 | 0.57 | 0.112 |

Verdicts: E1 PASS, E2 PASS, **E3 FAIL (marginal: floor-0.5 depth≥3.5 = 0.048 vs ≥ 0.05; collapse itself fixed, depth<1.5 = 0.54 vs 0.92 in v1)**,
E4 PASS, E5 PASS, H1/H1b/H1-ee not supported (as predicted), H2 supported, H3 not supported, E6 PASS (69% MACs within 1 pt), E7 PASS.
- Weighting vs its fair control: adaptive_0.5 − uniform_replacement = +0.36 pt (e40, Welch p 0.27), +0.66 pt (e15, p 0.22).
- Sampling with replacement costs: uniform_replacement − shuffled = −0.59 pt (e40, p 0.038), −1.06 pt (e15, p 0.040).
  → the weighting recovers part of the replacement cost, but not all of it; net adaptive ≤ shuffled.
- Feedback loop: the rank frontier down-weights the hardest samples, so they are seen less and their depth (only updated
  when sampled) stays stale/high: depth≥3.5 share 1.1% shuffled vs 4.8% floor 0.5 vs 11.2% floor 0.0.
- v3 idea: adaptive *without* replacement (every sample at least once per epoch, extra frontier repeats on top), and
  refresh stale depths (e.g. a cheap eval pass or decay toward the mean for unseen samples).
- Report: `python3 scripts/report_v2.py` → results/c100/report/{1_convergence,2_effect_sizes,3_accuracy_vs_compute,4_sampler_behaviour}.png,
  effect_sizes.csv, convergence.csv. Only "win": exit-1 acc vs uniform_replacement (+1.0 pt floor 0.5, p 0.055; +1.5 pt floor 0.0,
  p 0.045), which does not survive the ~40 comparisons made. Floor 0.0 is reliably *worse* than shuffled (final −0.84 pt, p 0.014).
  e40 converged (train acc 98–99%, val +0.7–1.6 pt over last 5 epochs as cosine LR → 0); e15 not converged (val +11–14 pt in last 5).
