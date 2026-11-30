# Frontier conflict in multi-exit curricula: Gate 0 (v3)

Pre-registered Gate 0 study: does a jointly trained 4-exit ResNet-18 on CIFAR-100 have exit-specific learning frontiers, and does weighting each exit's loss by its own frontier (an exit-specific curriculum) improve the accuracy-vs-compute trade-off?

**Result:** the exits' frontiers diverge (H0 PASS, Spearman ρ(exit 1, exit 4) = −0.107), but per-exit frontier weighting lowered accuracy at every exit (−0.8 to −1.2 pt) and the anytime AUC (−1.11 pt, 95% CI −1.47 to −0.74). No curriculum arm beat shuffled training. Pre-registered decision: "Any other combination: report rule by rule; no reinterpretation."

**Interactive report:** [`reports/frontier_gate0.html`](reports/frontier_gate0.html). Download it and open it in a browser; GitHub shows HTML as source.

## Contents

| Path | What |
|---|---|
| `FRONTIER_GATE0_VAST.md` | The brief this run followed |
| `EXPECTATIONS_v3_frontier.md` | Pre-registered rules (committed before any run) |
| `NOTES.md` | Full log: setup, deviations, smoke/timing, run log, results, hardware |
| `cifar10_early_exit/` | Code: model, data pipeline, per-exit weights, training, evaluation, analysis |
| `scripts/` | Sweep generation, runner, collection, rule checker, figures, progress |
| `configs/` | Sweep definition and the 45 generated run configs (plus smoke/timing) |
| `tests/` | 50 pytest tests |
| `data/splits/cifar100_split_v3.npz` | The fixed v3 split (45k/5k/10k), checksums in NOTES.md |
| `results/frontier_v3/` | `summary.csv`, `verdict_v3.json`, figures, and per-run `eval.json` / `metrics.json` / `config.json` |
| `logs/` | Per-run training logs, driver log, `pip_freeze.txt` |
| `reports/frontier_gate0.html` | Interactive report for readers |

Model checkpoints (`final.pt`, 1.9 GB) and per-epoch score dumps (`p_dumps/*.npy`, 533 MB) are not in git (repo `.gitignore` excludes `*.pt` / `*.npy`); they are kept locally by the author.

## Hardware

1× NVIDIA RTX 4090 (24 GB, 350 W cap, driver 610.57.04) on Vast.ai; AMD EPYC 7402 host with an 11.5-CPU container quota; PyTorch 2.14.1 / CUDA 13.2 / cuDNN 9.24.0; 3 concurrent runs; 72 min wall clock for 45 runs.

## Reproduce

```bash
pip install -r requirements.txt            # torch/torchvision from your CUDA build
python scripts/download_data.py --root /workspace/data
python scripts/check_split.py
bash scripts/run_local.sh tasks_phase1.txt 3 && bash scripts/run_local.sh tasks_phase2.txt 3
python scripts/collect.py --expect 45 && python scripts/check_expectations_v3.py && python scripts/make_figures.py
```

Commits in the original working repo: code `13e5b98`, pre-registration `fbddc70`.

## Caveats

v3 code was written from scratch because the v2 code was not available locally at run time. The v2 code is in this repo at `adaptive_curriculum/cifar10_early_exit/`, and its split (`torch.randperm(50000)` seed 0) differs from the v3 split. This does not affect the within-v3 verdicts but makes comparisons with v2 numbers exploratory. See NOTES.md.
