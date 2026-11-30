# C.L.U.E. v3: curriculum-guided adaptive computation

Status: Phase 0 (audit) and Phase 1 (oracle/failure analysis) are implemented. Phases 2–4 wait for Gate B approval.
See `CLUE_v3_AGENT_SPEC.md`, `PREREGISTRATION.md` and `NOTES.md`.

All commands run from the repo root (`adaptive_curriculum/`) with `PYTHONPATH=$PWD`.

```sh
# tests (CPU, ~5 s)
python -m pytest clue_v3/tests -q

# 1. cache frozen-backbone exit outputs (GPU; skips runs whose meta.json exists)
python -m clue_v3.data.cache_exits --roots results/c100/e40 results/c100/e15 --out results/clue_v3/cache \
    --splits val test train --features-budgets e40
#    smoke: add --subset 300 --limit-runs 2 --num-workers 0 --out results/clue_v3_smoke/cache

# 2. Phase 0 audit (Gate A): reproduction vs eval.json, MACs, split hashes, Welch vs paired effect sizes
python -m clue_v3.analysis.phase0 --roots results/c100/e40 results/c100/e15 --cache results/clue_v3/cache \
    --out results/clue_v3/phase0

# 3. Phase 1 oracle + failure analysis on VALIDATION (Gate B); refuses --split test
python -m clue_v3.analysis.phase1 --cache results/clue_v3/cache --out results/clue_v3/phase1

# 4. figures
python -m clue_v3.evaluation.plots --phase1 results/clue_v3/phase1

# Unity: all of the above in one GPU job
sbatch slurm/clue_v3_phase01.sbatch
```

Outputs:
- `results/clue_v3/cache/<budget>/<arm>/s<seed>/{val,test,train}.npz, meta.json`: per sample: id, label, 4 logits,
  preds, correctness, CE, confidence, entropy, margin, cumulative MACs; pooled features for e40.
- `results/clue_v3/phase0/{phase0.json, reproduction.csv, macs.csv, effect_sizes_welch_vs_paired.csv}`
- `results/clue_v3/phase1/{summary.csv, gate_b.json, figures/}` and per run `phase1.json`, `frontier_*.csv`,
  `classwise.csv`
