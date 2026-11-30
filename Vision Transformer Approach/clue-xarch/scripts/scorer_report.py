#!/usr/bin/env python3
"""Summarize every cached difficulty scorer: saturation percentiles, held-out accuracy, prediction
depth, and Spearman correlation of each ranking with a reference scorer (default resnet18 ref4).

    python scripts/scorer_report.py [--cache cache] [--ref difficulty_cifar10_resnet18_seed0_ref4.npy]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

LS_FLOOR = -np.log(0.9 + 0.1 / 10)  # min achievable plain CE for a model trained with label smoothing 0.1, 10 classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(Path(__file__).resolve().parent.parent / "cache"))
    ap.add_argument("--ref", default="difficulty_cifar10_resnet18_seed0_ref4.npy")
    a = ap.parse_args()
    C = Path(a.cache)
    files = sorted(p for p in C.glob("difficulty_*.npy") if not p.stem.endswith(("_exitcorrect", "_pd")))
    ref = np.load(C / a.ref) if (C / a.ref).exists() else None
    print(f"label-smoothing CE floor (eps=0.1, K=10): {LS_FLOOR:.4f}")
    print("| scorer | p1 | p10 | p25 | p50 | p75 | p90 | p99 | <0.01 | held-out acc e1/e2/e3/e4 | "
          f"spearman vs {a.ref.split('_seed')[0].replace('difficulty_', '')}{a.ref.split('seed0')[1][:-4]} | spearman(pd,loss) | fold s |")
    print("|---" * 13 + "|")
    for p in files:
        d = np.load(p)
        mp = Path(str(p)[:-4] + "_meta.json")
        m = json.loads(mp.read_text()) if mp.exists() else {}
        exc = Path(str(p)[:-4] + "_exitcorrect.npy")
        acc = np.load(exc).mean(0) * 100 if exc.exists() else [np.nan] * 4
        pc = [np.percentile(d, q) for q in (1, 10, 25, 50, 75, 90, 99)]
        rho = spearmanr(d, ref).correlation if ref is not None and len(ref) == len(d) else np.nan
        fold_s = np.mean([f["seconds"] for f in m.get("folds", [])]) if m.get("folds") else np.nan
        print(f"| {p.stem.replace('difficulty_', '')} | " + " | ".join(f"{v:.4f}" for v in pc)
              + f" | {100 * (d < 0.01).mean():.1f}% | " + "/".join(f"{v:.1f}" for v in acc)
              + f" | {rho:.3f} | {m.get('spearman_pd_vs_loss', np.nan):.3f} | {fold_s:.0f} |")


if __name__ == "__main__":
    main()
