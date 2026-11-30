#!/usr/bin/env python3
"""Merge all eval.json -> results/summary.csv (one row per run x exit) and results/runs.csv.

    python scripts/collect.py [--results results] [--repro]

--repro prints the ResNet-18 QUICK reproduction table against the friend's notebook output.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# Printed output of friend-notebooks/curriculum_early_exit_exp_2-2.ipynb, cell 17
# (QUICK=True, seed 0, REF_EPOCHS=4, Tesla T4, torch 2.14.1+cu130). Per-exit top-1 accuracy, %.
FRIEND_EXP1 = {
    (6, "baseline"): [69.20, 80.71, 85.74, 86.43],
    (6, "curriculum"): [70.24, 79.70, 83.04, 83.34],
    (6, "anti"): [65.51, 79.90, 85.75, 86.85],
    (12, "baseline"): [75.76, 87.34, 90.06, 90.46],
    (12, "curriculum"): [76.05, 85.96, 88.12, 88.36],
    (12, "anti"): [73.86, 87.23, 90.28, 90.81],
    (24, "baseline"): [79.38, 90.64, 92.47, 92.55],
    (24, "curriculum"): [79.44, 89.14, 90.38, 90.69],
    (24, "anti"): [79.56, 90.17, 92.54, 92.58],
}


def load(results):
    rows, runs = [], []
    for p in sorted(Path(results).rglob("eval.json")):
        e = json.loads(p.read_text())
        c = e["config"]
        base = {"dataset": c["dataset"], "arch": c["arch"], "arm": c["arm"], "budget": c["budget"],
                "seed": c["seed"], "scorer": c["scorer_arch"], "ref_epochs": c["ref_epochs"],
                "gpu": e["env"]["gpu"], "path": str(p.parent)}
        runs.append({**base, "train_seconds": e["train_seconds"],
                     "mean_epoch_s": float(np.mean(e["epoch_seconds"])),
                     **{f"acc{k + 1}": a for k, a in enumerate(e["per_exit_acc"])},
                     **{f"agree{k + 1}": a for k, a in enumerate(e["agree_with_final"])}})
        for k, (a, g) in enumerate(zip(e["per_exit_acc"], e["agree_with_final"])):
            rows.append({**base, "exit": k + 1, "acc": a, "agree_with_final": g,
                         "exit_macs": e["exit_macs"][k]})
    return pd.DataFrame(rows), pd.DataFrame(runs)


def repro_table(runs):
    r = runs[(runs.arch == "resnet18") & (runs.seed == 0) & (runs.scorer == "resnet18")]
    lines = ["| budget | arm | source | exit1 | exit2 | exit3 | exit4 |", "|---|---|---|---|---|---|---|"]
    deltas = []
    for (b, arm), fr in FRIEND_EXP1.items():
        m = r[(r.budget == b) & (r.arm == arm)]
        lines.append(f"| {b} | {arm} | friend | " + " | ".join(f"{v:.2f}" for v in fr) + " |")
        if len(m):
            ours = [m.iloc[0][f"acc{k}"] * 100 for k in range(1, 5)]
            lines.append(f"| {b} | {arm} | ours | " + " | ".join(f"{v:.2f}" for v in ours) + " |")
            lines.append(f"| {b} | {arm} | ours-friend | " + " | ".join(f"{o - f:+.2f}" for o, f in zip(ours, fr)) + " |")
            deltas.append([o - f for o, f in zip(ours, fr)])
    out = "\n".join(lines)
    # the comparison that matters: arm - baseline deltas, ours vs friend
    d = ["", "| budget | contrast | source | exit1 | exit2 | exit3 | exit4 |", "|---|---|---|---|---|---|---|"]
    for b in (6, 12, 24):
        base_o = r[(r.budget == b) & (r.arm == "baseline")]
        for arm in ("curriculum", "anti"):
            fr = np.array(FRIEND_EXP1[(b, arm)]) - np.array(FRIEND_EXP1[(b, "baseline")])
            d.append(f"| {b} | {arm}-baseline | friend | " + " | ".join(f"{v:+.2f}" for v in fr) + " |")
            m = r[(r.budget == b) & (r.arm == arm)]
            if len(m) and len(base_o):
                o = np.array([(m.iloc[0][f"acc{k}"] - base_o.iloc[0][f"acc{k}"]) * 100 for k in range(1, 5)])
                d.append(f"| {b} | {arm}-baseline | ours | " + " | ".join(f"{v:+.2f}" for v in o) + " |")
    out += "\n" + "\n".join(d)
    if deltas:
        dd = np.abs(np.array(deltas))
        out += f"\n\nmean |ours-friend| per exit: " + " ".join(f"{v:.2f}" for v in dd.mean(0)) + \
               f"  (max {dd.max():.2f})"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(Path(__file__).resolve().parent.parent / "results"))
    ap.add_argument("--repro", action="store_true")
    a = ap.parse_args()
    rows, runs = load(a.results)
    if rows.empty:
        print("no eval.json found under", a.results); return
    rows.to_csv(Path(a.results) / "summary.csv", index=False)
    runs.to_csv(Path(a.results) / "runs.csv", index=False)
    print(f"{len(runs)} runs -> {a.results}/summary.csv, runs.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(runs[["arch", "arm", "budget", "seed", "acc1", "acc2", "acc3", "acc4", "mean_epoch_s", "gpu"]]
              .sort_values(["arch", "budget", "arm", "seed"]).to_string(index=False))
    if a.repro:
        print(repro_table(runs))


if __name__ == "__main__":
    main()
