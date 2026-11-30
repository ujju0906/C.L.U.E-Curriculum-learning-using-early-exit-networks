"""Gate 0 figures (brief section 10). Each figure is written as PNG + PDF + CSV into <root>/figures/."""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cifar10_early_exit.analysis import PAIRS, frontier_stats_for_dump, load_summary, paired, values  # noqa: E402

JOINT_W = ["J_global_f50", "J_global_f25", "J_exit_f50", "J_exit_f25", "J_routing_f25"]
CURVE_ARMS = ["J_shuffled", "J_global_f25", "J_exit_f25", "J_routing_f25"]
DIAG_ARMS = ["J_global_f50", "J_global_f25", "J_exit_f50", "J_exit_f25", "J_routing_f25", "F_global_f25"]


def save(fig, out, name, rows, header):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=150, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def evals(root, arm):
    return {int(p.parent.name[1:]): json.loads(p.read_text()) for p in sorted((root / arm).glob("s*/eval.json"))}


def fig1(root, out):
    runs = sorted((root / "J_shuffled").glob("s*"))
    per = {}  # (pair, epoch) -> list over seeds
    for d in runs:
        for f in sorted((d / "p_dumps").glob("p_epoch*.npy")):
            t = int(f.stem.replace("p_epoch", ""))
            st = frontier_stats_for_dump(f)
            for i, j in PAIRS:
                per.setdefault((i, j, t), []).append(st[f"rho_{i}{j}"])
    rows = []
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, j in PAIRS:
        ts = sorted({t for (a, b, t) in per if (a, b) == (i, j)})
        m = np.array([np.mean(per[(i, j, t)]) for t in ts])
        s = np.array([np.std(per[(i, j, t)], ddof=1) if len(per[(i, j, t)]) > 1 else 0 for t in ts])
        ax.plot(ts, m, label=f"exits ({i},{j})")
        ax.fill_between(ts, m - s, m + s, alpha=0.2)
        rows += [[i, j, t, mm, ss, len(per[(i, j, t)])] for t, mm, ss in zip(ts, m, s)]
    ax.axvspan(10, 30, color="grey", alpha=0.08, label="H0 window (epochs 10-30)")
    ax.axhline(0.2, ls=":", c="k", lw=0.8)
    ax.axhline(0.5, ls="--", c="k", lw=0.8)
    ax.set(xlabel="epoch (0-based)", ylabel="Spearman rho of frontier scores", title="J_shuffled: frontier agreement between exits")
    ax.legend(fontsize=7)
    save(fig, out, "fig1_frontier_spearman", rows, ["exit_i", "exit_j", "epoch", "mean_rho", "sd_rho", "n_seeds"])


def fig2(table, out):
    comps = [(a, "J_shuffled", 4) for a in JOINT_W] + [("F_global_f25", "F_shuffled", 3)]
    rows = []
    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.8 / len(comps)
    for ci, (a, b, ne) in enumerate(comps):
        if a not in table or b not in table:
            continue
        ds, sds = [], []
        for k in range(ne):
            r = paired(values(table, a, f"acc_exit{k + 1}"), values(table, b, f"acc_exit{k + 1}"))
            ds.append(100 * r["mean_d"])
            sds.append(100 * r["pooled_sd"])
            rows.append([a, b, k + 1, r["mean_d"], r["pooled_sd"], r["ci95"][0], r["ci95"][1]])
        x = np.arange(ne) + (ci - len(comps) / 2 + 0.5) * width
        ax.bar(x, ds, width, yerr=sds, capsize=2, label=f"{a} vs {b}", hatch="//" if a.startswith("F") else None)
    ax.axhline(0, c="k", lw=0.8)
    ax.set_xticks(range(4), [f"exit {k}" for k in range(1, 5)])
    ax.set(ylabel="Δ test accuracy (pt), mean over seeds ± pooled SD", title="Per-exit Δ vs matching shuffled arm")
    ax.legend(fontsize=7)
    save(fig, out, "fig2_per_exit_delta", rows, ["arm", "baseline", "exit", "mean_d", "pooled_sd", "ci_lo", "ci_hi"])


def fig3(root, out):
    rows = []
    fig, ax = plt.subplots(figsize=(6, 4))
    for arm in CURVE_ARMS:
        ev = evals(root, arm)
        if not ev:
            continue
        curves = [e["fine_curve"] for e in ev.values()]
        th = [p["theta"] for p in curves[0]]
        comp = np.mean([[p["compute"] for p in c] for c in curves], axis=0)
        acc = np.mean([[p["acc"] for p in c] for c in curves], axis=0)
        ax.plot(comp, 100 * acc, label=arm)
        rows += [[arm, t, c, a, len(curves)] for t, c, a in zip(th, comp, acc)]
    ax.set(xlabel="average compute (fraction of ResNet-18 MACs)", ylabel="test accuracy (%)",
           title="Accuracy vs compute (fine θ grid, mean over seeds)")
    ax.legend(fontsize=7)
    save(fig, out, "fig3_acc_vs_compute", rows, ["arm", "theta", "mean_compute", "mean_acc", "n_seeds"])


def fig4(root, out):
    rows = []
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharex=False)
    for arm in DIAG_ARMS:
        ev = evals(root, arm)
        if not ev:
            continue
        for mi, metric in enumerate(["w_max_over_mean", "w_ess"]):
            for k in range(4):
                hist = [e["history"] for e in ev.values()]
                ep = [h["epoch"] for h in hist[0]]
                m = np.mean([[h[metric][k] for h in hs] for hs in hist], axis=0)
                axes[mi, k].plot(ep, m, label=arm)
                rows += [[arm, metric, k + 1, e_, v] for e_, v in zip(ep, m)]
    for k in range(4):
        axes[0, k].set_title(f"exit {k + 1}")
        axes[1, k].set_xlabel("epoch")
    axes[0, 0].set_ylabel("max/mean weight")
    axes[1, 0].set_ylabel("ESS per batch")
    axes[0, 0].legend(fontsize=6)
    save(fig, out, "fig4_weight_diagnostics", rows, ["arm", "metric", "exit", "epoch", "mean_over_seeds"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/frontier_v3")
    a = ap.parse_args()
    root = Path(a.root)
    out = root / "figures"
    table = load_summary(root / "summary.csv")
    fig1(root, out)
    fig2(table, out)
    fig3(root, out)
    fig4(root, out)
    print(f"figures -> {out}")


if __name__ == "__main__":
    main()
