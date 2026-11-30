"""Plots from a results root (after scripts/collect.py): accuracy vs compute, per-exit accuracy, sampler diagnostics.

    python -m cifar10_early_exit.plots results/main
"""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def main(root):
    root = pathlib.Path(root)
    figs = root / "figures"
    figs.mkdir(exist_ok=True)
    sw = pd.read_csv(root / "sweep.csv")
    summ = pd.read_csv(root / "summary.csv")
    arms = sorted(summ.arm.unique())

    # 1. accuracy vs average MACs fraction (mean over seeds, per theta)
    fig, ax = plt.subplots(figsize=(6, 4))
    for arm in arms:
        g = sw[sw.arm == arm].groupby("theta")[["macs_frac_of_plain", "acc"]].agg(["mean", "std"])
        ax.errorbar(g[("macs_frac_of_plain", "mean")], g[("acc", "mean")], yerr=g[("acc", "std")],
                    marker="o", ms=3, capsize=2, label=arm)
    ax.set_xlabel("avg MACs / single-exit ResNet-18"); ax.set_ylabel("test accuracy")
    ax.set_title("Early-exit speed vs accuracy (theta sweep)"); ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(figs / "acc_vs_macs.png", dpi=150)

    # 2. per-exit accuracy
    fig, ax = plt.subplots(figsize=(6, 4))
    width = 0.8 / len(arms)
    for i, arm in enumerate(arms):
        g = summ[summ.arm == arm][[f"exit{k}_acc" for k in range(1, 5)]]
        ax.bar([k + i * width for k in range(4)], g.mean(), width, yerr=g.std(), capsize=2, label=arm)
    ax.set_xticks([k + 0.4 - width / 2 for k in range(4)], [f"exit {k}" for k in range(1, 5)])
    ax.set_ylabel("test accuracy"); ax.set_ylim(0.4, 1.0); ax.legend(); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(figs / "per_exit_acc.png", dpi=150)

    # 3. sampler diagnostics over epochs
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.5))
    for i, arm in enumerate(arms):
        for j, d in enumerate(sorted((root / arm).glob("s*"))):
            h = pd.DataFrame([json.loads(l) for l in open(d / "history.jsonl")])
            kw = dict(color=f"C{i}", alpha=.7, label=arm if j == 0 else None)
            axs[0].plot(h.epoch, h.ess_frac, **kw)
            axs[1].plot(h.epoch, h.unique_frac, **kw)
            axs[2].plot(h.epoch, h.mean_depth, **kw)
    for a, t in zip(axs, ["ESS / N", "unique samples seen / N", "mean exit depth (train)"]):
        a.set_title(t); a.set_xlabel("epoch"); a.grid(alpha=.3)
    axs[0].legend(); fig.tight_layout(); fig.savefig(figs / "sampler_diagnostics.png", dpi=150)
    print(f"figures -> {figs}")


if __name__ == "__main__":
    main(sys.argv[1])
