#!/usr/bin/env python3
"""All figures and tables for spec section 9. Reads every results/<dataset>/<arch>/<arm>/b<B>_s<S>/eval.json
(the step-1 reproduction root results/repro_quick_* is ignored). Each figure is saved as PNG + PDF with the
CSV behind it in results/figures/.

    python scripts/plots.py [--results results] [--cache cache] [--shared 50]

Arm labels are the run directory names, so a ViT trained on the ResNet ranking shows up as
"curriculum__score-resnet18".
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Validated categorical order (dataviz default palette, light mode); fixed per arm, never cycled.
ARM_STYLE = {
    "baseline": ("#257de0", "o"), "curriculum": ("#f47230", "s"), "anti": ("#00b894", "^"),
    "random_pacing": ("#f2a600", "D"), "perexit_sigma1": ("#ee7fac", "v"),
    "curriculum__score-resnet18": ("#6a4ce2", "P"), "anti__score-resnet18": ("#008a17", "X"),
}
BUDGET_RAMP = ["#84b9f3", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"]  # sequential blue, light -> dark
ARCH_NAME = {"resnet18": "ResNet-18", "vit_small": "ViT (from scratch)"}
TEXT, GRID = "#191919", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#999999", "axes.labelcolor": TEXT, "xtick.color": TEXT,
                     "ytick.color": TEXT, "axes.titleweight": "bold", "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 2, "lines.markersize": 6})


def load(results):
    runs = []
    for p in sorted(Path(results).glob("*/*/*/b*_s*/eval.json")):
        if "repro_quick" in str(p):
            continue
        e = json.loads(p.read_text()); c = e["config"]
        runs.append({"dataset": c["dataset"], "arch": c["arch"], "arm": p.parent.parent.name,
                     "budget": c["budget"], "seed": c["seed"],
                     "acc": np.array(e["per_exit_acc"]) * 100, "agree": np.array(e["agree_with_final"]),
                     "curve": e["curve"]})
    return runs


def per_exit(runs):
    rows = []
    for r in runs:
        for k in range(4):
            rows.append({k2: r[k2] for k2 in ("dataset", "arch", "arm", "budget", "seed")} |
                        {"exit": k + 1, "acc": r["acc"][k], "agree": r["agree"][k]})
    return pd.DataFrame(rows)


def deltas(df):
    base = df[df.arm == "baseline"][["dataset", "arch", "budget", "seed", "exit", "acc"]]
    m = df[df.arm != "baseline"].merge(base, on=["dataset", "arch", "budget", "seed", "exit"], suffixes=("", "_base"))
    m["delta"] = m.acc - m.acc_base
    g = m.groupby(["dataset", "arch", "arm", "budget", "exit"]).delta
    return g.agg(["mean", "std", "count"]).reset_index()


def save(fig, figs, name, data):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(figs / f"{name}.{ext}", dpi=170)
    plt.close(fig)
    data.to_csv(figs / f"{name}.csv", index=False)


def style(ax):
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)


def headline(d, figs, archs):
    sub = d[d.arm == "curriculum"]
    fig, axes = plt.subplots(1, len(archs), figsize=(5.2 * len(archs), 4.2), squeeze=False, sharey=True)
    for ax, arch in zip(axes[0], archs):
        g_arch = sub[sub.arch == arch]
        budgets = sorted(g_arch.budget.unique())
        ramp = [BUDGET_RAMP[round(i * (len(BUDGET_RAMP) - 1) / max(1, len(budgets) - 1))] for i in range(len(budgets))]
        for col, b in zip(ramp, budgets):
            g = g_arch[g_arch.budget == b].sort_values("exit")
            ax.errorbar(g.exit, g["mean"], yerr=g["std"].fillna(0), color=col, marker="o", capsize=3, label=f"{b} epochs")
            ax.annotate(f"{b}", (4.08, g["mean"].iloc[-1]), color=TEXT, fontsize=8, va="center")
        ax.axhline(0, color="#666666", lw=1)
        ax.set_xticks([1, 2, 3, 4]); ax.set_xlim(0.8, 4.4)
        ax.set_title(ARCH_NAME.get(arch, arch)); ax.set_xlabel("exit (shallow → deep)")
        ax.legend(fontsize=8, frameon=False); style(ax)
    axes[0][0].set_ylabel("curriculum − baseline (accuracy pts)")
    fig.suptitle("Does easy-to-hard help shallow exits and hurt deep ones?\n(mean ± sd over seeds)", fontsize=10)
    save(fig, figs, "1_headline", sub)


def delta_table(d, figs):
    d = d.copy()
    d["cell"] = d.apply(lambda r: f"{r['mean']:+.2f} ± {r['std']:.2f}" if r["count"] > 1 else f"{r['mean']:+.2f}", axis=1)
    t = d.pivot_table(index=["arch", "arm", "budget"], columns="exit", values="cell", aggfunc="first")
    t.columns = [f"exit {c}" for c in t.columns]
    n = d.groupby(["arch", "arm", "budget"])["count"].max().rename("seeds")
    t = t.join(n).reset_index()
    t.to_csv(figs / "2_delta_table.csv", index=False)
    lines = ["| arch | contrast | epochs | exit 1 | exit 2 | exit 3 | exit 4 | seeds |", "|---|---|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        lines.append(f"| {ARCH_NAME.get(r.arch, r.arch)} | {r.arm} − baseline | {r.budget} | "
                     + " | ".join(str(r[f'exit {k}']) for k in range(1, 5)) + f" | {r.seeds} |")
    (figs / "2_delta_table.md").write_text("\n".join(lines) + "\n")


def acc_vs_compute(runs, figs, archs, budget):
    rows = []
    for r in runs:
        if r["budget"] != budget:
            continue
        for pt in r["curve"]:
            rows.append({"arch": r["arch"], "arm": r["arm"], "seed": r["seed"], "tau": pt["tau"],
                         "frac": pt["frac_of_full"], "acc": pt["acc"] * 100})
    if not rows:
        return
    df = pd.DataFrame(rows).groupby(["arch", "arm", "tau"])[["frac", "acc"]].mean().reset_index()
    fig, axes = plt.subplots(1, len(archs), figsize=(5.2 * len(archs), 4.2), squeeze=False)
    for ax, arch in zip(axes[0], archs):
        for arm, (col, mk) in ARM_STYLE.items():
            g = df[(df.arch == arch) & (df.arm == arm)].sort_values("frac")
            if g.empty:
                continue
            ax.plot(g.frac * 100, g.acc, color=col, marker=mk, ms=5, label=arm)
        ax.set_title(f"{ARCH_NAME.get(arch, arch)}, {budget} epochs"); ax.set_xlabel("compute used (% of full model)")
        ax.set_ylabel("test accuracy (%)"); ax.legend(fontsize=8, frameon=False); style(ax)
    save(fig, figs, f"3_acc_vs_compute_b{budget}", df)


def budget_plot(d, figs, archs):
    arms = [a for a in ("curriculum", "anti", "random_pacing", "perexit_sigma1") if a in set(d.arm)]
    sub = d[d.arm.isin(arms) & d.exit.isin([1, 4])]
    fig, axes = plt.subplots(2, len(archs), figsize=(5.2 * len(archs), 6.4), squeeze=False, sharey="row")
    for j, arch in enumerate(archs):
        for i, ex in enumerate((1, 4)):
            ax = axes[i][j]
            for arm in arms:
                g = sub[(sub.arch == arch) & (sub.arm == arm) & (sub.exit == ex)].sort_values("budget")
                if g.empty:
                    continue
                col, mk = ARM_STYLE[arm]
                ax.errorbar(g.budget, g["mean"], yerr=g["std"].fillna(0), color=col, marker=mk, capsize=3, label=arm)
            ax.axhline(0, color="#666666", lw=1); ax.set_xscale("log", base=2)
            bs = sorted(sub[sub.arch == arch].budget.unique()); ax.set_xticks(bs); ax.set_xticklabels(bs)
            ax.set_title(f"{ARCH_NAME.get(arch, arch)}: exit {ex}"); ax.set_xlabel("training budget (epochs)")
            ax.set_ylabel("arm − baseline (pts)"); ax.legend(fontsize=7, frameon=False); style(ax)
    save(fig, figs, "4_budget", sub)


def scorer_agreement(cache, figs):
    a, b = Path(cache) / "difficulty_cifar10_resnet18_seed0_ref4.npy", Path(cache) / "difficulty_cifar10_vit_small_seed0_ref30.npy"
    if not (a.exists() and b.exists()):
        return
    from scipy.stats import rankdata, spearmanr
    x, y = np.load(a), np.load(b)
    rho = spearmanr(x, y).correlation
    rx, ry = rankdata(x) / len(x), rankdata(y) / len(y)
    fig, ax = plt.subplots(figsize=(5, 4.4))
    hb = ax.hexbin(rx, ry, gridsize=40, cmap="Blues", mincnt=1)
    fig.colorbar(hb, ax=ax, label="images per cell")
    ax.set_xlabel("ResNet-18 difficulty rank (0 = easiest)"); ax.set_ylabel("ViT difficulty rank")
    ax.set_title(f"Do the architectures agree on 'easy'?\nSpearman ρ = {rho:.2f}")
    top = int(0.25 * len(x)); ex, ey = set(np.argsort(x)[:top]), set(np.argsort(y)[:top])
    ax.text(0.02, 0.97, f"overlap of easiest 25%: {len(ex & ey) / top:.0%}", transform=ax.transAxes, va="top", fontsize=8, color=TEXT)
    save(fig, figs, "5_scorer_agreement", pd.DataFrame({"resnet18_loss": x, "vit_loss": y, "resnet18_rank": rx, "vit_rank": ry}))
    return rho, len(ex & ey) / top


def exit_agreement(df, figs, archs, budget):
    sub = df[(df.budget == budget) & (df.exit < 4)].groupby(["arch", "arm", "exit"]).agree.agg(["mean", "std"]).reset_index()
    if sub.empty:
        return
    arms = [a for a in ARM_STYLE if a in set(sub.arm)]
    fig, axes = plt.subplots(1, len(archs), figsize=(5.2 * len(archs), 4.2), squeeze=False)
    w = 0.8 / len(arms)
    for ax, arch in zip(axes[0], archs):
        for i, arm in enumerate(arms):
            g = sub[(sub.arch == arch) & (sub.arm == arm)].sort_values("exit")
            if g.empty:
                continue
            col, mk = ARM_STYLE[arm]
            ax.errorbar(g.exit + (i - (len(arms) - 1) / 2) * w, g["mean"] * 100, yerr=g["std"].fillna(0) * 100,
                        color=col, marker=mk, ms=8, ls="none", capsize=3, label=arm)
        ax.set_xticks([1, 2, 3]); ax.set_xlabel("exit")
        ax.set_ylabel("predictions equal to final exit (%)"); ax.set_title(f"{ARCH_NAME.get(arch, arch)}, {budget} epochs")
        ax.legend(fontsize=7, frameon=False, loc="lower right"); style(ax)
    save(fig, figs, f"6_exit_agreement_b{budget}", sub)


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent.parent
    ap.add_argument("--results", default=str(root / "results"))
    ap.add_argument("--cache", default=str(root / "cache"))
    ap.add_argument("--shared", type=int, default=50)
    a = ap.parse_args()
    runs = [r for r in load(a.results) if r["dataset"] == "cifar10"]
    figs = Path(a.results) / "figures"; figs.mkdir(exist_ok=True)
    df = per_exit(runs)
    archs = [x for x in ("resnet18", "vit_small") if x in set(df.arch)]
    d = deltas(df)
    d.to_csv(figs / "deltas_long.csv", index=False)
    headline(d, figs, archs)
    delta_table(d, figs)
    acc_vs_compute(runs, figs, archs, a.shared)
    budget_plot(d, figs, archs)
    sa = scorer_agreement(a.cache, figs)
    exit_agreement(df, figs, archs, a.shared)
    print(f"{len(runs)} runs; archs {archs}; scorer agreement {sa}; wrote {figs}")


if __name__ == "__main__":
    main()
