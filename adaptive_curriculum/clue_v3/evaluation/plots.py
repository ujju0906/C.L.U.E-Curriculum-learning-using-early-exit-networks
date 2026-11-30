"""Phase 1 figures (validation split, simulated routing from cached outputs). Underlying numbers: the per-run
frontier_*.csv files and summary.csv in the same phase1 directory.

    python -m clue_v3.evaluation.plots --phase1 results/clue_v3/phase1
"""
import argparse
import csv
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mt  # noqa: E402
import numpy as np  # noqa: E402

ARMS = ["shuffled", "uniform_replacement", "adaptive_floor_0.5", "adaptive_floor_0.0"]
ARM_LABEL = {"shuffled": "shuffled", "uniform_replacement": "uniform w/ repl.",
             "adaptive_floor_0.5": "adaptive 0.5", "adaptive_floor_0.0": "adaptive 0.0"}
S1, S2, S3, S4, S5 = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"   # validated categorical slots 1-5
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#8a8a8a"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "legend.labelcolor": INK, "lines.linewidth": 2})


def rcsv(p):
    return [{k: (float(v) if _num(v) else v) for k, v in r.items()} for r in csv.DictReader(open(p))]


def _num(v):
    try:
        float(v); return True
    except (TypeError, ValueError):
        return False


def fig_frontier(root, out, budget="e40", arm="shuffled"):
    runs = sorted((root / budget / arm).glob("s*"))
    if not runs:
        return
    fig, axes = plt.subplots(1, len(runs), figsize=(4.6 * len(runs), 4.2), sharey=True, squeeze=False)
    for ax, rd in zip(axes[0], runs):
        p1 = json.load(open(rd / "phase1.json"))
        o = rcsv(rd / "frontier_oracle_budget.csv")
        ax.plot([r["cost"] for r in o], [r["acc"] for r in o], color=S1, label="label-aware oracle (not deployable)")
        for name, col, mk, lab in (("global", S2, "o", "global max-softmax θ"), ("global_T", S3, "s", "global θ + temperature"),
                                   ("per_exit", S4, "^", "per-exit θ (grid)")):
            t = rcsv(rd / f"frontier_{name}.csv")
            ax.plot([r["cost"] for r in t], [r["acc"] for r in t], color=col, marker=mk, ms=4, lw=1.5,
                    drawstyle="steps-post", label=lab)
        ag = p1["oracle"]["agree_oracle"]
        ax.plot([ag["cost"]], [ag["acc"]], marker="D", ms=8, color=S5, ls="none", mec="white", mew=1.5,
                label="agree-with-final oracle")
        ax.axhline(p1["target_acc"], color=NEUTRAL, lw=1, ls="--")
        ax.annotate(f"target {p1['target_acc']:.1%}", (1.04, p1["target_acc"]), xytext=(0, -11), ha="right",
                    textcoords="offset points", color=INK2, fontsize=8)
        ax.set_title(f"{budget} {arm} seed {p1['seed']}")
        ax.set_xlabel("mean compute (fraction of plain ResNet-18 MACs)")
        ax.xaxis.set_major_formatter(mt.PercentFormatter(1.0, decimals=0))
        ax.yaxis.set_major_formatter(mt.PercentFormatter(1.0, decimals=0))
        ax.set_xlim(0.27, 1.05)
        lo = min(r["acc"] for r in o)
        ax.set_ylim(lo - 0.01, p1["oracle"]["union_acc"] + 0.01)
    axes[0][0].set_ylabel("validation accuracy")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, fontsize=8.5, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Oracle vs threshold routing, validation (5k), simulated from cached outputs", y=1.09,
                 fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(out / "1_frontier_oracle_vs_thresholds.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_taxonomy(summary, out, budget="e40"):
    mets = [("union_acc", "any exit correct"), ("all_wrong", "all exits wrong"),
            ("rescued", "exit 1 wrong,\nlater correct"), ("overthinking", "overthinking\n(correct → wrong)"),
            ("early_correct_final_wrong", "early correct,\nfinal wrong")]
    rows = [r for r in summary if r["budget"] == budget]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    w = 0.19
    cols = [S1, S2, S3, S4]
    for j, arm in enumerate(ARMS):
        vals = [[r[m] for r in rows if r["arm"] == arm] for m, _ in mets]
        if not any(vals):
            continue
        x = np.arange(len(mets)) + (j - 1.5) * (w + 0.01)
        ax.bar(x, [np.mean(v) for v in vals], width=w, color=cols[j], label=ARM_LABEL[arm], edgecolor="white", lw=1)
        for xi, v in zip(x, vals):
            ax.plot([xi] * len(v), v, "o", ms=3, color=INK, alpha=0.6, zorder=3)
    ax.set_xticks(np.arange(len(mets)), [n for _, n in mets])
    ax.yaxis.set_major_formatter(mt.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("share of validation images")
    ax.set_title(f"Per-image exit outcomes, {budget} backbones (bars = mean, dots = seeds)", loc="left")
    ax.legend(ncol=4, fontsize=9, loc="upper right")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(out / "2_failure_taxonomy.png", dpi=160)
    plt.close(fig)


def fig_cost_at_target(summary, out):
    labels, ys = [], []
    fig, ax = plt.subplots(figsize=(8, 4.6))
    y = 0
    for budget in ("e40", "e15"):
        for arm in ARMS:
            rs = [r for r in summary if r["budget"] == budget and r["arm"] == arm]
            if not rs:
                continue
            for key, col, mk, lab in (("cost_oracle", S1, "o", "label-aware oracle"),
                                      ("cost_agree_oracle", S5, "D", "agree-with-final oracle"),
                                      ("best_cost", NEUTRAL, "s", "best threshold baseline")):
                v = [r[key] if key != "best_cost" else r[f"cost_{r['best_baseline']}"] for r in rs]
                ax.plot(v, [y] * len(v), mk, color=col, ms=7, mec="white", mew=1, ls="none",
                        label=lab if y == 0 else None)
            labels.append(f"{budget} {ARM_LABEL[arm]}"); ys.append(y); y += 1
    ax.set_yticks(ys, labels); ax.invert_yaxis()
    ax.xaxis.set_major_formatter(mt.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("min mean compute reaching target (val full-depth acc − 1 pp), fraction of plain MACs")
    ax.set_title("Compute needed at the matched-accuracy target (dots = seeds)", loc="left")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "3_cost_at_target.png", dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase1", default="results/clue_v3/phase1")
    a = ap.parse_args()
    root = pathlib.Path(a.phase1)
    out = root / "figures"; out.mkdir(exist_ok=True)
    summary = rcsv(root / "summary.csv")
    fig_frontier(root, out)
    fig_taxonomy(summary, out)
    fig_cost_at_target(summary, out)
    print(f"figures -> {out}")


if __name__ == "__main__":
    main()
