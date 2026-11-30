"""v2 report: convergence curves, effect sizes ("what did adaptive win at?"), accuracy vs compute, sampler behaviour.

    python scripts/report_v2.py            # reads results/c100/{e40,e15}, writes results/c100/report/
"""
import json
import math
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent / "results/c100"
OUT = ROOT / "report"
ARMS = ["shuffled", "uniform_replacement", "adaptive_floor_0.5", "adaptive_floor_0.0"]
LABEL = {"shuffled": "shuffled", "uniform_replacement": "uniform w/ replacement",
         "adaptive_floor_0.5": "adaptive, floor 0.5", "adaptive_floor_0.0": "adaptive, floor 0.0"}
COLOR = dict(zip(ARMS, ["#257de0", "#f47230", "#00b894", "#f2a600"]))   # validated categorical slots 1-4
MARK = dict(zip(ARMS, ["o", "s", "^", "D"]))
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "legend.labelcolor": INK})


def histories(budget):
    out = {}
    for arm in ARMS:
        out[arm] = [pd.DataFrame([json.loads(l) for l in open(d / "history.jsonl")])
                    for d in sorted((ROOT / budget / arm).glob("s*"))]
    return out


def mean_curve(hs, col, idx=None):
    vals = []
    for h in hs:
        s = h[col].dropna()
        e = h.loc[s.index, "epoch"].to_numpy() + 1
        v = np.array([x[idx] for x in s]) if idx is not None else s.to_numpy()
        vals.append(v)
    v = np.vstack(vals)
    return e, v.mean(0), v.std(0, ddof=1)


def end_label(ax, x, y, arm, dy=0.0):
    ax.annotate(LABEL[arm], (x, y), xytext=(6, dy), textcoords="offset points", va="center", fontsize=8.5, color=INK)


def spread_labels(ys, min_gap):
    """Nudge end-label y positions apart so they don't overlap (returns offsets in data units)."""
    order = np.argsort(ys)
    pos = np.array(ys, dtype=float)[order]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + min_gap)
    out = np.empty_like(pos)
    out[order] = pos
    return out


def fig_convergence(h40, h15):
    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    for row, (h, ep) in enumerate(((h40, 40), (h15, 15))):
        ax = axs[row, 0]
        ends = []
        for arm in ARMS:
            e, m, s = mean_curve(h[arm], "train_loss", 3)
            ax.plot(e, m, color=COLOR[arm], lw=2, label=LABEL[arm])
            ends.append(m[-1])
        ax.set_title(f"{ep} epochs: training loss (final exit)")
        ax.set_xlabel("epoch"); ax.set_ylabel("cross-entropy"); ax.set_yscale("log")
        ax.legend(loc="upper right")
        ax = axs[row, 1]
        ends, last_x = [], None
        for arm in ARMS:
            e, m, s = mean_curve(h[arm], "val_per_exit_acc", 3)
            ax.plot(e, m, color=COLOR[arm], lw=2, marker=MARK[arm], ms=8, mec="white", mew=1.5, label=LABEL[arm])
            ax.fill_between(e, m - s, m + s, color=COLOR[arm], alpha=0.12, lw=0)
            ends.append(m[-1]); last_x = e[-1]
        ax.legend(loc="lower right")
        ax.set_title(f"{ep} epochs: val accuracy, final exit (mean ± 1 SD, 3 seeds)")
        ax.set_xlabel("epoch"); ax.set_ylabel("accuracy")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    fig.tight_layout(); fig.savefig(OUT / "1_convergence.png", dpi=150); plt.close(fig)


def welch(a, b):
    a, b = np.asarray(a), np.asarray(b)
    d = a.mean() - b.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    p = stats.ttest_ind(a, b, equal_var=False).pvalue
    return d, d - stats.t.ppf(0.975, df) * se, d + stats.t.ppf(0.975, df) * se, p


METRICS = [("exit1_acc", "exit 1 acc"), ("exit2_acc", "exit 2 acc"), ("exit3_acc", "exit 3 acc"),
           ("exit4_acc", "exit 4 (final) acc"), ("acc_th0_9", "early-exit acc @θ=0.9")]


def effect_table(s40, s15):
    rows = []
    for budget, s in (("40 ep", s40), ("15 ep", s15)):
        for col, name in METRICS:
            for ref in ("shuffled", "uniform_replacement"):
                for arm in ("adaptive_floor_0.5", "adaptive_floor_0.0"):
                    d, lo, hi, p = welch(s[s.arm == arm][col], s[s.arm == ref][col])
                    rows.append({"budget": budget, "metric": name, "arm": arm, "vs": ref,
                                 "delta_pt": 100 * d, "ci_lo": 100 * lo, "ci_hi": 100 * hi, "p": p})
    return pd.DataFrame(rows)


def fig_effects(eff):
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.5), sharey=True)
    for ax, ref in zip(axs, ("shuffled", "uniform_replacement")):
        sub = eff[(eff.vs == ref) & (eff.arm == "adaptive_floor_0.5")]
        labels = [f"{r.metric} · {r.budget}" for r in sub.itertuples()]
        y = np.arange(len(sub))[::-1]
        for yi, r in zip(y, sub.itertuples()):
            c = COLOR["adaptive_floor_0.5"]
            ax.plot([r.ci_lo, r.ci_hi], [yi, yi], color=c, lw=2)
            ax.plot(r.delta_pt, yi, "^", color=c, ms=9, mec="white", mew=1.5)
            star = " *" if r.p < 0.05 else ""
            ax.annotate(f"{r.delta_pt:+.2f} pt  (p={r.p:.2f}){star}", (max(r.ci_hi, r.delta_pt), yi), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=8, color=INK)
        ax.axvline(0, color=INK2, lw=1)
        ax.set_yticks(y, labels)
        ax.set_xlabel("difference in accuracy, percentage points (95% CI, Welch, n = 3 vs 3)")
        ax.set_title(f"adaptive (floor 0.5) minus {LABEL[ref]}")
        lo, hi = ax.get_xlim(); ax.set_xlim(lo, hi + (hi - lo) * 0.25)
    axs[0].text(0.0, -0.13, "Right of 0 = adaptive wins. A CI crossing 0 = not distinguishable from seed noise.",
                transform=axs[0].transAxes, fontsize=8.5, color=INK2)
    fig.tight_layout(); fig.savefig(OUT / "2_effect_sizes.png", dpi=150); plt.close(fig)


def fig_compute(w40):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ends = []
    for arm in ARMS:
        g = w40[w40.arm == arm].groupby("theta")[["macs_frac_of_plain", "acc"]].mean().sort_values("macs_frac_of_plain")
        g = g[g.macs_frac_of_plain <= 1.0]
        ax.plot(g.macs_frac_of_plain, g.acc, color=COLOR[arm], lw=2, marker=MARK[arm], ms=8, mec="white", mew=1.5,
                label=LABEL[arm])
    ax.set_xlabel("average compute used, fraction of a plain ResNet-18")
    ax.set_ylabel("test accuracy")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_title("40 epochs: early-exit trade-off (θ sweep, mean of 3 seeds)")
    ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(OUT / "3_accuracy_vs_compute.png", dpi=150); plt.close(fig)


def fig_sampler(h40):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3))
    panels = [("ess_frac", "effective sample size / N", None), ("frac_depth_lt_1_5", "share of images 'easy' (depth < 1.5)", None),
              ("frac_depth_ge_3_5", "share of images 'hard' (depth ≥ 3.5)", None)]
    for ax, (col, title, _) in zip(axs, panels):
        ends = []
        for arm in ARMS[1:] + ARMS[:1]:          # draw shuffled last, dashed, so it shows where it overlaps
            e, m, s = mean_curve(h40[arm], col)
            ax.plot(e, m, color=COLOR[arm], lw=2, ls="--" if arm == "shuffled" else "-", label=LABEL[arm])
            ends.append(m[-1])
        ax.set_title(title); ax.set_xlabel("epoch")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axs[0].legend(loc="lower left")
    fig.suptitle("40 epochs: what the sampler did (mean of 3 seeds)", fontweight="bold", color=INK)
    fig.tight_layout(); fig.savefig(OUT / "4_sampler_behaviour.png", dpi=150); plt.close(fig)


def convergence_numbers(h, budget):
    rows = []
    for arm in ARMS:
        for i, df in enumerate(h[arm]):
            v = df.dropna(subset=["val_per_exit_acc"])
            va = [x[3] for x in v.val_per_exit_acc]
            rows.append({"budget": budget, "arm": arm, "seed": i,
                         "train_acc_final": df.train_acc.iloc[-1][3], "train_loss_final": df.train_loss.iloc[-1][3],
                         "val_acc_final": va[-1], "val_acc_prev_eval": va[-2],
                         "val_gain_last_eval_pt": 100 * (va[-1] - va[-2]),
                         "loss_drop_last5_pct": 100 * (1 - df.train_loss.iloc[-1][3] / df.train_loss.iloc[-6][3])})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    h40, h15 = histories("e40"), histories("e15")
    s40, s15 = pd.read_csv(ROOT / "e40/summary.csv"), pd.read_csv(ROOT / "e15/summary.csv")
    w40 = pd.read_csv(ROOT / "e40/sweep.csv")
    fig_convergence(h40, h15)
    eff = effect_table(s40, s15)
    eff.to_csv(OUT / "effect_sizes.csv", index=False)
    fig_effects(eff)
    fig_compute(w40)
    fig_sampler(h40)
    conv = pd.concat([convergence_numbers(h40, "40 ep"), convergence_numbers(h15, "15 ep")])
    conv.to_csv(OUT / "convergence.csv", index=False)
    pd.set_option("display.width", 200)
    print(conv.groupby(["budget", "arm"])[["train_acc_final", "train_loss_final", "val_acc_final",
                                           "val_gain_last_eval_pt", "loss_drop_last5_pct"]].mean().round(4).to_string())
    print()
    print(eff.round(3).to_string(index=False))
    print(f"\nfigures -> {OUT}")


if __name__ == "__main__":
    main()
