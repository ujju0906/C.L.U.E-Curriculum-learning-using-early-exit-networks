"""Figures 1-4 (spec 6) as PNG + PDF in <root>/figures/.

    python scripts/plots.py results/main [--gate0 results/gate0]

Palette: 5 categorical slots from the dataviz reference palette chosen so that every pair passes the all-pairs
CVD and normal-vision checks (validate_palette.js --pairs all, light mode). Light-mode contrast is < 3:1 for some
slots, so every series also gets a distinct marker and a direct label / legend (identity is never color alone).
"""
import argparse
import json
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from cluerobo.analysis import t_ci  # noqa: E402

ARMS = ["shuffled", "uniform_wr", "fixed_e2h", "adaptive_f05", "adaptive_f00"]
COLOR = {"shuffled": "#257de0", "uniform_wr": "#f2a600", "fixed_e2h": "#ec4647",
         "adaptive_f05": "#008a17", "adaptive_f00": "#00b894"}
MARK = {"shuffled": "o", "uniform_wr": "s", "fixed_e2h": "v", "adaptive_f05": "D", "adaptive_f00": "^"}
LABELS_C = {"better": "#257de0", "okay": "#f2a600", "worse": "#ec4647"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
                     "legend.frameon": False, "savefig.dpi": 160})


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / f"{name}.png")


def tau_order(c):
    return math.inf if c == "tau_inf" else float(c[4:])


def load(root):
    return [json.load(open(p)) for p in sorted(pathlib.Path(root).glob("*/*/s*/eval.json"))]


def fig1(runs, out):
    tasks = [t for t in ("can", "square", "lift") if any(r["task"] == t for r in runs)]
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.6 * len(tasks), 3.8), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        for arm in ARMS:
            rs = [r for r in runs if r["task"] == task and r["arm"] == arm]
            if not rs:
                continue
            conds = sorted({c for r in rs for c in r["conditions"] if c.startswith("tau_")}, key=tau_order)
            x = [np.mean([r["conditions"][c]["blocks_frac"] for r in rs]) for c in conds]
            ys = [t_ci([r["conditions"][c]["success_rate"] * 100 for r in rs]) for c in conds]
            y, h = np.array([m for m, _ in ys]), np.nan_to_num(np.array([w for _, w in ys]))
            o = np.argsort(x)
            x, y, h = np.array(x)[o], y[o], h[o]
            # a success rate lives in [0, 100]; a 3-seed t-CI can overshoot, so clip the band to the valid range
            ax.fill_between(x, np.clip(y - h, 0, 100), np.clip(y + h, 0, 100), color=COLOR[arm], alpha=0.12,
                            linewidth=0)
            ax.plot(x, y, color=COLOR[arm], marker=MARK[arm], markersize=6, label=f"{arm} (n={len(rs)})")
        ax.set_title(task.capitalize(), color=TEXT, loc="left")
        ax.set_xlabel("mean blocks per control step ÷ 4")
        ax.set_ylabel("success rate (%)")
        ax.set_xlim(0.2, 1.03)
        lo, hi = ax.get_ylim()
        lo, hi = max(lo, -1.5), min(hi, 101.5)
        if hi - lo < 20:                                       # at least a 20-pt span so noise isn't magnified
            lo, hi = (hi - 20, hi) if hi - 20 >= -1.5 else (lo, lo + 20)
        ax.set_ylim(lo, hi)
    axes[0][-1].legend(loc="lower right", fontsize=8)
    fig.suptitle("Success vs compute (tau_test sweep, final checkpoint, 95% t-CI over seeds)", color=TEXT, x=0.01,
                 ha="left", fontsize=11)
    save(fig, out, "fig1_success_vs_compute")


def fig2(runs, out):
    tasks = [t for t in ("can", "square", "lift") if any(r["task"] == t for r in runs)]
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.6 * len(tasks), 3.6), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        for j, arm in enumerate(ARMS):
            rs = [r for r in runs if r["task"] == task and r["arm"] == arm]
            if not rs:
                continue
            ks = [1, 2, 3, 4]
            if len(rs) > 1:                                    # CI over seeds
                ys = [t_ci([r["per_exit_success"][f"exit_{k}"] * 100 for r in rs]) for k in ks]
            else:                                              # one seed: binomial 95% over rollouts
                n = rs[0].get("n_rollouts", 200)
                ys = [(100 * q, 196 * np.sqrt(max(q * (1 - q), 1e-4) / n))
                      for q in (rs[0]["per_exit_success"][f"exit_{k}"] for k in ks)]
            xs = np.array(ks) + (j - 2) * 0.08
            m_ = np.array([m for m, _ in ys]); w_ = np.nan_to_num(np.array([w for _, w in ys]))
            yerr = np.vstack([np.minimum(w_, m_), np.minimum(w_, 100 - m_)])     # clipped to [0, 100]
            ax.errorbar(xs, m_, yerr=yerr, color=COLOR[arm],
                        marker=MARK[arm], markersize=6, capsize=2, linewidth=1.5, label=arm)
        lo, hi = ax.get_ylim()                                 # at least a 20-pt span so noise isn't magnified
        if hi - lo < 20:
            c = (hi + lo) / 2
            lo, hi = max(0, c - 10), min(100, c + 10)
            lo, hi = (hi - 20, hi) if hi - lo < 20 and lo > 0 else (lo, lo + 20)
            ax.set_ylim(lo, hi)
        lo, hi = ax.get_ylim()
        ax.set_ylim(max(lo, -1.5), min(hi, 101.5))
        ax.set_xticks([1, 2, 3, 4]); ax.set_xlabel("forced exit"); ax.set_ylabel("success rate (%)")
        ax.set_title(task.capitalize(), color=TEXT, loc="left")
    axes[0][-1].legend(loc="lower right", fontsize=8)
    fig.text(0.01, -0.02, "error bars: 95% CI over seeds (binomial over rollouts when one seed)", fontsize=8, color=TEXT)
    save(fig, out, "fig2_per_exit_success")


def fig4(runs, out):
    rs = [r for r in runs if r["arm"].startswith("adaptive")]
    if not rs:
        return
    tasks = [t for t in ("can", "square", "lift") if any(r["task"] == t for r in rs)]
    fig, axes = plt.subplots(2, len(tasks), figsize=(4.6 * len(tasks), 5.6), squeeze=False, sharex="col")
    for c, task in enumerate(tasks):
        for arm in ("adaptive_f05", "adaptive_f00", "shuffled"):
            for r in [r for r in runs if r["task"] == task and r["arm"] == arm]:
                lab = arm if r["seed"] == min(x["seed"] for x in runs if x["task"] == task and x["arm"] == arm) else None
                axes[0][c].plot(r["ess_trace"], color=COLOR[arm], linewidth=1.2, alpha=0.8, label=lab)
                axes[1][c].plot(r["near_gripper_share_trace"], color=COLOR[arm], linewidth=1.2, alpha=0.8, label=lab)
        axes[0][c].set_title(task.capitalize(), color=TEXT, loc="left")
        axes[0][c].set_ylabel("ESS / N"); axes[1][c].set_ylabel("share of draws near gripper event")
        axes[1][c].set_xlabel("epoch")
    axes[0][-1].legend(fontsize=8)
    save(fig, out, "fig4_ess_and_near_grasp_share")


def fig3(g0_root, out):
    for p in sorted(pathlib.Path(g0_root).glob("*/shuffled/s*/gate0.json")):
        g = json.load(open(p))
        tau = f"{g['tau_train_calibrated']:g}"
        b = g["by_tau"][tau]
        fig, ax = plt.subplots(1, 4, figsize=(18, 3.8))
        fig.subplots_adjust(wspace=0.38)
        for e, c in zip(g["examples"], ["#257de0", "#f2a600", "#ec4647"]):
            ax[0].plot(e["depth"], color=c, linewidth=1.4, label=f"{e['demo']} ({e['label']})", drawstyle="steps-mid")
            for t in e["events"]:
                ax[0].axvline(t, color=c, linewidth=0.8, linestyle=":")
        ax[0].set_ylim(0.7, 4.3); ax[0].set_yticks([1, 2, 3, 4])
        ax[0].set_xlabel("timestep (dotted = gripper open/close)"); ax[0].set_ylabel("exit depth")
        ax[0].legend(fontsize=7, loc="upper right")
        el = g["event_locked"]
        ax[1].plot(el["offsets"], [np.nan if v is None else v for v in el["mean_depth"]], color="#257de0", marker="o", markersize=3)
        ax[1].axvspan(-g["window"], g["window"], color="#257de0", alpha=0.08, linewidth=0)
        ax[1].set_xlabel("steps from gripper event"); ax[1].set_ylabel("mean exit depth")
        ax[1].set_title(f"rises at grasp: {g['rises_at_grasp']}", color=TEXT2, fontsize=9, loc="left")
        w = 0.26
        for j, (lab, h) in enumerate(b["hist_by_label"].items()):
            h = np.array(h) / max(1, sum(h))
            ax[2].bar(np.arange(1, 5) + (j - 1) * w, h, width=w - 0.03, color=LABELS_C[lab], label=lab)
        ax[2].set_xticks([1, 2, 3, 4]); ax[2].set_xlabel("exit depth"); ax[2].set_ylabel("fraction of samples")
        ax[2].legend(fontsize=8, title="operator", title_fontsize=8)
        sc = g["scatter"]
        jit = np.random.default_rng(0).uniform(-0.15, 0.15, len(sc["depth"]))
        ax[3].scatter(np.array(sc["depth"]) + jit, sc["err"], s=4, color="#257de0", alpha=0.25, linewidths=0)
        ax[3].set_xticks([1, 2, 3, 4]); ax[3].set_xlabel("exit depth (jittered)")
        ax[3].set_ylabel("final-exit action error (L2, normalized)"); ax[3].set_yscale("log")
        ax[3].set_title(f"Spearman ρ = {b['spearman_depth_err']:.3f}", color=TEXT2, fontsize=9, loc="left")
        fig.suptitle(f"Gate 0 — {g['task']}: tau_train = {tau}, verdict {g['verdict']}  "
                     f"(near {b['near_mean']:.2f} vs far {b['far_mean']:.2f})", color=TEXT, x=0.01, ha="left")
        save(fig, out, f"fig3_gate0_{g['task']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--gate0", default=None)
    a = ap.parse_args()
    out = pathlib.Path(a.root) / "figures"
    runs = load(a.root)
    if runs:
        fig1(runs, out); fig2(runs, out); fig4(runs, out)
    if a.gate0:
        fig3(a.gate0, pathlib.Path(a.gate0) / "figures")


if __name__ == "__main__":
    main()
