"""Collect every run, test the pre-registered hypotheses, write summary.csv, verdict.md and figures.

Pre-registered rules (fixed before any training run finished; see NOTES.md):
  Primary metric  S = test accuracy - lambda_max * mean loops   (the RL objective on held-out data,
                  loop count chosen by the learned head, greedy decoding)
  H1 (main)       curriculum_full beats baseline on S by more than 1 pooled SD, with accuracy not
                  lower by more than 1 SD.  Within 1 SD -> inconclusive.  Worse by > 1 SD -> refuted.
  H2 (collapse)   lazy collapse = frac(k=1) >= 0.9 on test. Compare collapse rate and accuracy.
  H3 (adaptive)   loops rise with difficulty: mean_k(hardest) - mean_k(easiest) > 0, averaged over seeds.
  Every arm is compared to baseline the same way; Welch t-test p-values are reported but with
  3 seeds per arm they are low-power, so the 1-SD rule is the decision rule.
"""
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

R = sys.argv[1] if len(sys.argv) > 1 else "results"
ARMS = ["baseline", "lam_warmup", "data_curr", "curriculum_full"]
FIG = os.path.join(R, "figures")
os.makedirs(FIG, exist_ok=True)


def welch_p(a, b):
    try:
        from scipy import stats
        return float(stats.ttest_ind(a, b, equal_var=False).pvalue)
    except Exception:
        return float("nan")


runs = defaultdict(list)
for f in sorted(glob.glob(os.path.join(R, "*", "seed*", "eval.json"))):
    arm = f.split(os.sep)[-3]
    ev = json.load(open(f))
    meta = json.load(open(os.path.join(os.path.dirname(f), "meta.json")))
    curves = [json.loads(l) for l in open(os.path.join(os.path.dirname(f), "metrics.jsonl"))]
    runs[arm].append({"ev": ev, "meta": meta, "curves": curves, "dir": os.path.dirname(f)})

if not runs:
    sys.exit("no finished runs")
lam = next(iter(runs.values()))[0]["meta"]["config"]["lambda_max"]
levels = next(iter(runs.values()))[0]["meta"]["config"]["levels"]
untrained = json.load(open(os.path.join(R, "untrained", "eval.json"))) if os.path.exists(os.path.join(R, "untrained", "eval.json")) else None

# ---------- table ----------
rows = []
for arm in [a for a in ARMS if a in runs] + [a for a in runs if a not in ARMS]:
    for r in runs[arm]:
        p = r["ev"]["policy"]
        row = {"arm": arm, "seed": r["meta"]["config"]["seed"], "acc": p["overall"]["acc"],
               "mean_k": p["overall"]["mean_k"], "frac_k1": p["overall"]["frac_k1"], "score": p["overall"]["score"]}
        for lv in levels:
            row[f"acc_L{lv}"] = p[f"level_{lv}"]["acc"]
            row[f"k_L{lv}"] = p[f"level_{lv}"]["mean_k"]
        for k, sm in r["ev"]["forced"].items():
            row[f"acc_forced_k{k}"] = sm["overall"]["acc"]
        rows.append(row)
with open(os.path.join(R, "summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)


def col(arm, key):
    return np.array([r[key] for r in rows if r["arm"] == arm])


def ms(x):
    return f"{x.mean():.3f} ± {x.std(ddof=1) if len(x) > 1 else 0:.3f}"


lines = [f"# Results and verdict\n", f"lambda_max = {lam}; score S = acc - {lam} * mean_k; "
         f"mean ± sample SD over seeds; test set = {levels} x {runs[next(iter(runs))][0]['meta']['config']['n_test']} problems.\n"]
if untrained:
    lines.append("## Untrained Ouro-1.4B, fixed k (reference)\n\n| k | acc | " + " | ".join(f"acc L{lv}" for lv in levels) + " | S |\n|---|---|" + "---|" * len(levels) + "---|")
    for k, sm in untrained["forced"].items():
        lines.append(f"| {k} | {sm['overall']['acc']:.3f} | " + " | ".join(f"{sm[f'level_{lv}']['acc']:.3f}" for lv in levels)
                     + f" | {sm['overall']['acc'] - lam * int(k):.3f} |")
    lines.append("")

lines.append("## Trained arms (learned k, greedy)\n")
lines.append("| arm | seeds | acc | mean k | frac k=1 | **S** | " + " | ".join(f"k@L{lv}" for lv in levels) + " |")
lines.append("|---|---|---|---|---|---|" + "---|" * len(levels))
for arm in dict.fromkeys(r["arm"] for r in rows):
    lines.append(f"| {arm} | {len(col(arm, 'acc'))} | {ms(col(arm, 'acc'))} | {ms(col(arm, 'mean_k'))} | {ms(col(arm, 'frac_k1'))} | "
                 f"**{ms(col(arm, 'score'))}** | " + " | ".join(f"{col(arm, f'k_L{lv}').mean():.2f}" for lv in levels) + " |")
lines.append("")


def verdict(arm):
    a, b = col(arm, "score"), col("baseline", "score")
    aa, ba = col(arm, "acc"), col("baseline", "acc")
    sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) if len(a) > 1 and len(b) > 1 else 0.0
    sda = np.sqrt((aa.var(ddof=1) + ba.var(ddof=1)) / 2) if len(aa) > 1 and len(ba) > 1 else 0.0
    d = a.mean() - b.mean()
    acc_ok = aa.mean() - ba.mean() >= -sda
    if d > sd and acc_ok:
        v = "SUPPORTED"
    elif d < -sd:
        v = "REFUTED (worse than baseline)"
    else:
        v = "INCONCLUSIVE (within 1 SD)" if acc_ok else "NOT SUPPORTED (accuracy dropped > 1 SD)"
    return d, sd, welch_p(a, b), aa.mean() - ba.mean(), v


lines.append("## Hypothesis tests vs baseline\n")
lines.append("| arm | ΔS | pooled SD | Welch p | Δacc | verdict |\n|---|---|---|---|---|---|")
for arm in [a for a in ARMS[1:] if a in runs and "baseline" in runs]:
    d, sd, p, dacc, v = verdict(arm)
    lines.append(f"| {arm} | {d:+.3f} | {sd:.3f} | {p:.3f} | {dacc:+.3f} | {v} |")
lines.append("")
lines.append("## H2 lazy collapse (frac k=1 >= 0.9) and H3 loops vs difficulty\n")
lines.append(f"| arm | collapsed seeds | k(L{levels[-1]}) - k(L{levels[0]}) | loops rise with difficulty? |\n|---|---|---|---|")
for arm in dict.fromkeys(r["arm"] for r in rows):
    coll = int((col(arm, "frac_k1") >= 0.9).sum())
    slope = (col(arm, f"k_L{levels[-1]}") - col(arm, f"k_L{levels[0]}"))
    lines.append(f"| {arm} | {coll}/{len(slope)} | {ms(slope)} | {'yes' if slope.mean() > 0.05 else 'no'} |")
open(os.path.join(R, "verdict.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

# ---------- figures ----------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit("matplotlib missing: skipped figures")

colors = {"baseline": "#7f7f7f", "lam_warmup": "#1f77b4", "data_curr": "#ff7f0e", "curriculum_full": "#2ca02c"}
arms_present = list(dict.fromkeys(r["arm"] for r in rows))


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=150)
    plt.close(fig)


# 1. headline: accuracy vs mean loops
fig, ax = plt.subplots(figsize=(5.5, 4.2))
if untrained:
    ks = sorted(untrained["forced"], key=int)
    ax.plot([int(k) for k in ks], [untrained["forced"][k]["overall"]["acc"] for k in ks], "k--o", ms=4, label="untrained, fixed k")
for arm in arms_present:
    x, y = col(arm, "mean_k"), col(arm, "acc")
    ax.errorbar(x.mean(), y.mean(), xerr=x.std(ddof=1) if len(x) > 1 else 0, yerr=y.std(ddof=1) if len(y) > 1 else 0,
                fmt="o", ms=8, capsize=3, color=colors.get(arm), label=arm)
    ax.scatter(x, y, s=12, alpha=0.4, color=colors.get(arm))
ax.set_xlabel("mean loops used (k)")
ax.set_ylabel("test accuracy")
ax.set_title("Accuracy vs compute (up-left is better)")
ax.legend(fontsize=8)
save(fig, "1_acc_vs_loops")

# 2. loops vs difficulty
fig, ax = plt.subplots(figsize=(5.5, 4.2))
for arm in arms_present:
    m = [col(arm, f"k_L{lv}").mean() for lv in levels]
    s = [col(arm, f"k_L{lv}").std(ddof=1) if len(col(arm, "acc")) > 1 else 0 for lv in levels]
    ax.errorbar(levels, m, yerr=s, marker="o", capsize=3, color=colors.get(arm), label=arm)
ax.set_xlabel("difficulty level")
ax.set_ylabel("mean loops chosen")
ax.set_xticks(levels)
ax.legend(fontsize=8)
ax.set_title("Loops vs difficulty")
save(fig, "2_loops_vs_difficulty")

# 3/4. training curves
def curve(arm, key, smooth=10):
    ys = []
    for r in runs[arm]:
        v = np.array([c[key] for c in r["curves"] if key in c and "val" not in c])
        if len(v) >= smooth:
            v = np.convolve(v, np.ones(smooth) / smooth, mode="valid")
        ys.append(v)
    n = min(map(len, ys))
    return np.stack([y[:n] for y in ys])


fig, axs = plt.subplots(1, 4, figsize=(16, 3.6))
for key, ax, title in zip(["acc", "frac_k1", "mean_k", "dead_frac"], axs,
                          ["rollout accuracy", "fraction k=1 (lazy)", "mean k", "dead-group rate"]):
    for arm in arms_present:
        y = curve(arm, key)
        ax.plot(y.mean(0), color=colors.get(arm), label=arm)
        ax.fill_between(range(y.shape[1]), y.min(0), y.max(0), color=colors.get(arm), alpha=0.15)
    ax.set_title(title)
    ax.set_xlabel("step (10-step moving avg)")
axs[0].legend(fontsize=7)
save(fig, "3_training_curves")

# 5. accuracy at forced k per level, untrained vs each arm
fig, axs = plt.subplots(1, len(levels), figsize=(4 * len(levels), 3.5), sharey=True)
for ax, lv in zip(axs, levels):
    if untrained:
        ks = sorted(untrained["forced"], key=int)
        ax.plot([int(k) for k in ks], [untrained["forced"][k][f"level_{lv}"]["acc"] for k in ks], "k--o", label="untrained")
    for arm in arms_present:
        ks = sorted(runs[arm][0]["ev"]["forced"], key=int)
        y = np.array([[r["ev"]["forced"][k][f"level_{lv}"]["acc"] for k in ks] for r in runs[arm]])
        ax.plot([int(k) for k in ks], y.mean(0), "-o", color=colors.get(arm), label=arm)
    ax.set_title(f"level {lv}: accuracy at forced k")
    ax.set_xlabel("k")
axs[0].legend(fontsize=7)
save(fig, "5_forced_k_by_level")
print("figures ->", FIG)
