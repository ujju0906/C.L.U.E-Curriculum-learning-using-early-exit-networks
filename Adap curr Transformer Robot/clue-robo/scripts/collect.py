"""Merge every eval.json under a results root into summary.csv and evaluate the spec-2 criteria.

    python scripts/collect.py results/main [--gate0 results/gate0]

Writes <root>/summary.csv (one row per run x condition), <root>/criteria.json and <root>/criteria.md.
Each criterion is reported two ways: on point estimates (mean over seeds) and with uncertainty (95% CI / paired
bootstrap over seeds and rollouts). With 3 seeds, "not significant" is stated explicitly.
"""
import argparse
import csv
import json
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from cluerobo.analysis import paired_bootstrap, t_ci  # noqa: E402

ARMS = ["shuffled", "uniform_wr", "fixed_e2h", "adaptive_f05", "adaptive_f00"]


def load(root):
    runs = []
    for p in sorted(pathlib.Path(root).glob("*/*/s*/eval.json")):
        runs.append(json.load(open(p)))
    return runs


def write_summary(runs, path):
    rows = []
    for r in runs:
        for cond, c in r["conditions"].items():
            rows.append({"task": r["task"], "arm": r["arm"], "seed": r["seed"], "condition": cond,
                         "success": c["success_rate"], "mean_blocks": c["mean_blocks"],
                         "blocks_frac": c.get("blocks_frac"), "mean_macs": c.get("mean_macs"),
                         "n": c["n"], "last3_periodic": r.get("last3_periodic_mean")})
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    return rows


def per_rollout(runs, task, arm, cond):
    rs = sorted([r for r in runs if r["task"] == task and r["arm"] == arm], key=lambda r: r["seed"])
    return np.array([r["conditions"][cond]["success"] for r in rs], float), [r["seed"] for r in rs]


def arm_cond(runs, task, arm, cond, key="success_rate"):
    return [r["conditions"][cond][key] for r in runs if r["task"] == task and r["arm"] == arm and cond in r["conditions"]]


def compare(runs, task, a, b, cond_a, cond_b=None):
    A, sa = per_rollout(runs, task, a, cond_a)
    B, sb = per_rollout(runs, task, b, cond_b or cond_a)
    common = sorted(set(sa) & set(sb))
    if not common:
        return None
    A = A[[sa.index(s) for s in common]]; B = B[[sb.index(s) for s in common]]
    return paired_bootstrap(A, B)


def criteria(runs, tasks, gate0=None):
    out = {}
    taus = sorted({c for r in runs for c in r["conditions"] if c.startswith("tau_")},
                  key=lambda c: math.inf if c == "tau_inf" else float(c[4:]))
    for task in tasks:
        T = {}
        have = {a for r in runs if r["task"] == task for a in [r["arm"]]}
        if not {"shuffled", "adaptive_f05"} <= have:
            out[task] = {"note": "missing arms", "have": sorted(have)}
            continue
        full = "tau_0"
        sh_full = np.mean(arm_cond(runs, task, "shuffled", full))
        # Strong win A: adaptive_f05 at some tau with <= 80% blocks, success drop <= 2 points vs shuffled full depth
        cands = []
        for c in taus:
            bl = arm_cond(runs, task, "adaptive_f05", c, "blocks_frac")
            if bl and np.mean(bl) <= 0.8:
                bs = compare(runs, task, "adaptive_f05", "shuffled", c, full)
                cands.append({"cond": c, "blocks_frac": float(np.mean(bl)),
                              "success": float(np.mean(arm_cond(runs, task, "adaptive_f05", c))), "vs_shuffled_full": bs})
        T["strong_A_point"] = any(x["vs_shuffled_full"]["diff"] >= -0.02 for x in cands)
        T["strong_A_ci"] = any(x["vs_shuffled_full"]["ci"][0] >= -0.02 for x in cands)
        T["strong_A_candidates"] = cands
        # Strong win B: +5 points at the same (full) compute
        b = compare(runs, task, "adaptive_f05", "shuffled", full)
        T["strong_B"] = b
        T["strong_B_point"] = b["diff"] >= 0.05
        T["strong_B_ci"] = b["ci"][0] >= 0.05
        # Weak win: beats uniform_wr and fixed_e2h, ties shuffled (full depth)
        vs = {o: compare(runs, task, "adaptive_f05", o, full) for o in ("uniform_wr", "fixed_e2h") if o in have}
        T["weak_vs"] = vs
        tie = b["ci"][0] <= 0 <= b["ci"][1]
        T["weak_point"] = all(v["diff"] > 0 for v in vs.values()) and len(vs) == 2 and b["diff"] >= -0.02
        T["weak_ci"] = all(v["ci"][0] > 0 for v in vs.values()) and len(vs) == 2 and tie
        T["fail"] = b["diff"] < 0 or tie
        # consistency: floor 0.5 >= no floor on exits 3-4 (forced exits; exit_4 == tau_0)
        if "adaptive_f00" in have:
            c34 = {"exit_3": compare(runs, task, "adaptive_f05", "adaptive_f00", "exit_3"),
                   "exit_4": compare(runs, task, "adaptive_f05", "adaptive_f00", "tau_0")}
            T["floor_ge_nofloor_deep"] = {"pass_point": all(v["diff"] >= 0 for v in c34.values()), "detail": c34}
        # consistency: fixed_e2h worst or near-worst (rank >= 4 of 5) at full depth
        means = {a: float(np.mean(arm_cond(runs, task, a, full))) for a in ARMS if a in have}
        rank = sorted(means, key=means.get)
        T["means_full_depth"] = {a: {"mean": m, "ci95": t_ci(arm_cond(runs, task, a, full))[1]} for a, m in means.items()}
        T["e2h_worst_or_near"] = ("fixed_e2h" in rank[:2]) if "fixed_e2h" in means else None
        T["shuffled_full"] = float(sh_full)
        if gate0 and task in gate0:
            T["depth_rises_at_grasp"] = gate0[task].get("rises_at_grasp")
            T["gate0_verdict"] = gate0[task].get("verdict")
        out[task] = T
    return out


def fmt(x):
    return "PASS" if x is True else ("FAIL" if x is False else "n/a")


def write_md(crit, path):
    L = ["| task | criterion | point estimate | with uncertainty | detail |", "|---|---|---|---|---|"]
    for task, T in crit.items():
        if "note" in T:
            L.append(f"| {task} | — | — | — | {T['note']}: {T['have']} |"); continue
        b = T["strong_B"]
        L.append(f"| {task} | strong win A (≤2pt drop at ≥20% less compute) | {fmt(T['strong_A_point'])} | "
                 f"{fmt(T['strong_A_ci'])} | {len(T['strong_A_candidates'])} tau points at ≤80% blocks |")
        L.append(f"| {task} | strong win B (+5pt at same compute) | {fmt(T['strong_B_point'])} | {fmt(T['strong_B_ci'])} | "
                 f"Δ {b['diff']*100:+.1f}pt CI [{b['ci'][0]*100:+.1f}, {b['ci'][1]*100:+.1f}] p={b['p']:.3f} |")
        vs = "; ".join(f"vs {o}: Δ {v['diff']*100:+.1f}pt p={v['p']:.3f}" for o, v in T["weak_vs"].items())
        L.append(f"| {task} | weak win | {fmt(T['weak_point'])} | {fmt(T['weak_ci'])} | {vs} |")
        L.append(f"| {task} | fail (worse than / indistinguishable from shuffled) | {fmt(T['fail'])} | | |")
        if "floor_ge_nofloor_deep" in T:
            d = T["floor_ge_nofloor_deep"]["detail"]
            L.append(f"| {task} | floor 0.5 ≥ no floor, exits 3–4 | {fmt(T['floor_ge_nofloor_deep']['pass_point'])} | | "
                     + "; ".join(f"{k}: Δ {v['diff']*100:+.1f}pt p={v['p']:.3f}" for k, v in d.items()) + " |")
        L.append(f"| {task} | fixed_e2h worst or near-worst | {fmt(T['e2h_worst_or_near'])} | | "
                 + ", ".join(f"{a} {v['mean']*100:.1f}±{v['ci95']*100:.1f}" for a, v in T["means_full_depth"].items()) + " |")
        if "depth_rises_at_grasp" in T:
            L.append(f"| {task} | depth rises at grasp (Gate 0) | {fmt(T['depth_rises_at_grasp'])} | | gate0 {T['gate0_verdict']} |")
    pathlib.Path(path).write_text("\n".join(L) + "\n")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--gate0", default=None, help="root of gate0 runs (reads */shuffled/s0/gate0.json)")
    a = ap.parse_args()
    runs = load(a.root)
    if not runs:
        print("no eval.json found"); return
    write_summary(runs, pathlib.Path(a.root) / "summary.csv")
    g0 = {}
    if a.gate0:
        for p in pathlib.Path(a.gate0).glob("*/shuffled/s*/gate0.json"):
            d = json.load(open(p)); g0[d["task"]] = d
    tasks = sorted({r["task"] for r in runs}, key=lambda t: ["can", "square", "lift"].index(t) if t in ("can", "square", "lift") else 9)
    crit = criteria(runs, tasks, g0)
    json.dump(crit, open(pathlib.Path(a.root) / "criteria.json", "w"), indent=1, default=float)
    print(f"{len(runs)} runs -> {a.root}/summary.csv")
    print(write_md(crit, pathlib.Path(a.root) / "criteria.md"))


if __name__ == "__main__":
    main()
