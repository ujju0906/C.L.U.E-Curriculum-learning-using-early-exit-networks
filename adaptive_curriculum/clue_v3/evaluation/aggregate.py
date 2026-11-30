"""Aggregate eval.json files of gate runs into summary.csv + paired comparisons (paired by backbone seed; gate-init
seeds within a backbone are averaged first, because images and gate seeds are not independent training runs).

    python -m clue_v3.evaluation.aggregate --root results/clue_v3/frozen_pilot/F2 --ref A
"""
import argparse
import csv
import json
import math
import pathlib

import numpy as np
from scipy import stats

KEYS = ["gate_cost", "conf_cost", "oracle_cost", "rel_saving_vs_conf_pct", "gate_area", "conf_area",
        "acc_tau05", "cost_tau05", "exit1_frac_tau05", "premature_tau05", "rescue_recall_tau05", "routed_ece15"]


def flatten(ev):
    g, b = ev["gate"], ev["baseline_conf"]
    t = ev["gate_tau05"]
    return {"arm": ev["arm"], "backbone_seed": ev.get("backbone_seed", ev["seed"]), "gate_seed": ev.get("gate_seed", 0),
            "gate_cost": g["cost_at_target"], "conf_cost": b["cost_at_target"], "oracle_cost": ev.get("oracle_cost_at_target"),
            "rel_saving_vs_conf_pct": ev.get("rel_saving_vs_conf_pct"), "gate_area": g.get("area_0.30_1.00"),
            "conf_area": b.get("area_0.30_1.00"), "acc_tau05": t["acc"], "cost_tau05": t["cost"],
            "exit1_frac_tau05": t["exit_frac"][0], "premature_tau05": t["premature_stop_rate"],
            "rescue_recall_tau05": t["rescue_recall"], "routed_ece15": ev.get("routed_ece15_tau05"),
            "lam_max": ev.get("lam_max"), "schedule": ev.get("schedule"), "curriculum": ev.get("curriculum")}


def paired_ci(dd):
    dd = np.asarray(dd, float)
    n = len(dd)
    if n < 2:
        return float(dd.mean()), None, None, None
    se = dd.std(ddof=1) / math.sqrt(n)
    t = stats.t.ppf(0.975, n - 1)
    p = float(stats.ttest_1samp(dd, 0).pvalue) if se > 0 else float("nan")
    return float(dd.mean()), float(dd.mean() - t * se), float(dd.mean() + t * se), p


def per_backbone(rows, arm, key):
    out = {}
    for r in rows:
        if r["arm"] == arm and r[key] is not None:
            out.setdefault(r["backbone_seed"], []).append(r[key])
    return {s: float(np.mean(v)) for s, v in out.items()}


def aggregate(root, ref="A"):
    root = pathlib.Path(root)
    rows = [flatten(json.load(open(p))) for p in sorted(root.rglob("eval.json"))]
    if not rows:
        return None
    with open(root / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    arms = sorted({r["arm"] for r in rows})
    table, comps = [], []
    for arm in arms:
        rec = {"arm": arm, "n_runs": sum(r["arm"] == arm for r in rows)}
        for k in KEYS:
            pb = per_backbone(rows, arm, k)
            rec[k] = float(np.mean(list(pb.values()))) if pb else None
            rec[k + "_per_backbone"] = json.dumps({s: round(v, 4) for s, v in sorted(pb.items())})
        table.append(rec)
        # paired vs reference arm and vs the confidence baseline (same backbone, same V images)
        for key, other, label in (("gate_cost", ref, f"cost@target {arm} - {ref}"),
                                  ("gate_area", ref, f"frontier area {arm} - {ref}")):
            if arm == other:
                continue
            a, b = per_backbone(rows, arm, key), per_backbone(rows, other, key)
            common = sorted(set(a) & set(b))
            if common:
                m, lo, hi, p = paired_ci([a[s] - b[s] for s in common])
                comps.append({"comparison": label, "n_backbones": len(common), "mean": m, "ci_lo": lo, "ci_hi": hi,
                              "p": p, "per_backbone": json.dumps({s: round(a[s] - b[s], 4) for s in common})})
        a, b = per_backbone(rows, arm, "gate_cost"), per_backbone(rows, arm, "conf_cost")
        common = sorted(set(a) & set(b))
        if common:
            m, lo, hi, p = paired_ci([a[s] - b[s] for s in common])
            comps.append({"comparison": f"cost@target {arm} - confidence threshold", "n_backbones": len(common),
                          "mean": m, "ci_lo": lo, "ci_hi": hi, "p": p,
                          "per_backbone": json.dumps({s: round(a[s] - b[s], 4) for s in common})})
    for name, rs in (("arms.csv", table), ("paired.csv", comps)):
        if rs:
            with open(root / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rs[0].keys())); w.writeheader(); w.writerows(rs)
    return table, comps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--ref", default="A")
    a = ap.parse_args()
    table, comps = aggregate(a.root, a.ref)
    for r in table:
        print(f"{r['arm']:28s} n={r['n_runs']:3d} cost@target gate {r['gate_cost']:.4f} conf {r['conf_cost']:.4f} "
              f"area {r['gate_area']:.4f} acc@.5 {r['acc_tau05']:.4f} exit1@.5 {r['exit1_frac_tau05']:.3f}")
    for c in comps:
        print(f"{c['comparison']:45s} {c['mean']:+.4f} [{c['ci_lo']}, {c['ci_hi']}] {c['per_backbone']}")


if __name__ == "__main__":
    main()
