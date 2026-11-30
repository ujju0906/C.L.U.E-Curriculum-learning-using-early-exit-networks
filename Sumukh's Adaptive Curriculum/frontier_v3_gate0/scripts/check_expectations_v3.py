"""Apply the pre-registered v3 rules (EXPECTATIONS_v3_frontier.md) to summary.csv and the J_shuffled p dumps.

Usage:
  python scripts/check_expectations_v3.py --root results/frontier_v3            # full gate
  python scripts/check_expectations_v3.py --root results/smoke --allow-incomplete  # pipeline check only
Writes <root>/verdict_v3.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cifar10_early_exit.analysis import (MIN_EFFECT, beats, h0_from_dumps, load_summary, lowers_family,  # noqa: E402
                                         paired, values)

ACC = [f"acc_exit{k}" for k in range(1, 5)]
NA = "INSUFFICIENT_DATA"


def mean_of(table, arm, key):
    v = values(table, arm, key)
    return float(np.mean(list(v.values()))) if v else None


def guard(fn, allow):
    try:
        return fn()
    except (ValueError, KeyError, FileNotFoundError, TypeError, IndexError) as e:
        if allow:
            return {"verdict": NA, "error": f"{type(e).__name__}: {e}"}
        raise


def rule_S1(t):
    m = [mean_of(t, "J_shuffled", k) for k in ACC]
    if any(v is None for v in m):
        raise KeyError("J_shuffled missing")
    in_range = 0.70 <= m[3] <= 0.78
    mono = all(m[k + 1] >= m[k] - 0.003 for k in range(3))
    return {"mean_acc_per_exit": m, "final_in_[0.70,0.78]": in_range, "non_decreasing_within_0.003": mono,
            "verdict": "PASS" if in_range and mono else "FAIL"}


def rule_S2(t):
    m = mean_of(t, "F0_backbone", "acc_exit4")
    if m is None:
        raise KeyError("F0_backbone missing")
    return {"mean_final_acc": m, "verdict": "PASS" if 0.70 <= m <= 0.80 else "FAIL"}


def rule_H0(root, t):
    seeds = sorted(values(t, "J_shuffled", "auc"))
    if not seeds:
        raise KeyError("J_shuffled missing")
    h = h0_from_dumps({s: Path(root) / "J_shuffled" / f"s{s}" for s in seeds})
    rho = h["mean"]["rho_14"]
    h["value_rho_14"] = rho
    h["verdict"] = "PASS" if rho <= 0.20 else ("KILL" if rho >= 0.50 else "AMBIGUOUS")
    return h


def per_exit_family(t, a, b, exits):
    fam = [dict(paired(values(t, a, ACC[k]), values(t, b, ACC[k])), exit=k + 1) for k in exits]
    return lowers_family(fam)


def rule_H1a(t):
    fam = per_exit_family(t, "J_global_f25", "J_shuffled", range(4))
    return {"comparison": "J_global_f25 vs J_shuffled, exits 1-4, Holm over 4", "per_exit": fam,
            "verdict": "PASS" if any(r["lowers"] for r in fam) else "FAIL"}


def rule_H1b(t, s2):
    fam = per_exit_family(t, "F_global_f25", "F_shuffled", range(3))
    v = "PASS" if not any(r["lowers"] for r in fam) else "FAIL"
    out = {"comparison": "F_global_f25 vs F_shuffled, exits 1-3, Holm over 3", "per_exit": fam, "verdict": v,
           "note": "absence test: weak alone, read with H1a"}
    if s2.get("verdict") != "PASS":
        out["verdict_raw"] = v
        out["verdict"] = "NOT_INTERPRETED (S2 not PASS)"
    return out


def auc_cmp(t, a, b):
    r = paired(values(t, a, "auc"), values(t, b, "auc"))
    r["beats"] = beats(r)
    r["comparison"] = f"{a} vs {b} (anytime AUC)"
    return r


def rule_H2a(t):
    r1, r2 = auc_cmp(t, "J_exit_f25", "J_shuffled"), auc_cmp(t, "J_exit_f25", "J_global_f25")
    return {"vs_J_shuffled": r1, "vs_J_global_f25": r2, "verdict": "PASS" if r1["beats"] and r2["beats"] else "FAIL"}


def rule_H2b(t):
    r = auc_cmp(t, "J_exit_f25", "J_routing_f25")
    return {"vs_J_routing_f25": r, "verdict": "PASS" if r["beats"] else "FAIL",
            "note": "routing arm is a simple surrogate baseline, not a reproduction of CGT or L2W"}


def rule_H3(t):
    per = []
    for k in range(4):
        r = paired(values(t, "J_exit_f25", ACC[k]), values(t, "J_shuffled", ACC[k]))
        per.append({"exit": k + 1, "mean_d": r["mean_d"], "pooled_sd": r["pooled_sd"], "ci95": r["ci95"],
                    "more_than_0.3pt_below": r["mean_d"] < -MIN_EFFECT})
    return {"per_exit": per, "verdict": "FAIL" if any(x["more_than_0.3pt_below"] for x in per) else "PASS"}


def rule_H4(t):
    def worst(arm):
        return min(paired(values(t, arm, ACC[k]), values(t, "J_shuffled", ACC[k]))["mean_d"] for k in range(4))

    def gain(arm):
        return paired(values(t, arm, "auc"), values(t, "J_shuffled", "auc"))["mean_d"]

    w25, w50 = worst("J_global_f25"), worst("J_global_f50")
    g25, g50 = gain("J_exit_f25"), gain("J_exit_f50")
    ess = {arm: [mean_of(t, arm, f"ess_exit{k}") if all(r[f"ess_exit{k}"] is not None for r in t[arm].values()) else None
                 for k in range(1, 5)] for arm in t}
    return {"i_worst_mean_delta_global": {"f25": w25, "f50": w50, "f25_more_negative": w25 < w50},
            "ii_auc_gain_exit": {"f25": g25, "f50": g50, "f25_larger": g25 > g50},
            "mean_weight_ess_per_arm_exit": ess, "v2_reference_sampler_ess_over_N": {"v2_floor_0.5": 0.91, "v2_floor_0.0": 0.71},
            "verdict": "REPORT_ONLY (secondary, no decision weight)"}


def decision(v):
    s1, h0 = v["S1"]["verdict"], v["H0"]["verdict"]
    h1a, h2a, h2b, h3 = (v[k]["verdict"] for k in ("H1a", "H2a", "H2b", "H3"))
    if s1 != "PASS":
        return "S1 not PASS: stop, debug, do not interpret."
    if h0 == "KILL":
        return "H0 KILL: frontier-conflict hypothesis rejected; report and stop."
    if h0 == "AMBIGUOUS":
        return "H0 AMBIGUOUS: report all rules; no scale-up decision; discuss with the user."
    if h0 == "PASS" and h2a == "PASS" and h3 == "PASS":
        s = "H0 PASS + H2a PASS + H3 PASS: GO to scale-up of the method."
        if h2b != "PASS":
            s += (" H2b FAIL: no claim of improvement over routing-based weighting; scale-up must include faithful "
                  "CGT and L2W reproductions before any such claim.")
        return s
    if h0 == "PASS" and h1a == "PASS" and h2a == "FAIL":
        return "H0 PASS + H1a PASS + H2a FAIL: mechanism result only (report H1b alongside); no method scale-up."
    return "Other combination: report rule by rule; no reinterpretation."


def check(root, table, allow=False, skip_h0=False):
    v = {"accuracy_units": "fraction in [0,1]; 0.3 pt = 0.003", "root": str(root)}
    v["S1"] = guard(lambda: rule_S1(table), allow)
    v["S2"] = guard(lambda: rule_S2(table), allow)
    v["H0"] = {"verdict": "SKIPPED"} if skip_h0 else guard(lambda: rule_H0(root, table), allow)
    v["H1a"] = guard(lambda: rule_H1a(table), allow)
    v["H1b"] = guard(lambda: rule_H1b(table, v["S2"]), allow)
    v["H2a"] = guard(lambda: rule_H2a(table), allow)
    v["H2b"] = guard(lambda: rule_H2b(table), allow)
    v["H3"] = guard(lambda: rule_H3(table), allow)
    v["H4"] = guard(lambda: rule_H4(table), allow)
    v["decision"] = decision(v)
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/frontier_v3")
    ap.add_argument("--summary", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--allow-incomplete", action="store_true", help="pipeline checks only (smoke)")
    ap.add_argument("--skip-h0", action="store_true")
    a = ap.parse_args()
    root = Path(a.root)
    table = load_summary(a.summary or root / "summary.csv")
    v = check(root, table, allow=a.allow_incomplete, skip_h0=a.skip_h0)
    out = Path(a.out or root / "verdict_v3.json")
    out.write_text(json.dumps(v, indent=1, default=float) + "\n")
    print(f"wrote {out}")
    for k in ("S1", "S2", "H0", "H1a", "H1b", "H2a", "H2b", "H3", "H4"):
        print(f"  {k}: {v[k]['verdict']}")
    print("DECISION:", v["decision"])


if __name__ == "__main__":
    main()
