"""Phase 1: oracle and failure analysis on cached VALIDATION outputs (no retraining), plus the Gate B summary.

    python -m clue_v3.analysis.phase1 --cache results/clue_v3/cache --out results/clue_v3/phase1

Per run -> <out>/<budget>/<arm>/s<seed>/{phase1.json, frontier_*.csv, classwise.csv}; aggregate -> <out>/summary.csv,
<out>/gate_b.json. The test split is refused (decisions use validation only; the test set was already viewed in v2).

Target accuracy (frozen per run before looking at any learned gate): val final-exit accuracy minus `--target-drop`.
Baselines are compared in-sample on the full validation split (as is the oracle); cross-fitted 2-fold numbers
(select on one half, report on the other) are given as an honesty check for the tuned baselines.
"""
import argparse
import csv
import json
import pathlib

import numpy as np

from clue_v3.analysis import oracle as O
from clue_v3.common import meta, write_json
from clue_v3.evaluation import metrics as Mx
from clue_v3.evaluation import routing as R

LAMBDAS = np.concatenate([[0.0], np.logspace(-2, 1.5, 140)])
GRID = np.concatenate([np.linspace(0.2, 0.9, 15), [0.925, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999, 1.01]])
BUDGETS = [0.40, 0.50, 0.60, 0.70, 0.80]


def load(path):
    z = np.load(path)
    d = {k: z[k] for k in z.files}
    d["C"] = d["cum_macs"].astype(float) / float(d["plain_macs"])
    return d


def write_csv(rows, path):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def family_points(d, idx, T=None):
    """Evaluate every policy of the three baseline families on the samples `idx`. Returns {family: (acc, cost, params)}"""
    corr, C = d["correct"][idx], d["C"]
    conf = d["conf"][idx] if T is None else R.conf_with_temperature(d["logits"][idx], T)
    g = R.global_sweep(conf, corr, C)
    thr, acc, cost = R.per_exit_grid(conf, corr, C, GRID)
    return {"global": (np.array([r["acc"] for r in g]), np.array([r["cost"] for r in g]),
                       np.array([r["theta"] for r in g])),
            "per_exit": (acc, cost, thr)}


def eval_fixed_policies(d, idx, conf_all, fam, params):
    corr, C = d["correct"][idx], d["C"]
    conf = conf_all[idx]
    if fam == "global":
        rs = [R.evaluate_route(R.route_by_conf(conf, [t, t, t]), corr, C) for t in params]
    else:
        rs = [R.evaluate_route(R.route_by_conf(conf, t), corr, C) for t in params]
    return np.array([r["acc"] for r in rs]), np.array([r["cost"] for r in rs])


def crossfit(d, target_drop, seed=0):
    """2-fold: tune each family (and the temperature) on fold A, report on fold B; average both directions.
    The target on fold A is fold A's own full-depth accuracy - target_drop (a 2.5k half can sit > 1 pp below the full
    split, in which case no policy would reach the full-split target; fixed 2026-11-29 after 53/72 cells came out empty).
    Reported: fold-B accuracy minus fold-B full-depth accuracy, and fold-B cost."""
    N = len(d["label"])
    perm = np.random.default_rng(seed).permutation(N)
    folds = [np.sort(perm[: N // 2]), np.sort(perm[N // 2:])]
    out = {}
    for fam in ("global", "per_exit", "global_T"):
        res = []
        for a, b in ((0, 1), (1, 0)):
            A, B = folds[a], folds[b]
            if fam == "global_T":
                T = R.fit_temperature(d["logits"][A], d["label"][A])
                pts = family_points(d, A, T)["global"]
                conf_all = R.conf_with_temperature(d["logits"], T)
                accB, costB = eval_fixed_policies(d, B, conf_all, "global", pts[2])
            else:
                pts = family_points(d, A)[fam]
                accB, costB = eval_fixed_policies(d, B, d["conf"], fam, pts[2])
            tA = d["correct"][A, 3].mean() - target_drop
            s = R.crossfit_select(pts[0], pts[1], accB, costB, tA)
            if s is not None:
                s["acc_minus_full_B"] = s["acc"] - d["correct"][B, 3].mean()
            res.append(s)
        if all(r is not None for r in res):
            out[fam] = {"acc": float(np.mean([r["acc"] for r in res])), "cost": float(np.mean([r["cost"] for r in res])),
                        "acc_minus_full_pp": float(100 * np.mean([r["acc_minus_full_B"] for r in res]))}
        else:
            out[fam] = None
    return out


def analyse(d, target_drop):
    corr, C, N = d["correct"], d["C"], len(d["label"])
    full_acc = float(corr[:, 3].mean())
    target = full_acc - target_drop
    res = {"n": N, "C_norm": C.tolist(), "cum_macs": d["cum_macs"].tolist(), "plain_macs": int(d["plain_macs"]),
           "full_depth_acc": full_acc, "target_acc": target, "target_drop": target_drop,
           "taxonomy": Mx.taxonomy(corr)}
    ds, cls = Mx.depth_signal_comparison(d["pred"], corr, d["ce"], d["label"].astype(int), d["logits"].shape[-1])
    res["depth_signals"] = ds
    res["calibration"] = Mx.calibration_and_separability(d["logits"], d["label"], corr, d["conf"], d["entropy"],
                                                          d["margin"])
    # ---- frontiers ----
    o_acc, o_cost = O.oracle_budget_frontier(corr, C)
    lam = O.oracle_sweep(corr, C, LAMBDAS)
    k_ag, ag_cost = O.agree_oracle(d["pred"], C)
    fam = family_points(d, np.arange(N))
    T = R.fit_temperature(d["logits"], d["label"])
    famT = family_points(d, np.arange(N), T)["global"]
    fams = {"global": fam["global"], "global_T": famT, "per_exit": fam["per_exit"]}
    res["temperature_in_sample"] = T.tolist()
    res["oracle"] = {"cheapest_correct": {"acc": lam[0]["acc"], "cost": lam[0]["cost"], "exit_hist": lam[0]["exit_hist"]},
                     "union_acc": float(corr.any(1).mean()),
                     "agree_oracle": {"acc": full_acc, "cost": ag_cost,
                                      "exit_hist": np.bincount(k_ag, minlength=4).tolist()}}
    # ---- matched-accuracy comparison at the frozen target ----
    at = {"oracle": O_min_cost(o_acc, o_cost, target), "agree_oracle": ag_cost}
    for name, (a, c, p) in fams.items():
        cmin, i = R.min_cost_at_acc(a, c, target)
        at[name] = cmin
        if name == "global" and i is not None:
            h = R.evaluate_route(R.route_by_conf(d["conf"], [p[i]] * 3), corr, C)
            res["global_at_target"] = {"theta": float(p[i]), **h,
                                       "random_matched_acc": R.random_matched(corr, h["exit_hist"])}
    best_name = min((n for n in fams if at[n] is not None), key=lambda n: at[n], default=None)
    res["at_target"] = {"min_cost": at, "best_baseline": best_name}
    if best_name is not None:
        cb = at[best_name]
        res["at_target"]["oracle_rel_saving_pct"] = 100 * (cb - at["oracle"]) / cb
        res["at_target"]["agree_oracle_rel_saving_pct"] = 100 * (cb - ag_cost) / cb
        oa, _ = R.max_acc_at_cost(o_acc, o_cost, cb)
        res["at_target"]["oracle_acc_gain_pp_at_baseline_cost"] = 100 * (oa - target) if oa is not None else None
        # oracle vs baseline at the baseline's own accuracy at that cost (baseline acc >= target there)
        ba, _ = R.max_acc_at_cost(fams[best_name][0], fams[best_name][1], cb)
        res["at_target"]["baseline_acc_at_its_cost"] = ba
        res["at_target"]["oracle_minus_baseline_acc_pp_at_same_cost"] = 100 * (oa - ba) if oa is not None else None
    # ---- matched compute ----
    mb = {}
    for B in BUDGETS:
        row = {"oracle": R.max_acc_at_cost(o_acc, o_cost, B)[0]}
        for name, (a, c, _) in fams.items():
            row[name] = R.max_acc_at_cost(a, c, B)[0]
        mb[f"{B:.2f}"] = row
    res["at_budget_acc"] = mb
    res["crossfit_2fold"] = crossfit(d, target_drop)
    # frontier tables (Pareto points only, plus the whole oracle frontier subsampled)
    sub = np.unique(np.linspace(0, len(o_acc) - 1, 400).astype(int))
    tables = {"oracle_budget": [{"acc": float(o_acc[i]), "cost": float(o_cost[i])} for i in sub],
              "oracle_lambda": [{k: v for k, v in r.items() if k != "exit_hist"} for r in lam]}
    for name, (a, c, p) in fams.items():
        idx = R.pareto(a, c)
        tables[name] = [{"acc": float(a[i]), "cost": float(c[i]),
                         "param": json.dumps(np.atleast_1d(p[i]).round(4).tolist())} for i in idx]
    return res, tables, cls


def O_min_cost(acc, cost, target):
    c, _ = R.min_cost_at_acc(acc, cost, target)
    return c


def gate_b(rows, ref_budget="e40", ref_arm="shuffled", min_saving=5.0, min_pp=1.0):
    ref = [r for r in rows if r["budget"] == ref_budget and r["arm"] == ref_arm]
    if not ref:
        return {"status": "no reference runs"}
    sav = np.array([r["oracle_rel_saving_pct"] for r in ref], dtype=float)
    pp = np.array([r["oracle_minus_baseline_acc_pp_at_same_cost"] for r in ref], dtype=float)
    agree = np.array([r["agree_oracle_rel_saving_pct"] for r in ref], dtype=float)
    negligible = bool(np.nanmean(sav) < min_saving and np.nanmean(pp) < min_pp)
    return {"reference": f"{ref_budget}/{ref_arm}", "seeds": [r["seed"] for r in ref],
            "rule": f"negligible if mean oracle saving < {min_saving}% AND mean acc gain < {min_pp} pp",
            "oracle_rel_saving_pct": sav.tolist(), "oracle_rel_saving_pct_mean": float(np.nanmean(sav)),
            "oracle_acc_gain_pp_same_cost": pp.tolist(), "oracle_acc_gain_pp_mean": float(np.nanmean(pp)),
            "agree_oracle_rel_saving_pct": agree.tolist(), "agree_oracle_rel_saving_pct_mean": float(np.nanmean(agree)),
            "target_acc": [r["target_acc"] for r in ref], "negligible": negligible,
            "decision": "reconsider learned routing" if negligible else "headroom exists: proceed to Phase 2 "
                        "(upper bound only; not proof a gate can realise it)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="results/clue_v3/cache")
    ap.add_argument("--out", default="results/clue_v3/phase1")
    ap.add_argument("--split", default="val")
    ap.add_argument("--target-drop", type=float, default=0.01)
    a = ap.parse_args()
    if a.split == "test":
        raise SystemExit("Phase 1 decisions use validation only; refusing --split test.")
    out = pathlib.Path(a.out)
    rows = []
    for f in sorted(pathlib.Path(a.cache).glob(f"*/*/s*/{a.split}.npz")):
        budget, arm, seed = f.parts[-4], f.parts[-3], int(f.parts[-2][1:])
        d = load(f)
        res, tables, cls = analyse(d, a.target_drop)
        od = out / budget / arm / f"s{seed}"
        od.mkdir(parents=True, exist_ok=True)
        res.update({"budget": budget, "arm": arm, "seed": seed, "split": a.split, "meta": meta()})
        write_json(res, od / "phase1.json")
        for name, t in tables.items():
            write_csv(t, od / f"frontier_{name}.csv")
        write_csv(cls, od / "classwise.csv")
        at, tx, cf = res["at_target"], res["taxonomy"], res["crossfit_2fold"]
        row = {"budget": budget, "arm": arm, "seed": seed, "n": res["n"], "full_depth_acc": res["full_depth_acc"],
               "target_acc": res["target_acc"], **{f"acc_exit{k + 1}": float(d["correct"][:, k].mean()) for k in range(4)},
               "union_acc": res["oracle"]["union_acc"], "all_wrong": tx["all_exits_wrong"],
               "rescued": tx["rescued_exit1_wrong_later_correct"], "overthinking": tx["overthinking_any"],
               "early_correct_final_wrong": tx["early_correct_final_wrong"],
               "cost_oracle": at["min_cost"]["oracle"], "cost_agree_oracle": at["min_cost"]["agree_oracle"],
               "cost_global": at["min_cost"]["global"], "cost_global_T": at["min_cost"]["global_T"],
               "cost_per_exit": at["min_cost"]["per_exit"], "best_baseline": at["best_baseline"],
               "oracle_rel_saving_pct": at.get("oracle_rel_saving_pct"),
               "agree_oracle_rel_saving_pct": at.get("agree_oracle_rel_saving_pct"),
               "oracle_minus_baseline_acc_pp_at_same_cost": at.get("oracle_minus_baseline_acc_pp_at_same_cost"),
               "xfit_global_acc": (cf["global"] or {}).get("acc"), "xfit_global_cost": (cf["global"] or {}).get("cost"),
               "xfit_per_exit_acc": (cf["per_exit"] or {}).get("acc"),
               "xfit_per_exit_cost": (cf["per_exit"] or {}).get("cost"),
               "xfit_global_T_acc": (cf["global_T"] or {}).get("acc"),
               "xfit_global_T_cost": (cf["global_T"] or {}).get("cost"),
               **{f"xfit_{k}_drop_pp": (cf[k] or {}).get("acc_minus_full_pp") for k in ("global", "per_exit", "global_T")},
               "auroc_conf_exit1": res["calibration"]["exit1"]["auroc_conf"],
               "auroc_rescuable_exit1": res["calibration"]["exit1_wrong_rescuable_vs_hopeless_auroc_low_conf"],
               "strict_vs_earliest_disagree": res["depth_signals"]["strict_vs_earliest_correct_disagree"]}
        rows.append(row)
        print(f"{budget}/{arm}/s{seed}: full {row['full_depth_acc']:.4f} target {row['target_acc']:.4f} | cost@target "
              f"oracle {row['cost_oracle']:.3f} agree {row['cost_agree_oracle']:.3f} global {row['cost_global']} "
              f"perexit {row['cost_per_exit']} | saving {row['oracle_rel_saving_pct']}", flush=True)
    write_csv(rows, out / "summary.csv")
    gb = gate_b(rows)
    write_json(gb, out / "gate_b.json")
    print(json.dumps(gb, indent=1))


if __name__ == "__main__":
    main()
