"""Check every expectation in clue_v3/PREREGISTRATION.md against the Phase 0/1 outputs; prints PASS/FAIL/REPORT.

    python -m clue_v3.analysis.check_prereg --root results/clue_v3
"""
import argparse
import csv
import json
import pathlib

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/clue_v3")
    ap.add_argument("--slurm-elapsed-min", type=float, default=None)
    a = ap.parse_args()
    root = pathlib.Path(a.root)
    p0 = json.load(open(root / "phase0/phase0.json"))
    rep = list(csv.DictReader(open(root / "phase0/reproduction.csv")))
    summ = list(csv.DictReader(open(root / "phase1/summary.csv")))
    ref = [r for r in summ if r["budget"] == "e40" and r["arm"] == "shuffled"]
    p1 = [json.load(open(root / f"phase1/e40/shuffled/s{r['seed']}/phase1.json")) for r in ref]
    metas = [json.load(open(p)) for p in sorted((root / "cache").glob("*/*/s*/meta.json"))]
    f = lambda k: np.array([float(r[k]) if r[k] != "" else np.nan for r in ref])  # noqa: E731
    out = []

    def add(i, ok, msg):
        out.append((i, "PASS" if ok is True else "FAIL" if ok is False else "REPORT", msg))

    add("A1", len(metas) == 24 and all(m["splits"]["val"]["n_classes"] == 100 for m in metas),
        f"{len(metas)} runs cached, 4 exits x 100 classes asserted")
    add("A2", p0["macs_monotone"] and p0["all_cum_macs_match_v2"], "C1<C2<C3<C4, equal to v2 meta")
    b = max(x for x in (p0["max_test_bf16_maxdiff"], p0["max_val_bf16_maxdiff"]) if x is not None)
    add("A3", b <= 0.001, f"max bf16 replay |Δ| = {100 * b:.3f} pp (sweep max {100 * max(p0['max_test_bf16_sweep_maxdiff'], p0['max_val_bf16_sweep_maxdiff']):.3f} pp)")
    fp = max(p0["max_test_fp32_maxdiff"], p0["max_val_fp32_maxdiff"])
    add("A4", fp <= 0.003, f"max fp32 vs historical |Δ| = {100 * fp:.3f} pp")
    add("A5", p0["max_determinism_max_abs_logit_diff"] == 0.0 and p0["all_backbones_unchanged"],
        f"determinism max diff {p0['max_determinism_max_abs_logit_diff']}, backbone unchanged {p0['all_backbones_unchanged']}")
    add("A6", p0["split"]["cache_matches_expected"] and p0["split"]["disjoint"], json.dumps(p0["split"]["val_hashes_seen"]))
    add("A7", p0["effect_sizes_match_historical"], f"{p0['n_effect_rows']} rows; CIs excluding 0: Welch "
        f"{p0['n_welch_ci_excluding_zero']}, paired {p0['n_paired_ci_excluding_zero']}")
    add("B1", None, f"union acc {f('union_acc').round(4).tolist()} vs final {f('full_depth_acc').round(4).tolist()} (pred 0.77–0.84)")
    add("B2", None, f"all-wrong {f('all_wrong').round(4).tolist()} (pred ≈0.20)")
    add("B3", None, f"rescued {f('rescued').round(4).tolist()} (pred ≈0.30)")
    add("B4", None, f"overthinking {f('overthinking').round(4).tolist()}, early-correct-final-wrong "
        f"{f('early_correct_final_wrong').round(4).tolist()} (pred 0.10–0.15 / ≈0.07)")
    sav, pp = f("oracle_rel_saving_pct"), f("oracle_minus_baseline_acc_pp_at_same_cost")
    add("B5", bool(sav.mean() >= 5 or pp.mean() >= 1), f"oracle saving {sav.round(1).tolist()}% (mean {sav.mean():.1f}), "
        f"acc gain at baseline cost {pp.round(2).tolist()} pp")
    add("B6", None, f"agree-oracle saving {f('agree_oracle_rel_saving_pct').round(1).tolist()}% (pred 20–40)")
    g, pe = f("cost_global"), f("cost_per_exit")
    add("B7", bool((pe <= g + 1e-9).all() and ((g - pe) / g * 100).max() <= 5),
        f"cost@target global {g.round(3).tolist()} per-exit {pe.round(3).tolist()} global_T {f('cost_global_T').round(3).tolist()}")
    xa, xc = f("xfit_per_exit_acc"), f("xfit_per_exit_cost")
    xd = f("xfit_per_exit_drop_pp")
    add("B8", bool((xc <= pe + 0.05).all() and (xd >= -1.5).all()),
        f"cross-fit per-exit: acc − full-depth {xd.round(2).tolist()} pp (in-sample −1.0), cost {xc.round(3).tolist()} "
        f"vs in-sample {pe.round(3).tolist()}; global {f('xfit_global_drop_pp').round(2).tolist()} pp @ "
        f"{f('xfit_global_cost').round(3).tolist()}")
    au = f("auroc_conf_exit1")
    add("B9", bool(((au >= 0.80) & (au <= 0.88)).all()), f"AUROC(conf1, correct1) {au.round(3).tolist()}")
    ar = f("auroc_rescuable_exit1")
    add("B10", bool(((ar >= 0.45) & (ar <= 0.60)).all()), f"AUROC rescuable vs hopeless (−conf1) {ar.round(3).tolist()}")
    tr = [json.loads(r["train_fp32_exit_acc"]) for r in rep if r["budget"] == "e40" and r["arm"] == "shuffled"]
    add("B11", all(t[2] >= 0.97 and t[3] >= 0.97 for t in tr), f"train per-exit acc (eval tf) {tr}")
    if a.slurm_elapsed_min is not None:
        add("L1", a.slurm_elapsed_min <= 30, f"elapsed {a.slurm_elapsed_min:.1f} min")
    gb = json.load(open(root / "phase1/gate_b.json"))
    for i, s, m in out:
        print(f"{i:4s} {s:6s} {m}")
    print(f"\nGate B: {gb['decision']}")


if __name__ == "__main__":
    main()
