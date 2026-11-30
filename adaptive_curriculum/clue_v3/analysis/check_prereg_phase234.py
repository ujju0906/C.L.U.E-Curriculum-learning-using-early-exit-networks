"""Check every expectation in clue_v3/PREREGISTRATION_phase234.md; prints PASS / FAIL / REPORT per item.

    python -m clue_v3.analysis.check_prereg_phase234 --root results/clue_v3
"""
import argparse
import json
import math
import pathlib

import numpy as np
from scipy import stats

from clue_v3.evaluation import routing as R


def ci(d):
    d = np.asarray(d, float)
    if len(d) < 2:
        return float(d.mean()), None, None
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
    return float(d.mean()), float(d.mean() - h), float(d.mean() + h)


def fmt(m, lo, hi):
    return f"{m:+.4f}" + (f" [{lo:+.4f}, {hi:+.4f}]" if lo is not None else "")


def load_frozen(root, stage, arm, lam):
    """{backbone: mean over gate seeds of eval} for a frozen arm."""
    out = {}
    for p in sorted((root / "frozen_pilot" / stage / f"{arm}_lam{lam}").glob("b*_g*/eval.json")):
        e = json.load(open(p))
        out.setdefault(e["backbone_seed"], []).append(e)
    return out


def mean_key(d, f):
    return {b: float(np.mean([f(e) for e in es])) for b, es in d.items() if all(f(e) is not None for e in es)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/clue_v3")
    a = ap.parse_args()
    root = pathlib.Path(a.root)
    rows = []

    def add(i, verdict, msg):
        rows.append((i, verdict, msg))

    cost = lambda e: e["gate"]["cost_at_target"]  # noqa: E731
    # ---------------- frozen ----------------
    sel = json.load(open(root / "frozen_pilot/lambda_selection.json"))
    lam = sel["lambda_star"]
    add("P1", "REPORT", f"lambda* = {lam}; A mean cost@target by lambda {sel['A_mean_cost_at_target_by_lambda']}")
    F2 = {arm: load_frozen(root, "F2", arm, lam) for arm in ["A", "B", "C", "D", "E", "F", "G", "C_step", "B_ce"]}
    A = mean_key(F2["A"], cost)
    conf = mean_key(F2["A"], lambda e: e["baseline_conf"]["cost_at_target"])
    m, lo, hi = ci([A[b] - conf[b] for b in sorted(A)])
    v = "gate better" if m <= -0.02 else "gate worse" if m >= 0.02 else "tie"
    add("GC1", "PASS" if v == "tie" else "FAIL", f"A − confidence Δcost {fmt(m, lo, hi)} → {v} "
        f"(A {[round(A[b], 3) for b in sorted(A)]}, conf {[round(conf[b], 3) for b in sorted(conf)]})")
    F1 = {arm: mean_key(load_frozen(root, "F1", arm, lam), cost) for arm in ["A", "A_feats", "A_trainsrc", "A_bce", "A_ce", "A_hist"]}
    a1 = F1["A"]
    ok = all(F1["A_feats"][b] > a1[b] for b in a1)
    add("GC2", "PASS" if ok else "FAIL", f"A_feats {[round(F1['A_feats'][b], 3) for b in sorted(a1)]} vs A {[round(a1[b], 3) for b in sorted(a1)]}")
    if F1["A_trainsrc"]:
        d = np.mean([F1["A_trainsrc"][b] - a1[b] for b in a1])
        add("GC3", "PASS" if d > 0.03 else "FAIL", f"A_trainsrc − A mean {d:+.4f} ({[round(F1['A_trainsrc'][b], 3) for b in sorted(a1)]})")
    else:
        add("GC3", "FAIL", "A_trainsrc: no completed runs reached the target")
    d = np.mean([F1["A_bce"][b] - a1[b] for b in a1])
    add("GC4", "PASS" if abs(d) < 0.02 else "FAIL", f"A_bce − A mean {d:+.4f}")
    for k in ("A_ce", "A_hist"):
        add(k, "REPORT", f"{k} − A mean {np.mean([F1[k][b] - a1[b] for b in a1 if b in F1[k]]):+.4f}")

    def frozen_cmp(i, x, y, label):
        X, Y = mean_key(F2[x], cost), mean_key(F2[y], cost)
        common = sorted(set(X) & set(Y))
        m, lo, hi = ci([X[b] - Y[b] for b in common])
        supported = m <= -0.01 and hi is not None and hi < 0
        add(i, "REPORT", f"{label}: Δcost {fmt(m, lo, hi)} per backbone {[round(X[b] - Y[b], 4) for b in common]} → "
            f"{'supported' if supported else 'not supported'} (pred not supported)")
    frozen_cmp("H3a", "B", "A", "B − A (decision curriculum)")
    frozen_cmp("H3b", "B", "E", "B − E (vs permuted)")
    frozen_cmp("H3b'", "B", "F", "B − F (vs conventional difficulty)")
    frozen_cmp("H3c", "G", "A", "G − A (reverse curriculum)")
    frozen_cmp("H2f", "C", "A", "C − A (warmup, frozen)")
    frozen_cmp("H2f'", "C_step", "A", "C_step − A (exposure-matched step)")
    frozen_cmp("H4f", "D", "A", "D − A (combined, frozen)")
    # ---------------- joint ----------------
    jr = root / "joint"
    jsel = json.load(open(jr / "lam_pilot/lambda_selection.json"))
    add("JP", "REPORT", f"joint lambda* = {jsel['lambda_star']}; " + "; ".join(
        f"λ={k}: gate {v['gate_cost']}, conf {v['conf_cost']}, full {v['full_depth_acc']:.4f}, collapse {v['collapse']}, "
        f"exit@τ.5 {[round(x, 2) for x in v['exit_frac_tau05']]}" for k, v in jsel["by_lambda"].items()))
    J = {arm: {int(p.parent.name[1:]): json.load(open(p)) for p in sorted((jr / "pilot" / arm).glob("s*/eval.json"))}
         for arm in "ABCD"}
    seeds = sorted(set.intersection(*[set(J[x]) for x in "ABCD"]))
    import csv
    r0 = {int(r["seed"]): r for r in csv.DictReader(open(root / "phase1/summary.csv"))
          if r["budget"] == "e40" and r["arm"] == "shuffled"}
    dacc = [J["A"][s]["full_depth_acc_V"] - float(r0[s]["full_depth_acc"]) for s in seeds]
    add("J1", "PASS" if all(abs(x) <= 0.015 for x in dacc) else "FAIL",
        f"joint A − R0 full-depth val acc {[round(100 * x, 2) for x in dacc]} pp")
    lam4 = jsel["by_lambda"].get("4.0", jsel["by_lambda"].get(4.0))
    add("J2", "REPORT", f"λ=4 collapse_operational = {lam4['collapse'] if lam4 else None} (pred ~50%)")
    coll = {f"{x}s{s}": J[x][s]["collapse_operational"] for x in "ABCD" for s in seeds}
    add("J3", "PASS" if not any(coll.values()) else "FAIL", f"collapse at λ*: {coll}")
    prem = {x: [J[x][s]["gate_tau05"]["premature_stop_rate"] for s in seeds] for x in "AC"}
    dc = [cost(J["C"][s]) - cost(J["A"][s]) for s in seeds if cost(J["C"][s]) is not None and cost(J["A"][s]) is not None]
    h2 = all(c < a_ for c, a_ in zip(prem["C"], prem["A"])) and (np.mean(dc) <= 0.01 if dc else False)
    add("H2", "REPORT", f"premature@τ.5 C {np.round(prem['C'], 4).tolist()} vs A {np.round(prem['A'], 4).tolist()}; "
        f"C − A Δcost {fmt(*ci(dc)) if dc else 'n/a'} → {'supported' if h2 else 'not supported'} (pred not supported)")

    def jcmp(i, x, y):
        d = [cost(J[x][s]) - cost(J[y][s]) for s in seeds if cost(J[x][s]) is not None and cost(J[y][s]) is not None]
        if not d:
            add(i, "REPORT", f"{x} − {y}: n/a"); return
        m, lo, hi = ci(d)
        add(i, "REPORT", f"{x} − {y} Δcost@target {fmt(m, lo, hi)} per seed {np.round(d, 4).tolist()} → "
            f"{'supported' if (m <= -0.01 and hi is not None and hi < 0) else 'not supported'}")
    jcmp("H1", "D", "A"); jcmp("H3j", "B", "A"); jcmp("H2j", "C", "A")
    inter = [cost(J["D"][s]) - cost(J["B"][s]) - cost(J["C"][s]) + cost(J["A"][s]) for s in seeds
             if all(cost(J[x][s]) is not None for x in "ABCD")]
    add("H4", "REPORT", f"D − B − C + A {fmt(*ci(inter)) if inter else 'n/a'}")
    # joint gate vs its own confidence baseline, and vs R0
    for x in "ABCD":
        d = [cost(J[x][s]) - J[x][s]["baseline_conf"]["cost_at_target"] for s in seeds
             if cost(J[x][s]) is not None and J[x][s]["baseline_conf"]["cost_at_target"] is not None]
        add(f"Gate-{x}", "REPORT", f"joint {x}: gate − own confidence Δcost {fmt(*ci(d)) if d else 'n/a'}")
    r0c = {}
    for s in seeds:
        z = np.load(root / f"cache/e40/shuffled/s{s}/val.npz")
        C = z["cum_macs"].astype(float) / float(z["plain_macs"])
        r0c[s] = R.frontier_summary(z["conf"], z["correct"], C, J["A"][s]["target_V"])["cost_at_target"]
    jc = [J["A"][s]["baseline_conf"]["cost_at_target"] for s in seeds]
    ok = all(c is not None and c < r0c[s] for c, s in zip(jc, seeds))
    add("J4", "PASS" if ok else "FAIL", f"joint A confidence cost@target {np.round([c if c else np.nan for c in jc], 4).tolist()} "
        f"vs R0 {np.round([r0c[s] for s in seeds], 4).tolist()}")
    best = {x: [cost(J[x][s]) for s in seeds] for x in "ABCD"}
    add("vsR0", "REPORT", "joint gate cost@target per seed " + str({x: np.round([c if c else np.nan for c in v], 4).tolist()
                                                                    for x, v in best.items()}) +
        f" vs R0 confidence {np.round([r0c[s] for s in seeds], 4).tolist()}")
    tt = [J[x][s]["train_time_s"] / 60 for x in "ABCD" for s in seeds]
    add("L1", "PASS" if max(tt) <= 12 else "FAIL", f"joint train time {min(tt):.1f}–{max(tt):.1f} min/run")
    lat = jr / "pilot/latency.json"
    if lat.exists():
        for r in json.load(open(lat))["runs"]:
            add("LAT", "REPORT", f"{r['run'].split('pilot/')[-1]}: batch-1 median ms full {r['latency_full_depth']['median_ms']:.2f} "
                f"gate {r.get('latency_gate', {}).get('median_ms', float('nan')):.2f} conf {r.get('latency_conf', {}).get('median_ms', float('nan')):.2f}; "
                f"real vs sim gate acc {r.get('real_gate', {}).get('acc')} vs {r['sim_gate']['acc']}, "
                f"exit agreement {r.get('real_gate', {}).get('exit_agreement_with_sim')}")
    for i, v, msg in rows:
        print(f"{i:7s} {v:6s} {msg}")


if __name__ == "__main__":
    main()
