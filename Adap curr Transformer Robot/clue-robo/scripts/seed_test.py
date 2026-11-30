"""Pre-registered 10-seed test on Square (EXPECTATIONS.md, Phase 3b/4b): adaptive_f05 vs shuffled.

Pools seeds 0-2 from results/main with seeds 3-9 from results/square_seeds. For each tau_test in (primary 0,
secondary 0.1): per-seed paired difference, two-sided paired t-test over seeds, paired bootstrap over seeds and
rollouts (same reset seeds in both arms), and Holm correction across the two tests. Significant = Holm-adjusted
p < 0.05 AND bootstrap CI excludes 0. Strong win B additionally needs the bootstrap CI lower bound >= +5 pt.

    python scripts/seed_test.py [--out results/square_seeds/seed_test.json]
"""
import argparse
import json
import pathlib
import sys

import numpy as np
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cluerobo.analysis import paired_bootstrap  # noqa: E402

SOURCES = [("results/main", range(0, 3)), ("results/square_seeds", range(3, 10))]
TESTS = [("primary", "tau_0"), ("secondary", "tau_0.1")]


def load(arm, cond):
    rows, blocks, seeds = [], [], []
    for root, rng in SOURCES:
        for s in rng:
            p = ROOT / root / "square" / arm / f"s{s}" / "eval.json"
            if not p.exists():
                continue
            c = json.load(open(p))["conditions"][cond]
            rows.append(np.asarray(c["success"], float))
            blocks.append(c["mean_blocks"])
            seeds.append(s)
    return seeds, np.stack(rows), np.asarray(blocks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/square_seeds/seed_test.json")
    a = ap.parse_args()
    res = {}
    for name, cond in TESTS:
        sa, A, ba = load("adaptive_f05", cond)
        sb, B, bb = load("shuffled", cond)
        common = sorted(set(sa) & set(sb))
        A = A[[sa.index(s) for s in common]]
        B = B[[sb.index(s) for s in common]]
        d = (A.mean(1) - B.mean(1)) * 100
        t = stats.ttest_rel(A.mean(1), B.mean(1))
        h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        bs = paired_bootstrap(A, B)
        res[name] = {"cond": cond, "seeds": common, "n": len(common),
                     "adaptive_f05_mean": float(A.mean() * 100), "shuffled_mean": float(B.mean() * 100),
                     "shuffled_sd_over_seeds": float(B.mean(1).std(ddof=1) * 100),
                     "adaptive_f05_sd_over_seeds": float(A.mean(1).std(ddof=1) * 100),
                     "per_seed_diff": [round(float(x), 1) for x in d], "mean_diff": float(d.mean()),
                     "t_ci": [float(d.mean() - h), float(d.mean() + h)], "t_p": float(t.pvalue),
                     "boot_ci": [x * 100 for x in bs["ci"]], "boot_p": bs["p"],
                     "blocks": {"adaptive_f05": float(ba.mean()), "shuffled": float(bb.mean())}}
    # Holm over the two t-tests
    order = sorted(res, key=lambda k: res[k]["t_p"])
    m = len(order)
    running = 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * res[k]["t_p"]))
        res[k]["holm_p"] = running
    for k, r in res.items():
        r["significant"] = bool(r["holm_p"] < 0.05 and (r["boot_ci"][0] > 0 or r["boot_ci"][1] < 0))
    res["primary"]["strong_win_B"] = bool(res["primary"]["boot_ci"][0] >= 5)
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    for k in ("primary", "secondary"):
        r = res[k]
        print(f"{k:9s} {r['cond']:8s} n={r['n']}  f05 {r['adaptive_f05_mean']:.1f} (sd {r['adaptive_f05_sd_over_seeds']:.1f})"
              f"  shuffled {r['shuffled_mean']:.1f} (sd {r['shuffled_sd_over_seeds']:.1f})  d {r['mean_diff']:+.1f} pt"
              f"  t-CI [{r['t_ci'][0]:+.1f}, {r['t_ci'][1]:+.1f}] p={r['t_p']:.3f} holm={r['holm_p']:.3f}"
              f"  boot-CI [{r['boot_ci'][0]:+.1f}, {r['boot_ci'][1]:+.1f}]  significant={r['significant']}")
        print(f"          per-seed d: {r['per_seed_diff']}  blocks f05 {r['blocks']['adaptive_f05']:.2f} vs "
              f"shuffled {r['blocks']['shuffled']:.2f}")
    print("strong win B (primary boot-CI lower >= +5):", res["primary"]["strong_win_B"])


if __name__ == "__main__":
    main()
