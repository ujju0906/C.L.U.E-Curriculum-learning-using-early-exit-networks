"""Phase 0 audit: checkpoint reproduction, MAC accounting, split audit, and v2 effect sizes (Welch vs paired).

    python -m clue_v3.analysis.phase0 --roots results/c100/e40 results/c100/e15 --cache results/clue_v3/cache \
        --out results/clue_v3/phase0 [--historical results/c100/report/effect_sizes.csv]

Reads the v2 eval.json files (historical, bf16 on GPU) and the cache meta.json files written by
clue_v3.data.cache_exits. Test numbers here are only the *historical* v2 test numbers being re-derived; no new
decision is taken on test.
"""
import argparse
import csv
import json
import math
import pathlib

import numpy as np
from scipy import stats

from cifar10_early_exit.data import split_indices
from clue_v3.common import find_runs, ids_sha1, meta, write_json

METRICS = [("exit1_acc", "exit 1 acc"), ("exit2_acc", "exit 2 acc"), ("exit3_acc", "exit 3 acc"),
           ("exit4_acc", "exit 4 (final) acc"), ("acc_th0_9", "early-exit acc @θ=0.9")]
COMPARISONS = [(a, ref) for ref in ("shuffled", "uniform_replacement")
               for a in ("adaptive_floor_0.5", "adaptive_floor_0.0")]
GATE_MLP_HIDDEN = 64


def v2_metrics(ev):
    pe = ev["per_exit_acc"]
    th = {round(r["theta"], 4): r for r in ev["sweep"]}
    return {"exit1_acc": pe[0], "exit2_acc": pe[1], "exit3_acc": pe[2], "exit4_acc": pe[3],
            "acc_th0_9": th[0.9]["acc"]}


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a.mean() - b.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    t = stats.t.ppf(0.975, df)
    return d, d - t * se, d + t * se, float(stats.ttest_ind(a, b, equal_var=False).pvalue)


def paired(a, b):
    """Paired by seed (same seed = same init, same split, same data order RNG seed)."""
    dd = np.asarray(a, float) - np.asarray(b, float)
    n = len(dd)
    se = dd.std(ddof=1) / math.sqrt(n)
    t = stats.t.ppf(0.975, n - 1)
    p = float(stats.ttest_rel(a, b).pvalue) if se > 0 else float("nan")
    return dd.mean(), dd.mean() - t * se, dd.mean() + t * se, p, dd.tolist()


def _max(rows, k):
    v = [r[k] for r in rows if r.get(k) is not None]
    return max(v) if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--cache", default="results/clue_v3/cache")
    ap.add_argument("--out", default="results/clue_v3/phase0")
    ap.add_argument("--historical", default="results/c100/report/effect_sizes.csv")
    ap.add_argument("--tol-fp32", type=float, default=0.003, help="max |fp32 - historical| per-exit acc")
    ap.add_argument("--tol-bf16", type=float, default=0.001, help="max |bf16 replay - historical| per-exit acc")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    runs = find_runs(a.roots, marker="eval.json")      # effect sizes need only eval.json
    repro, mac_rows, issues = [], [], []
    val_hashes, train_hashes, metr = set(), set(), {}
    for r in runs:
        ev = json.load(open(r["dir"] / "eval.json"))
        metr[(r["budget"], r["arm"], r["seed"])] = v2_metrics(ev)
        mp = pathlib.Path(a.cache) / r["budget"] / r["arm"] / f"s{r['seed']}" / "meta.json"
        if not mp.exists():
            issues.append(f"missing cache for {r['dir']}"); continue
        m = json.load(open(mp))
        row = {"budget": r["budget"], "arm": r["arm"], "seed": r["seed"], "backbone_unchanged": m["backbone_unchanged"],
               "cum_macs_match_v2": m["cum_macs_match_v2"], "subset": m.get("subset")}
        for split, hist in (("test", ev["per_exit_acc"]), ("val", ev["val"]["per_exit_acc"])):
            s = m["splits"].get(split)
            if s is None:
                continue
            row[f"{split}_hist_exit4"] = hist[3]
            row[f"{split}_fp32_maxdiff"] = max(abs(x - y) for x, y in zip(s["per_exit_acc_fp32"], hist))
            if "repro_bf16" in s:
                row[f"{split}_bf16_maxdiff"] = max(abs(x - y) for x, y in zip(s["repro_bf16"]["per_exit_acc"], hist))
                hs = {round(q["theta"], 4): q["acc"] for q in (ev["sweep"] if split == "test" else ev["val"]["sweep"])}
                row[f"{split}_bf16_sweep_maxdiff"] = max(abs(q["acc"] - hs[round(q["theta"], 4)])
                                                         for q in s["repro_bf16"]["sweep"])
            if split == "val":
                row["determinism_max_abs_logit_diff"] = s.get("determinism_max_abs_logit_diff")
                val_hashes.add(s.get("full_split_ids_sha1"))
        if "train" in m["splits"]:
            train_hashes.add(m["splits"]["train"].get("full_split_ids_sha1"))
            row["train_fp32_exit_acc"] = json.dumps([round(x, 4) for x in m["splits"]["train"]["per_exit_acc_fp32"]])
        if m.get("subset") is None:
            for split in ("test", "val"):
                if row.get(f"{split}_fp32_maxdiff", 0) > a.tol_fp32:
                    issues.append(f"{r['budget']}/{r['arm']}/s{r['seed']} {split} fp32 diff {row[f'{split}_fp32_maxdiff']:.4f}")
                if row.get(f"{split}_bf16_maxdiff", 0) > a.tol_bf16:
                    issues.append(f"{r['budget']}/{r['arm']}/s{r['seed']} {split} bf16 diff {row[f'{split}_bf16_maxdiff']:.4f}")
        if not m["backbone_unchanged"]:
            issues.append(f"backbone changed: {r['dir']}")
        repro.append(row)
        if not mac_rows:
            cum, plain = m["cum_macs"], m["plain_macs"]
            feat = [128, 128, 128]
            gate = [(f + 3) * GATE_MLP_HIDDEN + GATE_MLP_HIDDEN for f in feat]   # Linear(f+3, 64) + Linear(64, 1)
            for k in range(4):
                mac_rows.append({"exit": k + 1, "cum_macs": cum[k], "cum_gmacs": cum[k] / 1e9,
                                 "norm_plain": cum[k] / plain, "norm_full_multi_exit": cum[k] / cum[3],
                                 "cum_gate_macs_planned": sum(gate[:min(k + 1, 3)]),
                                 "norm_plain_with_gates": (cum[k] + sum(gate[:min(k + 1, 3)])) / plain})
    # split audit (against an independent recomputation of the v2 split)
    cfg0 = runs[0]["cfg"]
    tr, va = split_indices(50000, cfg0["data"]["val_size"], cfg0["data"]["split_seed"])
    split = {"val_ids_sha1_expected": ids_sha1(va), "train_ids_sha1_expected": ids_sha1(tr),
             "val_hashes_seen": sorted(h for h in val_hashes if h), "train_hashes_seen": sorted(h for h in train_hashes if h),
             "disjoint": len(set(tr) & set(va)) == 0, "n_train": len(tr), "n_val": len(va),
             "all_runs_same_split": len({json.dumps(r["cfg"]["data"], sort_keys=True) for r in runs}) == 1}
    split["cache_matches_expected"] = (split["val_hashes_seen"] == [split["val_ids_sha1_expected"]] and
                                       split["train_hashes_seen"] in ([], [split["train_ids_sha1_expected"]]))
    if not split["cache_matches_expected"]:
        issues.append("split hash mismatch")
    monotone = all(mac_rows[k]["cum_macs"] < mac_rows[k + 1]["cum_macs"] for k in range(3)) if mac_rows else None
    # effect sizes: Welch (historical method) vs paired-by-seed
    eff = []
    hist = {}
    if pathlib.Path(a.historical).exists():
        for h in csv.DictReader(open(a.historical)):
            hist[(h["budget"], h["metric"], h["arm"], h["vs"])] = float(h["delta_pt"])
    for budget in sorted({r["budget"] for r in runs}, reverse=True):
        bl = f"{budget[1:]} ep"
        seeds = sorted({s for (b, _, s) in metr if b == budget})
        for col, name in METRICS:
            for arm, ref in COMPARISONS:
                xa = [metr[(budget, arm, s)][col] for s in seeds if (budget, arm, s) in metr]
                xb = [metr[(budget, ref, s)][col] for s in seeds if (budget, ref, s) in metr]
                if len(xa) < 2 or len(xa) != len(xb):
                    continue
                d, lo, hi, p = welch(xa, xb)
                pd_, plo, phi, pp, dd = paired(xa, xb)
                hv = hist.get((bl, name, arm, ref))
                eff.append({"budget": bl, "metric": name, "arm": arm, "vs": ref, "n_seeds": len(xa),
                            "welch_delta_pt": 100 * d, "welch_ci_lo": 100 * lo, "welch_ci_hi": 100 * hi, "welch_p": p,
                            "paired_ci_lo": 100 * plo, "paired_ci_hi": 100 * phi, "paired_p": pp,
                            "per_seed_delta_pt": json.dumps([round(100 * x, 3) for x in dd]),
                            "historical_delta_pt": hv,
                            "matches_historical": None if hv is None else abs(100 * d - hv) < 1e-6})
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("reproduction.csv", repro), ("macs.csv", mac_rows), ("effect_sizes_welch_vs_paired.csv", eff)):
        if rows:
            keys = list(dict.fromkeys(k for r in rows for k in r))
            with open(out / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    summary = {"n_runs": len(runs), "n_cached": len(repro), "macs_monotone": monotone, "split": split,
               **{f"max_{k}": _max(repro, k) for k in ("test_fp32_maxdiff", "val_fp32_maxdiff", "test_bf16_maxdiff",
                                                      "val_bf16_maxdiff", "test_bf16_sweep_maxdiff",
                                                      "val_bf16_sweep_maxdiff", "determinism_max_abs_logit_diff")},
               "all_backbones_unchanged": all(r["backbone_unchanged"] for r in repro),
               "all_cum_macs_match_v2": all(r["cum_macs_match_v2"] for r in repro),
               "effect_sizes_match_historical": all(e["matches_historical"] in (True, None) for e in eff),
               "n_effect_rows": len(eff),
               "n_paired_ci_excluding_zero": sum(1 for e in eff if e["paired_ci_lo"] > 0 or e["paired_ci_hi"] < 0),
               "n_welch_ci_excluding_zero": sum(1 for e in eff if e["welch_ci_lo"] > 0 or e["welch_ci_hi"] < 0),
               "issues": issues, "meta": meta()}
    write_json(summary, out / "phase0.json")
    print(json.dumps({k: v for k, v in summary.items() if k != "meta"}, indent=1))


if __name__ == "__main__":
    main()
