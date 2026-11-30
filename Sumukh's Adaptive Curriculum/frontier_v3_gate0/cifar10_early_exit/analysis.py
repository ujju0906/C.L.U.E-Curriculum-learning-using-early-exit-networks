"""Statistics for the pre-registered rules (brief section 8). Accuracies are fractions; 0.3 pt = 0.003."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy import stats

MIN_EFFECT = 0.003  # 0.3 pt in fraction units
ALPHA = 0.05


def load_summary(path) -> dict:
    """{arm: {seed: row-dict with floats where numeric}}"""
    table = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            conv = {}
            for k, v in r.items():
                try:
                    conv[k] = float(v)
                except (TypeError, ValueError):
                    conv[k] = v if v != "" else None
            table.setdefault(r["arm"], {})[int(r["seed"])] = conv
    return table


def values(table, arm, key):
    return {s: r[key] for s, r in table.get(arm, {}).items()}


def paired(a: dict, b: dict) -> dict:
    """Paired comparison A - B over seeds. Requires identical seed sets and >= 2 seeds."""
    if set(a) != set(b):
        raise ValueError(f"seed sets differ: {sorted(a)} vs {sorted(b)}")
    seeds = sorted(a)
    n = len(seeds)
    if n < 2:
        raise ValueError("need >= 2 seeds")
    xa = np.array([a[s] for s in seeds], dtype=float)
    xb = np.array([b[s] for s in seeds], dtype=float)
    d = xa - xb
    sd_a, sd_b = xa.std(ddof=1), xb.std(ddof=1)
    pooled = float(np.sqrt((sd_a ** 2 + sd_b ** 2) / 2))
    mean_d = float(d.mean())
    sd_d = float(d.std(ddof=1))
    df = n - 1
    tcrit = float(stats.t.ppf(0.975, df))
    if sd_d == 0.0:
        p = 0.0 if mean_d != 0 else 1.0
        ci = (mean_d, mean_d)
    else:
        se = sd_d / np.sqrt(n)
        p = float(2 * stats.t.sf(abs(mean_d / se), df))
        ci = (mean_d - tcrit * se, mean_d + tcrit * se)
    return {"n": n, "seeds": seeds, "mean_a": float(xa.mean()), "mean_b": float(xb.mean()), "sd_a": float(sd_a),
            "sd_b": float(sd_b), "pooled_sd": pooled, "mean_d": mean_d, "sd_d": sd_d, "ci95": [float(ci[0]), float(ci[1])],
            "p": p, "d": d.tolist()}


def beats(res: dict) -> bool:
    """mean(d) >= max(1 pooled SD, 0.3 pt) AND paired 95% CI lower bound > 0."""
    return res["mean_d"] >= max(res["pooled_sd"], MIN_EFFECT) and res["ci95"][0] > 0


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj.tolist()


def lowers_family(results: list) -> list:
    """For a family of per-exit paired results, add Holm-adjusted p and the 'lowers' flag to each."""
    adj = holm([r["p"] for r in results])
    out = []
    for r, pa in zip(results, adj):
        r = dict(r)
        r["p_holm"] = pa
        r["lowers"] = bool(r["mean_d"] <= -max(r["pooled_sd"], MIN_EFFECT) and pa < ALPHA and r["mean_d"] < 0)
        out.append(r)
    return out


# ----------------------------------------------------------------------------- H0 mechanism
def frontier(p):
    p = np.asarray(p, dtype=np.float64)
    return 4.0 * p * (1.0 - p)


def spearman(x, y) -> float:
    return float(stats.spearmanr(x, y).statistic)


def jaccard_top(x, y, frac=0.3) -> float:
    n = len(x)
    k = int(round(frac * n))
    a = set(np.argsort(-x, kind="stable")[:k].tolist())
    b = set(np.argsort(-y, kind="stable")[:k].tolist())
    return len(a & b) / len(a | b)


PAIRS = [(1, 4), (1, 2), (2, 3), (3, 4)]


def frontier_stats_for_dump(path) -> dict:
    f = frontier(np.load(path))
    out = {f"rho_{i}{j}": spearman(f[:, i - 1], f[:, j - 1]) for i, j in PAIRS}
    out["jaccard_top30_14"] = jaccard_top(f[:, 0], f[:, 3])
    return out


def h0_from_dumps(run_dirs: dict, epochs=range(10, 31)) -> dict:
    """run_dirs: {seed: Path to J_shuffled/s<seed>}. Average over epochs, then over seeds."""
    per_seed = {}
    for s, d in sorted(run_dirs.items()):
        recs = [frontier_stats_for_dump(Path(d) / "p_dumps" / f"p_epoch{t:02d}.npy") for t in epochs]
        per_seed[s] = {k: float(np.mean([r[k] for r in recs])) for k in recs[0]}
    keys = next(iter(per_seed.values())).keys()
    mean = {k: float(np.mean([v[k] for v in per_seed.values()])) for k in keys}
    return {"per_seed": per_seed, "mean": mean, "epochs": [min(epochs), max(epochs)], "jaccard_chance": 0.3 / 1.7}
