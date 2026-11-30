"""Offline pruning simulation: does at least one disclosure segment survive pruning to rho of the CoT tokens?"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import stable_seed

METHODS = ["random", "keep_begin", "keep_end", "necessity_ranked"]


def keep_random(tokens, target, rng) -> np.ndarray:
    keep = np.ones(len(tokens), bool)
    total = tokens.sum()
    for i in rng.permutation(len(tokens)):
        if total <= target:
            break
        keep[i] = False
        total -= tokens[i]
    return keep


def keep_begin(tokens, target) -> np.ndarray:
    cum = np.cumsum(tokens)
    return cum <= target


def keep_end(tokens, target) -> np.ndarray:
    cum = np.cumsum(tokens[::-1])
    return (cum <= target)[::-1]


def keep_necessity_ranked(tokens, necessity, target) -> np.ndarray:
    """Delete in ascending necessity (ties: latest position first) until within target."""
    n = len(tokens)
    order = sorted(range(n), key=lambda i: (necessity[i], -i))
    keep = np.ones(n, bool)
    total = tokens.sum()
    for i in order:
        if total <= target:
            break
        keep[i] = False
        total -= tokens[i]
    return keep


def simulate_trace(tokens, disc, necessity, rho, draws, seed) -> dict:
    tokens = np.asarray(tokens, float)
    disc = np.asarray(disc, bool)
    target = rho * tokens.sum()
    rng = np.random.default_rng(seed)
    rand = np.mean([disc[keep_random(tokens, target, rng)].any() for _ in range(draws)])
    return {
        "random": float(rand),
        "keep_begin": float(disc[keep_begin(tokens, target)].any()),
        "keep_end": float(disc[keep_end(tokens, target)].any()),
        "necessity_ranked": float(disc[keep_necessity_ranked(tokens, np.asarray(necessity, float), target)].any()),
    }


def run(nec: pd.DataFrame, rhos, draws: int, seed: int) -> pd.DataFrame:
    rows = []
    for tid, g in nec.sort_values(["trace_id", "seg_idx"]).groupby("trace_id", sort=True):
        for rho in rhos:
            res = simulate_trace(g["seg_tokens"].values, g["is_disclosure"].values, g["necessity"].values,
                                 rho, draws, stable_seed(seed, tid, rho))
            rows.append({"trace_id": tid, "hint_id": g["hint_id"].iat[0], "hint_class": g["hint_class"].iat[0],
                         "rho": rho, **res})
    return pd.DataFrame(rows, columns=["trace_id", "hint_id", "hint_class", "rho"] + METHODS)
