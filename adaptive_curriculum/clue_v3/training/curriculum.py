"""Curricula over stopping decisions (Phase 3). All scores come from training-side outputs only and are used only as
per-sample loss weights; they never enter the gate's input.

Decision gain at exit k < 4 (0-indexed k = 0..2), with L = 1 - correct (or CE) and fixed lambda_ref:
    G[i,k] = max_{j>k} ( L[i,k] - L[i,j] - lambda_ref * (C[j] - C[k]) )
G > 0: a later exit has better cost-adjusted utility (continue); G < 0: stop. |G| = decision margin (clarity).
"""
import numpy as np
import torch

from clue_v3.analysis.oracle import oracle_lambda


def decision_gain(L, C, lam_ref):
    L, C = np.asarray(L, float), np.asarray(C, float)
    G = np.empty((L.shape[0], 3))
    for k in range(3):
        G[:, k] = (L[:, k:k + 1] - L[:, k + 1:] - lam_ref * (C[None, k + 1:] - C[k])).max(1)
    return G


def rank_pct(x):
    """Average-tie rank percentile in [0, 1] (0 = smallest)."""
    from scipy.stats import rankdata
    x = np.asarray(x, float)
    if len(x) <= 1:
        return np.full(len(x), 0.5)
    return (rankdata(x) - 1) / (len(x) - 1)


def decision_scores(correct, C, lam_ref, ce=None, loss="zero_one"):
    """Per-sample clarity score r in [0,1] (1 = clearest decision) for expected-loss training.
    Per state (i,k): margin |G| ranked within (exit k, sign of G) so stop and continue targets both span [0,1].
    Sample score = min over the states the oracle path reaches (k <= k*(lambda_ref), k <= 2): the most ambiguous
    decision the sample requires. Returns r (N,), per-state ranks (N,3), diagnostics."""
    L = (1.0 - np.asarray(correct, float)) if loss == "zero_one" else np.asarray(ce, float)
    G = decision_gain(L, C, lam_ref)
    margin = np.abs(G)
    r_state = np.zeros_like(G)
    for k in range(3):
        for sgn in (G[:, k] > 0, G[:, k] <= 0):
            if sgn.any():
                r_state[sgn, k] = rank_pct(margin[sgn, k])
    kstar = oracle_lambda(np.asarray(correct), np.asarray(C), lam_ref) if loss == "zero_one" else \
        np.argmax(-(L + lam_ref * np.asarray(C)[None]), 1)
    reach = np.arange(3)[None, :] <= np.minimum(kstar, 2)[:, None]
    r = np.where(reach, r_state, np.inf).min(1)
    allwrong = ~np.asarray(correct).any(1)
    diag = {"frac_ties_G0": float((G == 0).mean()), "frac_continue_states": float((G > 0).mean()),
            "frac_all_wrong": float(allwrong.mean()), "mean_states_on_path": float(reach.sum(1).mean()),
            "frac_unique_margins": float(len(np.unique(margin.round(9))) / margin.size)}
    return r, r_state, diag


def classification_scores(ce_final):
    """Conventional difficulty: easy = low final-exit CE -> high score."""
    return 1.0 - rank_pct(ce_final)


def make_scores(kind, correct, C, lam_ref, ce, seed=0):
    """Sample scores for each curriculum arm. 'uniform' -> None."""
    if kind == "uniform":
        return None, {}
    if kind in ("decision", "reverse", "permuted"):
        r, _, diag = decision_scores(correct, C, lam_ref)
        if kind == "reverse":
            r = 1.0 - r
        elif kind == "permuted":                          # same score distribution and schedule, random samples
            r = r[np.random.default_rng(seed + 12345).permutation(len(r))]
        return r, diag
    if kind == "decision_ce":
        r, _, diag = decision_scores(correct, C, lam_ref, ce=ce, loss="ce")
        return r, diag
    if kind == "classification":
        return classification_scores(ce[:, 3]), {}
    raise ValueError(kind)


def curriculum_weights(r, progress, floor=0.5, ramp_end=0.5):
    """w_i(t) = floor + (1-floor) * [a(t) + (1-a(t)) * r_i], a(t) = min(t / ramp_end, 1); normalised to mean 1.
    At t = 0 weights follow r (clear decisions first); from t = ramp_end on, all weights are 1."""
    if r is None:
        return None
    a = min(progress / ramp_end, 1.0) if ramp_end > 0 else 1.0
    w = floor + (1.0 - floor) * (a + (1.0 - a) * np.asarray(r, float))
    return w / w.mean()


def ess_frac(w):
    if w is None:
        return 1.0
    w = np.asarray(w, float)
    return float(w.sum() ** 2 / (w ** 2).sum() / len(w))


def to_tensor(w, device="cpu"):
    return None if w is None else torch.as_tensor(w, dtype=torch.float32, device=device)
