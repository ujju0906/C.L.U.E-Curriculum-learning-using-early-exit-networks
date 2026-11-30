"""Halting objectives and compute-cost schedules."""
import torch
import torch.nn.functional as F

from clue_v3.analysis.oracle import oracle_lambda


def expected_objective(p, L, C, lam, w=None):
    """J = mean_i w_i * sum_k p[i,k] * (L[i,k] + lam * C[k]).  p, L: (B,4); C: (4,); w: (B,) or None.
    Exact expectation over the 4 exits (no sampling / RL needed for this action space)."""
    per = (p * (L + lam * C[None, :])).sum(-1)
    return per.mean() if w is None else (w * per).mean()


def oracle_stop_targets(correct, C, lam):
    """Supervised-oracle alternative. Oracle exit k* = argmax_k correct[k] - lam*C[k] (ties -> cheaper).
    Targets (N,3): continue (0) at gates k < k*, stop (1) at gate k* (if k* < 3); mask (N,3) is 1 only on states the
    oracle path reaches (k <= k*), so unreachable later states are never labelled 'continue'."""
    import numpy as np
    ks = oracle_lambda(np.asarray(correct), np.asarray(C), lam)
    k = torch.as_tensor(ks)
    ar = torch.arange(3)[None, :]
    target = (ar == k[:, None]).float()
    mask = (ar <= k[:, None]).float()
    return target, mask, k


def masked_bce(stop_logits, target, mask, w=None):
    l = F.binary_cross_entropy_with_logits(stop_logits, target, reduction="none") * mask
    per = l.sum(-1) / mask.sum(-1).clamp_min(1)
    return per.mean() if w is None else (w * per).mean()


def cost_schedule(u, lam_max, kind="constant"):
    """u = training progress in [0,1].
    constant: lam_max throughout.
    warmup:   0 for u <= 0.2, linear to lam_max at u = 0.7, constant after (integral = 0.55 * lam_max).
    step:     0 until u = 0.45, then lam_max (same integral as warmup: diagnostic for 'ordering vs exposure')."""
    if kind == "constant":
        return lam_max
    if kind == "warmup":
        return lam_max * min(max((u - 0.2) / 0.5, 0.0), 1.0)
    if kind == "step":
        return lam_max if u >= 0.45 else 0.0
    raise ValueError(kind)
