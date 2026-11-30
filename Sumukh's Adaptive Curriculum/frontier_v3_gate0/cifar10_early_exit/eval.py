"""Final evaluation: per-exit accuracy, confidence-threshold sweeps, anytime AUC (brief section 5)."""
from __future__ import annotations

import numpy as np
import torch

# Fine grid {0.00, 0.01, ..., 1.00} U {1.01}
FINE_THETAS = [round(0.01 * i, 2) for i in range(101)] + [1.01]
# Coarse grid for tables (the v2 grid could not be recovered; see NOTES.md DEVIATION)
COARSE_THETAS = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01]
# Compute budgets {0.30, 0.35, ..., 1.00}: 15 points
COMPUTE_GRID = [round(0.30 + 0.05 * i, 2) for i in range(15)]


@torch.no_grad()
def collect_probs(model, batches, n_exits=4):
    """Softmax (fp32) of every exit on every sample. Returns probs (K,N,C) float32 numpy, labels (N,)."""
    probs = [[] for _ in range(n_exits)]
    labels = []
    for x, y in batches:
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=x.device.type == "cuda"):
            outs = model(x)
        for k, o in enumerate(outs):
            probs[k].append(torch.softmax(o.float(), dim=1).cpu())
        labels.append(y.cpu())
    return torch.stack([torch.cat(p) for p in probs]).numpy(), torch.cat(labels).numpy()


def per_exit_accuracy(probs: np.ndarray, labels: np.ndarray):
    return [float((probs[k].argmax(1) == labels).mean()) for k in range(probs.shape[0])]


def threshold_sweep(probs: np.ndarray, labels: np.ndarray, cum_cost, thetas):
    """Exit at the first exit k < K whose max-softmax >= theta; otherwise at the final exit.

    Returns list of dicts: theta, compute (mean cumulative-cost fraction), acc, exit_fractions.
    """
    K, N, _ = probs.shape
    conf = probs.max(axis=2)  # K,N
    pred = probs.argmax(axis=2)  # K,N
    correct = pred == labels[None, :]
    cum_cost = np.asarray(cum_cost, dtype=np.float64)
    out = []
    for th in thetas:
        exit_at = np.full(N, K - 1)
        undecided = np.ones(N, dtype=bool)
        for k in range(K - 1):
            take = undecided & (conf[k] >= th)
            exit_at[take] = k
            undecided &= ~take
        acc = float(correct[exit_at, np.arange(N)].mean())
        comp = float(cum_cost[exit_at].mean())
        frac = [float((exit_at == k).mean()) for k in range(K)]
        out.append({"theta": float(th), "compute": comp, "acc": acc, "exit_fractions": frac})
    return out


def anytime_auc(curve, grid=COMPUTE_GRID, tol=1e-9):
    """AUC = mean over c in grid of acc*(c) = best acc among thresholds with compute <= c.

    Raises if any budget has no admissible threshold (never fills in a value).
    """
    comps = np.array([pt["compute"] for pt in curve])
    accs = np.array([pt["acc"] for pt in curve])
    best = []
    for c in grid:
        ok = comps <= c + tol
        if not ok.any():
            raise ValueError(f"no threshold with average compute <= {c} (min compute {comps.min():.4f})")
        best.append(float(accs[ok].max()))
    return float(np.mean(best)), best


def evaluate(probs, labels, cum_cost):
    fine = threshold_sweep(probs, labels, cum_cost, FINE_THETAS)
    auc, acc_star = anytime_auc(fine)
    return {
        "test_acc_per_exit": per_exit_accuracy(probs, labels),
        "auc": auc,
        "auc_acc_star": dict(zip([f"{c:.2f}" for c in COMPUTE_GRID], acc_star)),
        "compute_grid": COMPUTE_GRID,
        "fine_curve": fine,
        "coarse_sweep": threshold_sweep(probs, labels, cum_cost, COARSE_THETAS),
        "cum_cost_fraction": list(map(float, cum_cost)),
    }
