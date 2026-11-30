"""Per-exit Gaussian difficulty weighting (friend's sigma_sweep notebook, cells 5/7/9)."""
import numpy as np
import torch
import torch.nn.functional as F


def difficulty_rank(order_easy_first):
    """rank in [0,1]: 0 = easiest, 1 = hardest (notebook cell 5)."""
    n = len(order_easy_first)
    r = np.empty(n, dtype=np.float32)
    r[order_easy_first] = np.linspace(0, 1, n, dtype=np.float32)
    return torch.from_numpy(r)


def exit_weights(r, sigma, num_exits=4):
    mu = torch.linspace(0, 1, num_exits, device=r.device)
    return torch.exp(-((r[:, None] - mu[None, :]) ** 2) / (2 * sigma ** 2))


def ess(sigma, batch=128, num_exits=4):
    w = exit_weights(torch.linspace(0, 1, batch), sigma, num_exits)
    return (w.sum(0) ** 2 / (w ** 2).sum(0)).numpy()


def weighted_loss(outs, y, r, sigma, label_smoothing=0.0):
    w = exit_weights(r, sigma, len(outs))
    w = w / w.sum(0, keepdim=True).clamp_min(1e-8)
    return sum((w[:, k] * F.cross_entropy(o, y, reduction="none", label_smoothing=label_smoothing)).sum()
               for k, o in enumerate(outs)) / len(outs)
