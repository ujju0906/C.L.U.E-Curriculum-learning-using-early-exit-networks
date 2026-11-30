"""Per-sample, per-exit tracking and per-exit loss weights (brief section 3).

Nothing in this module consumes random numbers.
"""
from __future__ import annotations

import torch

SCORES = ("none", "global", "exit", "routing")


class FrontierTracker:
    """p[N,4]: EMA of each exit's softmax prob on the true label.
    c[N,4]: EMA of each exit's max softmax prob. seen[N]: visited at least once.

    Kept on the training device (implementation note: the brief says CPU; values and
    update order are identical, only the storage device differs).
    """

    def __init__(self, n: int, n_exits: int = 4, device="cpu", ema: float = 0.5):
        self.p = torch.zeros(n, n_exits, device=device, dtype=torch.float32)
        self.c = torch.zeros(n, n_exits, device=device, dtype=torch.float32)
        self.seen = torch.zeros(n, device=device, dtype=torch.bool)
        self.ema = ema

    @torch.no_grad()
    def update(self, idx: torch.Tensor, p_now: torch.Tensor, c_now: torch.Tensor):
        """First visit: copy. Otherwise: new = ema*now + (1-ema)*old. idx must be unique."""
        first = ~self.seen[idx]
        p_old, c_old = self.p[idx], self.c[idx]
        f = first[:, None]
        self.p[idx] = torch.where(f, p_now, self.ema * p_now + (1 - self.ema) * p_old)
        self.c[idx] = torch.where(f, c_now, self.ema * c_now + (1 - self.ema) * c_old)
        self.seen[idx] = True

    def state_dict(self):
        return {"p": self.p.cpu(), "c": self.c.cpu(), "seen": self.seen.cpu(), "ema": self.ema}

    def load_state_dict(self, d):
        self.p.copy_(d["p"])
        self.c.copy_(d["c"])
        self.seen.copy_(d["seen"])
        self.ema = d["ema"]


# ----------------------------------------------------------------------------- scores
def frontier_scores(p: torch.Tensor) -> torch.Tensor:
    """f_k = 4 p (1-p), in [0, 1]; 1 at p = 0.5."""
    return (4.0 * p * (1.0 - p)).clamp_(0.0, 1.0)


def global_score(p: torch.Tensor, exits) -> torch.Tensor:
    """g = mean over `exits` of f_k; shape (B,)."""
    return frontier_scores(p[:, list(exits)]).mean(dim=1)


def routing_scores(c: torch.Tensor) -> torch.Tensor:
    """r_1 = 1; r_k = prod_{j<k} (1 - c_j). Shape (B, K)."""
    surv = torch.cumprod((1.0 - c).clamp(0.0, 1.0), dim=1)
    r = torch.ones_like(c)
    r[:, 1:] = surv[:, :-1]
    return r


def arm_scores(score: str, p_b: torch.Tensor, c_b: torch.Tensor, loss_exits) -> torch.Tensor:
    """Score s_k(i) for each exit, shape (B, K)."""
    if score == "exit":
        return frontier_scores(p_b)
    if score == "global":
        return global_score(p_b, loss_exits)[:, None].expand_as(p_b)
    if score == "routing":
        return routing_scores(c_b)
    raise ValueError(f"unknown score {score!r}")


@torch.no_grad()
def compute_weights(score: str, phi, tracker: FrontierTracker, idx: torch.Tensor, epoch: int, loss_exits):
    """Detached weights w (B, K) for a batch, from the *stored* p and c.

    Returns (w, n_unseen) with n_unseen a 0-dim tensor (no host sync).
    Exits not in loss_exits get weight 1 (they carry no loss).
    """
    b = idx.shape[0]
    k = tracker.p.shape[1]
    ones = torch.ones(b, k, device=tracker.p.device)
    if score == "none" or epoch == 0:
        return ones, torch.zeros((), dtype=torch.long, device=ones.device)
    p_b, c_b, seen_b = tracker.p[idx], tracker.c[idx], tracker.seen[idx]
    s = arm_scores(score, p_b, c_b, loss_exits)
    raw = phi + (1.0 - phi) * s
    unseen = ~seen_b
    n_unseen = unseen.sum()
    # safety rule: unseen samples after epoch 0 get raw = 1 on every exit
    raw = torch.where(unseen[:, None], torch.ones_like(raw), raw)
    w = raw / raw.mean(dim=0, keepdim=True)
    mask = torch.zeros(k, dtype=torch.bool, device=w.device)
    mask[list(loss_exits)] = True
    w = torch.where(mask[None, :], w, ones)
    return w, n_unseen


@torch.no_grad()
def weight_diagnostics(w: torch.Tensor) -> torch.Tensor:
    """Per exit: [mean, std, max/mean, ESS], ESS = (sum w)^2 / (|B| sum w^2). Shape (4, K)."""
    b = w.shape[0]
    mean = w.mean(0)
    std = w.std(0, unbiased=False)
    mx = w.max(0).values / mean
    ess = w.sum(0) ** 2 / (b * (w ** 2).sum(0))
    return torch.stack([mean, std, mx, ess])
