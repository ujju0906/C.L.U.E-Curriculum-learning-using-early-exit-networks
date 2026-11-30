"""Per-epoch index samplers for the 5 arms (spec 4). Every arm draws exactly N indices per epoch, so the number of
gradient steps per epoch (and in total) is identical across arms.

    shuffled      randperm(N)                       (without replacement)
    uniform_wr    N uniform draws with replacement
    fixed_e2h     friend's root pacing over an easy-first order; N uniform draws from the easiest k(epoch)
    adaptive      spec 3.5: floor/N + (1-floor) * w_raw/sum(w_raw), w_raw = edge + moved + eps; uniform warm-up
"""
import math

import numpy as np
import torch


def ess_frac(p):
    p = p.double()
    return float(1.0 / (p * p).sum() / len(p))


def pace(epoch, epochs, lambda0=0.25, grow_frac=0.5):
    """Root pacing (friend's notebook): fraction of data available at this epoch."""
    t = min(1.0, epoch / max(1, grow_frac * epochs))
    return min(1.0, math.sqrt(lambda0 ** 2 + (1 - lambda0 ** 2) * t))


def adaptive_probs(depth, depth_prev, floor, K=4, eps=1e-3):
    depth, depth_prev = depth.double(), depth_prev.double()
    mid, half = (K + 1) / 2, (K - 1) / 2                      # 2.5, 1.5 for K=4
    edge = 1 - (depth - mid).abs() / half                      # 1 at mid-depth, 0 at depth 1 or K
    moved = (depth - depth_prev).abs() / (K - 1)
    w = edge + moved + eps
    N = len(w)
    return floor / N + (1 - floor) * w / w.sum()


class EpochSampler:
    def __init__(self, kind, N, epochs, seed, batch_size, floor=0.5, warmup_frac=0.1, eps=1e-3, K=4,
                 order=None, lambda0=0.25, grow_frac=0.5):
        self.kind, self.N, self.epochs, self.bs = kind, N, epochs, batch_size
        self.floor, self.eps, self.K = floor, eps, K
        self.warmup_epochs = int(round(warmup_frac * epochs))
        self.order = None if order is None else torch.as_tensor(order, dtype=torch.long)
        self.lambda0, self.grow_frac = lambda0, grow_frac
        self.g = torch.Generator().manual_seed(10_000 + seed)
        if kind == "fixed_e2h":
            assert self.order is not None and len(self.order) == N
        assert kind in ("shuffled", "uniform_wr", "fixed_e2h", "adaptive"), kind

    def state_dict(self):
        return {"g": self.g.get_state()}

    def load_state_dict(self, s):
        self.g.set_state(s["g"])

    def indices(self, epoch, depth=None, depth_prev=None):
        """Returns (idx LongTensor of length N, diagnostics dict)."""
        N = self.N
        if self.kind == "shuffled":
            return torch.randperm(N, generator=self.g), {"ess_frac": 1.0, "available_frac": 1.0}
        if self.kind == "uniform_wr" or (self.kind == "adaptive" and epoch < self.warmup_epochs):
            return torch.randint(N, (N,), generator=self.g), {"ess_frac": 1.0, "available_frac": 1.0,
                                                              "warmup": self.kind == "adaptive"}
        if self.kind == "fixed_e2h":
            k = max(self.bs, int(pace(epoch, self.epochs, self.lambda0, self.grow_frac) * N))
            k = min(k, N)
            return self.order[torch.randint(k, (N,), generator=self.g)], {"ess_frac": k / N,
                                                                          "available_frac": k / N}
        p = adaptive_probs(depth, depth_prev, self.floor, self.K, self.eps)
        idx = torch.multinomial(p.float(), N, replacement=True, generator=self.g)
        return idx, {"ess_frac": ess_frac(p), "available_frac": 1.0, "p_max_over_uniform": float(p.max() * N),
                     "p_min_over_uniform": float(p.min() * N)}
