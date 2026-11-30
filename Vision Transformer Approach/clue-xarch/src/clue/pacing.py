"""Root pacing + per-epoch samplers (friend's notebook cell 11, plus the new random_pacing arm).

Every arm draws exactly N samples per epoch -> identical number of steps.
Implementation note: instead of building a new DataLoader every epoch (as the notebook does), we
keep ONE DataLoader with persistent workers and swap the sampler underneath it each epoch. The
sampler objects and their distributions are identical to the notebook's; only worker start-up cost
is saved. Sampling still happens in the main process from the torch global RNG.
"""
import math

import numpy as np
import torch
from torch.utils.data import RandomSampler, Sampler, WeightedRandomSampler

PACED_ARMS = ("curriculum", "anti", "random_pacing")


def pace(epoch, epochs, lambda0=0.25, grow_frac=0.5):
    t = min(1.0, epoch / max(1, grow_frac * epochs))
    return min(1.0, math.sqrt(lambda0 ** 2 + (1 - lambda0 ** 2) * t))


def random_order(n, seed):
    """Fixed random permutation per seed. Own RNG, so the global RNG stream is untouched."""
    return np.random.default_rng(10_000 + seed).permutation(n)


def arm_order(arm, order_easy_first, n, seed):
    if arm == "curriculum":
        return order_easy_first
    if arm == "anti":
        return order_easy_first[::-1]
    if arm == "random_pacing":
        return random_order(n, seed)
    raise ValueError(arm)


def epoch_sampler(arm, epoch, epochs, n, batch, order=None, lambda0=0.25, grow_frac=0.5, data_source=None):
    """Sampler for one epoch. `order` is the arm's ordering (only for paced arms)."""
    if arm not in PACED_ARMS:  # baseline, perexit_sigma*: random order, full data
        return RandomSampler(data_source)  # == DataLoader(shuffle=True)
    k = max(batch, int(pace(epoch, epochs, lambda0, grow_frac) * n))
    available = order[:k].copy()
    w = torch.zeros(n)
    w[torch.as_tensor(available, dtype=torch.long)] = 1.0
    return WeightedRandomSampler(w, num_samples=n, replacement=True)  # N draws -> same steps


class SwappableSampler(Sampler):
    """Delegates iteration to whatever sampler was set for the current epoch."""

    def __init__(self, n):
        self.n = n
        self.inner = None

    def set(self, sampler):
        self.inner = sampler

    def __iter__(self):
        return iter(self.inner)

    def __len__(self):
        return self.n
