"""Curriculum samplers. Interface: sample(step, n) -> list[example]; update(step, results)."""
import random
from collections import deque


class RandomSampler:
    """Baseline: uniform over difficulty levels, then uniform within a level."""

    name = "random"

    def __init__(self, pools: dict, total_steps: int, rng: random.Random, **_):
        self.pools, self.levels, self.rng = pools, sorted(pools), rng

    def sample(self, step: int, n: int):
        return [self.rng.choice(self.pools[self.rng.choice(self.levels)]) for _ in range(n)]

    def update(self, step: int, results):  # results: list[(level, correct)]
        pass

    def state(self):
        return {"frontier": max(self.levels)}


class AdaptiveE2HSampler:
    """Easy-to-hard with readiness-based unlocking.

    - Starts with only the easiest level unlocked (the "frontier").
    - Each batch: `frontier_frac` from the frontier, the rest replayed uniformly from easier levels.
    - Unlock the next level when rolling rollout accuracy on the frontier >= `threshold`
      (after at least `min_dwell` steps), or unconditionally after `max_dwell_frac` of training,
      so every level is guaranteed training time.
    - Once all levels are unlocked: uniform over all levels (same distribution as the baseline),
      so the only difference from `random` is the ORDER in which data is seen.
    """

    name = "adaptive_e2h"

    def __init__(self, pools: dict, total_steps: int, rng: random.Random, threshold=0.5,
                 frontier_frac=0.75, window=4, min_dwell=8, max_dwell_frac=0.2, **_):
        self.pools, self.levels, self.rng = pools, sorted(pools), rng
        self.f = 0
        self.threshold, self.frontier_frac = threshold, frontier_frac
        self.min_dwell = min_dwell
        self.max_dwell = max(min_dwell, int(max_dwell_frac * total_steps))
        self.entered = 0
        self.hist = deque(maxlen=window)  # per-step frontier accuracies
        self.unlocks = []

    @property
    def all_unlocked(self):
        return self.f == len(self.levels) - 1

    def sample(self, step: int, n: int):
        out = []
        for _ in range(n):
            if self.all_unlocked:
                lv = self.rng.choice(self.levels)
            elif self.f == 0 or self.rng.random() < self.frontier_frac:
                lv = self.levels[self.f]
            else:
                lv = self.rng.choice(self.levels[: self.f])
            out.append(self.rng.choice(self.pools[lv]))
        return out

    def update(self, step: int, results):
        if self.all_unlocked:
            return
        lv = self.levels[self.f]
        fr = [c for l, c in results if l == lv]
        if fr:
            self.hist.append(sum(fr) / len(fr))
        dwell = step - self.entered + 1
        ready = len(self.hist) == self.hist.maxlen and sum(self.hist) / len(self.hist) >= self.threshold
        if (dwell >= self.min_dwell and ready) or dwell >= self.max_dwell:
            self.f += 1
            self.entered = step + 1
            self.unlocks.append({"step": step + 1, "level": self.levels[self.f],
                                 "reason": "ready" if ready else "max_dwell"})
            self.hist.clear()

    def state(self):
        return {"frontier": self.levels[self.f]}


SAMPLERS = {"random": RandomSampler, "adaptive_e2h": AdaptiveE2HSampler}


def lambda_at(step: int, total_steps: int, lam_max: float, schedule: str,
              warmup_start=0.25, warmup_end=0.5) -> float:
    """Loop-cost price. linear_warmup: 0 until warmup_start, linear rise, lam_max from warmup_end."""
    if schedule == "const":
        return lam_max
    if schedule == "linear_warmup":
        t = step / max(1, total_steps)
        if t < warmup_start:
            return 0.0
        if t >= warmup_end:
            return lam_max
        return lam_max * (t - warmup_start) / (warmup_end - warmup_start)
    raise ValueError(schedule)
