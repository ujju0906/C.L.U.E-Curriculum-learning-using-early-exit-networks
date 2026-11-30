"""Task registry, deterministic disjoint splits, and few-shot prompt building."""
import random

from . import arith, countdown

TASKS = {"countdown": countdown, "arith": arith}


def build_splits(task: str, levels, n_train: int, n_val: int, n_test: int, seed: int = 1234,
                 n_shots_seed: int = 999, gen_kwargs=None):
    """Splits are fixed by `seed` (independent of the run seed) and disjoint by key."""
    mod = TASKS[task]
    gen_kwargs = gen_kwargs or {}
    seen = set()
    out = {"train": {}, "val": {}, "test": {}, "shots": []}

    # few-shot examples: one per level, from a separate seed; excluded from all splits
    rng = random.Random(n_shots_seed)
    for lv in levels:
        ex = mod.generate_one(rng, lv, **gen_kwargs)
        seen.add(mod.key(ex))
        out["shots"].append(ex)

    # test and val first so train can never contain them
    for split, n, off in (("test", n_test, 1), ("val", n_val, 2), ("train", n_train, 3)):
        for lv in levels:
            rng = random.Random(seed * 100 + off * 10 + lv)
            pool, tries = [], 0
            while len(pool) < n and tries < n * 50:
                tries += 1
                ex = mod.generate_one(rng, lv, **gen_kwargs)
                k = mod.key(ex)
                if k in seen:
                    continue
                seen.add(k)
                pool.append(ex)
            out[split][lv] = pool
    return out


def make_prompt(task: str, shots, ex) -> str:
    mod = TASKS[task]
    return mod.INSTRUCTION + "".join(mod.format_shot(s) for s in shots) + mod.format_query(ex)


def query_text(task: str, ex) -> str:
    return TASKS[task].format_query(ex)


def verify(task: str, completion: str, ex) -> bool:
    return TASKS[task].verify(completion, ex)


def extract(task: str, completion: str) -> str:
    return TASKS[task].extract(completion)
