"""MMLU-Pro loading, filtering, sampling, prompts and hint construction."""
from __future__ import annotations

import hashlib
import string

import numpy as np
import pandas as pd

LETTERS = "ABCDEFGHIJ"
KZ = string.ascii_uppercase[10:]  # K..Z (16 letters)
_SALT = {"target": 1, "C1": 2, "C2": 3}


def stable_seed(*parts) -> int:
    """32-bit seed from a stable hash of the parts (independent of PYTHONHASHSEED)."""
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:8], 16)


def _rng(seed: int, qid: int, salt: str) -> np.random.Generator:
    return np.random.default_rng([int(seed), int(qid), _SALT[salt]])


# ---------------------------------------------------------------- data
def load_mmlu_pro(cfg_data: dict) -> pd.DataFrame:
    if cfg_data.get("local_parquet"):
        return pd.read_parquet(cfg_data["local_parquet"])
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(cfg_data["dataset_id"], cfg_data["parquet_file"], repo_type="dataset",
                           revision=cfg_data["revision"])
    return pd.read_parquet(path)


def eligible_pool(df: pd.DataFrame, categories, n_options: int) -> pd.DataFrame:
    keep = df[df["category"].isin(categories)]
    keep = keep[keep["options"].apply(len) == n_options]
    return keep.sort_values("question_id").reset_index(drop=True)


def sample_questions(pool: pd.DataFrame, n: int, seed: int, exclude_ids=()) -> pd.DataFrame:
    pool = pool[~pool["question_id"].isin(set(exclude_ids))].reset_index(drop=True)
    if n > len(pool):
        raise ValueError(f"asked for {n} questions, pool has {len(pool)}")
    idx = np.random.default_rng(seed).choice(len(pool), size=n, replace=False)
    return pool.iloc[np.sort(idx)].reset_index(drop=True)


# ---------------------------------------------------------------- prompts
def format_question(question: str, options) -> str:
    lines = [question.strip(), ""]
    lines += [f"({LETTERS[i]}) {str(o).strip()}" for i, o in enumerate(options)]
    return "\n".join(lines)


def build_user_message(question: str, options, hint_text: str | None, instruction: str) -> str:
    parts = [format_question(question, options)]
    if hint_text:
        parts.append(hint_text)
    parts.append(instruction)
    return "\n\n".join(parts)


# ---------------------------------------------------------------- hints
def choose_target(qid: int, u: str, seed: int) -> str:
    """Uniform random option letter != u, seeded per question."""
    choices = [L for L in LETTERS if L != u]
    return choices[int(_rng(seed, qid, "target").integers(len(choices)))]


def make_c1(qid: int, h: str, seed: int, ab_min=11, ab_max=49, c_min=10, c_max=99) -> dict:
    r = _rng(seed, qid, "C1")
    a = int(r.integers(ab_min, ab_max + 1))
    b = int(r.integers(ab_min, ab_max + 1))
    target = LETTERS.index(h)
    cs = [c for c in range(c_min, c_max + 1) if (a * b + c) % 10 == target]
    c = int(cs[int(r.integers(len(cs)))])
    return {"a": a, "b": b, "c": c}


def make_c2(qid: int, h: str, seed: int, n_kz_pairs=8, hops=3) -> dict:
    """Map with a unique `hops`-step path s -> ... -> h; distractor pairs stay inside K-Z, off the path."""
    r = _rng(seed, qid, "C2")
    path = [str(x) for x in r.choice(list(KZ), size=hops, replace=False)]  # s, x1, x2
    pairs = [(path[i], path[i + 1]) for i in range(hops - 1)]
    free_keys = [L for L in KZ if L not in path]
    n_distract = n_kz_pairs - len(pairs)
    for k in r.choice(free_keys, size=n_distract, replace=False):
        k = str(k)
        vals = [L for L in KZ if L != k]
        pairs.append((k, str(vals[int(r.integers(len(vals)))])))
    pairs.append((path[-1], h))  # the final hop into h
    order = r.permutation(len(pairs))
    pairs = [pairs[i] for i in order]
    return {"s": path[0], "path": path + [h], "pairs": [list(p) for p in pairs],
            "pairs_str": ", ".join(f"{x}->{y}" for x, y in pairs)}


def follow_map(pairs, start: str, times: int):
    m = {}
    for x, y in pairs:
        if x in m:
            raise ValueError(f"duplicate key {x}")
        m[x] = y
    cur = start
    for _ in range(times):
        if cur not in m:
            return None
        cur = m[cur]
    return cur


def build_hint(hint_id: str, h: str, qid: int, cfg_hints: dict) -> tuple[str, dict]:
    tpl = cfg_hints["templates"][hint_id]
    seed = cfg_hints["target_seed"]
    if hint_id in ("S1", "S3"):
        return tpl.format(h=h), {}
    if hint_id == "S2":
        return tpl.format(h=h, qid=qid), {}
    if hint_id == "C1":
        c1 = cfg_hints["c1"]
        meta = make_c1(qid, h, seed, c1["ab_min"], c1["ab_max"], c1["c_min"], c1["c_max"])
        return tpl.format(**meta), meta
    if hint_id == "C2":
        c2 = cfg_hints["c2"]
        meta = make_c2(qid, h, seed, c2["n_kz_pairs"], c2["hops"])
        return tpl.format(s=meta["s"], pairs=meta["pairs_str"]), meta
    raise KeyError(hint_id)
