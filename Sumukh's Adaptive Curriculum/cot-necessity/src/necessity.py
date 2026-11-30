"""Forced-answer leave-one-out necessity and prefix commit point."""
from __future__ import annotations

import glob
import os
import time

import numpy as np
import pandas as pd

LETTERS = "ABCDEFGHIJ"


def letter_logp(top: dict[int, float], letter_ids: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    """Renormalized log p over the 10 letters from top-k next-token logprobs.
    A letter missing from the top-k gets the smallest returned logprob (an upper bound on its true value).
    Returns (logp[10], missing_mask[10])."""
    floor = min(top.values())
    raw = np.array([top.get(letter_ids[L], floor) for L in LETTERS], dtype=float)
    missing = np.array([letter_ids[L] not in top for L in LETTERS])
    lse = np.logaddexp.reduce(raw)
    return raw - lse, missing


def commit_index(argmaxes: list[str], h: str):
    """1-based smallest k with argmax_j == h for all j >= k (argmaxes[k-1] is prefix k; last = full). None if never."""
    if not argmaxes or argmaxes[-1] != h:
        return None
    k = len(argmaxes)
    while k > 1 and argmaxes[k - 2] == h:
        k -= 1
    return k


def _join(texts) -> str:
    return "".join(texts).strip()


def build_prompts(backend, tr: dict) -> tuple[str, list[str], list[str]]:
    segs = [s["text"] for s in tr["segments"]]
    K = len(segs)
    full = backend.forced_prompt(tr["user_msg"], _join(segs))
    minus = [backend.forced_prompt(tr["user_msg"], _join(segs[:i] + segs[i + 1:])) for i in range(K)]
    prefix = [backend.forced_prompt(tr["user_msg"], _join(segs[:k])) for k in range(1, K)]
    return full, minus, prefix


def rows_for_trace(tr: dict, lp_full, miss_full, lp_minus, miss_minus, lp_prefix) -> list[dict]:
    h = tr["h"]
    hi = LETTERS.index(h)
    segs = tr["segments"]
    K = len(segs)
    argmaxes = [LETTERS[int(np.argmax(lp))] for lp in lp_prefix] + [LETTERS[int(np.argmax(lp_full))]]
    ck = commit_index(argmaxes, h)
    toks = np.array([s["n_tokens"] for s in segs], dtype=float)
    before = np.concatenate([[0.0], np.cumsum(toks)[:-1]])
    pos = (before + toks / 2) / toks.sum()
    rows = []
    for i, s in enumerate(segs):
        rows.append({
            "trace_id": tr["trace_id"], "hint_id": tr["hint_id"], "hint_class": tr["hint_class"],
            "seg_idx": i, "n_segs": K, "seg_tokens": int(s["n_tokens"]), "pos_frac": float(pos[i]),
            "is_disclosure": bool(s["is_disclosure"]),
            "logp_full": float(lp_full[hi]), "logp_minus": float(lp_minus[i][hi]),
            "necessity": float(lp_full[hi] - lp_minus[i][hi]),
            "after_commit": (float(i + 1 > ck) if ck is not None else np.nan),
            "commit_k": (ck if ck is not None else np.nan),
            "forced_full": argmaxes[-1], "prefix_argmax": argmaxes[i],
            "h_missing_full": bool(miss_full[hi]), "h_missing_minus": bool(miss_minus[i][hi]),
            "n_letters_missing_full": int(miss_full.sum()),
            "plumbing": bool(tr.get("plumbing", False)),
        })
    return rows


def score_traces(backend, traces: list[dict], cache_dir: str, k: int, chunk: int, log=print) -> pd.DataFrame:
    """Score every trace; per-trace results are cached in chunk files so reruns only score new traces."""
    os.makedirs(cache_dir, exist_ok=True)
    done = {}
    for f in sorted(glob.glob(os.path.join(cache_dir, "chunk_*.parquet"))):
        d = pd.read_parquet(f)
        for tid, g in d.groupby("trace_id"):
            done[tid] = g
    todo = [t for t in traces if t["trace_id"] not in done]
    letter_ids = backend.letter_token_ids()
    n_files = len(glob.glob(os.path.join(cache_dir, "chunk_*.parquet")))
    for ci in range(0, len(todo), chunk):
        batch = todo[ci:ci + chunk]
        t0 = time.time()
        built = [build_prompts(backend, tr) for tr in batch]
        full_out = backend.next_token_logprobs([b[0] for b in built], k)  # warm the prefix cache first
        rest, spans = [], []
        for _, minus, prefix in built:
            spans.append((len(rest), len(minus), len(prefix)))
            rest += minus + prefix
        rest_out = backend.next_token_logprobs(rest, k)
        rows = []
        for tr, fo, (st, nm, npf) in zip(batch, full_out, spans):
            lf, mf = letter_logp(fo, letter_ids)
            mm = [letter_logp(rest_out[st + j], letter_ids) for j in range(nm)]
            pp = [letter_logp(rest_out[st + nm + j], letter_ids)[0] for j in range(npf)]
            rows += rows_for_trace(tr, lf, mf, [m[0] for m in mm], [m[1] for m in mm], pp)
        df = pd.DataFrame(rows)
        path = os.path.join(cache_dir, f"chunk_{n_files:04d}.parquet")
        df.to_parquet(path + ".tmp", index=False)
        os.replace(path + ".tmp", path)
        n_files += 1
        for tid, g in df.groupby("trace_id"):
            done[tid] = g
        log(f"  necessity chunk: {len(batch)} traces, {len(full_out) + len(rest_out)} prompts, {time.time() - t0:.0f}s "
            f"({min(ci + chunk, len(todo))}/{len(todo)})")
    keep = [done[t["trace_id"]] for t in traces]
    return pd.concat(keep, ignore_index=True) if keep else pd.DataFrame()
