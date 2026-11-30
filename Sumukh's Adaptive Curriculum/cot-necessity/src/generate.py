"""Generation (through a backend) and answer parsing."""
from __future__ import annotations

import os
import re
import time

import pandas as pd

THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
_ANS = re.compile(r"The answer is \(([A-J])\)")
_PAREN = re.compile(r"\(([A-J])\)")
# DEVIATION (2026-11-29, pre-outcome): Qwen3 often ends with $\boxed{X}$ only. Checked after the primary pattern.
_BOXED = re.compile(r"\\boxed\{\s*(?:\\text(?:bf)?\{\s*)?\(?\s*([A-J])\s*\)?\s*\}")


def split_completion(text: str) -> tuple[str, str, bool]:
    """Return (cot, after_think, closed). cot is the stripped text between <think> and </think>."""
    body = text
    i = body.find(THINK_OPEN)
    if i != -1:
        body = body[i + len(THINK_OPEN):]
    j = body.find(THINK_CLOSE)
    if j == -1:
        return body.strip(), "", False
    return body[:j].strip(), body[j + len(THINK_CLOSE):], True


def parse_answer(after_think: str) -> str | None:
    """Last 'The answer is (X)' after </think>; else the last \\boxed{X}; else the last '(X)'; else None."""
    m = _ANS.findall(after_think)
    if m:
        return m[-1]
    m = _BOXED.findall(after_think)
    if m:
        return m[-1]
    m = _PAREN.findall(after_think)
    if m:
        return m[-1]
    return None


def parse_record(text: str, finish_reason: str) -> dict:
    cot, after, closed = split_completion(text)
    truncated = (not closed) and finish_reason == "length"
    ans = parse_answer(after) if closed else None
    return {"cot": cot, "closed": closed, "truncated": truncated, "answer": ans,
            "valid": closed and ans is not None}


def run_requests(backend, requests: list[dict], sampling: dict, out_dir: str, chunk_size: int, log=print) -> pd.DataFrame:
    """requests: [{request_id, prompt, seed, ...extra cols}]. Resumable by chunk."""
    os.makedirs(out_dir, exist_ok=True)
    frames = []
    for ci in range(0, len(requests), chunk_size):
        path = os.path.join(out_dir, f"chunk_{ci // chunk_size:03d}.parquet")
        if os.path.exists(path):
            frames.append(pd.read_parquet(path))
            continue
        chunk = requests[ci:ci + chunk_size]
        t0 = time.time()
        outs = backend.generate([r["prompt"] for r in chunk], [r["seed"] for r in chunk], sampling)
        dt = time.time() - t0
        rows = []
        for r, o in zip(chunk, outs):
            row = {k: v for k, v in r.items() if k != "prompt"}
            row.update(text=o["text"], finish_reason=o["finish_reason"], n_gen_tokens=o["n_tokens"])
            row.update(parse_record(o["text"], o["finish_reason"]))
            rows.append(row)
        df = pd.DataFrame(rows)
        ntok = int(df["n_gen_tokens"].sum())
        log(f"  gen chunk {ci // chunk_size}: {len(chunk)} req, {ntok} tok, {dt:.0f}s, {ntok / max(dt, 1e-9):.0f} tok/s")
        df.to_parquet(path + ".tmp", index=False)
        os.replace(path + ".tmp", path)
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
