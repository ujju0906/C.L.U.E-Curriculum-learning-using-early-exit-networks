"""Multi-step arithmetic: compute an integer expression, answer directly.

Difficulty level = number of operators (1..4).
"""
import random
import re

from .safe_math import parse

INSTRUCTION = "Compute the value of each expression.\n\n"


def generate_one(rng: random.Random, m: int, lo: int = 2, hi: int = 20, max_abs: int = 999):
    while True:
        nums = [rng.randint(lo, hi) for _ in range(m + 1)]
        ops = [rng.choice("+-*") for _ in range(m)]
        if ops.count("*") > 2:
            continue
        toks = [str(nums[0])]
        for o, x in zip(ops, nums[1:]):
            toks += [o, str(x)]
        # optional parentheses around a sub-span of >= 2 numbers (not the whole thing)
        if m >= 2 and rng.random() < 0.5:
            i = rng.randint(0, m - 1)
            j = rng.randint(i + 1, min(m, i + 2))
            if not (i == 0 and j == m):
                toks[2 * i] = "(" + toks[2 * i]
                toks[2 * j] = toks[2 * j] + ")"
        expr = " ".join(toks)
        r = parse(expr.replace(" ", ""))
        if r is None:
            continue
        val = r[0]
        if val.denominator != 1 or abs(val) > max_abs:
            continue
        return {"task": "arith", "level": m, "expr": expr, "target": int(val)}


def key(ex) -> tuple:
    return (ex["expr"],)


def format_query(ex) -> str:
    return f"{ex['expr']} ="


def format_shot(ex) -> str:
    return format_query(ex) + f" {ex['target']}\n\n"


_INT = re.compile(r"-?\d+")


def extract(completion: str) -> str:
    m = _INT.search(completion.split("\n")[0])
    return m.group(0) if m else ""


def verify(answer: str, ex) -> bool:
    s = extract(answer)
    return s != "" and int(s) == ex["target"]
