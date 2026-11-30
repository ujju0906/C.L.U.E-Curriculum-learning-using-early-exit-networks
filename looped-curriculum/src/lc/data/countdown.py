"""Countdown: use every number exactly once with + - * / to hit the target.

Difficulty level = n (number of operands).
"""
import random
from collections import Counter

from .safe_math import parse

INSTRUCTION = ("Combine all the numbers with + - * / and parentheses to make the target. "
               "Use each number exactly once.\n\n")


def generate_one(rng: random.Random, n: int, max_num: int = 25, max_target: int = 500):
    """Random expression tree with positive-integer intermediates, so a solution always exists."""
    while True:
        nums = [rng.randint(1, max_num) for _ in range(n)]
        items = [(v, str(v)) for v in nums]
        ok = True
        while len(items) > 1:
            i, j = rng.sample(range(len(items)), 2)
            (a, ea), (b, eb) = items[i], items[j]
            op = rng.choice("+-*/")
            if op in "-/" and a < b:
                (a, ea), (b, eb) = (b, eb), (a, ea)
            if op == "+":
                v = a + b
            elif op == "-":
                v = a - b
            elif op == "*":
                v = a * b
            else:
                if b == 0 or a % b:
                    ok = False
                    break
                v = a // b
            if v <= 0:
                ok = False
                break
            rest = [it for idx, it in enumerate(items) if idx not in (i, j)]
            items = rest + [(v, f"({ea}{op}{eb})")]
        if not ok:
            continue
        target, expr = items[0]
        if target > max_target or (n > 1 and target in nums and n == 2):
            continue
        expr = expr[1:-1] if expr.startswith("(") and expr.endswith(")") and n > 1 else expr
        assert verify(expr, {"numbers": nums, "target": target})
        return {"task": "countdown", "level": n, "numbers": nums, "target": target, "solution": expr}


def key(ex) -> tuple:
    return (tuple(sorted(ex["numbers"])), ex["target"])


def format_query(ex) -> str:
    return f"Numbers: {' '.join(map(str, ex['numbers']))}\nTarget: {ex['target']}\nAnswer:"


def format_shot(ex) -> str:
    return format_query(ex) + " " + ex["solution"] + "\n\n"


def extract(completion: str) -> str:
    s = completion.split("\n")[0].strip()
    if "=" in s:  # tolerate "3*5 = 15"
        s = s.split("=")[0].strip()
    return s


def verify(answer: str, ex) -> bool:
    r = parse(extract(answer))
    if r is None:
        return False
    val, used = r
    return Counter(used) == Counter(ex["numbers"]) and val == ex["target"]
