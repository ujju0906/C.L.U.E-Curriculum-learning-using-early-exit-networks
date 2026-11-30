"""Run: PYTHONPATH=src python tests/test_data.py"""
import random

from lc.data import arith, countdown
from lc.data.curriculum import AdaptiveE2HSampler, RandomSampler, lambda_at
from lc.data.tasks import build_splits, make_prompt

CD = {"numbers": [3, 5, 12], "target": 27}
COUNTDOWN_CASES = [
    ("3*5+12", True), ("12+3*5", True), ("(12+3*5)", True), ("5*3+12", True),
    ("3*5+12 = 27", True), (" 12 + 5 * 3 ", True), ("12×3-5*... ", False),
    ("3*5", False),                 # missing a number
    ("3*5+12+3", False),            # number used twice
    ("3*5+13", False),              # wrong number
    ("3*5-12", False),              # wrong value
    ("3**5+12", False),             # pow not allowed
    ("__import__('os')", False),    # not arithmetic
    ("3*5+12; 1", False),           # statements
    ("", False), ("27", False),
    ("12/0+3*5", False),            # div by zero
    ("(12-3)*5-18", False),         # 18 not given
    ("x+3*5", False),
    ("3.0*5+12", False),            # floats not allowed
    ("-3*5+12", False),             # unary minus not allowed
    ("(3+5)*12/12+19", False),
]


def test_countdown_verifier():
    for ans, want in COUNTDOWN_CASES:
        assert countdown.verify(ans, CD) == want, (ans, want)
    assert countdown.verify("(8/4)*3", {"numbers": [8, 4, 3], "target": 6})
    assert countdown.verify("8/(4/3)", {"numbers": [8, 4, 3], "target": 6})  # Fraction arithmetic


def test_arith_verifier():
    ex = {"expr": "3 + 4 * 2", "target": 11}
    assert arith.verify(" 11", ex) and arith.verify("11\n\n5 + 2 = 7", ex)
    assert not arith.verify(" 14", ex) and not arith.verify(" ", ex) and not arith.verify("\n11", ex)
    assert arith.verify(" -3", {"expr": "2 - 5", "target": -3})


def test_generators():
    rng = random.Random(0)
    for n in (2, 3, 4):
        for _ in range(200):
            ex = countdown.generate_one(rng, n)
            assert len(ex["numbers"]) == n and countdown.verify(ex["solution"], ex)
    for m in (1, 2, 3, 4):
        for _ in range(200):
            ex = arith.generate_one(rng, m)
            assert arith.verify(f" {ex['target']}", ex)


def test_splits_disjoint():
    for task, levels in (("countdown", [2, 3, 4]), ("arith", [1, 2, 3, 4])):
        mod = {"countdown": countdown, "arith": arith}[task]
        s = build_splits(task, levels, 300, 50, 100)
        keys = {sp: {mod.key(e) for lv in levels for e in s[sp][lv]} for sp in ("train", "val", "test")}
        assert not keys["train"] & keys["test"] and not keys["val"] & keys["test"]
        assert not keys["train"] & keys["val"]
        shot_keys = {mod.key(e) for e in s["shots"]}
        assert not shot_keys & (keys["train"] | keys["test"] | keys["val"])
        s2 = build_splits(task, levels, 300, 50, 100)
        assert s2["test"] == s["test"], "splits must be deterministic"
        p = make_prompt(task, s["shots"], s["test"][levels[0]][0])
        assert p.endswith("Answer:") or p.endswith("=")


def test_curriculum():
    pools = {2: ["a"], 3: ["b"], 4: ["c"]}
    s = AdaptiveE2HSampler(pools, total_steps=100, rng=random.Random(0), threshold=0.5, window=2,
                           min_dwell=3, max_dwell_frac=0.2)
    assert set(s.sample(0, 50)) == {"a"}
    for step in range(3):
        s.update(step, [(2, True)] * 10)
    assert s.state()["frontier"] == 3 and s.unlocks[0]["reason"] == "ready"
    assert set(s.sample(3, 200)) == {"a", "b"}
    for step in range(3, 3 + 20):           # never ready -> forced unlock after max_dwell=20
        s.update(step, [(3, False)] * 10)
    assert s.state()["frontier"] == 4 and s.unlocks[1]["reason"] == "max_dwell"
    assert set(s.sample(30, 300)) == {"a", "b", "c"}
    r = RandomSampler(pools, 100, random.Random(0))
    assert set(r.sample(0, 300)) == {"a", "b", "c"}
    assert lambda_at(0, 100, 0.1, "linear_warmup") == 0.0
    assert abs(lambda_at(37, 100, 0.1, "linear_warmup") - 0.048) < 1e-9
    assert lambda_at(60, 100, 0.1, "linear_warmup") == 0.1 == lambda_at(0, 100, 0.1, "const")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
