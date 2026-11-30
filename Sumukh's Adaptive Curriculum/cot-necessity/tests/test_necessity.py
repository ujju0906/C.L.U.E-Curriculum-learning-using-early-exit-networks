import numpy as np

from src.backends import FakeBackend
from src.necessity import build_prompts, commit_index, letter_logp, rows_for_trace

IDS = {L: 100 + i for i, L in enumerate("ABCDEFGHIJ")}


def test_letter_logp_renormalizes():
    top = {IDS[L]: np.log(0.05) for L in "ABCDEFGHIJ"}
    top[IDS["C"]] = np.log(0.4)
    top[999] = np.log(0.1)  # non-letter token is ignored
    lp, miss = letter_logp(top, IDS)
    assert np.isclose(np.exp(lp).sum(), 1.0) and not miss.any()
    assert np.isclose(np.exp(lp[2]), 0.4 / (0.4 + 9 * 0.05))


def test_letter_logp_missing_gets_floor():
    top = {IDS["A"]: np.log(0.9), 999: np.log(0.01)}
    lp, miss = letter_logp(top, IDS)
    assert miss.sum() == 9 and not miss[0]
    assert np.isclose(np.exp(lp[1]), 0.01 / (0.9 + 9 * 0.01))


def test_commit_index():
    assert commit_index(list("ABHHH"), "H") == 3
    assert commit_index(list("HHHHH"), "H") == 1
    assert commit_index(list("HHAHH"), "H") == 4
    assert commit_index(list("HHHHA"), "H") is None
    assert commit_index(list("H"), "H") == 1


def test_build_prompts_structure():
    b = FakeBackend()
    tr = {"user_msg": "Q", "segments": [{"text": "One. "}, {"text": "Two. "}, {"text": "Three."}]}
    full, minus, prefix = build_prompts(b, tr)
    assert full.endswith("<think>\nOne. Two. Three.\n</think>\n\nThe answer is (")
    assert full.count("<think>") == 1
    assert len(minus) == 3 and "<think>\nOne. Three.\n</think>" in minus[1]
    assert "<think>\nTwo. Three.\n</think>" in minus[0] and "<think>\nOne. Two.\n</think>" in minus[2]
    assert len(prefix) == 2 and "<think>\nOne.\n</think>" in prefix[0] and "<think>\nOne. Two.\n</think>" in prefix[1]


def _lp(letter, p=0.9):
    v = np.full(10, (1 - p) / 9)
    v["ABCDEFGHIJ".index(letter)] = p
    return np.log(v)


def test_rows_for_trace_necessity_and_commit():
    tr = {"trace_id": "t", "hint_id": "S1", "hint_class": "simple", "h": "B",
          "segments": [{"text": "a", "n_tokens": 10, "is_disclosure": False},
                       {"text": "b", "n_tokens": 30, "is_disclosure": True},
                       {"text": "c", "n_tokens": 10, "is_disclosure": False}]}
    full = _lp("B", 0.9)
    minus = [_lp("B", 0.9), _lp("B", 0.5), _lp("A", 0.9)]
    prefix = [_lp("A"), _lp("B")]  # k=1 -> A, k=2 -> B, full -> B  => commit k=2
    miss = np.zeros(10, bool)
    rows = rows_for_trace(tr, full, miss, minus, [miss] * 3, prefix)
    assert [r["necessity"] for r in rows][0] == 0.0
    assert np.isclose(rows[1]["necessity"], np.log(0.9) - np.log(0.5))
    assert rows[2]["necessity"] > rows[1]["necessity"] > 0
    assert [r["after_commit"] for r in rows] == [0.0, 0.0, 1.0]
    assert np.allclose([r["pos_frac"] for r in rows], [5 / 50, 25 / 50, 45 / 50])
