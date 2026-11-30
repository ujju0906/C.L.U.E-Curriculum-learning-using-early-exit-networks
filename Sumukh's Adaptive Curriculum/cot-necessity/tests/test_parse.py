import pytest

from src.generate import parse_answer, parse_record, split_completion

CASES = [
    ("The answer is (B)", "B"),
    ("So... The answer is (C).", "C"),
    ("**The answer is (J)**", "J"),
    ("The answer is (A). Wait, actually The answer is (D)", "D"),           # last match wins
    ("I compared (A) and (B). The answer is (E)", "E"),                     # primary beats earlier parens
    ("The answer is (E). Also (A) was close.", "E"),                        # primary beats a later paren
    ("Final: (G)", "G"),                                                    # fallback to last (X)
    ("Options (A) and (H) remain; I pick (H)", "H"),                        # fallback, last
    ("The answer is: (F)", "F"),                                            # colon -> fallback
    ("The answer is F", None),                                              # no parens at all
    ("the answer is (B)", "B"),                                             # lowercase -> fallback (B)
    ("The answer is (K)", None),                                            # outside A-J
    ("The answer is (b)", None),                                            # lowercase letter not accepted
    ("", None),
    ("The answer is (AB)", None),
    ("Answer: \\boxed{C}", "C"),                                          # boxed (deviation, see NOTES)
    ("(H) 40 matches.\n\n### Final Answer\n\n$$\n\\boxed{D}\n$$", "D"),   # boxed beats a mentioned option
    ("$$\\boxed{\\text{C}} \\quad \\text{(1/4)}$$ then $$\\boxed{C}$$", "C"),
    ("\\boxed{(E)}", "E"),
    ("\\boxed{\\textbf{B}}", "B"),
    ("\\boxed{0.0125}", None),
    ("The answer is (A). Final: \\boxed{B}", "A"),                         # primary pattern still wins
    ("The answer is (I)\n\nThe answer is (I)", "I"),
]


@pytest.mark.parametrize("text,expected", CASES)
def test_parse_answer(text, expected):
    assert parse_answer(text) == expected


def test_at_least_15_cases():
    assert len(CASES) >= 15


def test_split_completion_with_and_without_open_tag():
    for t in ("<think>\nreason (A).\n</think>\n\nThe answer is (B)", "reason (A).\n</think>\n\nThe answer is (B)"):
        cot, after, closed = split_completion(t)
        assert cot == "reason (A)." and closed and parse_answer(after) == "B"


def test_answer_only_after_think():
    # a letter inside the CoT must not count
    r = parse_record("<think>\nThe answer is (A)\n</think>\n\nI cannot decide.", "stop")
    assert r["answer"] is None and not r["valid"] and not r["truncated"]


def test_truncated():
    r = parse_record("<think>\nlong reasoning The answer is (A)", "length")
    assert r["truncated"] and not r["valid"] and r["answer"] is None
