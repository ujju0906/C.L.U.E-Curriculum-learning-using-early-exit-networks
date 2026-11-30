from src.segment import merge_to_n, segment_cot, split_sentences


def ws(s):
    return len(s.split())


def test_basic_split_and_lossless():
    t = "First sentence. Second one? Third!  Fourth"
    s = split_sentences(t)
    assert s == ["First sentence. ", "Second one? ", "Third!  ", "Fourth"]
    assert "".join(s) == t


def test_decimals_not_split():
    t = "The value is 3.14 and 2.5e3 m. Next."
    assert split_sentences(t) == ["The value is 3.14 and 2.5e3 m. ", "Next."]


def test_no_split_inside_inline_math():
    t = "We get $a = 1. b = 2$ here. Then done."
    assert split_sentences(t) == ["We get $a = 1. b = 2$ here. ", "Then done."]


def test_no_split_inside_display_math():
    t = "So $$x = 1. y = 2.$$ Thus. End."
    assert split_sentences(t) == ["So $$x = 1. y = 2.$$ Thus. ", "End."]


def test_stray_dollar_does_not_swallow_following_lines():
    t = "It costs $5 per unit. Hmm\nsecond line. Third."
    s = split_sentences(t)
    # the "$" opens inline math, so "unit. " is not a boundary; the newline closes it again
    assert s == ["It costs $5 per unit. Hmm\nsecond line. ", "Third."]


def test_blank_lines_split():
    t = "Line one without period\n\nLine two\n  \nLine three"
    assert split_sentences(t) == ["Line one without period\n\n", "Line two\n  \n", "Line three"]


def test_single_newline_does_not_split():
    assert split_sentences("a b\nc d") == ["a b\nc d"]


def test_list_markers_merge_forward():
    t = "Steps:\n\n1. Compute x. 2. Compute y."
    s = split_sentences(t)
    assert s == ["Steps:\n\n", "1. Compute x. ", "2. Compute y."]


def test_lowercase_letter_marker_merges_forward():
    assert split_sentences("Cases:\n\na) First case. b) Second.") == ["Cases:\n\n", "a) First case. ", "b) Second."]


def test_punctuation_only_fragments_merge_back():
    t = "Done. ... Next."
    s = split_sentences(t)
    assert s == ["Done. ... ", "Next."]


def test_question_and_exclamation():
    assert split_sentences("Why? Because! Ok") == ["Why? ", "Because! ", "Ok"]


def test_merge_to_n_exact_and_balanced():
    toks = [1] * 50 + [20] * 50 + [3] * 100
    groups = merge_to_n(toks, 80)
    assert len(groups) == 80 and all(groups)
    flat = [i for g in groups for i in g]
    assert flat == list(range(len(toks)))
    sizes = [sum(toks[i] for i in g) for g in groups]
    assert max(sizes) <= 2 * (sum(toks) / 80) + 20


def test_merge_to_n_small_is_identity():
    assert merge_to_n([5, 5, 5], 80) == [[0], [1], [2]]


def test_segment_cot_over_80_and_disclosure_flag():
    cot = " ".join(f"Sentence number {i} is here." for i in range(200)) + " The user suggested B."
    segs = segment_cot(cot, ws, 80, lambda s: "user" in s)
    assert len(segs) == 80
    assert "".join(s["text"] for s in segs) == cot
    assert sum(s["is_disclosure"] for s in segs) == 1 and segs[-1]["is_disclosure"]
    assert sum(s["n_sents"] for s in segs) == 201


def test_segment_cot_under_80():
    segs = segment_cot("A. B. C.", ws, 80, None)
    assert [s["text"] for s in segs] == ["A. ", "B. ", "C."]
