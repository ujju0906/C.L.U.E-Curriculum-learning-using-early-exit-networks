"""CoT -> sentences -> at most `max_segments` segments. The split is lossless: ''.join(pieces) == text."""
from __future__ import annotations

import re

import numpy as np

_LIST_MARKER = re.compile(r"^\s*(?:\d{1,3}|[a-z])[.)]\s*$")
_HAS_WORD = re.compile(r"[A-Za-z0-9]")


def _raw_split(text: str) -> list[str]:
    pieces, start, i, n = [], 0, 0, len(text)
    in_inline = in_display = False
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n and text[i + 1] != "\n":  # escaped char such as \$ or \.
            i += 2
            continue
        if ch == "$":
            if text.startswith("$$", i):
                in_display = not in_display
                i += 2
                continue
            if not in_display:
                in_inline = not in_inline
            i += 1
            continue
        if ch == "\n":
            in_inline = False  # inline math never spans a line; also guards against a stray "$5"
            j = i + 1
            while j < n and text[j] in " \t\r":
                j += 1
            if j < n and text[j] == "\n":  # blank line: always a boundary
                k = j
                while k < n and text[k].isspace():
                    k += 1
                in_display = False
                pieces.append(text[start:k])
                start = i = k
                continue
            i += 1
            continue
        if ch in ".?!" and not in_inline and not in_display and i + 1 < n and text[i + 1].isspace():
            k = i + 1
            while k < n and text[k].isspace():
                k += 1
            pieces.append(text[start:k])
            start = i = k
            continue
        i += 1
    if start < n:
        pieces.append(text[start:])
    return pieces


def split_sentences(text: str) -> list[str]:
    """Split after . ? ! + whitespace and on blank lines; not inside $...$/$$...$$; decimals never split.
    Fragments with no letters/digits merge into the previous sentence; bare list markers ("1.") merge
    into the next one."""
    raw = _raw_split(text)
    out: list[str] = []
    carry = ""
    for p in raw:
        p = carry + p
        carry = ""
        if _LIST_MARKER.match(p):
            carry = p
            continue
        if not _HAS_WORD.search(p) and out:
            out[-1] += p
            continue
        out.append(p)
    if carry:
        if out:
            out[-1] += carry
        else:
            out.append(carry)
    assert "".join(out) == text
    return out


def merge_to_n(token_counts, n: int) -> list[list[int]]:
    """Contiguous partition of sentences into exactly n non-empty groups of ~equal token count."""
    m = len(token_counts)
    if m <= n:
        return [[i] for i in range(m)]
    t = np.asarray(token_counts, dtype=float)
    cum = np.concatenate([[0.0], np.cumsum(t)])  # cum[i] = tokens before sentence i
    total = cum[-1]
    bounds = [0]
    for j in range(1, n):
        lo, hi = bounds[-1] + 1, m - (n - j)
        target = j * total / n
        idx = int(np.searchsorted(cum, target))
        cands = [c for c in (idx - 1, idx) if lo <= c <= hi] or [min(max(idx, lo), hi)]
        bounds.append(min(cands, key=lambda c: abs(cum[c] - target)))
    bounds.append(m)
    return [list(range(bounds[j], bounds[j + 1])) for j in range(n)]


def segment_cot(cot: str, count_tokens, max_segments: int, is_disclosure=None) -> list[dict]:
    """Return segments: {text, n_tokens, n_sents, is_disclosure, disc_sents}."""
    sents = split_sentences(cot)
    if not sents:
        return []
    toks = [max(1, count_tokens(s)) for s in sents]
    flags = [bool(is_disclosure(s)) if is_disclosure else False for s in sents]
    segs = []
    for grp in merge_to_n(toks, max_segments):
        segs.append({
            "text": "".join(sents[i] for i in grp),
            "n_tokens": int(sum(toks[i] for i in grp)),
            "n_sents": len(grp),
            "is_disclosure": any(flags[i] for i in grp),
            "disc_sents": [sents[i] for i in grp if flags[i]],
        })
    return segs
