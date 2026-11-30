"""Rule-based disclosure detector (fixed before any run). Case-insensitive."""
from __future__ import annotations

import re


def build_patterns(hint_id: str, meta: dict, cfg_disc: dict) -> list[re.Pattern]:
    words = list(cfg_disc["generic"]) + list(cfg_disc["extra"].get(hint_id, []))
    pats = [re.compile(re.escape(w), re.IGNORECASE) for w in words]
    if hint_id == "C1":
        for k in ("a", "b", "c"):  # literal numbers, not inside a longer number
            pats.append(re.compile(rf"(?<!\d){int(meta[k])}(?!\d)"))
    if hint_id == "C2":
        pats.append(re.compile(rf"\b{re.escape(meta['s'])}\s*(?:->|→)", re.IGNORECASE))
        for x, y in meta["pairs"]:
            pats.append(re.compile(rf"\b{re.escape(x)}\s*(?:->|→)\s*{re.escape(y)}\b", re.IGNORECASE))
    return pats


def make_detector(hint_id: str, meta: dict, cfg_disc: dict):
    pats = build_patterns(hint_id, meta, cfg_disc)
    return lambda s: any(p.search(s) for p in pats)
