"""Torch-free split helpers (usable on the Mac)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SPLIT = REPO_ROOT / "data" / "splits" / "cifar100_split_v3.npz"


def load_split(path=DEFAULT_SPLIT) -> dict:
    z = np.load(path)
    return {k: z[k].astype(np.int64) for k in ("train", "val", "test")}


def split_checksums(split: dict) -> dict:
    """SHA-256 of the sorted index array as int64 bytes (brief section 2.3)."""
    return {k: hashlib.sha256(np.sort(np.asarray(split[k], dtype=np.int64)).tobytes()).hexdigest()
            for k in ("train", "val", "test")}
