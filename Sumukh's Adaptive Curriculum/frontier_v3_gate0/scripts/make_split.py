"""Create the fixed v3 CIFAR-100 split (45k train / 5k val from the official train set; official 10k test).

The v2 split could not be recovered (see NOTES.md DEVIATION D1), so v3 uses its own fixed split,
generated once on the Mac, committed, and verified by checksum on the instance.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np

SPLIT_SEED = 20261129


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data/splits/cifar100_split_v3.npz"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and not a.force:
        raise SystemExit(f"{out} exists; refusing to overwrite (use --force only before any run)")
    perm = np.random.default_rng(SPLIT_SEED).permutation(50000)
    split = {"train": np.sort(perm[5000:]).astype(np.int64), "val": np.sort(perm[:5000]).astype(np.int64),
             "test": np.arange(10000, dtype=np.int64)}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **split)
    for k, v in split.items():
        print(k, len(v), hashlib.sha256(np.sort(v).astype(np.int64).tobytes()).hexdigest())


if __name__ == "__main__":
    main()
