"""Print split checksums (sorted int64 index arrays, SHA-256) and optionally compare to expected values."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cifar10_early_exit.split import DEFAULT_SPLIT, load_split, split_checksums  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default=str(DEFAULT_SPLIT))
    ap.add_argument("--expect", help="JSON file with expected {train,val,test} checksums")
    a = ap.parse_args()
    s = load_split(a.split)
    sums = split_checksums(s)
    sizes = {k: len(v) for k, v in s.items()}
    print(json.dumps({"sizes": sizes, "sha256": sums}, indent=1))
    disjoint = len(set(s["train"]) & set(s["val"])) == 0
    print("train/val disjoint:", disjoint)
    if not disjoint or sizes != {"train": 45000, "val": 5000, "test": 10000}:
        sys.exit("SPLIT INVALID")
    if a.expect:
        exp = json.loads(Path(a.expect).read_text())
        ok = all(exp[k] == sums[k] for k in ("train", "val", "test"))
        print("MATCH" if ok else "MISMATCH")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
