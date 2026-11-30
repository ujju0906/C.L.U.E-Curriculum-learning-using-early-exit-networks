"""Collect every <root>/<arm>/s<seed>/eval.json into <root>/summary.csv (stdlib only)."""
import argparse
import csv
import json
import sys
from pathlib import Path

FIELDS = (["arm", "seed", "regime", "score", "phi", "epochs", "n_train"]
          + [f"acc_exit{k}" for k in range(1, 5)] + ["auc"]
          + [f"val_acc_exit{k}" for k in range(1, 5)]
          + [f"ess_exit{k}" for k in range(1, 5)]
          + [f"maxmean_exit{k}" for k in range(1, 5)]
          + ["wall_minutes", "code_commit", "gpu"])


def row(ev):
    r = {k: ev.get(k) for k in ("arm", "seed", "regime", "score", "phi", "epochs", "n_train", "auc", "wall_minutes",
                                "code_commit", "gpu")}
    for k in range(4):
        r[f"acc_exit{k + 1}"] = ev["test_acc_per_exit"][k]
        r[f"val_acc_exit{k + 1}"] = ev["final_val_acc_per_exit"][k]
        r[f"ess_exit{k + 1}"] = ev["mean_weight_ess_per_exit"][k]
        r[f"maxmean_exit{k + 1}"] = ev["mean_weight_max_over_mean_per_exit"][k]
    return {k: ("" if v is None else v) for k, v in r.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/frontier_v3")
    ap.add_argument("--expect", type=int, help="fail unless exactly this many eval.json files")
    a = ap.parse_args()
    root = Path(a.root)
    files = sorted(root.glob("*/s*/eval.json"))
    rows = sorted((row(json.loads(f.read_text())) for f in files), key=lambda r: (r["arm"], int(r["seed"])))
    out = root / "summary.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} runs -> {out}")
    if a.expect is not None and len(rows) != a.expect:
        sys.exit(f"expected {a.expect} eval.json files, found {len(rows)}")


if __name__ == "__main__":
    main()
