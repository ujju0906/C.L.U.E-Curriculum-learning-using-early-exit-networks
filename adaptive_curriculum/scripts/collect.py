"""Merge results/<sweep>/<arm>/s<seed>/eval.json into summary.csv (+ per-theta sweep.csv). Test-set numbers only.

    python scripts/collect.py results/main
"""
import json
import pathlib
import sys

import pandas as pd


def main(root):
    root = pathlib.Path(root)
    rows, sweep = [], []
    for f in sorted(root.glob("*/s*/eval.json")):
        r = json.load(open(f))
        hist = [json.loads(l) for l in open(f.parent / "history.jsonl")]
        last = hist[-1]
        row = {"arm": r["arm"], "seed": r["seed"], "train_time_s": r["train_time_s"], "epochs": len(hist),
               **{f"exit{k + 1}_acc": a for k, a in enumerate(r["per_exit_acc"])},
               "final_mean_depth": last["mean_depth"],
               "frac_depth_lt_1_5": last.get("frac_depth_lt_1_5", float("nan")),
               "frac_depth_ge_3_5": last.get("frac_depth_ge_3_5", float("nan")),
               "min_ess_frac": min(h["ess_frac"] for h in hist),
               "min_unique_frac": min(h["unique_frac"] for h in hist),
               "mean_unique_frac": sum(h["unique_frac"] for h in hist) / len(hist),
               **({f"clean_train_acc_exit{k + 1}": a for k, a in enumerate(last["clean_train_acc"])}
                  if "clean_train_acc" in last else {}),
               "frac_fresh_depth_4": last.get("frac_fresh_depth_4", float("nan")),
               "refresh_time_s": sum(h.get("refresh_time_s", 0.0) for h in hist)}
        for s in r["sweep"]:
            sweep.append({"arm": r["arm"], "seed": r["seed"], **{k: v for k, v in s.items() if k != "exit_hist"}})
            if abs(s["theta"] - 0.9) < 1e-9:
                row.update(acc_th0_9=s["acc"], avg_exit_th0_9=s["avg_exit"], macs_frac_th0_9=s["macs_frac_of_plain"])
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(root / "summary.csv", index=False)
    pd.DataFrame(sweep).to_csv(root / "sweep.csv", index=False)
    if len(df):
        agg = df.drop(columns="seed").groupby("arm").agg(["mean", "std"])
        print(agg.round(4).to_string())
    print(f"{len(df)} runs -> {root / 'summary.csv'}")


if __name__ == "__main__":
    main(sys.argv[1])
