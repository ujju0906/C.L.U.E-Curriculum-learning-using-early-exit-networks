"""Oracle diagnostic: how much room is there to exit better? No training needed.

Usage:
    python oracle_analysis.py --inputs "outputs/*.npz" --results_dir results
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common
from config import EXIT_COSTS, MAIN_THETA, NUM_EXITS


def analyze(path):
    name = common.model_name(path)
    probs, preds, correct, labels = common.load_outputs(path)
    confidence = probs.max(axis=-1)

    row = {"name": name, "group": common.group_name(name), "num_samples": len(labels)}
    for k in range(NUM_EXITS):
        row[f"exit{k + 1}_acc"] = correct[k].mean() * 100

    for key, value in common.bucket_fractions(correct).items():
        row[f"pct_{key}"] = value * 100

    oracle_acc, oracle_cost = common.oracle_point(correct, EXIT_COSTS)
    row["oracle_acc"] = oracle_acc
    row["oracle_cost"] = oracle_cost

    conf_acc, conf_cost, fractions = common.run_policy(confidence, MAIN_THETA, correct, EXIT_COSTS)
    row["conf_acc"] = conf_acc
    row["conf_cost"] = conf_cost
    for k in range(NUM_EXITS):
        row[f"conf_pct_exit{k + 1}"] = fractions[k] * 100

    curve = common.sweep_policy(confidence, correct, EXIT_COSTS)
    final_acc = row[f"exit{NUM_EXITS}_acc"]
    row["conf_cost_to_match_final"] = common.min_cost_for_accuracy(curve, final_acc - 0.5)
    row["oracle_acc_gain_over_final"] = oracle_acc - final_acc
    row["oracle_acc_gain_over_conf"] = oracle_acc - conf_acc

    return row, curve


def plot_model(row, curve, plot_dir):
    plt.figure(figsize=(6, 4.5))
    plt.plot(curve[:, 2], curve[:, 1], label="confidence threshold sweep")
    plt.scatter([row["conf_cost"]], [row["conf_acc"]], marker="o", zorder=3,
                label=f"confidence θ={MAIN_THETA}")
    plt.scatter([1.0], [row[f"exit{NUM_EXITS}_acc"]], marker="s", zorder=3, label="always final exit")
    plt.scatter([row["oracle_cost"]], [row["oracle_acc"]], marker="*", s=150, zorder=3, label="oracle")
    plt.xlabel("average compute (fraction of full network)")
    plt.ylabel("accuracy (%)")
    plt.title(row["name"])
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"tradeoff_{row['name']}.png"), dpi=150)
    plt.close()


def plot_groups(per_model, curves, plot_dir):
    plt.figure(figsize=(6.5, 4.5))
    for group in sorted(per_model["group"].unique()):
        names = per_model.loc[per_model["group"] == group, "name"]
        stacked = []
        for name in names:
            stacked.append(curves[name])
        mean_curve = np.mean(np.stack(stacked), axis=0)
        line = plt.plot(mean_curve[:, 2], mean_curve[:, 1], label=f"{group} (confidence)")
        subset = per_model[per_model["group"] == group]
        plt.scatter([subset["oracle_cost"].mean()], [subset["oracle_acc"].mean()],
                    marker="*", s=150, color=line[0].get_color(), label=f"{group} (oracle)")
    plt.xlabel("average compute (fraction of full network)")
    plt.ylabel("accuracy (%)")
    plt.title("Accuracy vs compute, mean over seeds")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "tradeoff_by_group.png"), dpi=150)
    plt.close()

    bucket_cols = ["pct_always_correct", "pct_rescued", "pct_never_correct",
                   "pct_overthinking", "pct_unstable"]
    means = per_model.groupby("group")[bucket_cols].mean()
    means.columns = [c.replace("pct_", "") for c in bucket_cols]
    means.plot(kind="bar", figsize=(7, 4.5))
    plt.ylabel("% of test images")
    plt.title("Where images get answered correctly, mean over seeds")
    plt.xticks(rotation=20, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "buckets_by_group.png"), dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", default="outputs/*.npz")
    parser.add_argument("--results_dir", default="results")
    args = parser.parse_args()

    paths = sorted(glob.glob(args.inputs))
    if len(paths) == 0:
        raise SystemExit(f"No files match {args.inputs}")

    plot_dir = os.path.join(args.results_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    rows = []
    curves = {}
    for path in paths:
        row, curve = analyze(path)
        rows.append(row)
        curves[row["name"]] = curve
        plot_model(row, curve, plot_dir)

    per_model = pd.DataFrame(rows)
    per_model.to_csv(os.path.join(args.results_dir, "oracle_per_model.csv"), index=False)

    numeric_cols = per_model.columns.drop(["name", "group"])
    by_group = per_model.groupby("group")[numeric_cols].agg(["mean", "std"])
    by_group.to_csv(os.path.join(args.results_dir, "oracle_by_group.csv"))

    plot_groups(per_model, curves, plot_dir)

    show = ["name", f"exit{NUM_EXITS}_acc", "conf_acc", "conf_cost", "oracle_acc",
            "oracle_cost", "pct_rescued", "pct_overthinking", "pct_never_correct"]
    print(per_model[show].round(2).to_string(index=False))
    print(f"\nSaved CSVs and plots to {args.results_dir}/")


if __name__ == "__main__":
    main()
