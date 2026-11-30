"""Frozen-backbone halting head: a tiny learned 'stop or continue' rule.

Trained on the calibration half of the test set, evaluated on the other half.
At each compute budget, the halting threshold is chosen on the calibration half only.

Usage:
    python halting_head.py --inputs "outputs/*.npz" --results_dir results
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier

import common
from config import BUDGET_THETAS, EXIT_COSTS, HEAD_SEEDS, NUM_EXITS, SPLIT_SEED


def stop_labels(correct):
    """Label 1 (stop) if this exit is right, or if no deeper exit would fix it."""
    num_exits, n = correct.shape
    labels = np.zeros((num_exits, n), dtype=int)
    for k in range(num_exits):
        deeper_helps = np.zeros(n, dtype=bool)
        for j in range(k + 1, num_exits):
            deeper_helps = deeper_helps | correct[j]
        labels[k] = (correct[k] | (~deeper_helps)).astype(int)
    return labels


def train_head(features, labels, seed):
    """Train one small MLP shared across exits (the last exit is excluded: it always stops)."""
    num_features = features.shape[-1]
    x = features[:NUM_EXITS - 1].reshape(-1, num_features)
    y = labels[:NUM_EXITS - 1].reshape(-1)
    head = MLPClassifier(hidden_layer_sizes=(32,), alpha=1e-4, max_iter=500,
                         early_stopping=True, random_state=seed)
    head.fit(x, y)
    return head


def stop_scores(head, features):
    num_exits, n, num_features = features.shape
    probs = head.predict_proba(features.reshape(-1, num_features))
    stop_col = list(head.classes_).index(1)
    scores = probs[:, stop_col].reshape(num_exits, n)
    scores[num_exits - 1] = 1.0
    return scores


def pick_threshold(scores, correct, budget):
    """Most accurate threshold whose average cost stays within the budget."""
    best_t = 0.0
    best_acc = -1.0
    for t in common.THRESHOLDS:
        acc, cost, _ = common.run_policy(scores, t, correct, EXIT_COSTS)
        if cost <= budget + 1e-9 and acc > best_acc:
            best_t = t
            best_acc = acc
    return best_t


def decision_accuracy(scores, labels):
    """How often the head's stop/continue call matches the label (exits 1 to K-1)."""
    predicted = scores[:NUM_EXITS - 1] >= 0.5
    return (predicted == labels[:NUM_EXITS - 1].astype(bool)).mean() * 100


def run_one(path, plot_dir):
    name = common.model_name(path)
    probs, preds, correct, labels = common.load_outputs(path)
    features = common.exit_features(probs, preds)
    targets = stop_labels(correct)
    confidence = probs.max(axis=-1)

    calib, evals = common.split_indices(len(labels), SPLIT_SEED)

    rows = []
    first_curve = None
    for seed in HEAD_SEEDS:
        head = train_head(features[:, calib], targets[:, calib], seed)
        calib_scores = stop_scores(head, features[:, calib])
        eval_scores = stop_scores(head, features[:, evals])
        decision_acc = decision_accuracy(eval_scores, targets[:, evals])

        for theta in BUDGET_THETAS:
            _, budget, _ = common.run_policy(confidence[:, calib], theta, correct[:, calib], EXIT_COSTS)
            tau = pick_threshold(calib_scores, correct[:, calib], budget)

            conf_acc, conf_cost, _ = common.run_policy(confidence[:, evals], theta, correct[:, evals], EXIT_COSTS)
            halt_acc, halt_cost, _ = common.run_policy(eval_scores, tau, correct[:, evals], EXIT_COSTS)

            rows.append({
                "name": name,
                "group": common.group_name(name),
                "head_seed": seed,
                "theta": theta,
                "tau": tau,
                "conf_acc": conf_acc,
                "conf_cost": conf_cost,
                "halt_acc": halt_acc,
                "halt_cost": halt_cost,
                "acc_diff": halt_acc - conf_acc,
                "cost_diff": halt_cost - conf_cost,
                "head_decision_acc": decision_acc,
            })

        if first_curve is None:
            first_curve = common.sweep_policy(eval_scores, correct[:, evals], EXIT_COSTS)

    conf_curve = common.sweep_policy(confidence[:, evals], correct[:, evals], EXIT_COSTS)
    oracle_acc, oracle_cost = common.oracle_point(correct[:, evals], EXIT_COSTS)

    plt.figure(figsize=(6, 4.5))
    plt.plot(conf_curve[:, 2], conf_curve[:, 1], label="confidence threshold")
    plt.plot(first_curve[:, 2], first_curve[:, 1], label=f"halting head (seed {HEAD_SEEDS[0]})")
    plt.scatter([oracle_cost], [oracle_acc], marker="*", s=150, zorder=3, label="oracle")
    plt.xlabel("average compute (fraction of full network)")
    plt.ylabel("accuracy (%) on evaluation half")
    plt.title(name)
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"halting_{name}.png"), dpi=150)
    plt.close()

    return rows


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

    all_rows = []
    for path in paths:
        all_rows.extend(run_one(path, plot_dir))

    per_run = pd.DataFrame(all_rows)
    per_run.to_csv(os.path.join(args.results_dir, "halting_per_run.csv"), index=False)

    value_cols = ["conf_acc", "conf_cost", "halt_acc", "halt_cost", "acc_diff",
                  "cost_diff", "head_decision_acc"]
    by_group = per_run.groupby(["group", "theta"])[value_cols].agg(["mean", "std"])
    by_group.to_csv(os.path.join(args.results_dir, "halting_by_group.csv"))

    summary = per_run.groupby(["group", "theta"])[["conf_acc", "halt_acc", "acc_diff",
                                                    "conf_cost", "halt_cost"]].mean()
    print(summary.round(3).to_string())
    print(f"\nSaved CSVs and plots to {args.results_dir}/")


if __name__ == "__main__":
    main()
