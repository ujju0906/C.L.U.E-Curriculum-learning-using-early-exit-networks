"""Shared helpers for the oracle diagnostic and the halting head."""
import os

import numpy as np

from config import NUM_EXITS

# Thresholds swept to trace accuracy-compute curves.
THRESHOLDS = np.concatenate([np.linspace(0.0, 0.99, 100), [0.995, 0.999, 1.0001]])


def softmax(logits):
    shifted = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=-1, keepdims=True)


def load_outputs(path):
    """Return probs (K,N,C), preds (K,N), correct (K,N), labels (N,)."""
    data = np.load(path)
    logits = data["logits"]
    labels = data["labels"]
    if logits.shape[0] != NUM_EXITS:
        raise ValueError(f"{path}: expected {NUM_EXITS} exits, got {logits.shape[0]}")
    probs = softmax(logits)
    preds = probs.argmax(axis=-1)
    correct = preds == labels[np.newaxis, :]
    return probs, preds, correct, labels


def model_name(path):
    return os.path.splitext(os.path.basename(path))[0]


def group_name(name):
    """'c100_shuffled_s0' -> 'c100_shuffled' (drops the seed suffix)."""
    if "_s" in name:
        return name.rsplit("_s", 1)[0]
    return name


def split_indices(n, seed):
    """Split the test set into a calibration half and an evaluation half."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    half = n // 2
    return order[:half], order[half:]


def run_policy(stop_scores, threshold, correct, costs):
    """Stop at the first exit whose score >= threshold. The last exit always stops.

    Returns accuracy (%), average cost, and the fraction of samples at each exit.
    """
    num_exits, n = stop_scores.shape
    chosen = np.full(n, num_exits - 1)
    decided = np.zeros(n, dtype=bool)
    for k in range(num_exits - 1):
        stop_now = (stop_scores[k] >= threshold) & (~decided)
        chosen[stop_now] = k
        decided = decided | stop_now
    acc = correct[chosen, np.arange(n)].mean() * 100
    cost = np.asarray(costs)[chosen].mean()
    exit_fractions = np.bincount(chosen, minlength=num_exits) / n
    return acc, cost, exit_fractions


def sweep_policy(stop_scores, correct, costs):
    """Return an array of rows (threshold, accuracy %, average cost)."""
    rows = []
    for t in THRESHOLDS:
        acc, cost, _ = run_policy(stop_scores, t, correct, costs)
        rows.append((t, acc, cost))
    return np.array(rows)


def min_cost_for_accuracy(curve, target_acc):
    """Cheapest point on a curve that reaches target_acc. NaN if none does."""
    ok = curve[:, 1] >= target_acc
    if not ok.any():
        return np.nan
    return curve[ok, 2].min()


def oracle_point(correct, costs):
    """Perfect exit picker: cheapest correct exit. Samples never correct exit at 1."""
    any_correct = correct.any(axis=0)
    first_correct = correct.argmax(axis=0)
    chosen = np.zeros(correct.shape[1], dtype=int)
    chosen[any_correct] = first_correct[any_correct]
    acc = any_correct.mean() * 100
    cost = np.asarray(costs)[chosen].mean()
    return acc, cost


def bucket_fractions(correct):
    """Sort samples into 5 non-overlapping groups based on right/wrong at each exit."""
    all_right = correct.all(axis=0)
    all_wrong = ~correct.any(axis=0)
    final_right = correct[-1]
    first_right = correct[0]

    overthinking = (~final_right) & (~all_wrong)
    rescued = final_right & (~first_right)
    unstable = final_right & first_right & (~all_right)

    return {
        "always_correct": all_right.mean(),
        "rescued": rescued.mean(),
        "never_correct": all_wrong.mean(),
        "overthinking": overthinking.mean(),
        "unstable": unstable.mean(),
    }


def exit_features(probs, preds):
    """Cheap per-exit features for the halting head, shape (K, N, F).

    Features: top-1 prob, top-1 minus top-2, normalized entropy,
    agrees with previous exit, one-hot exit index.
    """
    num_exits, n, num_classes = probs.shape
    sorted_probs = np.sort(probs, axis=-1)
    top1 = sorted_probs[..., -1]
    margin = top1 - sorted_probs[..., -2]
    entropy = -(probs * np.log(probs + 1e-12)).sum(axis=-1) / np.log(num_classes)

    agree_prev = np.zeros((num_exits, n))
    for k in range(1, num_exits):
        agree_prev[k] = (preds[k] == preds[k - 1]).astype(float)

    features = []
    for k in range(num_exits):
        exit_onehot = np.zeros((n, num_exits))
        exit_onehot[:, k] = 1.0
        f = np.column_stack([top1[k], margin[k], entropy[k], agree_prev[k], exit_onehot])
        features.append(f)
    return np.stack(features)
