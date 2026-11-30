"""Label-aware routing oracles. NOT deployable: they use true labels and future exits' outputs, and their compute is
counterfactual (a real router cannot know a later exit is correct without running it). They bound what any router
using the same four classifiers could achieve; they are not evidence that a gate can realise that bound.

Exits 0-indexed (0..3); C = cumulative normalised costs (4,).
"""
import numpy as np


def oracle_lambda(correct, C, lam):
    """Per sample: k maximising correct[k] - lam * C[k]; ties go to the cheaper (earlier) exit.
    lam = 0 gives the cheapest-correct oracle (all-wrong samples -> exit 1)."""
    C = np.asarray(C, dtype=float)
    util = correct.astype(float) - lam * C[None, :]
    best = util.max(1, keepdims=True)
    return (util >= best - 1e-12).argmax(1)


def oracle_sweep(correct, C, lams):
    C = np.asarray(C, dtype=float)
    rows = []
    N = correct.shape[0]
    for lam in lams:
        k = oracle_lambda(correct, C, lam)
        rows.append({"lambda": float(lam), "acc": float(correct[np.arange(N), k].mean()),
                     "cost": float(C[k].mean()), "exit_hist": np.bincount(k, minlength=4).tolist()})
    return rows


def earliest_correct(correct):
    """0-indexed earliest correct exit, or -1 if all exits are wrong."""
    any_c = correct.any(1)
    return np.where(any_c, correct.argmax(1), -1)


def oracle_budget_frontier(correct, C):
    """Exact label-aware accuracy-vs-mean-budget frontier. Every sample starts at exit 1; a sample whose earliest
    correct exit is kc > 0 gains +1/N accuracy for an extra (C[kc] - C[0])/N budget. With equal gains, adding samples
    in ascending extra-cost order is optimal (greedy is exact for unit-value knapsack). All-wrong samples stay at exit 1.
    Returns acc (M+1,), cost (M+1,) for M rescuable samples."""
    C = np.asarray(C, dtype=float)
    N = correct.shape[0]
    kc = earliest_correct(correct)
    acc0 = correct[:, 0].mean()
    extra = np.sort(C[kc[kc > 0]] - C[0])
    acc = acc0 + np.arange(len(extra) + 1) / N
    cost = C[0] + np.concatenate([[0.0], np.cumsum(extra)]) / N
    return acc, cost


def agree_oracle(pred, C):
    """Non-deployable, label-free: stop at the earliest exit whose prediction equals the final exit's. Reproduces the
    final exit's predictions exactly (so its accuracy = final-exit accuracy) at the least compute any router could."""
    C = np.asarray(C, dtype=float)
    k = (pred == pred[:, 3:4]).argmax(1)
    return k, float(C[k].mean())
