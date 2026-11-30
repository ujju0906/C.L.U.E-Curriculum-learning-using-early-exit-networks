"""Per-sample failure taxonomy, depth-signal comparisons, calibration and separability on cached exit outputs.
Exits 0-indexed internally; reported 1-indexed ("exit 1".."exit 4")."""
import numpy as np
from scipy import stats

from clue_v3.analysis.oracle import earliest_correct


def taxonomy(correct):
    c = correct.astype(bool)
    N = c.shape[0]
    later_wrong_after_correct = np.zeros(N, dtype=bool)          # exists j < k: correct[j] and not correct[k]
    seen = np.zeros(N, dtype=bool)
    for k in range(4):
        later_wrong_after_correct |= seen & ~c[:, k]
        seen |= c[:, k]
    kc = earliest_correct(c)
    return {"n": int(N),
            "first_exit_correct": float(c[:, 0].mean()),
            "final_exit_correct": float(c[:, 3].mean()),
            "all_exits_correct": float(c.all(1).mean()),
            "all_exits_wrong": float((~c).all(1).mean()),
            "union_any_exit_correct": float(c.any(1).mean()),
            "rescued_exit1_wrong_later_correct": float((~c[:, 0] & c[:, 1:].any(1)).mean()),
            "overthinking_any": float(later_wrong_after_correct.mean()),
            "early_correct_final_wrong": float((c[:, :3].any(1) & ~c[:, 3]).mean()),
            "earliest_correct_hist": {**{f"exit{k + 1}": float((kc == k).mean()) for k in range(4)},
                                      "none": float((kc == -1).mean())}}


def strict_depth(pred, correct):
    """v2 `strict` depth, 1-indexed: first k such that exits k..4 all agree with the final prediction AND the final
    prediction is correct; else 4. (Same rule as cifar10_early_exit.model.exit_depth(mode='strict').)"""
    agree = pred == pred[:, 3:4]
    ok = np.flip(np.cumprod(np.flip(agree, 1), 1), 1).astype(bool) & correct[:, 3:4]
    ok[:, 3] = True
    return ok.argmax(1) + 1


def depth_signal_comparison(pred, correct, ce, labels, n_classes):
    sd = strict_depth(pred, correct)
    kc = earliest_correct(correct)
    ec = np.where(kc >= 0, kc + 1, 4)                            # all-wrong -> 4 for comparison
    ce_final, ce_mean = ce[:, 3], ce.mean(1)
    rho = lambda a, b: float(stats.spearmanr(a, b).correlation)  # noqa: E731
    cls = []
    for y in range(n_classes):
        m = labels == y
        if m.any():
            cls.append({"class": y, "n": int(m.sum()), "strict_depth": float(sd[m].mean()),
                        "earliest_correct": float(ec[m].mean()), "all_wrong": float((kc[m] == -1).mean()),
                        "final_acc": float(correct[m, 3].mean()), "ce_final": float(ce_final[m].mean())})
    sdh = np.bincount(sd - 1, minlength=4) / len(sd)
    return {"strict_depth_hist": {f"d{k + 1}": float(sdh[k]) for k in range(4)},
            "strict_vs_earliest_correct_disagree": float((sd != ec).mean()),
            "strict_gt_earliest_correct": float((sd > ec).mean()),
            "spearman": {"strict_vs_earliest": rho(sd, ec), "strict_vs_ce_final": rho(sd, ce_final),
                         "earliest_vs_ce_final": rho(ec, ce_final), "strict_vs_ce_mean": rho(sd, ce_mean)},
            "classwise_strict_depth_range": [min(c["strict_depth"] for c in cls), max(c["strict_depth"] for c in cls)],
            "classwise_all_wrong_range": [min(c["all_wrong"] for c in cls), max(c["all_wrong"] for c in cls)]}, cls


def ece(conf, correct, n_bins=15):
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, bins[1:-1], right=True), 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(e)


def brier(logits, labels):
    z = logits - logits.max(-1, keepdims=True)
    p = np.exp(z); p /= p.sum(-1, keepdims=True)
    oh = np.zeros_like(p); oh[np.arange(len(labels)), labels] = 1.0
    return float(((p - oh) ** 2).sum(-1).mean())


def auroc(score, positive):
    """P(score of a random positive > score of a random negative), ties count 1/2 (Mann-Whitney)."""
    positive = positive.astype(bool)
    n1, n0 = positive.sum(), (~positive).sum()
    if n1 == 0 or n0 == 0:
        return None
    r = stats.rankdata(score)
    return float((r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def calibration_and_separability(logits, labels, correct, conf, entropy, margin):
    out = {}
    for k in range(4):
        c = correct[:, k]
        out[f"exit{k + 1}"] = {"acc": float(c.mean()), "ece15": ece(conf[:, k], c),
                               "brier": brier(logits[:, k].astype(np.float64), labels.astype(np.int64)),
                               "auroc_conf": auroc(conf[:, k], c), "auroc_margin": auroc(margin[:, k], c),
                               "auroc_neg_entropy": auroc(-entropy[:, k], c)}
    # can exit-1 confidence find the samples a later exit rescues? (positive = exit-1 wrong & later correct;
    # among exit-1-wrong samples, a router must spot which are worth continuing for)
    w1 = ~correct[:, 0]
    resc = correct[:, 1:].any(1)
    out["exit1_wrong_rescuable_vs_hopeless_auroc_low_conf"] = auroc(-conf[w1, 0], resc[w1])
    return out
