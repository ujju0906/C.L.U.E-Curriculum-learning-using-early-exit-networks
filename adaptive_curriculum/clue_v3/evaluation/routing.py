"""Non-learned routing baselines on cached exit outputs (simulated routing: valid for accuracy/MACs, not latency).

Conventions: exits are 0-indexed here (0..3 = exit 1..4); C is the cumulative cost vector (4,), normalised by the plain
single-exit ResNet-18 (so C[3] = 1.027 because the three intermediate heads are evaluated on the way). Exit 4 always
stops. Frontier points are (acc, cost); "min cost at target" is a step function over evaluated policies (no
interpolation / randomised mixtures).
"""
import itertools

import numpy as np


def route_by_conf(conf, thr):
    """First exit k < 3 with conf[:, k] >= thr[k], else the final exit. conf (N, 4), thr (3,). Returns (N,) ints."""
    N = conf.shape[0]
    ok = np.zeros((N, 4), dtype=bool)
    ok[:, :3] = conf[:, :3] >= np.asarray(thr)[None, :]
    ok[:, 3] = True
    return ok.argmax(1)


def evaluate_route(k, correct, C):
    N = len(k)
    return {"acc": float(correct[np.arange(N), k].mean()), "cost": float(np.asarray(C)[k].mean()),
            "exit_hist": np.bincount(k, minlength=4).tolist()}


def global_sweep(conf, correct, C, n_thetas=400):
    """Global max-softmax threshold theta at every exit. Thetas = quantiles of the exit-1..3 confidences, plus 0 and
    1.01 (always exit 1 / always full depth)."""
    q = np.quantile(conf[:, :3], np.linspace(0, 1, n_thetas))
    thetas = np.unique(np.concatenate([[0.0], q, [1.01]]))
    rows = []
    for t in thetas:
        r = evaluate_route(route_by_conf(conf, [t, t, t]), correct, C)
        rows.append({"theta": float(t), **r})
    return rows


def per_exit_grid(conf, correct, C, grid):
    """All (t1, t2, t3) in grid^3 (or grid[0] x grid[1] x grid[2] if `grid` is a list of 3 equal-length per-exit grids).
    Vectorised over t3. Returns arrays thr (M, 3), acc (M,), cost (M,)."""
    C = np.asarray(C, dtype=float)
    c = correct.astype(float)
    grids = [np.asarray(g) for g in grid] if np.ndim(grid[0]) == 1 else [np.asarray(grid)] * 3
    G = len(grids[0])
    M = [conf[:, k][None, :] >= grids[k][:, None] for k in range(3)]             # (G, N) each
    N = conf.shape[0]
    thr, acc, cost = [], [], []
    for a, b in itertools.product(range(G), range(G)):
        s1 = M[0][a]
        s2 = ~s1 & M[1][b]
        rem = ~s1 & ~M[1][b]
        base_acc = (s1 @ c[:, 0] + s2 @ c[:, 1] + rem @ c[:, 3])
        base_cost = s1.sum() * C[0] + s2.sum() * C[1] + rem.sum() * C[3]
        m3 = M[2] & rem[None, :]                                               # (G, N): stop at exit 3
        acc.append((base_acc + m3 @ (c[:, 2] - c[:, 3])) / N)
        cost.append((base_cost + m3.sum(1) * (C[2] - C[3])) / N)
        thr.append(np.stack([np.full(G, grids[0][a]), np.full(G, grids[1][b]), grids[2]], 1))
    return np.concatenate(thr), np.concatenate(acc), np.concatenate(cost)


def fit_temperature(logits, labels, grid=np.exp(np.linspace(np.log(0.25), np.log(4.0), 121))):
    """Per-exit temperature by grid search on NLL. logits (N, 4, C). Returns T (4,)."""
    T = []
    y = labels.astype(np.int64)
    for k in range(logits.shape[1]):
        z = logits[:, k].astype(np.float64)
        best, bt = np.inf, 1.0
        for t in grid:
            zt = z / t
            lse = np.logaddexp.reduce(zt, axis=1)
            nll = (lse - zt[np.arange(len(y)), y]).mean()
            if nll < best:
                best, bt = nll, t
        T.append(float(bt))
    return np.asarray(T)


def conf_with_temperature(logits, T):
    z = logits.astype(np.float64) / np.asarray(T)[None, :, None]
    z = z - z.max(-1, keepdims=True)
    p = np.exp(z)
    return (p.max(-1) / p.sum(-1)).astype(np.float32)


def pareto(acc, cost):
    """Indices of non-dominated points (lower cost, higher acc), sorted by cost."""
    acc, cost = np.asarray(acc), np.asarray(cost)
    o = np.lexsort((-acc, cost))
    keep, best = [], -np.inf
    for i in o:
        if acc[i] > best + 1e-12:
            keep.append(i); best = acc[i]
    return np.asarray(keep, dtype=int)


def min_cost_at_acc(acc, cost, target):
    acc, cost = np.asarray(acc), np.asarray(cost)
    ok = acc >= target - 1e-12
    if not ok.any():
        return None, None
    i = np.flatnonzero(ok)[np.argmin(cost[ok])]
    return float(cost[i]), int(i)


def max_acc_at_cost(acc, cost, budget):
    acc, cost = np.asarray(acc), np.asarray(cost)
    ok = cost <= budget + 1e-12
    if not ok.any():
        return None, None
    i = np.flatnonzero(ok)[np.argmax(acc[ok])]
    return float(acc[i]), int(i)


def random_matched(correct, exit_hist):
    """Expected accuracy of routing each sample to a random exit drawn with the given exit proportions
    (independent of the sample): sum_k p_k * acc_k."""
    p = np.asarray(exit_hist, dtype=float)
    p = p / p.sum()
    return float((p * correct.mean(0)).sum())


def crossfit_select(acc_a, cost_a, acc_b, cost_b, target):
    """Pick the cheapest policy reaching `target` on fold A, report it on fold B (both arrays index the same policies).
    Returns dict or None if no policy reaches the target on A."""
    ca, i = min_cost_at_acc(acc_a, cost_a, target)
    if ca is None:
        return None
    return {"acc": float(acc_b[i]), "cost": float(cost_b[i]), "selected_index": i}


def quantile_grids(score, n=14):
    """Per-exit threshold grids from score quantiles (plus 0 and 1.01 so 'always stop' and 'never stop' are included)."""
    gs = []
    for k in range(3):
        q = np.quantile(score[:, k], np.linspace(0, 1, n - 2))
        gs.append(np.concatenate([[0.0], np.sort(q), [1.01]]))
    return gs


def frontier_summary(score, correct, C, target, budgets=(0.4, 0.5, 0.6, 0.7, 0.8), n_grid=14):
    """Routing on a per-exit stop score in [0,1] (gate probability or softmax confidence): global-threshold sweep +
    per-exit quantile grid; returns the merged Pareto front, min cost at `target`, and max acc at each budget."""
    g = global_sweep(score, correct, C)
    thr, acc, cost = per_exit_grid(score, correct, C, quantile_grids(score, n_grid))
    a = np.concatenate([[r["acc"] for r in g], acc]); c = np.concatenate([[r["cost"] for r in g], cost])
    params = np.concatenate([np.array([[r["theta"]] * 3 for r in g]), thr])
    idx = pareto(a, c)
    cmin, i = min_cost_at_acc(a, c, target)
    return {"cost_at_target": cmin, "target": float(target),
            "policy_at_target": None if i is None else [float(x) for x in params[i]],
            "acc_at_target_policy": None if i is None else float(a[i]),
            "acc_at_budget": {f"{b:.2f}": max_acc_at_cost(a, c, b)[0] for b in budgets},
            "pareto": [[float(a[i]), float(c[i])] for i in idx]}


def frontier_area(pareto_pts, lo, hi):
    """Area under the step frontier (max acc reachable at cost <= x) over common support [lo, hi], divided by (hi-lo)."""
    pts = sorted(pareto_pts, key=lambda t: t[1])
    xs = np.linspace(lo, hi, 400)
    best = np.full_like(xs, np.nan)
    for a, c in pts:
        best = np.where(xs >= c - 1e-12, np.fmax(best, a), best)
    return float(np.nanmean(best)) if np.isfinite(best).all() else None
