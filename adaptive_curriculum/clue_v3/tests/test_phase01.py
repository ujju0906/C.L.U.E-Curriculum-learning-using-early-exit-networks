"""Unit tests for Phase 0/1 code.  Run from the repo root:  python -m pytest clue_v3/tests -q"""
import itertools
import sys

import numpy as np
import pytest
import torch

from cifar10_early_exit.data import split_indices
from cifar10_early_exit.model import MultiExitResNet18, cumulative_flops, exit_depth
from cifar10_early_exit.train import _heads_macs
from clue_v3.analysis import oracle as O
from clue_v3.common import state_sha1
from clue_v3.data.cache_exits import derived, forward_split
from clue_v3.evaluation import metrics as Mx
from clue_v3.evaluation import routing as R

C = np.array([0.29, 0.54, 0.785, 1.027])


def B(rows):
    return np.array(rows, dtype=bool)


# ---------------- oracle ----------------
def test_oracle_ties_allwrong_overthinking():
    corr = B([[1, 1, 1, 1],    # all correct -> exit 1 (tie, cheapest)
              [0, 0, 0, 0],    # all wrong   -> exit 1
              [1, 0, 0, 0],    # overthinking: early correct, final wrong -> exit 1
              [0, 0, 1, 1],    # rescued at exit 3
              [0, 1, 0, 1]])   # rescued at exit 2, overthinking at 3
    k = O.oracle_lambda(corr, C, 0.0)
    assert k.tolist() == [0, 0, 0, 2, 1]
    # large lambda: rescuing exit 3 is not worth it once lam * (C3 - C1) > 1
    lam = 1.0 / (C[2] - C[0]) + 1e-6
    assert O.oracle_lambda(corr, C, lam).tolist() == [0, 0, 0, 0, 1]
    assert O.oracle_lambda(corr, C, 100.0).tolist() == [0, 0, 0, 0, 0]
    tx = Mx.taxonomy(corr)
    assert tx["all_exits_wrong"] == pytest.approx(0.2)
    assert tx["rescued_exit1_wrong_later_correct"] == pytest.approx(0.4)
    assert tx["overthinking_any"] == pytest.approx(0.4)            # rows 2 and 4
    assert tx["early_correct_final_wrong"] == pytest.approx(0.2)   # row 2
    assert tx["union_any_exit_correct"] == pytest.approx(0.8)
    assert tx["earliest_correct_hist"] == {"exit1": 0.4, "exit2": 0.2, "exit3": 0.2, "exit4": 0.0, "none": 0.2}


def test_oracle_budget_frontier_hand():
    corr = B([[1, 1, 1, 1], [0, 0, 0, 0], [0, 0, 1, 1], [0, 1, 0, 1]])
    acc, cost = O.oracle_budget_frontier(corr, C)
    assert acc.tolist() == pytest.approx([0.25, 0.5, 0.75])
    assert cost.tolist() == pytest.approx([C[0], C[0] + (C[1] - C[0]) / 4, C[0] + (C[1] - C[0] + C[2] - C[0]) / 4])
    # the frontier dominates every lambda-oracle point
    for r in O.oracle_sweep(corr, C, np.linspace(0, 10, 50)):
        a, _ = R.max_acc_at_cost(acc, cost, r["cost"])
        assert a >= r["acc"] - 1e-12


def test_agree_oracle_reproduces_final():
    rng = np.random.default_rng(0)
    pred = rng.integers(0, 3, size=(200, 4))
    k, _ = O.agree_oracle(pred, C)
    assert (pred[np.arange(200), k] == pred[:, 3]).all()
    assert (k <= 3).all()


# ---------------- routing ----------------
def test_routing_final_forced_and_extremes():
    conf = np.random.default_rng(1).random((100, 4))
    assert (R.route_by_conf(conf, [1.01] * 3) == 3).all()          # nothing reaches 1.01 -> final exit forced
    assert (R.route_by_conf(conf, [0.0] * 3) == 0).all()
    conf[:, 3] = 0.0                                                # final exit stops regardless of its confidence
    assert (R.route_by_conf(conf, [1.01] * 3) == 3).all()


def test_per_exit_grid_matches_bruteforce():
    rng = np.random.default_rng(2)
    conf = rng.random((300, 4)); corr = rng.random((300, 4)) < 0.6
    grid = [0.1, 0.5, 0.8, 1.01]
    thr, acc, cost = R.per_exit_grid(conf, corr, C, grid)
    assert len(acc) == len(grid) ** 3
    for i, t in enumerate(thr):
        r = R.evaluate_route(R.route_by_conf(conf, t), corr, C)
        assert acc[i] == pytest.approx(r["acc"]) and cost[i] == pytest.approx(r["cost"])
    assert set(map(tuple, thr)) == set(itertools.product(grid, repeat=3))


def test_pareto_and_lookup():
    acc = np.array([0.5, 0.6, 0.55, 0.7, 0.7]); cost = np.array([0.3, 0.5, 0.6, 0.8, 0.9])
    assert R.pareto(acc, cost).tolist() == [0, 1, 3]
    assert R.min_cost_at_acc(acc, cost, 0.6)[0] == pytest.approx(0.5)
    assert R.min_cost_at_acc(acc, cost, 0.71)[0] is None
    assert R.max_acc_at_cost(acc, cost, 0.65)[0] == pytest.approx(0.6)


def test_random_matched_and_temperature():
    corr = B([[1, 0, 0, 1], [0, 0, 1, 1]])
    assert R.random_matched(corr, [1, 0, 0, 1]) == pytest.approx(0.5 * 0.5 + 0.5 * 1.0)
    rng = np.random.default_rng(3)
    z = rng.normal(scale=2.0, size=(4000, 4, 10))
    p = np.exp(z[:, 0]); p /= p.sum(-1, keepdims=True)
    y = np.array([rng.choice(10, p=q) for q in p])                  # labels drawn from softmax(z): z is calibrated
    T = R.fit_temperature(z * 3.0, y)                               # 3x over-confident -> T ~ 3 at exit 1
    assert 2.4 < T[0] < 3.7


# ---------------- depth signals ----------------
def test_strict_depth_matches_v2():
    g = torch.Generator().manual_seed(0)
    logits = [torch.randn(500, 5, generator=g) for _ in range(4)]
    logits[3] = logits[3] + 0.5 * logits[2]; logits[2] = logits[2] + logits[3]
    y = torch.randint(0, 5, (500,), generator=g)
    v2 = exit_depth(logits, "strict", labels=y).numpy().astype(int)
    pred = torch.stack([l.argmax(-1) for l in logits], 1).numpy()
    corr = pred == y.numpy()[:, None]
    assert (Mx.strict_depth(pred, corr) == v2).all()


def test_auroc_and_ece():
    s = np.array([0.1, 0.2, 0.8, 0.9]); pos = B([0, 0, 1, 1])
    assert Mx.auroc(s, pos) == 1.0 and Mx.auroc(-s, pos) == 0.0
    assert Mx.ece(np.full(4, 0.5), pos.astype(float)) == pytest.approx(0.0)


# ---------------- MACs, splits, caching ----------------
def test_cumulative_macs():
    m = MultiExitResNet18(num_classes=100)
    cum = cumulative_flops(m)
    plain = cum[3] - _heads_macs(m, "cpu")
    assert cum[0] < cum[1] < cum[2] < cum[3] and plain < cum[3]
    # exit-1 head: 1x1 conv 64->128 at 32x32 + Linear(128, 100)
    head1 = 32 * 32 * 64 * 128 + 128 * 100
    stem_stage1 = cum[0] - head1
    assert stem_stage1 == 3 * 9 * 64 * 32 * 32 + 4 * (64 * 9 * 64 * 32 * 32)
    assert cum == [161165824, 299590656, 435918336, 570187264]      # = v2 meta.json for CIFAR-100


def test_split_deterministic_disjoint():
    a = split_indices(50000, 5000, 0); b = split_indices(50000, 5000, 0)
    assert a == b and not (set(a[0]) & set(a[1])) and len(a[1]) == 5000
    assert split_indices(50000, 5000, 1)[1] != a[1]


class _FakeDS(torch.utils.data.Dataset):
    def __init__(self, n):
        g = torch.Generator().manual_seed(0)
        self.x = torch.randn(n, 3, 32, 32, generator=g); self.y = torch.randint(0, 10, (n,), generator=g)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return i, self.x[i], self.y[i]


def test_cache_forward_frozen_features_and_derived():
    torch.manual_seed(0)
    m = MultiExitResNet18(num_classes=10)
    m.train()
    for _ in range(2):                                            # give BN non-trivial running stats
        m(torch.randn(8, 3, 32, 32))
    m.eval()
    h0 = state_sha1(m)
    loader = torch.utils.data.DataLoader(_FakeDS(12), batch_size=5)
    r = forward_split(m, loader, torch.device("cpu"), True)
    assert state_sha1(m) == h0                                    # BN running stats untouched
    assert r["logits"].shape == (12, 4, 10) and (r["idx"] == np.arange(12)).all()
    # features are exactly what each exit's final Linear consumes (fp16-rounded)
    with torch.no_grad():
        for k, lin in enumerate([m.exits[0].fc, m.exits[1].fc, m.exits[2].fc, m.final]):
            z = lin(torch.from_numpy(r[f"feat{k + 1}"]).float()).numpy()
            assert np.abs(z - r["logits"][:, k]).max() < 2e-2
    assert r["feat1"].shape[1] == 128 and r["feat4"].shape[1] == 512
    r2 = forward_split(m, loader, torch.device("cpu"), False)
    assert np.array_equal(r["logits"], r2["logits"])              # deterministic
    y = np.random.default_rng(0).integers(0, 10, 12)
    d = derived(r["logits"], y)
    assert (d["pred"] == r["logits"].argmax(-1)).all()
    assert ((d["margin"] >= 0) & (d["margin"] <= d["conf"])).all()
    assert np.allclose(d["ce"], -np.log(np.take_along_axis(
        torch.from_numpy(r["logits"]).double().softmax(-1).numpy(), y[:, None, None].repeat(4, 1), -1)[..., 0]),
        atol=1e-4)


def test_phase1_refuses_test(monkeypatch):
    from clue_v3.analysis import phase1
    monkeypatch.setattr(sys, "argv", ["phase1", "--split", "test"])
    with pytest.raises(SystemExit):
        phase1.main()
