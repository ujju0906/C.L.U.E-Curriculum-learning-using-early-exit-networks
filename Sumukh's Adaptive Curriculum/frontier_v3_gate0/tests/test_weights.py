import pytest
import torch

from cifar10_early_exit.weights import (FrontierTracker, compute_weights, frontier_scores, global_score,
                                        routing_scores, weight_diagnostics)


def tracker_with(n=128, seed=0, p=None, c=None):
    g = torch.Generator().manual_seed(seed)
    t = FrontierTracker(n)
    t.p = torch.rand(n, 4, generator=g) if p is None else p
    t.c = torch.rand(n, 4, generator=g) if c is None else c
    t.seen[:] = True
    return t


@pytest.mark.parametrize("score", ["global", "exit", "routing"])
@pytest.mark.parametrize("phi", [0.5, 0.25])
@pytest.mark.parametrize("exits", [[0, 1, 2, 3], [0, 1, 2]])
def test_normalization_and_bound(score, phi, exits):
    t = tracker_with()
    idx = torch.randperm(128, generator=torch.Generator().manual_seed(1))[:100]
    w, _ = compute_weights(score, phi, t, idx, epoch=3, loss_exits=exits)
    for k in exits:
        assert abs(w[:, k].mean().item() - 1.0) < 1e-5
        assert (w[:, k].max() / w[:, k].mean()).item() <= 1.0 / phi + 1e-5
    assert (w > 0).all()
    assert not w.requires_grad


@pytest.mark.parametrize("phi", [0.5, 0.25])
def test_bound_extreme(phi):
    # one sample on the frontier (p=0.5), all others fully learned -> max/mean close to but <= 1/phi
    p = torch.ones(1000, 4)
    p[0] = 0.5
    t = tracker_with(1000, p=p, c=torch.ones(1000, 4))
    w, _ = compute_weights("exit", phi, t, torch.arange(1000), epoch=5, loss_exits=[0, 1, 2, 3])
    r = (w[:, 0].max() / w[:, 0].mean()).item()
    assert r <= 1 / phi + 1e-6 and r > 0.95 / phi


def test_frontier_range_and_peak():
    p = torch.linspace(0, 1, 1001)
    f = frontier_scores(p)
    assert f.min() >= 0 and f.max() <= 1
    assert frontier_scores(torch.tensor(0.5)).item() == pytest.approx(1.0)
    assert frontier_scores(torch.tensor([0.0, 1.0])).tolist() == [0.0, 0.0]


def test_global_is_mean_of_f():
    p = torch.rand(50, 4)
    assert torch.allclose(global_score(p, [0, 1, 2, 3]), frontier_scores(p).mean(1))
    assert torch.allclose(global_score(p, [0, 1, 2]), frontier_scores(p[:, :3]).mean(1))


def test_global_weights_same_for_all_loss_exits():
    t = tracker_with()
    w, _ = compute_weights("global", 0.25, t, torch.arange(128), epoch=2, loss_exits=[0, 1, 2, 3])
    assert torch.allclose(w[:, 0], w[:, 3])


def test_routing_scores():
    c = torch.rand(200, 4)
    r = routing_scores(c)
    assert torch.all(r[:, 0] == 1)
    assert torch.all(r[:, 1:] <= r[:, :-1] + 1e-7)
    assert torch.allclose(r[:, 2], (1 - c[:, 0]) * (1 - c[:, 1]))


@pytest.mark.parametrize("score", ["none", "global", "exit", "routing"])
def test_uniform_for_shuffled_and_epoch0(score):
    t = tracker_with()
    w0, _ = compute_weights(score, 0.25, t, torch.arange(64), epoch=0, loss_exits=[0, 1, 2, 3])
    assert torch.all(w0 == 1)
    w_none, _ = compute_weights("none", None, t, torch.arange(64), epoch=7, loss_exits=[0, 1, 2, 3])
    assert torch.all(w_none == 1)


def test_first_visit_copies_then_ema():
    t = FrontierTracker(10)
    idx = torch.tensor([2, 5])
    p1 = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.9, 0.8, 0.7, 0.6]])
    t.update(idx, p1, p1)
    assert torch.equal(t.p[idx], p1) and torch.equal(t.c[idx], p1)
    assert t.seen.tolist() == [False, False, True, False, False, True, False, False, False, False]
    p2 = torch.full((2, 4), 0.5)
    t.update(idx, p2, p2)
    assert torch.allclose(t.p[idx], 0.5 * p2 + 0.5 * p1)
    assert torch.all(t.p[[0, 1, 3]] == 0)


def test_unseen_safety_rule():
    t = tracker_with(10)
    t.seen[3] = False
    w, n = compute_weights("exit", 0.25, t, torch.arange(10), epoch=4, loss_exits=[0, 1, 2, 3])
    assert int(n) == 1
    p_b = t.p
    raw = 0.25 + 0.75 * frontier_scores(p_b)
    raw[3] = 1.0
    assert torch.allclose(w, raw / raw.mean(0, keepdim=True), atol=1e-6)


def test_non_loss_exits_get_weight_one():
    t = tracker_with()
    w, _ = compute_weights("exit", 0.25, t, torch.arange(64), epoch=3, loss_exits=[0, 1, 2])
    assert torch.all(w[:, 3] == 1)


def test_no_random_numbers_consumed():
    t = tracker_with()
    state = torch.get_rng_state()
    for s in ("global", "exit", "routing"):
        compute_weights(s, 0.25, t, torch.arange(64), epoch=3, loss_exits=[0, 1, 2, 3])
    assert torch.equal(state, torch.get_rng_state())


def test_diagnostics():
    w = torch.ones(10, 4)
    d = weight_diagnostics(w)
    assert torch.allclose(d[3], torch.ones(4))  # ESS = 1 for uniform weights
    w2 = torch.zeros(10, 4)
    w2[0] = 10
    assert torch.allclose(weight_diagnostics(w2)[3], torch.full((4,), 0.1))
