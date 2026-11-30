import copy

import pytest
import torch
import torch.nn as nn

from cifar10_early_exit.model import (MultiExitResNet18, freeze_backbone, mac_table, reinit_exit_heads,
                                      set_train_mode)
from cifar10_early_exit.train import frozen_checksum, train_step
from cifar10_early_exit.weights import FrontierTracker


def small_batch(b=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, 3, 32, 32, generator=g), torch.randint(0, 100, (b,), generator=g)


def test_forward_shapes():
    outs = MultiExitResNet18()(torch.zeros(2, 3, 32, 32))
    assert len(outs) == 4 and all(o.shape == (2, 100) for o in outs)


def test_mac_fractions():
    cum = mac_table(MultiExitResNet18())["cumulative_fraction"]
    assert 0.27 < cum[0] < 0.31  # exit-1-only ~0.29
    assert all(a < b for a, b in zip(cum, cum[1:]))
    assert 1.0 < cum[3] < 1.05  # full depth + head overhead ~1.03


def test_set_train_mode_frozen():
    m = MultiExitResNet18()
    set_train_mode(m, "frozen")
    for name, mod in m.named_modules():
        if isinstance(mod, nn.BatchNorm2d):
            assert mod.training == name.startswith("heads."), name
    set_train_mode(m, "joint")
    assert all(mod.training for mod in m.modules())


def make_frozen(seed=0):
    torch.manual_seed(seed)
    m = MultiExitResNet18()
    reinit_exit_heads(m, seed)
    freeze_backbone(m)
    return m


def test_reinit_heads_deterministic_and_changes_heads():
    torch.manual_seed(0)
    m = MultiExitResNet18()
    before = copy.deepcopy(m.heads.state_dict())
    reinit_exit_heads(m, 1)
    a = copy.deepcopy(m.heads.state_dict())
    reinit_exit_heads(m, 1)
    assert all(torch.equal(a[k], v) for k, v in m.heads.state_dict().items())
    assert not torch.equal(before["0.conv.weight"], a["0.conv.weight"])


def test_f1_training_leaves_backbone_and_bn_buffers_unchanged():
    m = make_frozen()
    s0 = frozen_checksum(m)
    head0 = m.heads[0].conv.weight.detach().clone()
    head_bn0 = m.heads[0].bn.running_mean.clone()
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=0.1, momentum=0.9, nesterov=True, weight_decay=5e-4)
    tr = FrontierTracker(32)
    for step in range(3):
        x, y = small_batch(8, step)
        idx = torch.arange(8 * step, 8 * step + 8)
        set_train_mode(m, "frozen")
        train_step(m, opt, None, x, y, idx, tr, "global", 0.25, 1, "frozen")
    assert frozen_checksum(m) == s0
    assert not torch.equal(head0, m.heads[0].conv.weight)
    assert not torch.equal(head_bn0, m.heads[0].bn.running_mean)  # head BN learns


def test_backbone_regime_exit_heads_get_no_update():
    torch.manual_seed(0)
    m = MultiExitResNet18()
    heads0 = copy.deepcopy({k: v for k, v in m.heads.state_dict().items() if "running" not in k and "num_batches" not in k})
    opt = torch.optim.SGD(m.parameters(), lr=0.1, momentum=0.9, nesterov=True, weight_decay=5e-4)
    tr = FrontierTracker(8)
    x, y = small_batch()
    m.train()
    train_step(m, opt, None, x, y, torch.arange(8), tr, "none", None, 0, "backbone")
    for k, v in m.heads.state_dict().items():
        if k in heads0:
            assert torch.equal(v, heads0[k]), k
    assert all(p.grad is None for p in m.heads.parameters())


@pytest.mark.parametrize("score,phi", [("none", None), ("exit", 0.25), ("routing", 0.25)])
def test_joint_step_runs_and_updates_tracker(score, phi):
    torch.manual_seed(0)
    m = MultiExitResNet18()
    opt = torch.optim.SGD(m.parameters(), lr=0.01)
    tr = FrontierTracker(8)
    x, y = small_batch()
    m.train()
    st = train_step(m, opt, None, x, y, torch.arange(8), tr, score, phi, 0, "joint")
    assert tr.seen.all() and torch.isfinite(st["loss"])
    st = train_step(m, opt, None, x, y, torch.arange(8), tr, score, phi, 1, "joint")
    assert torch.isfinite(st["loss"])
