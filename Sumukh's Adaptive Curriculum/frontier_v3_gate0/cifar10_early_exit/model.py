"""4-exit CIFAR ResNet-18.

Backbone: CIFAR-style ResNet-18 (3x3 stem, no max-pool), stages of 64/128/256/512
channels. Exits 1-3 sit after stages 1-3; exit 4 is the standard final head.
Exit head (k=1..3): conv1x1(C_k -> 128) -> BN -> ReLU -> global avg pool -> Linear(128, 100).
With this head, exit-1-only inference costs ~0.29 of plain ResNet-18 MACs and
running every exit costs ~1.03, matching the budgets assumed in the brief.
"""
from __future__ import annotations

import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F

STAGE_CHANNELS = (64, 128, 256, 512)
HEAD_WIDTH = 128
N_EXITS = 4


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.shortcut = nn.Sequential()
        if stride != 1 or cin != cout:
            self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ExitHead(nn.Module):
    def __init__(self, cin, num_classes, width=HEAD_WIDTH):
        super().__init__()
        self.conv = nn.Conv2d(cin, width, 1, bias=False)
        self.bn = nn.BatchNorm2d(width)
        self.fc = nn.Linear(width, num_classes)

    def forward(self, x):
        x = F.relu(self.bn(self.conv(x)))
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)


class FinalHead(nn.Module):
    def __init__(self, cin, num_classes):
        super().__init__()
        self.fc = nn.Linear(cin, num_classes)

    def forward(self, x):
        return self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))


def init_module(m: nn.Module):
    """Standard init: Kaiming-normal convs, BN (1, 0), PyTorch default Linear."""
    if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)
        m.reset_running_stats()
    elif isinstance(m, nn.Linear):
        m.reset_parameters()


class MultiExitResNet18(nn.Module):
    def __init__(self, num_classes=100):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        layers, cin = [], 64
        for i, c in enumerate(STAGE_CHANNELS):
            stride = 1 if i == 0 else 2
            layers.append(nn.Sequential(BasicBlock(cin, c, stride), BasicBlock(c, c, 1)))
            cin = c
        self.layers = nn.ModuleList(layers)
        self.heads = nn.ModuleList([ExitHead(c, num_classes) for c in STAGE_CHANNELS[:3]])
        self.final = FinalHead(STAGE_CHANNELS[3], num_classes)
        self.apply(init_module)

    def exit_modules(self):
        return [self.heads[0], self.heads[1], self.heads[2], self.final]

    def forward(self, x):
        x = self.stem(x)
        outs = []
        for k in range(N_EXITS):
            x = self.layers[k](x)
            outs.append(self.heads[k](x) if k < 3 else self.final(x))
        return outs


# ----------------------------------------------------------------------------- frozen regime
def reinit_exit_heads(model: MultiExitResNet18, seed: int):
    """Re-initialize exit heads 1-3 with the standard init, seeded from the run seed only."""
    from .data import derive_seed

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(derive_seed(seed, "F1_head_reinit") % (2**31))
        for h in model.heads:
            h.apply(init_module)


def freeze_backbone(model: MultiExitResNet18):
    """Freeze stem, all stages and the final head; exit heads 1-3 stay trainable."""
    for p in model.parameters():
        p.requires_grad_(False)
    for h in model.heads:
        for p in h.parameters():
            p.requires_grad_(True)


def set_train_mode(model: MultiExitResNet18, regime: str):
    """Training-mode switch. Frozen regime: backbone + final head in eval (BN stats fixed),
    exit heads 1-3 in train mode (their BN must learn). Other regimes: everything trains."""
    if regime == "frozen":
        model.eval()
        for h in model.heads:
            h.train()
    else:
        model.train()


# ----------------------------------------------------------------------------- compute
def mac_table(model: MultiExitResNet18, image_size=32) -> dict:
    """Conv + Linear MACs per segment and cumulative cost of exiting at k (fraction of plain ResNet-18).

    Exiting at exit k costs backbone stages 1..k plus heads 1..k (all earlier heads were
    evaluated and declined). Plain ResNet-18 = stem + 4 stages + final head.
    """
    macs = {}

    def hook(name):
        def f(mod, inp, out):
            if isinstance(mod, nn.Conv2d):
                n = out.numel() // out.shape[0] * (mod.in_channels // mod.groups) * mod.kernel_size[0] * mod.kernel_size[1]
            else:
                n = mod.in_features * mod.out_features
            macs[name] = macs.get(name, 0) + n
        return f

    handles = [m.register_forward_hook(hook(n)) for n, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    was_training = model.training
    model.eval()
    p = next(model.parameters())
    with torch.no_grad():
        model(torch.zeros(1, 3, image_size, image_size, device=p.device, dtype=p.dtype))
    for h in handles:
        h.remove()
    model.train(was_training)

    seg = [0] * 4
    head = [0] * 4
    for name, n in macs.items():
        if name.startswith("stem"):
            seg[0] += n
        elif name.startswith("layers."):
            seg[int(name.split(".")[1])] += n
        elif name.startswith("heads."):
            head[int(name.split(".")[1])] += n
        elif name.startswith("final"):
            head[3] += n
        else:
            raise RuntimeError(f"unassigned module {name}")
    plain = sum(seg) + head[3]
    cum, run = [], 0
    for k in range(4):
        run += seg[k] + head[k]
        cum.append(run / plain)
    return {"plain_macs": plain, "segment_macs": seg, "head_macs": head, "cumulative_fraction": cum}


@contextlib.contextmanager
def eval_mode(model):
    was = {m: m.training for m in model.modules()}
    model.eval()
    try:
        yield
    finally:
        for m, t in was.items():
            m.training = t
