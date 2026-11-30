"""CIFAR ResNet-18 with K=4 exits (after stages 1-3, plus the final head) and the exit-depth proxy."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, cin, cout, stride=1):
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
    """Lightweight branch: 1x1 conv projection -> BN -> ReLU -> global avg pool -> linear."""

    def __init__(self, cin, emb, num_classes):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(cin, emb, 1, bias=False), nn.BatchNorm2d(emb), nn.ReLU(inplace=True))
        self.fc = nn.Linear(emb, num_classes)

    def forward(self, x):
        return self.fc(F.adaptive_avg_pool2d(self.proj(x), 1).flatten(1))


class MultiExitResNet18(nn.Module):
    K = 4

    def __init__(self, num_classes=10, exit_emb=128, widths=(64, 128, 256, 512), blocks=(2, 2, 2, 2)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, widths[0], 3, 1, 1, bias=False), nn.BatchNorm2d(widths[0]),
                                  nn.ReLU(inplace=True))
        stages, cin = [], widths[0]
        for i, (w, b) in enumerate(zip(widths, blocks)):
            layers = []
            for j in range(b):
                layers.append(BasicBlock(cin, w, stride=(2 if (i > 0 and j == 0) else 1)))
                cin = w
            stages.append(nn.Sequential(*layers))
        self.stages = nn.ModuleList(stages)
        self.exits = nn.ModuleList([ExitHead(widths[i], exit_emb, num_classes) for i in range(3)])
        self.final = nn.Linear(widths[3], num_classes)

    def forward(self, x):
        """Returns [logits_1, logits_2, logits_3, logits_4], each (B, num_classes)."""
        h = self.stem(x)
        outs = []
        for i, stage in enumerate(self.stages):
            h = stage(h)
            if i < 3:
                outs.append(self.exits[i](h))
        outs.append(self.final(F.adaptive_avg_pool2d(h, 1).flatten(1)))
        return outs


@torch.no_grad()
def exit_depth(logits, mode="agree", conf_thresh=0.9, labels=None):
    """Shallowest exit k in 1..K (1-indexed) that qualifies; falls back to K. Returns float (B,).

    agree : exit k's argmax equals the final exit's argmax (v1).
    strict: exits k..K ALL agree with the final argmax AND the final prediction is correct (v2; needs labels).
            A sample whose final prediction is wrong gets depth K (hard).
    conf  : exit k's top-1 softmax prob >= conf_thresh."""
    K = len(logits)
    if mode == "agree":
        pred_final = logits[-1].argmax(-1)
        ok = torch.stack([l.argmax(-1) == pred_final for l in logits], 1)
    elif mode == "strict":
        pred_final = logits[-1].argmax(-1)
        agree = torch.stack([l.argmax(-1) == pred_final for l in logits], 1)
        # suffix-AND: ok[:, k] is True iff exits k..K all agree with the final exit
        ok = agree.flip(1).int().cumprod(1).flip(1).bool()
        ok &= (pred_final == labels)[:, None]
    elif mode == "conf":
        ok = torch.stack([l.float().softmax(-1).amax(-1) >= conf_thresh for l in logits], 1)
    else:
        raise ValueError(mode)
    ok[:, -1] = True                                    # fallback to K
    return (ok.float().argmax(1) + 1).float()          # argmax returns first True


@torch.no_grad()
def cumulative_flops(model, device="cpu"):
    """MACs (multiply-accumulates) of a 1-image forward, cumulative to each exit, counting every exit head
    evaluated on the way (an early-exit model at inference runs heads 1..k to decide at exit k)."""
    macs = {}

    def hook(name):
        def f(m, inp, out):
            if isinstance(m, nn.Conv2d):
                n = out.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
            else:
                n = m.in_features * m.out_features
            macs[name] = macs.get(name, 0) + n
        return f

    hs = []
    for name, m in model.named_modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            hs.append(m.register_forward_hook(hook(name)))
    was = model.training
    model.eval()
    model(torch.zeros(1, 3, 32, 32, device=device))
    model.train(was)
    for h in hs:
        h.remove()

    def part(prefix):
        return sum(v for k, v in macs.items() if k.startswith(prefix))

    stem = part("stem")
    stage = [part(f"stages.{i}.") for i in range(4)]
    head = [part(f"exits.{i}.") for i in range(3)] + [part("final")]
    cum, total = [], 0
    for k in range(4):
        total += (stem if k == 0 else 0) + stage[k] + head[k]
        cum.append(total)
    return cum  # cum[k] = MACs to decide at exit k+1
