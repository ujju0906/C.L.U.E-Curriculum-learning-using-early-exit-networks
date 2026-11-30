"""Learned halting on a 4-exit ResNet-18: per-exit stop gates, stop-probability algebra, and real early-exit inference.

Gate k (k = 1..3) sees ONLY information available by exit k: optionally exit k's pooled feature (the input of its
Linear classifier), confidence / entropy / top-2 margin of exit k's softmax, and (history=True) the same statistics of
exits 1..k-1 plus whether each earlier exit's prediction agrees with exit k's (zero-padded to a fixed width).
Exit 4 always stops.
    h_k = sigmoid(MLP_k([LayerNorm(feat_k)?, stats_k, history_k?]))
    p1 = h1, p2 = (1-h1) h2, p3 = (1-h1)(1-h2) h3, p4 = (1-h1)(1-h2)(1-h3)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

N_STATS = 3
HIST_DIM = 2 * N_STATS + 2          # stats of up to 2 earlier exits + 2 agreement flags (zero-padded)


def gate_stat_inputs(stats, preds, k, history):
    """stats (B, >=k+1, 3), preds (B, >=k+1) -> (B, 3 [+ HIST_DIM]) input for gate k (0-indexed). Uses exits <= k only."""
    x = [stats[:, k]]
    if history:
        B = stats.shape[0]
        h = torch.zeros(B, HIST_DIM, dtype=stats.dtype, device=stats.device)
        for j in range(k):
            h[:, N_STATS * j:N_STATS * (j + 1)] = stats[:, j]
            h[:, 2 * N_STATS + j] = (preds[:, j] == preds[:, k]).to(stats.dtype)
        x.append(h)
    return torch.cat(x, -1)


def logit_stats(logits):
    """(B, C) logits -> (B, 3): max-softmax confidence, entropy, top-2 margin (computed in fp32)."""
    logp = logits.float().log_softmax(-1)
    p = logp.exp()
    top2 = p.topk(2, -1).values
    return torch.stack([top2[:, 0], -(p * logp).sum(-1), top2[:, 0] - top2[:, 1]], -1)


class GateMLP(nn.Module):
    def __init__(self, feat_dim, hidden=64, use_feats=True, history=False):
        super().__init__()
        self.use_feats = use_feats
        self.norm = nn.LayerNorm(feat_dim) if use_feats else None
        self.net = nn.Sequential(nn.Linear((feat_dim if use_feats else 0) + N_STATS + (HIST_DIM if history else 0),
                                           hidden), nn.ReLU(inplace=True), nn.Linear(hidden, 1))

    def forward(self, feat, stats):
        x = torch.cat([self.norm(feat.float()), stats.float()], -1) if self.use_feats else stats.float()
        return self.net(x).squeeze(-1)                   # stop logit


class GateSet(nn.Module):
    def __init__(self, feat_dims=(128, 128, 128), hidden=64, use_feats=True, history=False):
        super().__init__()
        self.history = history
        self.gates = nn.ModuleList([GateMLP(d, hidden, use_feats, history) for d in feat_dims])

    def gate(self, k, feat, stats, preds):
        """Stop logit of gate k from exits <= k only."""
        return self.gates[k](feat, gate_stat_inputs(stats, preds, k, self.history))

    def forward(self, feats, stats, preds):
        """feats: list of >= 3 (B, d_k); stats: (B, >=3, 3); preds (B, >=3). Returns stop logits (B, 3)."""
        return torch.stack([self.gate(k, feats[k], stats, preds) for k in range(3)], -1)

    def macs(self):
        """Linear-layer MACs of all three gates (LayerNorm and elementwise ops ignored; < 0.001% of the backbone)."""
        return sum(m.in_features * m.out_features for m in self.modules() if isinstance(m, nn.Linear))

    def macs_per_gate(self):
        return [sum(m.in_features * m.out_features for m in g.modules() if isinstance(m, nn.Linear)) for g in self.gates]


def stop_probs(h):
    """Conditional stop probabilities h (B, 3) -> exit distribution p (B, 4)."""
    cont = torch.cumprod(1 - h, -1)                                       # (1-h1), (1-h1)(1-h2), ...
    reach = torch.cat([torch.ones_like(h[:, :1]), cont], -1)              # P(reach exit k), k = 1..4
    p = reach * torch.cat([h, torch.ones_like(h[:, :1])], -1)
    return p


def backbone_forward(model, x):
    """MultiExitResNet18 forward that also returns each exit's pooled feature (input of its final Linear).
    Must equal model(x) exactly (tested)."""
    h = model.stem(x)
    logits, feats = [], []
    for i, stage in enumerate(model.stages):
        h = stage(h)
        if i < 3:
            e = model.exits[i]
            f = F.adaptive_avg_pool2d(e.proj(h), 1).flatten(1)
            logits.append(e.fc(f)); feats.append(f)
    f = F.adaptive_avg_pool2d(h, 1).flatten(1)
    logits.append(model.final(f)); feats.append(f)
    return logits, feats


class HaltingResNet(nn.Module):
    def __init__(self, backbone, gates, detach_gate_inputs=True):
        super().__init__()
        self.backbone, self.gates, self.detach = backbone, gates, detach_gate_inputs

    def forward(self, x):
        """All exits (training / simulated routing). Returns logits list (4 x (B,C)), stop logits (B,3)."""
        logits, feats = backbone_forward(self.backbone, x)
        gf = [f.detach() if self.detach else f for f in feats[:3]]
        st = torch.stack([logit_stats(l.detach() if self.detach else l) for l in logits[:3]], 1)
        pr = torch.stack([l.argmax(-1) for l in logits[:3]], 1)
        return logits, self.gates(gf, st, pr)

    @torch.no_grad()
    def forward_early(self, x, tau):
        """Real conditional execution with active-batch compaction: after exit k, samples whose gate fires
        (sigmoid(stop logit) >= tau[k]) leave the batch and later stages run only on the rest.
        Returns (pred (B,), exit index 0..3 (B,))."""
        m, B = self.backbone, x.shape[0]
        pred = torch.empty(B, dtype=torch.long, device=x.device)
        ex = torch.full((B,), 3, dtype=torch.long, device=x.device)
        active = torch.arange(B, device=x.device)
        stats, preds = [], []
        h = m.stem(x)
        for i, stage in enumerate(m.stages):
            h = stage(h)
            if i < 3:
                e = m.exits[i]
                f = F.adaptive_avg_pool2d(e.proj(h), 1).flatten(1)
                lg = e.fc(f)
                stats.append(logit_stats(lg)); preds.append(lg.argmax(-1))
                s = torch.sigmoid(self.gates.gate(i, f, torch.stack(stats, 1), torch.stack(preds, 1))) >= tau[i]
                if s.any():
                    idx = active[s]
                    pred[idx] = lg[s].argmax(-1); ex[idx] = i
                keep = ~s
                if not keep.any():
                    return pred, ex
                active, h = active[keep], h[keep]
                stats, preds = [t[keep] for t in stats], [t[keep] for t in preds]
            else:
                pred[active] = m.final(F.adaptive_avg_pool2d(h, 1).flatten(1)).argmax(-1)
        return pred, ex
