"""EarlyExitPolicy (spec 3.2): obs tokens + H action-query tokens -> 4 pre-LN transformer blocks, an exit head after
each block. forward() returns the list of K action chunks (B, H, A), shallowest first."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d, heads, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.h, self.p = heads, dropout
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp_ratio * d), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(mlp_ratio * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, L, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, L, D)))
        return x + self.drop(self.mlp(self.ln2(x)))


class ExitHead(nn.Module):
    def __init__(self, d, act_dim):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, act_dim))

    def forward(self, q):
        return self.net(q)


class EarlyExitPolicy(nn.Module):
    def __init__(self, obs_dim, act_dim=7, T_obs=2, H=8, d=256, n_blocks=4, heads=8, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.T_obs, self.H, self.K, self.d = T_obs, H, n_blocks, d
        self.in_proj = nn.Linear(obs_dim, d)
        self.queries = nn.Parameter(torch.zeros(1, H, d))
        self.pos = nn.Parameter(torch.zeros(1, T_obs + H, d))
        nn.init.trunc_normal_(self.queries, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(d, heads, mlp_ratio, dropout) for _ in range(n_blocks)])
        self.heads = nn.ModuleList([ExitHead(d, act_dim) for _ in range(n_blocks)])

    def embed(self, obs):
        x = torch.cat([self.in_proj(obs), self.queries.expand(obs.shape[0], -1, -1)], 1)
        return self.drop(x + self.pos)

    def head(self, x, k):
        """Exit head k (0-based) on the action-query tokens of hidden state x."""
        return self.heads[k](x[:, self.T_obs:])

    def forward_until(self, obs, k):
        """Run only the first k blocks; return heads 1..k."""
        x, outs = self.embed(obs), []
        for i in range(k):
            x = self.blocks[i](x)
            outs.append(self.head(x, i))
        return outs

    def forward(self, obs):
        return self.forward_until(obs, self.K)

    @torch.no_grad()
    def early_exit(self, obs, tau):
        """True sequential DeeR-style inference for one batch: stop at the first k>=2 with
        chunk_dist(a_k, a_{k-1}) < tau for *every* sample still running (samples that stop keep their action).
        Used to check that the batched selection in rollout.py gives identical actions and block counts."""
        from .depth import chunk_dist
        B = obs.shape[0]
        x = self.embed(obs)
        x = self.blocks[0](x)
        prev = self.head(x, 0)
        out, blocks = prev.clone(), torch.ones(B, dtype=torch.long, device=obs.device)
        alive = torch.ones(B, dtype=torch.bool, device=obs.device)
        for k in range(1, self.K):
            x = self.blocks[k](x)           # a real deployment would run this only on `alive` rows
            a = self.head(x, k)
            blocks[alive] = k + 1
            out[alive] = a[alive]
            stop = alive & (chunk_dist(a, prev) < tau)
            alive = alive & ~stop
            prev = a
            if not alive.any():
                break
        return out, blocks


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def analytic_macs(model, obs_dim, act_dim=7):
    """MACs of running the embedding + first k blocks + head k, for k = 1..K (one sample).
    Per-block: L*(4d^2 + 2*r*d^2) for projections/MLP + 2*L^2*d for attention scores and mixing."""
    d, L, H, K = model.d, model.T_obs + model.H, model.H, model.K
    r = model.blocks[0].mlp[0].out_features // d
    emb = model.T_obs * obs_dim * d
    blk = L * (4 * d * d + 2 * r * d * d) + 2 * L * L * d
    head = H * (d * d + d * act_dim)
    # early exit at k runs heads 1..k (each head is needed to test agreement)
    return [emb + k * blk + k * head for k in range(1, K + 1)]


def fvcore_flops(model, obs_dim, device="cpu"):
    """fvcore FLOP count (fvcore counts one fused multiply-add as one flop) for forward_until(k), k=1..K.
    Returns None if fvcore is not installed."""
    try:
        from fvcore.nn import FlopCountAnalysis
    except ImportError:
        return None

    class Until(nn.Module):
        def __init__(self, m, k):
            super().__init__()
            self.m, self.k = m, k

        def forward(self, o):
            return self.m.forward_until(o, self.k)

    was = model.training
    model.eval()
    x = torch.zeros(1, model.T_obs, obs_dim, device=device)
    out = []
    for k in range(1, model.K + 1):
        fa = FlopCountAnalysis(Until(model, k), x)
        fa.unsupported_ops_warnings(False)
        fa.uncalled_modules_warnings(False)
        out.append(int(fa.total()))
    model.train(was)
    return out
