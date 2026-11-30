"""Early-exit ViT for CIFAR (spec section 5.2), trained from scratch.

patch 4 -> 8x8 = 64 tokens; 8 pre-norm transformer blocks; width 256; 8 heads; MLP ratio 2;
learned positional embedding; no CLS token (mean-pool); exits after blocks 2, 4, 6, 8,
each exit = LayerNorm -> mean over tokens -> Linear(256, ncls).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        # False -> explicit matmuls (so fvcore/hand counting can see QK^T and AV)
        self.use_sdpa = True

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).reshape(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        if self.use_sdpa:
            o = F.scaled_dot_product_attention(q, k, v)
        else:
            a = (q @ k.transpose(-2, -1)) * (q.shape[-1] ** -0.5)
            o = a.softmax(-1) @ v
        return self.proj(o.transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(),
                                 nn.Linear(int(dim * mlp_ratio), dim))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class TokenExitHead(nn.Module):
    """LayerNorm -> mean over tokens -> Linear. Cheap, like the ResNet heads."""

    def __init__(self, dim, ncls):
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, ncls)

    def forward(self, h):
        return self.fc(self.ln(h).mean(1))


class EarlyExitViT(nn.Module):
    def __init__(self, ncls=10, img=32, patch=4, dim=256, depth=8, heads=8, mlp_ratio=2,
                 exits=(2, 4, 6, 8)):
        super().__init__()
        self.ntok = (img // patch) ** 2
        self.patch_embed = nn.Conv2d(3, dim, patch, patch)
        self.pos = nn.Parameter(torch.zeros(1, self.ntok, dim))
        self.blocks = nn.ModuleList([Block(dim, heads, mlp_ratio) for _ in range(depth)])
        self.exits = tuple(exits)
        self.heads = nn.ModuleDict({str(i): TokenExitHead(dim, ncls) for i in self.exits})
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def embed(self, x):
        return self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos  # [B, 64, 256]

    def forward(self, x):
        h = self.embed(x)
        outs = []
        for i, blk in enumerate(self.blocks, 1):
            h = blk(h)
            if i in self.exits:
                outs.append(self.heads[str(i)](h))
        return outs
