"""Cumulative MACs to reach each exit, including the cost of every earlier head.

ResNet-18: the friend's exact procedure (notebook cell 7): forward hooks on Conv2d/Linear, per stage.
ViT: the same hooks, plus the attention matmuls (QK^T and attn x V = 2 * T^2 * D per block), which
are not nn.Linear. NOTE: the friend's Linear hook counts in*out once, which is right for a Linear on
a pooled vector (ResNet heads) but undercounts a token-wise Linear by a factor of T. The hook below
counts (out.numel() / out_features) * in * out, which equals the friend's formula for ResNet.
"""
import numpy as np
import torch
import torch.nn as nn


def macs_of(module, inp):
    """MACs (conv + linear) of one forward of `module` on `inp` (batch of 1)."""
    total = 0
    hooks = []

    def hk(m, i, out):
        nonlocal total
        if isinstance(m, nn.Conv2d):
            total += out.numel() * m.in_channels // m.groups * m.kernel_size[0] * m.kernel_size[1]
        elif isinstance(m, nn.Linear):
            total += (out.numel() // m.out_features) * m.in_features * m.out_features

    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            hooks.append(m.register_forward_hook(hk))
    was = module.training
    module.eval()
    with torch.no_grad():
        out = module(inp)
    for h in hooks:
        h.remove()
    module.train(was)
    return total, out


def resnet_exit_macs(model):
    m = model.cpu()
    x = torch.zeros(1, 3, 32, 32)
    stem, x = macs_of(m.stem, x)
    costs, c = [], stem
    for layer, head in [(m.layer1, m.exit1), (m.layer2, m.exit2), (m.layer3, m.exit3), (m.layer4, m.exit4)]:
        l, x = macs_of(layer, x)
        h, _ = macs_of(head, x)
        c = c + l + h
        costs.append(c)
    return np.array(costs, dtype=np.float64)


def vit_attention_macs(ntok, dim):
    return 2 * ntok * ntok * dim  # QK^T (T x T x D) + attn @ V (T x T x D)


def vit_block_macs_by_hand(ntok, dim, mlp_ratio):
    qkv = ntok * dim * 3 * dim
    proj = ntok * dim * dim
    mlp = 2 * ntok * dim * int(dim * mlp_ratio)
    return qkv + proj + mlp + vit_attention_macs(ntok, dim)


def vit_exit_macs(model):
    m = model.cpu()
    x = torch.zeros(1, 3, 32, 32)
    pe, _ = macs_of(m.patch_embed, x)
    with torch.no_grad():
        h = m.embed(x)
    ntok, dim = h.shape[1], h.shape[2]
    costs, c = [], pe
    for i, blk in enumerate(m.blocks, 1):
        b, h = macs_of(blk, h)
        c += b + vit_attention_macs(ntok, dim)
        if i in m.exits:
            hd, _ = macs_of(m.heads[str(i)], h)
            c += hd
            costs.append(c)
    return np.array(costs, dtype=np.float64)


def exit_macs(arch, model):
    if arch == "resnet18":
        return resnet_exit_macs(model)
    if arch == "vit_small":
        return vit_exit_macs(model)
    raise NotImplementedError(arch)


def fvcore_crosscheck_vit(model):
    """Optional: fvcore count of one ViT block with explicit-matmul attention."""
    from fvcore.nn import FlopCountAnalysis  # fvcore counts 1 "flop" per MAC
    blk = model.blocks[0]
    blk.attn.use_sdpa = False
    h = torch.zeros(1, model.ntok, model.pos.shape[-1])
    fc = FlopCountAnalysis(blk.eval(), h)
    fc.unsupported_ops_warnings(False); fc.uncalled_modules_warnings(False)
    total = fc.total()
    blk.attn.use_sdpa = True
    return total, dict(fc.by_operator())


if __name__ == "__main__":
    import argparse
    from .models import make_model
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="resnet18")
    a = ap.parse_args()
    model = make_model(a.arch)
    em = exit_macs(a.arch, model)
    for i, f in enumerate(em, 1):
        print(f"exit {i}: {f / 1e6:8.1f} MMac   ({100 * f / em[-1]:5.1f}% of full network)")
    if a.arch == "vit_small":
        hand = vit_block_macs_by_hand(64, 256, 2)
        hooked, _ = macs_of(model.blocks[0], torch.zeros(1, 64, 256))
        print(f"one block: by hand {hand / 1e6:.3f} MMac | hooks {hooked / 1e6:.3f} + attn "
              f"{vit_attention_macs(64, 256) / 1e6:.3f} = {(hooked + vit_attention_macs(64, 256)) / 1e6:.3f} MMac")
        try:
            tot, ops = fvcore_crosscheck_vit(model)
            print(f"fvcore one block: {tot / 1e6:.3f} MMac  by op: {ops}")
        except ImportError:
            print("fvcore not installed; skipped fvcore cross-check")
