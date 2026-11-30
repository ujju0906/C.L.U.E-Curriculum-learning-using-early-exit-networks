"""Test-time early exiting: per-exit accuracy and a confidence-threshold sweep (accuracy vs avg layers / FLOPs)."""
import torch

DEFAULT_THETAS = [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999, 1.01]


@torch.no_grad()
def collect_probs(model, loader, device, autocast_ctx):
    model.eval()
    probs, labels = None, []
    for _, x, y in loader:
        x = x.to(device, non_blocking=True)
        if device.type == "cuda":
            x = x.to(memory_format=torch.channels_last)
        with autocast_ctx():
            logits = model(x)
        p = [l.float().softmax(-1).cpu() for l in logits]
        probs = [[q] for q in p] if probs is None else [a + [q] for a, q in zip(probs, p)]
        labels.append(y)
    model.train()
    return [torch.cat(p) for p in probs], torch.cat(labels)   # list of K (N, C), (N,)


def per_exit_accuracy(probs, labels):
    return [(p.argmax(-1) == labels).float().mean().item() for p in probs]


def threshold_sweep(probs, labels, cum_macs, plain_macs, thetas=DEFAULT_THETAS):
    """Exit at the first k with max softmax >= theta (fallback to the final exit)."""
    K = len(probs)
    conf = torch.stack([p.amax(-1) for p in probs], 1)          # (N, K)
    pred = torch.stack([p.argmax(-1) for p in probs], 1)        # (N, K)
    cum = torch.tensor(cum_macs, dtype=torch.double)
    rows = []
    for th in thetas:
        ok = conf >= th
        ok[:, -1] = True
        k = ok.float().argmax(1)                                # 0-indexed exit
        chosen = pred.gather(1, k[:, None]).squeeze(1)
        macs = cum[k].mean().item()
        rows.append({"theta": th, "acc": (chosen == labels).float().mean().item(),
                     "avg_exit": (k.float() + 1).mean().item(),
                     "avg_macs": macs, "macs_frac_of_plain": macs / plain_macs,
                     "exit_hist": torch.bincount(k, minlength=K).tolist()})
    return rows


def evaluate(model, loader, device, autocast_ctx, cum_macs, plain_macs, thetas=DEFAULT_THETAS):
    probs, labels = collect_probs(model, loader, device, autocast_ctx)
    return {"per_exit_acc": per_exit_accuracy(probs, labels),
            "cum_macs": cum_macs, "plain_macs": plain_macs,
            "sweep": threshold_sweep(probs, labels, cum_macs, plain_macs, thetas)}
