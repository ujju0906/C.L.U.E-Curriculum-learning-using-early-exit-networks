"""Per-exit accuracy, tau sweep / compute curve (friend's notebook cell 13), plus agree_with_final."""
import numpy as np
import torch

TAUS = (0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.925, 0.95, 0.97, 0.99, 0.995, 0.999, 1.01)


@torch.no_grad()
def collect_logits(model, loader, dev, autocast):
    model.eval()
    L, Y = [], []
    for batch in loader:
        x, y = batch[0], batch[1]
        with autocast():
            outs = model(x.to(dev, non_blocking=True))
        L.append(torch.stack([o.float().cpu() for o in outs], 1))  # [B, exits, classes]
        Y.append(y)
    return torch.cat(L), torch.cat(Y)


def evaluate(logits, labels, exit_macs, taus=TAUS):
    exit_macs = np.asarray(exit_macs, dtype=np.float64)
    num_exits = logits.shape[1]
    probs = torch.softmax(logits, -1)
    conf, pred = probs.max(-1)  # [N, exits]
    correct = (pred == labels[:, None])
    per_exit = correct.float().mean(0).numpy()  # accuracy if every sample used that exit
    agree = (pred == pred[:, -1:]).float().mean(0).numpy()  # agree_with_final[k]

    curve = []
    for tau in taus:
        passes = conf >= tau
        passes[:, -1] = True  # final exit always accepts
        chosen = passes.float().argmax(1)  # first exit clearing tau
        acc = correct[torch.arange(len(labels)), chosen].float().mean().item()
        macs = exit_macs[chosen.numpy()].mean()
        rate = np.bincount(chosen.numpy(), minlength=num_exits) / len(labels)
        curve.append({"tau": tau, "acc": acc, "macs": float(macs),
                      "frac_of_full": float(macs / exit_macs[-1]),
                      "exit_rates": rate.tolist()})
    return {"per_exit_acc": per_exit.tolist(), "agree_with_final": agree.tolist(), "curve": curve}


def macs_at_accuracy(curve, target):
    """Cheapest configuration that still reaches `target` accuracy. None if unreachable."""
    ok = [c for c in curve if c["acc"] >= target]
    return min(ok, key=lambda c: c["macs"]) if ok else None
