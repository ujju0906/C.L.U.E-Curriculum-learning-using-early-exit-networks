"""Exit depth (spec 3.4): depth = min{k : mean_over_chunk ||a_k - a_K||_2 < tau}, so depth <= K always."""
import torch


def chunk_dist(a, b):
    """(B,H,A),(B,H,A) -> (B,): per-step L2 over action dims, averaged over the chunk (normalized units)."""
    return (a.float() - b.float()).norm(dim=-1).mean(-1)


def dists_to_final(preds):
    """List of K (B,H,A) -> (B,K) distances of each exit to the final exit (last column is 0)."""
    return torch.stack([chunk_dist(p, preds[-1]) for p in preds], 1)


def depth_from_dists(d, tau):
    ok = d < tau
    ok[:, -1] = True
    return ok.float().argmax(1) + 1          # first True, 1-based


def exit_depth(preds, tau):
    return depth_from_dists(dists_to_final(preds), tau)


@torch.no_grad()
def refresh_pass(model, data, tau, batch_size=4096, autocast=None, idx=None):
    """Clean (eval-mode) pass over the dataset. Returns depth (N,), dists to final (N,K),
    final-exit per-sample L1 and L2 error vs the target chunk, and per-exit mean L1."""
    import contextlib
    autocast = autocast or contextlib.nullcontext
    was = model.training
    model.eval()
    idx = torch.arange(data.N) if idx is None else torch.as_tensor(idx)
    D, L1, L2 = [], [], []
    for s in range(0, len(idx), batch_size):
        b = idx[s:s + batch_size]
        obs, act = data.batch(b)
        with autocast():
            preds = model(obs)
        preds = [p.float() for p in preds]
        D.append(dists_to_final(preds).cpu())
        L1.append(torch.stack([(p - act).abs().mean((1, 2)) for p in preds], 1).cpu())
        L2.append(chunk_dist(preds[-1], act).cpu())
    model.train(was)
    D, L1, L2 = torch.cat(D), torch.cat(L1), torch.cat(L2)
    return {"depth": depth_from_dists(D.clone(), tau), "dists": D, "final_l1": L1[:, -1], "final_l2": L2,
            "per_exit_l1": L1.mean(0).tolist()}
