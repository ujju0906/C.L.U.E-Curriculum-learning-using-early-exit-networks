"""fixed_e2h difficulty: the friend's 2-fold teacher-loss score, ported from CIFAR images to robot demos.

Split the training *demos* (not samples: samples of one demo are strongly correlated) into two halves with the run
seed. Train a reference EarlyExitPolicy (shuffled, same recipe, `e2h.ref_frac` of the main sample budget) on half A,
score every sample of half B by its final-exit L1 loss (eval mode), then swap. Low score = easy.

Cached at <cache_root>/e2h_<task>_s<seed>_ref<frac>_<code>.npy with a file lock, so concurrent jobs score once.
"""
import fcntl
import json
import math
import pathlib
import time

import numpy as np
import torch
import torch.nn.functional as F


def _train_ref(cfg, data, idx_pool, n_samples, dev, autocast, seed):
    from .train import make_model, make_opt, seed_all, train_step
    seed_all(seed)
    model = make_model(cfg, data.obs_dim, data.act_dim).to(dev)
    bs = cfg["train"]["batch_size"]
    pool = torch.as_tensor(idx_pool, dtype=torch.long)
    steps = math.ceil(n_samples / bs)
    opt, sched = make_opt(cfg, model, steps)
    g = torch.Generator().manual_seed(20_000 + seed)
    model.train()
    done, perm, ptr = 0, torch.randperm(len(pool), generator=g), 0
    while done < steps:
        if ptr + bs > len(perm):                        # shuffled epochs over the half
            perm, ptr = torch.randperm(len(pool), generator=g), 0
        idx = pool[perm[ptr:ptr + bs]]
        ptr += bs
        obs, act = data.batch(idx)
        train_step(model, opt, sched, obs, act, autocast, cfg["train"].get("grad_clip"))
        done += 1
    return model


@torch.no_grad()
def _score(model, data, idx, autocast, bs=4096):
    model.eval()
    out = []
    idx = torch.as_tensor(idx, dtype=torch.long)
    for s in range(0, len(idx), bs):
        obs, act = data.batch(idx[s:s + bs])
        with autocast():
            p = model(obs)[-1].float()
        out.append((p - act).abs().mean((1, 2)).cpu())
    return torch.cat(out).numpy()


def e2h_scores(cfg, data, dev, autocast):
    from .train import budget
    e = cfg["e2h"]
    root = pathlib.Path(cfg["cache_root"])
    root.mkdir(parents=True, exist_ok=True)
    # the reference model's sample budget depends on budget_scale, so it must be part of the cache key
    tag = f"e2h_{cfg['task']}_s{cfg['seed']}_ref{e['ref_frac']}_b{cfg['train'].get('budget_scale', 1.0)}" + (f"_md{cfg['max_demos']}" if cfg.get("max_demos") else "")
    path = root / f"{tag}.npy"
    with open(str(path) + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if path.exists():
            print(f"[e2h] reusing cached scores {path}", flush=True)
            return np.load(path)
        t0 = time.time()
        epochs, spe = budget(cfg, data.N)
        n_samples = int(e["ref_frac"] * epochs * spe * cfg["train"]["batch_size"])
        rng = np.random.default_rng(cfg["seed"])
        perm = rng.permutation(len(data.demos))
        halves = [perm[: len(perm) // 2], perm[len(perm) // 2:]]
        score = np.full(data.N, np.nan, dtype=np.float32)
        folds = []
        for f, (a, b) in enumerate([(halves[0], halves[1]), (halves[1], halves[0])]):
            ia, ib = data.subset_by_demos(a), data.subset_by_demos(b)
            m = _train_ref(cfg, data, ia, n_samples, dev, autocast, cfg["seed"] * 10 + f)
            score[ib] = _score(m, data, ib, autocast)
            folds.append({"n_train": int(len(ia)), "n_scored": int(len(ib)),
                          "heldout_mean_l1": float(score[ib].mean()),
                          "train_mean_l1": float(_score(m, data, ia, autocast).mean())})
            print(f"[e2h] fold {f}: {folds[-1]}", flush=True)
            del m
        assert not np.isnan(score).any()
        meta = {"folds": folds, "seconds": time.time() - t0, "ref_samples": n_samples,
                "percentiles": {q: float(np.percentile(score, q)) for q in (1, 10, 25, 50, 75, 90, 99)}}
        # sanity: is the teacher score related to the gripper events / operator quality?
        near = data.meta["near_gripper_event"]
        meta["mean_score_near_gripper"] = float(score[near].mean())
        meta["mean_score_far"] = float(score[~near].mean())
        meta["mean_score_by_label"] = {str(l): float(score[data.meta["label"] == l].mean()) for l in (0, 1, 2)}
        pathlib.Path(str(path)[:-4] + "_meta.json").write_text(json.dumps(meta, indent=1))
        np.save(path, score)
        print(f"[e2h] scored in {meta['seconds']:.0f}s: {meta}", flush=True)
        return score
