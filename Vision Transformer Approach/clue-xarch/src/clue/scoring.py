"""2-fold cross-validated difficulty scoring (friend's notebook cell 9) + caching + saturation check
+ prediction depth.

    python -m clue.scoring --arch resnet18 --ref-epochs 4 --seed 0 [--data-root ...] [--cache-root ...]

Cache: cache/difficulty_<dataset>_<scorer-arch>_seed<s>_ref<E>.npy (+ _meta.json, _exitcorrect.npy)
"""
import argparse
import fcntl
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from .data import IndexedDataset, get_datasets, num_classes
from .models import make_model

QS = [1, 10, 25, 50, 75, 90, 99]


def cache_path(c, arch, seed, ref_epochs):
    sub = f"_sub{c['subset_train']}" if c.get("subset_train") else ""
    return Path(c["cache_root"]) / f"difficulty_{c['dataset']}_{arch}_seed{seed}_ref{ref_epochs}{sub}.npy"


def train_reference(c, arch, rec, trainset, idx, epochs, seed, dev):
    from .train import AMP, log, make_loader, set_seed, train_loop
    set_seed(seed)
    model = make_model(arch, num_classes(c["dataset"])).to(dev)
    amp = AMP(dev, rec["amp"])
    loader = make_loader(IndexedDataset(Subset(trainset, idx)), rec["batch"], c["num_workers"],
                         shuffle=True)
    times = train_loop(model, loader, epochs, rec, dev, amp, tag=f"ref {arch} E{epochs}")
    return model, amp, times


@torch.no_grad()
def score_fold(model, amp, scoreset, idx, dev):
    """Per-sample CE at the FINAL exit on un-augmented images, plus per-exit correctness."""
    model.eval()
    loader = DataLoader(Subset(scoreset, idx), batch_size=512, shuffle=False, num_workers=2)
    losses, correct = [], []
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        with amp.autocast():
            outs = model(x)
        losses.append(F.cross_entropy(outs[-1].float(), y, reduction="none").cpu())
        correct.append(torch.stack([o.argmax(-1) == y for o in outs], 1).cpu())
    return torch.cat(losses).numpy(), torch.cat(correct).numpy()


def prediction_depth(exit_correct):
    """First exit k (1-based) whose prediction is correct and stays correct at every later exit;
    num_exits+1 if the final exit is wrong."""
    E = exit_correct.shape[1]
    stays = np.flip(np.cumprod(np.flip(exit_correct, 1), 1), 1).astype(bool)  # correct from k onward
    pd = np.where(stays.any(1), stays.argmax(1) + 1, E + 1)
    return pd.astype(np.int8)


def compute_difficulty(c, arch, seed, ref_epochs, datasets=None, dev=None):
    from .train import RECIPES, log, set_seed
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    trainset, scoreset, _ = datasets or get_datasets(c["dataset"], c["data_root"], False,
                                                     c.get("subset_train"), c.get("subset_test"))
    rec = dict(RECIPES[arch])
    if c.get("arch") == arch:
        rec.update(c.get("recipe") or {})
    N = len(trainset)
    set_seed(seed)
    perm = np.random.permutation(N)
    half_a, half_b = perm[:N // 2], perm[N // 2:]
    diff = np.zeros(N, dtype=np.float32)
    exc = np.zeros((N, 4), dtype=bool)
    meta = {"arch": arch, "seed": seed, "ref_epochs": ref_epochs, "folds": []}
    for tr, te in [(half_a, half_b), (half_b, half_a)]:
        t0 = time.time()
        ref, amp, times = train_reference(c, arch, rec, trainset, tr, ref_epochs, seed, dev)
        diff[te], exc[te] = score_fold(ref, amp, scoreset, te, dev)
        acc = exc[te].mean(0).tolist()
        meta["folds"].append({"seconds": time.time() - t0, "epoch_seconds": times,
                              "heldout_per_exit_acc": acc})
        log(f"  fold done in {time.time() - t0:.0f}s  held-out per-exit acc "
            + " ".join(f"{a * 100:.1f}" for a in acc))
        del ref
        if dev == "cuda":
            torch.cuda.empty_cache()
    meta["percentiles"] = {q: float(np.percentile(diff, q)) for q in QS}
    meta["frac_below_0.01"] = float((diff < 0.01).mean())
    meta["heldout_final_acc"] = float(exc[:, -1].mean())
    pd = prediction_depth(exc)
    try:
        from scipy.stats import spearmanr
        meta["spearman_pd_vs_loss"] = float(spearmanr(pd, diff).correlation)
    except Exception:  # scipy optional
        pass
    meta["pd_hist"] = np.bincount(pd, minlength=6)[1:].tolist()
    return diff, exc, pd, meta


def saturation_report(diff, meta=None):
    from .train import log
    log("difficulty percentiles:", {q: round(float(np.percentile(diff, q)), 4) for q in QS})
    log("fraction with loss < 0.01: %.1f%%" % (100 * (diff < 0.01).mean()))
    p25 = float(np.percentile(diff, 25))
    if p25 < 0.01:
        log(f"WARNING: p25 = {p25:.4f} ~ 0 -> scorer looks saturated; consider lowering ref_epochs")
    if meta is not None:
        log(f"held-out final-exit acc {meta['heldout_final_acc'] * 100:.2f}%  "
            f"prediction-depth hist (1..4, never) {meta['pd_hist']}  "
            f"spearman(pd, loss) {meta.get('spearman_pd_vs_loss', float('nan')):.3f}")


def get_difficulty(c, arch, seed, ref_epochs, datasets=None):
    """Cached, with a file lock so concurrent array tasks don't score twice."""
    from .train import log
    path = cache_path(c, arch, seed, ref_epochs)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path) + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if path.exists():
            log(f"reusing cached difficulty scores {path}")
            diff = np.load(path)
        else:
            diff, exc, pd, meta = compute_difficulty(c, arch, seed, ref_epochs, datasets)
            np.save(str(path)[:-4] + "_exitcorrect.npy", exc)
            np.save(str(path)[:-4] + "_pd.npy", pd)
            Path(str(path)[:-4] + "_meta.json").write_text(json.dumps(meta, indent=1))
            np.save(path, diff)
            saturation_report(diff, meta)
            return diff
    saturation_report(diff)
    return diff


def main(argv=None):
    from .train import DEFAULTS, resolve
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--dataset", default="cifar10")
    ap.add_argument("--ref-epochs", type=int, nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-root", default=DEFAULTS["data_root"])
    ap.add_argument("--cache-root", default=DEFAULTS["cache_root"])
    ap.add_argument("--num-workers", type=int, default=DEFAULTS["num_workers"])
    ap.add_argument("--subset-train", type=int, default=None)
    a = ap.parse_args(argv)
    c = resolve({"arch": a.arch, "dataset": a.dataset, "data_root": a.data_root,
                 "cache_root": a.cache_root, "num_workers": a.num_workers,
                 "subset_train": a.subset_train})
    for E in a.ref_epochs:
        get_difficulty(c, a.arch, a.seed, E)


if __name__ == "__main__":
    main()
