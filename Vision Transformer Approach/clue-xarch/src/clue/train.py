"""One run: (arch, dataset, arm, budget, seed) -> results/<dataset>/<arch>/<arm>/b<budget>_s<seed>/eval.json

    python -m clue.train --config configs/some_run.yaml [--set key=value ...]

Skips itself if eval.json already exists. ResNet-18 logic is the friend's notebook (cells 9/11);
the ViT recipe is spec section 5.2.
"""
import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
import platform
import random
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Subset

from . import pacing
from .data import IndexedDataset, get_datasets, num_classes
from .evaluate import collect_logits, evaluate
from .flops import exit_macs
from .models import make_model
from .weighting import difficulty_rank, weighted_loss

NUM_EXITS = 4
SRC_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SRC_DIR.parent.parent

RECIPES = {
    # friend's notebook, cell 1 / 9 / 11
    "resnet18": dict(opt="sgd", lr=0.1, weight_decay=5e-4, momentum=0.9, nesterov=True,
                     sched="onecycle", batch=128, label_smoothing=0.0, clip=None, amp="fp16",
                     ref_epochs=4, lambda0=0.25, grow_frac=0.5),
    # spec 5.2: AdamW 1e-3, wd 0.05, cosine w/ 5 warmup epochs, batch 128, LS 0.1, clip 1.0
    "vit_small": dict(opt="adamw", lr=1e-3, weight_decay=0.05, betas=(0.9, 0.999),
                      sched="cosine", warmup_epochs=5, batch=128, label_smoothing=0.1, clip=1.0,
                      amp="bf16", ref_epochs=None, lambda0=0.25, grow_frac=0.5),
}

DEFAULTS = dict(arch="resnet18", dataset="cifar10", arm="baseline", budget=6, seed=0,
                scorer_arch=None, ref_epochs=None, score_seed=0, sigma=1.0,
                difficulty="loss", exit_loss="all",  # difficulty: loss | pd ; exit_loss: all | final
                data_root="./data", results_root="./results", cache_root="./cache",
                num_workers=4, subset_train=None, subset_test=None, device=None, recipe={},
                save_logits=True, log_every=5)


# ----------------------------------------------------------------------------- utils
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def log(*a):
    print(*a, flush=True)


def resolve(cfg):
    c = copy.deepcopy(DEFAULTS)
    c.update({k: v for k, v in cfg.items() if k != "recipe"})
    rec = copy.deepcopy(RECIPES[c["arch"]])
    rec.update(cfg.get("recipe") or {})
    c["recipe"] = rec
    c["scorer_arch"] = c["scorer_arch"] or c["arch"]
    if c["ref_epochs"] is None:
        c["ref_epochs"] = RECIPES[c["scorer_arch"]]["ref_epochs"]
    for k in ("data_root", "results_root", "cache_root"):
        c[k] = str(Path(os.path.expandvars(c[k])).expanduser())
    return c


def run_dir(c):
    arm = c["arm"]
    if c["arm"] != "baseline" and c["scorer_arch"] != c["arch"]:
        arm = f"{arm}__score-{c['scorer_arch']}"
    if c.get("difficulty", "loss") != "loss" and c["arm"] not in ("baseline", "random_pacing"):
        arm = f"{arm}__diff-{c['difficulty']}"
    if c.get("exit_loss", "all") != "all":
        arm = f"{arm}__exits-{c['exit_loss']}"
    return Path(c["results_root"]) / c["dataset"] / c["arch"] / arm / f"b{c['budget']}_s{c['seed']}"


def code_sha():
    h = hashlib.sha1()
    for p in sorted(SRC_DIR.rglob("*.py")):
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def env_info():
    import torchvision
    return {"python": platform.python_version(), "torch": torch.__version__,
            "torchvision": torchvision.__version__, "numpy": np.__version__,
            "cuda": torch.version.cuda, "host": socket.gethostname(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "code_sha": code_sha(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "slurm_array": os.environ.get("SLURM_ARRAY_JOB_ID"), "slurm_task": os.environ.get("SLURM_ARRAY_TASK_ID")}


class AMP:
    def __init__(self, dev, mode):
        self.on = dev == "cuda" and mode in ("fp16", "bf16")
        self.dtype = torch.float16 if mode == "fp16" else torch.bfloat16
        en = self.on and mode == "fp16"
        try:  # torch >= 2.3
            self.scaler = torch.amp.GradScaler("cuda", enabled=en)
        except (AttributeError, TypeError):
            self.scaler = torch.cuda.amp.GradScaler(enabled=en)

    def autocast(self):
        if not self.on:
            return contextlib.nullcontext()
        return torch.autocast("cuda", dtype=self.dtype)


def make_optimizer(model, rec, epochs, steps_per_epoch):
    total = epochs * steps_per_epoch
    if rec["opt"] == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=rec["lr"], momentum=rec["momentum"],
                              weight_decay=rec["weight_decay"], nesterov=rec["nesterov"])
    else:  # AdamW; no weight decay on norms, biases and the positional embedding (standard ViT practice)
        decay, no_decay = [], []
        for n, p in model.named_parameters():
            (no_decay if p.ndim <= 1 or n == "pos" else decay).append(p)
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": rec["weight_decay"]},
                                 {"params": no_decay, "weight_decay": 0.0}],
                                lr=rec["lr"], betas=tuple(rec.get("betas", (0.9, 0.999))))
    if rec["sched"] == "onecycle":
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=rec["lr"], total_steps=total)
    else:
        # warmup = 5 epochs (spec). For short reference-scorer runs: min(5, max(1, epochs // 5)),
        # which is exactly 5 for every main ViT budget (25/50/100).
        w = min(rec["warmup_epochs"], max(1, epochs // 5)) * steps_per_epoch

        def f(s):
            if s < w:
                return (s + 1) / w
            return 0.5 * (1 + math.cos(math.pi * min(1.0, (s - w) / max(1, total - w))))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, f)
    return opt, sched


def train_loop(model, loader, epochs, rec, dev, amp, set_epoch=None, loss_fn=None, tag=""):
    """Generic loop used by both main runs and reference scorers. Returns per-epoch seconds."""
    steps = len(loader)
    opt, sched = make_optimizer(model, rec, epochs, steps)
    ls = rec.get("label_smoothing", 0.0)
    if loss_fn is None:
        def loss_fn(outs, y, idx):
            return sum(F.cross_entropy(o, y, label_smoothing=ls) for o in outs) / len(outs)
    times = []
    t0 = time.time()
    for ep in range(epochs):
        if set_epoch is not None:
            set_epoch(ep)
        model.train()
        te = time.time()
        for batch in loader:
            x, y, idx = (b.to(dev, non_blocking=True) for b in batch)
            opt.zero_grad(set_to_none=True)
            with amp.autocast():
                outs = model(x)
                loss = loss_fn(outs, y, idx)
            amp.scaler.scale(loss).backward()
            if rec.get("clip"):
                amp.scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), rec["clip"])
            amp.scaler.step(opt); amp.scaler.update(); sched.step()
        if dev == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - te)
        if (ep + 1) % 5 == 0 or ep == epochs - 1 or ep == 0:
            log(f"    [{tag}] epoch {ep + 1}/{epochs} loss {loss.item():.3f} "
                f"lr {opt.param_groups[0]['lr']:.4g} ({time.time() - t0:.0f}s, last epoch {times[-1]:.1f}s)")
    return times


def make_loader(ds, batch, nw, sampler=None, shuffle=False, drop_last=True, persistent=True):
    return DataLoader(ds, batch_size=batch, sampler=sampler, shuffle=shuffle, num_workers=nw,
                      pin_memory=torch.cuda.is_available(), drop_last=drop_last,
                      persistent_workers=persistent and nw > 0)


# ----------------------------------------------------------------------------- main run
def run(cfg):
    c = resolve(cfg)
    out = run_dir(c)
    if (out / "eval.json").exists():
        log(f"SKIP {out} (eval.json exists)")
        return json.loads((out / "eval.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    dev = c["device"] or ("cuda" if torch.cuda.is_available() else "cpu")
    rec = c["recipe"]
    log(f"=== {c['arch']} | {c['arm']} | b{c['budget']} | s{c['seed']} | dev {dev} -> {out}")
    log(json.dumps(c, default=str))

    trainset, scoreset, testset = get_datasets(c["dataset"], c["data_root"], False,
                                               c["subset_train"], c["subset_test"])
    n = len(trainset)
    ncls = num_classes(c["dataset"])
    emacs = exit_macs(c["arch"], make_model(c["arch"], ncls))

    order = r = None
    if c["arm"] in pacing.PACED_ARMS and c["arm"] != "random_pacing" or c["arm"].startswith("perexit"):
        from .scoring import get_difficulty
        diff = get_difficulty(c, c["scorer_arch"], c["score_seed"], c["ref_epochs"],
                              datasets=(trainset, scoreset, testset))
        if c.get("difficulty", "loss") == "pd":
            # Prediction depth from the reference model's own exits (first exit that is correct and stays
            # correct; 5 = final exit wrong). Ties within a depth are broken by the loss score.
            from .scoring import cache_path
            pd = np.load(str(cache_path(c, c["scorer_arch"], c["score_seed"], c["ref_epochs"]))[:-4] + "_pd.npy")
            diff = pd.astype(np.float64) + (np.argsort(np.argsort(diff)) / len(diff)) * 0.999
            log("difficulty = prediction depth; share per depth 1..5: "
                + " ".join(f"{(pd == k).mean():.3f}" for k in range(1, 6)))
        order_easy_first = np.argsort(diff, kind="stable")
        if c["arm"] in pacing.PACED_ARMS:
            order = pacing.arm_order(c["arm"], order_easy_first, n, c["seed"])
        else:
            r = difficulty_rank(order_easy_first).to(dev)
    elif c["arm"] == "random_pacing":
        order = pacing.random_order(n, c["seed"])
    elif c["arm"] != "baseline":
        raise ValueError(c["arm"])

    set_seed(c["seed"])
    model = make_model(c["arch"], ncls).to(dev)
    amp = AMP(dev, rec["amp"])
    sampler = pacing.SwappableSampler(n)
    loader = make_loader(IndexedDataset(trainset), rec["batch"], c["num_workers"], sampler=sampler)
    assert len(loader) == n // rec["batch"]
    test_loader = make_loader(testset, 512, min(4, c["num_workers"]), drop_last=False, persistent=False)

    paces = []

    def set_epoch(ep):
        sampler.set(pacing.epoch_sampler(c["arm"], ep, c["budget"], n, rec["batch"], order,
                                         rec["lambda0"], rec["grow_frac"], data_source=trainset))
        paces.append(pacing.pace(ep, c["budget"], rec["lambda0"], rec["grow_frac"])
                     if c["arm"] in pacing.PACED_ARMS else 1.0)

    loss_fn = None
    if c.get("exit_loss", "all") == "final":
        if r is not None:
            raise ValueError("exit_loss=final is not defined for per-exit weighting")
        ls_ = rec.get("label_smoothing", 0.0)

        def loss_fn(outs, y, idx):  # single-exit control: only the final head is trained
            return F.cross_entropy(outs[-1], y, label_smoothing=ls_)
    if r is not None:
        def loss_fn(outs, y, idx):
            return weighted_loss(outs, y, r[idx], c["sigma"], rec.get("label_smoothing", 0.0))

    t0 = time.time()
    times = train_loop(model, loader, c["budget"], rec, dev, amp, set_epoch, loss_fn,
                       tag=f"{c['arch']} {c['arm']} s{c['seed']}")
    train_s = time.time() - t0
    logits, labels = collect_logits(model, test_loader, dev, amp.autocast)
    res = evaluate(logits, labels, emacs)
    res.update({"config": c, "env": env_info(), "exit_macs": emacs.tolist(), "paces": paces,
                "epoch_seconds": times, "train_seconds": train_s, "steps_per_epoch": len(loader),
                "n_train": n, "n_test": len(labels)})
    if c["save_logits"]:
        np.save(out / "test_logits.npy", logits.numpy().astype(np.float16))
    tmp = out / "eval.json.tmp"
    tmp.write_text(json.dumps(res, indent=1, default=str))
    tmp.rename(out / "eval.json")
    log("per-exit acc: " + "  ".join(f"{a * 100:6.2f}%" for a in res["per_exit_acc"]))
    log("agree_with_final: " + "  ".join(f"{a:.3f}" for a in res["agree_with_final"]))
    log(f"train time {train_s:.0f}s  mean epoch {np.mean(times):.1f}s")
    return res


def parse_sets(sets):
    d = {}
    for s in sets or []:
        k, v = s.split("=", 1)
        d[k] = yaml.safe_load(v)
    return d


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", required=True, help="one or more run YAMLs (run sequentially)")
    ap.add_argument("--set", nargs="*", help="key=value overrides")
    a = ap.parse_args(argv)
    for path in a.config:
        cfg = yaml.safe_load(Path(path).read_text())
        cfg.update(parse_sets(a.set))
        run(cfg)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
