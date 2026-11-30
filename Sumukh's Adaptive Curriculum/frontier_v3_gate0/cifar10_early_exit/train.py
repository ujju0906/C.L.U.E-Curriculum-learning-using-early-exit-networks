"""Train one run (arm x seed) end to end: train -> final.pt -> test evaluation -> eval.json.

Usage: python -m cifar10_early_exit.train --config configs/generated/frontier_v3/J_exit_f25_s0.yaml

Regimes:
  joint     all four exits trained (loss over exits 1-4)
  backbone  F0: final-exit loss only (exits 1-3 present, loss weight 0, no gradient)
  frozen    F1: load F0 final.pt, re-init heads 1-3, freeze the rest, train heads 1-3 only
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import (REPO_ROOT, Normalizer, TensorSet, batch_slices, eval_batches, load_cifar100,
                   split_checksums, train_batches)
from .eval import collect_probs, evaluate
from .model import (MultiExitResNet18, eval_mode, freeze_backbone, mac_table, reinit_exit_heads,
                    set_train_mode)
from .utils import atomic_torch_save, atomic_write_bytes, atomic_write_json, load_config, pushed_commit
from .weights import FrontierTracker, compute_weights, weight_diagnostics

REGIMES = {
    "joint": {"loss_exits": [0, 1, 2, 3]},
    "backbone": {"loss_exits": [3]},
    "frozen": {"loss_exits": [0, 1, 2]},
}


def resolve(p):
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def frozen_checksum(model) -> str:
    """SHA-256 over every frozen parameter and every non-exit-head buffer (incl. BN stats)."""
    h = hashlib.sha256()
    for name, t in list(model.named_parameters()) + list(model.named_buffers()):
        if name.startswith("heads."):
            continue
        h.update(name.encode())
        h.update(t.detach().float().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def train_step(model, opt, sched, x, y, idx, tracker, score, phi, epoch, regime):
    """One step. Order (brief 3.2): weights from stored p/c -> forward/loss/backward/step -> update p/c."""
    loss_exits = REGIMES[regime]["loss_exits"]
    w, n_unseen = compute_weights(score, phi, tracker, idx, epoch, loss_exits)
    use_amp = x.device.type == "cuda"
    with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=use_amp):
        outs = model(x)
    ces = [F.cross_entropy(o.float(), y, reduction="none") for o in outs]
    loss = sum((w[:, k] * ces[k]).mean() for k in loss_exits)  # equal exit weights, w detached
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    if sched is not None:
        sched.step()
    with torch.no_grad():
        probs = [torch.softmax(o.detach().float(), dim=1) for o in outs]
        p_now = torch.stack([pr.gather(1, y[:, None]).squeeze(1) for pr in probs], dim=1)
        c_now = torch.stack([pr.max(dim=1).values for pr in probs], dim=1)
        tracker.update(idx, p_now, c_now)
        ce_sum = torch.stack([ce.detach().sum() for ce in ces])
        correct = torch.stack([(pr.argmax(1) == y).sum() for pr in probs]).float()
        diag = weight_diagnostics(w)
    return {"ce_sum": ce_sum, "correct": correct, "diag": diag, "n_unseen": n_unseen, "loss": loss.detach()}


@torch.no_grad()
def eval_accuracy(model, ds, norm, batch_size=1000):
    correct = None
    with eval_mode(model):
        for x, y in eval_batches(ds, batch_size, norm):
            with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=x.device.type == "cuda"):
                outs = model(x)
            c = torch.stack([(o.argmax(1) == y).sum() for o in outs]).float()
            correct = c if correct is None else correct + c
    return (correct / ds.n).tolist()


def npy_bytes(arr) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr)
    return buf.getvalue()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)

    out = resolve(cfg["out_dir"])
    if (out / "eval.json").exists():
        print(f"[skip] {out}/eval.json exists")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))

    arm, seed, regime = cfg["arm"], int(cfg["seed"]), cfg["regime"]
    score, phi = cfg["score"], (None if cfg.get("phi") is None else float(cfg["phi"]))
    epochs, bs = int(cfg["epochs"]), int(cfg["batch_size"])
    ckpt_every = int(cfg.get("ckpt_every", 5))
    loss_exits = REGIMES[regime]["loss_exits"]
    if score != "none" and phi is None:
        raise ValueError("weighted arm needs phi")

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    arrays, split = load_cifar100(cfg["data_root"], resolve(cfg["split_path"]), cfg.get("train_subset"))
    checks = split_checksums(split)
    train = TensorSet(*arrays["train"], device)
    val = TensorSet(*arrays["val"], device)
    test = TensorSet(*arrays["test"], device)
    norm = Normalizer(device)
    print(f"[{arm} s{seed}] regime={regime} score={score} phi={phi} epochs={epochs} "
          f"n_train={train.n} n_val={val.n} n_test={test.n} split_sha={ {k: v[:12] for k, v in checks.items()} }",
          flush=True)

    # model init depends on the run seed only (pairing across arms)
    torch.manual_seed(seed)
    model = MultiExitResNet18(100)
    frozen_sum_before = None
    if regime == "frozen":
        bpath = resolve(cfg["backbone_ckpt"])
        if not bpath.exists():
            print(f"FATAL: backbone checkpoint {bpath} not found; F0_backbone seed {seed} must finish first",
                  file=sys.stderr)
            return 2
        sd = torch.load(bpath, map_location="cpu")
        model.load_state_dict(sd["model"])
        reinit_exit_heads(model, seed)
        freeze_backbone(model)
    model = model.to(device).to(memory_format=torch.channels_last)
    if regime == "frozen":
        frozen_sum_before = frozen_checksum(model)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=float(cfg["lr"]), momentum=float(cfg["momentum"]), nesterov=bool(cfg["nesterov"]),
                          weight_decay=float(cfg["weight_decay"]))
    steps_per_epoch = len(batch_slices(train.n, bs))
    total_steps = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1.0 + math.cos(math.pi * min(s, total_steps) / total_steps)))
    tracker = FrontierTracker(train.n, device=device)

    history, start_epoch, elapsed_prev = [], 0, 0.0
    ckpt_path = out / "ckpt.pt"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        tracker.load_state_dict(ck["tracker"])
        history, start_epoch, elapsed_prev = ck["history"], ck["epoch"], ck["elapsed"]
        print(f"[resume] from epoch {start_epoch}", flush=True)

    t_run = time.time()
    pdir = out / "p_dumps"
    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        set_train_mode(model, regime)
        ce_sum = torch.zeros(4, device=device)
        correct = torch.zeros(4, device=device)
        diag_sum = torch.zeros(4, 4, device=device)
        unseen = torch.zeros((), dtype=torch.long, device=device)
        nb = 0
        for idx, x, y in train_batches(train, seed, epoch, bs, norm):
            st = train_step(model, opt, sched, x, y, idx, tracker, score, phi, epoch, regime)
            ce_sum += st["ce_sum"]
            correct += st["correct"]
            diag_sum += st["diag"]
            unseen += st["n_unseen"]
            nb += 1
        ce = (ce_sum / train.n).tolist()
        if not all(math.isfinite(v) for v in ce):
            print(f"FATAL: non-finite training loss at epoch {epoch}: {ce}", file=sys.stderr)
            return 3
        n_unseen = int(unseen.item())
        if n_unseen and epoch > 0:
            print(f"WARNING: {n_unseen} unseen samples got raw weight 1 in epoch {epoch}", flush=True)
        diag = (diag_sum / nb).tolist()  # rows: mean, std, max/mean, ess ; cols: exits
        val_acc = eval_accuracy(model, val, norm)
        atomic_write_bytes(pdir / f"p_epoch{epoch:02d}.npy", npy_bytes(tracker.p.cpu().numpy().astype(np.float16)))
        rec = {
            "epoch": epoch, "lr_end": sched.get_last_lr()[0], "train_ce": ce,
            "train_acc": (correct / train.n).tolist(), "val_acc": val_acc,
            "w_mean": diag[0], "w_std": diag[1], "w_max_over_mean": diag[2], "w_ess": diag[3],
            "n_unseen": n_unseen, "seconds": time.time() - t0,
        }
        history.append(rec)
        print(json.dumps({"arm": arm, "seed": seed, **{k: (np.round(v, 4).tolist() if isinstance(v, list) else v)
                                                        for k, v in rec.items()}}), flush=True)
        atomic_write_json(out / "metrics.json", {"history": history})
        if (epoch + 1) % ckpt_every == 0 and epoch + 1 < epochs:
            atomic_torch_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                               "tracker": tracker.state_dict(), "history": history, "epoch": epoch + 1,
                               "elapsed": elapsed_prev + time.time() - t_run}, ckpt_path)

    if regime == "frozen":
        after = frozen_checksum(model)
        if after != frozen_sum_before:
            print("FATAL: frozen backbone parameters/buffers changed during F1 training", file=sys.stderr)
            return 4

    atomic_torch_save({"model": model.state_dict(), "arm": arm, "seed": seed}, out / "final.pt")

    # ---- final evaluation on test (once, last-epoch model) ----
    probs, labels = collect_probs(model.eval(), eval_batches(test, 1000, norm))
    macs = mac_table(model)
    ev = evaluate(probs, labels, macs["cumulative_fraction"])
    weighted_epochs = [h for h in history if h["epoch"] >= 1] or history
    mean_ess = [float(np.mean([h["w_ess"][k] for h in weighted_epochs])) if k in loss_exits else None for k in range(4)]
    mean_maxmean = [float(np.mean([h["w_max_over_mean"][k] for h in weighted_epochs])) if k in loss_exits else None
                    for k in range(4)]
    ev.update({
        "arm": arm, "seed": seed, "regime": regime, "score": score, "phi": phi, "epochs": epochs,
        "n_train": train.n, "final_val_acc_per_exit": history[-1]["val_acc"],
        "mean_weight_ess_per_exit": mean_ess, "mean_weight_max_over_mean_per_exit": mean_maxmean,
        "wall_minutes": (elapsed_prev + time.time() - t_run) / 60.0,
        "mac_table": macs, "split_sha256": checks, "code_commit": pushed_commit(REPO_ROOT),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "accuracy_units": "fraction in [0,1]", "config": cfg, "history": history,
        "frozen_checksum_ok": True if regime == "frozen" else None,  # mismatch aborts above
    })
    atomic_write_json(out / "eval.json", ev)  # done marker, written last
    if ckpt_path.exists():
        ckpt_path.unlink()
    print(f"[done] {arm} s{seed} test_acc={np.round(ev['test_acc_per_exit'], 4).tolist()} auc={ev['auc']:.4f} "
          f"wall={ev['wall_minutes']:.1f}min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
