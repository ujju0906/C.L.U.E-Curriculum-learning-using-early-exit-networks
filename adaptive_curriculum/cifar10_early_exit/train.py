"""Train one run from a config: multi-exit CE, EMA exit-depth tracking, adaptive sampler, resumable checkpoints.

    python -m cifar10_early_exit.train --config configs/generated/<sweep>/<run>.yaml

Skips itself if <out_dir>/eval.json exists; resumes from <out_dir>/ckpt.pt if present (preemption-safe).
"""
import argparse
import contextlib
import hashlib
import json
import os
import pathlib
import platform
import random
import socket
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from . import data as D
from .eval import collect_probs, evaluate, per_exit_accuracy
from .model import MultiExitResNet18, cumulative_flops, exit_depth

ROOT = pathlib.Path(__file__).resolve().parent


def code_sha1():
    h = hashlib.sha1()
    for p in sorted(ROOT.glob("*.py")):
        h.update(p.name.encode()); h.update(p.read_bytes())
    return h.hexdigest()[:12]


def meta():
    m = {"host": socket.gethostname(), "python": platform.python_version(), "torch": torch.__version__,
         "code_sha1": code_sha1(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
         "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
         "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
         "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    try:
        import torchvision
        m["torchvision"] = torchvision.__version__
    except Exception:
        pass
    return m


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def atomic_save(obj, path):
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_json(obj, path):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def run(cfg):
    out = pathlib.Path(cfg["out_dir"])
    if (out / "eval.json").exists():
        print(f"[skip] {out}/eval.json exists"); return
    out.mkdir(parents=True, exist_ok=True)
    write_json(cfg, out / "config.json")

    seed_all(cfg["seed"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    else:
        autocast = contextlib.nullcontext

    gen = torch.Generator().manual_seed(cfg["seed"])
    train_loader, val_loader, test_loader, sampler, N, num_classes, refresh_loader = D.make_loaders(cfg, gen)
    mon_loader, mon_name = (val_loader, "val") if val_loader is not None else (test_loader, "test")
    K = MultiExitResNet18.K
    model = MultiExitResNet18(num_classes=num_classes, exit_emb=cfg["model"]["exit_emb"]).to(dev)
    if dev.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    cum_macs = cumulative_flops(model, dev)
    # plain backbone (no intermediate heads) = total minus the three exit heads' MACs
    plain_macs = cum_macs[3] - _heads_macs(model, dev)

    t = cfg["train"]
    opt = torch.optim.SGD(model.parameters(), lr=t["lr"], momentum=t["momentum"], nesterov=t["nesterov"],
                          weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"])
    s = cfg["sampler"]
    weighted = s["kind"] in ("adaptive", "systematic")
    refresh = s.get("depth_source", "train") == "refresh"
    depth = torch.full((N,), float(K))
    prev_depth = depth.clone()
    history, start_epoch = [], 0

    ck = out / "ckpt.pt"
    if ck.exists():
        st = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        depth, prev_depth, history, start_epoch = st["depth"], st["prev_depth"], st["history"], st["epoch"] + 1
        gen.set_state(st["gen"]); torch.set_rng_state(st["torch_rng"])
        print(f"[resume] from epoch {start_epoch}")

    m = meta(); m["N_train"] = N; m["cum_macs"] = cum_macs; m["plain_macs"] = plain_macs
    write_json(m, out / "meta.json")
    print(json.dumps(m))

    for epoch in range(start_epoch, t["epochs"]):
        t0 = time.time()
        # ---- sampler update at the epoch boundary ----
        if weighted:
            if epoch == 0:
                w = torch.full((N,), 1.0 / N, dtype=torch.double)
            else:
                w = D.adaptive_weights(depth.double(), prev_depth.double(), K, s["uniform_frac"], s["beta"], s["eps"],
                                       s.get("frontier", "absolute"))
                if s.get("permute_weights", False):
                    # v3 control: same weight distribution (same repeat structure), assigned to random samples
                    w = w[torch.randperm(N, generator=gen)]
            sampler.set_weights(w)
            diag = D.weight_diagnostics(w)
        else:
            diag = {"weight_entropy_norm": 1.0, "ess_frac": 1.0, "w_max_over_uniform": 1.0, "w_min_over_uniform": 1.0}
        prev_depth = depth.clone()

        # ---- train one epoch ----
        model.train()
        seen = torch.zeros(N, dtype=torch.int32)
        loss_sum = torch.zeros(K); correct = torch.zeros(K); count = 0
        for idx, x, y in train_loader:
            x = x.to(dev, non_blocking=True); y = y.to(dev, non_blocking=True)
            if dev.type == "cuda":
                x = x.to(memory_format=torch.channels_last)
            with autocast():
                logits = model(x)
                losses = [F.cross_entropy(l.float(), y) for l in logits]
                loss = sum(losses)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if not refresh:
                # v1/v2 depth proxy from the already-computed logits (no extra passes). One EMA step per *draw*,
                # and samples not drawn keep a stale depth.
                d_new = exit_depth([l.detach() for l in logits], s["depth_mode"], s["conf_thresh"], y).cpu()
                depth[idx] = s["ema_alpha"] * d_new + (1 - s["ema_alpha"]) * depth[idx]
            seen[idx] += 1
            b = y.numel(); count += b
            loss_sum += torch.tensor([l.item() for l in losses]) * b
            correct += torch.tensor([(l.argmax(-1) == y).sum().item() for l in logits], dtype=torch.float)
        sched.step()
        time_train = time.time() - t0
        clean = {}
        if refresh:
            # v3: one clean eval-mode pass over all training images; one EMA step per sample per epoch
            t1 = time.time()
            d_new, clean_acc = refresh_depth(model, refresh_loader, dev, autocast, s, N)
            depth = s["ema_alpha"] * d_new + (1 - s["ema_alpha"]) * depth
            clean = {"clean_train_acc": clean_acc, "refresh_time_s": time.time() - t1,
                     "frac_fresh_depth_4": (d_new == K).float().mean().item()}

        rec = {"epoch": epoch, "lr": opt.param_groups[0]["lr"], "time_s": time_train, **clean,
               "train_loss": (loss_sum / count).tolist(), "train_acc": (correct / count).tolist(),
               "mean_depth": depth.mean().item(),
               "depth_hist": torch.histc(depth, bins=K, min=1, max=K).tolist(),
               "frac_depth_lt_1_5": (depth < 1.5).float().mean().item(),
               "frac_depth_ge_3_5": (depth >= 3.5).float().mean().item(),
               "mean_abs_moved": (depth - prev_depth).abs().mean().item(),
               "unique_frac": (seen > 0).float().mean().item(), "max_repeats": int(seen.max()), **diag}
        if (epoch + 1) % cfg["eval_every"] == 0 or epoch + 1 == t["epochs"]:
            probs, labels = collect_probs(model, mon_loader, dev, autocast)
            rec[f"{mon_name}_per_exit_acc"] = per_exit_accuracy(probs, labels)
        history.append(rec)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()
                          if k != "depth_hist"}), flush=True)
        with open(out / "history.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in history)
        if (epoch + 1) % cfg["ckpt_every"] == 0 or epoch + 1 == t["epochs"]:
            atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                         "depth": depth, "prev_depth": prev_depth, "history": history, "epoch": epoch,
                         "gen": gen.get_state(), "torch_rng": torch.get_rng_state()}, ck)

    # ---- final evaluation ----
    res = evaluate(model, test_loader, dev, autocast, cum_macs, plain_macs)
    if val_loader is not None:
        res["val"] = evaluate(model, val_loader, dev, autocast, cum_macs, plain_macs)
    res["run"] = cfg["name"]; res["arm"] = cfg["arm"]; res["seed"] = cfg["seed"]
    res["train_time_s"] = sum(r["time_s"] for r in history)
    torch.save({"model": model.state_dict()}, out / "final.pt")
    torch.save({"depth": depth}, out / "depth.pt")
    write_json(res, out / "eval.json")                       # written last: marks the run done
    if ck.exists() and not cfg.get("keep_ckpt", False):
        ck.unlink()
    print(f"[done] per-exit acc {res['per_exit_acc']}")


@torch.no_grad()
def refresh_depth(model, loader, dev, autocast, s, N):
    """Fresh depth for every training image (eval mode, test transform) + clean per-exit train accuracy."""
    model.eval()
    d_new = torch.empty(N)
    correct, count = None, 0
    for idx, x, y in loader:
        x = x.to(dev, non_blocking=True); y = y.to(dev, non_blocking=True)
        if dev.type == "cuda":
            x = x.to(memory_format=torch.channels_last)
        with autocast():
            logits = [l.float() for l in model(x)]
        d_new[idx] = exit_depth(logits, s["depth_mode"], s["conf_thresh"], y).cpu()
        c = torch.tensor([(l.argmax(-1) == y).sum().item() for l in logits], dtype=torch.float)
        correct = c if correct is None else correct + c
        count += y.numel()
    model.train()
    return d_new, (correct / count).tolist()


def _heads_macs(model, dev):
    """MACs of the three intermediate exit heads (to get the plain single-exit backbone cost)."""
    total = 0

    def hook(m, i, o):
        nonlocal total
        if isinstance(m, torch.nn.Conv2d):
            total += o.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
        else:
            total += m.in_features * m.out_features

    hs = [m.register_forward_hook(hook) for h in model.exits for m in h.modules()
          if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))]
    was = model.training; model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, 32, 32, device=dev))
    model.train(was)
    for h in hs:
        h.remove()
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    with open(a.config) as f:
        run(yaml.safe_load(f))


if __name__ == "__main__":
    main()
