"""One run: (task, arm, seed) -> checkpoints, train_log.jsonl, final.pt, then the final evaluation (eval.json).

    python -m cluerobo.train --config <merged run config .yaml>

Skips itself if <out_dir>/eval.json exists. Resumes from <out_dir>/ckpt.pt (preemption-safe). If final.pt exists
but eval.json does not, goes straight to evaluation.

Budget: identical *samples* (hence gradient steps) for every arm of a task:
    total_samples = robomimic_epochs[task] * 100 steps * 100 batch   (robomimic's BC low-dim recipe)
    epochs = ceil(total_samples / N_train), each epoch = N_train draws = ceil(N_train / batch) steps.
"""
import argparse
import contextlib
import hashlib
import json
import math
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

from .data import DemoData, env_meta
from .depth import exit_depth, refresh_pass
from .model import EarlyExitPolicy, analytic_macs, count_params, fvcore_flops
from .samplers import EpochSampler

PKG = pathlib.Path(__file__).resolve().parent


# ---------------------------------------------------------------- utils
def code_sha1():
    h = hashlib.sha1()
    for p in sorted(PKG.glob("*.py")):
        h.update(p.name.encode()); h.update(p.read_bytes())
    return h.hexdigest()[:12]


def versions():
    v = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__}
    for m in ("robosuite", "robomimic", "mujoco", "h5py"):
        try:
            v[m] = __import__(m).__version__
        except Exception:
            v[m] = None
    return v


def run_meta():
    m = {"host": socket.gethostname(), "code_sha1": code_sha1(), **versions(),
         "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    for k in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID"):
        m[k.lower()] = os.environ.get(k)
    try:
        import subprocess
        m["git"] = subprocess.run(["git", "-C", str(PKG), "rev-parse", "--verify", "-q", "HEAD"], capture_output=True,
                                  text=True, timeout=5).stdout.strip() or None
    except Exception:
        m["git"] = None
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
        json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, path)


def device_and_autocast(cfg):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda" and cfg["train"].get("amp", "bf16") == "bf16":
        return dev, lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    return dev, contextlib.nullcontext


def data_path(cfg):
    return str(pathlib.Path(cfg["data_root"]) / cfg["task"] / cfg.get("dataset_type", "mh") / cfg.get(
        "hdf5_name", "low_dim_v15.hdf5"))


def load_data(cfg, dev):
    p = data_path(cfg)
    kw = dict(obs_keys=cfg["obs_keys"], T_obs=cfg["T_obs"], H=cfg["H"], max_demos=cfg.get("max_demos"))
    tr = DemoData(p, split="train", **kw)
    va = DemoData(p, split="valid", stats=tr.stats, **kw)
    return tr.to(dev), va.to(dev)


def make_model(cfg, obs_dim, act_dim):
    m = cfg["model"]
    return EarlyExitPolicy(obs_dim, act_dim, cfg["T_obs"], cfg["H"], m["d"], m["n_blocks"], m["heads"],
                           m["mlp_ratio"], m["dropout"])


def budget(cfg, N):
    t = cfg["train"]
    total = t["robomimic_epochs"][cfg["task"]] * t["robomimic_samples_per_epoch"] * t.get("budget_scale", 1.0)
    epochs = max(1, math.ceil(total / N))
    steps_per_epoch = math.ceil(N / t["batch_size"])
    return epochs, steps_per_epoch


def make_opt(cfg, model, total_steps):
    t = cfg["train"]
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    w = min(t["warmup_steps"], max(1, total_steps // 10))

    def lr_lambda(s):
        if s < w:
            return (s + 1) / w
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (s - w) / max(1, total_steps - w))))
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


def train_step(model, opt, sched, obs, act, autocast, grad_clip=None):
    with autocast():
        preds = model(obs)
    preds = [p.float() for p in preds]
    l1 = [F.l1_loss(p, act) for p in preds]
    loss = sum(l1)                                        # w_k = 1 for every exit
    opt.zero_grad(set_to_none=True)
    loss.backward()
    if grad_clip:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    opt.step()
    sched.step()
    with torch.no_grad():
        mse = [F.mse_loss(p, act).item() for p in preds]
    return preds, [x.item() for x in l1], mse


@torch.no_grad()
def val_losses(model, data, autocast, bs=4096):
    was = model.training
    model.eval()
    K = model.K
    l1, mse, n = np.zeros(K), np.zeros(K), 0
    for s in range(0, data.N, bs):
        obs, act = data.batch(torch.arange(s, min(s + bs, data.N)))
        with autocast():
            preds = model(obs)
        b = len(obs)
        l1 += np.array([F.l1_loss(p.float(), act).item() for p in preds]) * b
        mse += np.array([F.mse_loss(p.float(), act).item() for p in preds]) * b
        n += b
    model.train(was)
    return (l1 / n).tolist(), (mse / n).tolist()


def hist(depth, K):
    return torch.bincount(depth.long().cpu(), minlength=K + 1)[1:].tolist()


# ---------------------------------------------------------------- main run
def run(cfg):
    out = pathlib.Path(cfg["out_dir"])
    if (out / "eval.json").exists():
        print(f"[skip] {out}/eval.json exists", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    write_json(cfg, out / "config.json")
    seed_all(cfg["seed"])
    dev, autocast = device_and_autocast(cfg)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    tr, va = load_data(cfg, dev)
    K = cfg["model"]["n_blocks"]
    model = make_model(cfg, tr.obs_dim, tr.act_dim).to(dev)
    epochs, spe = budget(cfg, tr.N)
    total_steps = epochs * spe
    tau = cfg["depth"]["tau_train"]

    meta = run_meta()
    meta.update(N_train=tr.N, N_valid=va.N, n_demos_train=len(tr.demos), obs_dim=tr.obs_dim, epochs=epochs,
                steps_per_epoch=spe, total_steps=total_steps, params=count_params(model),
                params_blocks=sum(count_params(b) for b in model.blocks),
                macs_per_exit=analytic_macs(model, tr.obs_dim, tr.act_dim))
    try:
        meta["fvcore_flops_per_exit"] = fvcore_flops(model, tr.obs_dim, dev)
    except Exception as e:                                 # fvcore tracing is best-effort
        meta["fvcore_flops_per_exit"] = f"failed: {e!r}"
    write_json(meta, out / "meta.json")
    print(json.dumps(meta), flush=True)

    if not (out / "final.pt").exists():
        train(cfg, model, tr, va, dev, autocast, epochs, spe, total_steps, tau, K, out)
    from .evaluate import final_eval
    final_eval(cfg, out, model=None, dev=dev)


def train(cfg, model, tr, va, dev, autocast, epochs, spe, total_steps, tau, K, out):
    t = cfg["train"]
    s = cfg["sampler"]
    opt, sched = make_opt(cfg, model, total_steps)
    order = None
    if s["kind"] == "fixed_e2h":
        from .scoring import e2h_scores
        scores = e2h_scores(cfg, tr, dev, autocast)
        order = np.argsort(scores, kind="stable")          # easy (low teacher loss) first
    sampler = EpochSampler(s["kind"], tr.N, epochs, cfg["seed"], t["batch_size"], floor=s.get("floor", 0.5),
                           warmup_frac=s.get("warmup_frac", 0.1), eps=s.get("eps", 1e-3), K=K, order=order,
                           lambda0=cfg["e2h"]["lambda0"], grow_frac=cfg["e2h"]["grow_frac"])
    depth = torch.full((tr.N,), K, dtype=torch.long)        # live depth (on-the-fly + refreshes)
    depth_epoch = torch.full((tr.N,), -1, dtype=torch.long)  # epoch each entry was last written
    # `moved` = |live depth - depth at the previous refresh|. At each refresh r: depth_prev_refresh <- fresh depth
    # of refresh r-1 (or of r itself at the first refresh, so moved starts at 0), last_refresh <- fresh depth of r.
    depth_prev_refresh = depth.clone()
    last_refresh = None
    start_epoch, periodic = 0, []

    ck = out / "ckpt.pt"
    if ck.exists():
        st = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        sampler.load_state_dict(st["sampler"]); torch.set_rng_state(st["torch_rng"])
        if dev.type == "cuda" and st.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(st["cuda_rng"])
        depth, depth_epoch, depth_prev_refresh = st["depth"], st["depth_epoch"], st["depth_prev_refresh"]
        last_refresh = st["last_refresh"]
        start_epoch, periodic = st["epoch"] + 1, st["periodic"]
        print(f"[resume] from epoch {start_epoch}", flush=True)
        # drop log lines past the checkpoint so the log has no duplicates
        if (out / "train_log.jsonl").exists():
            keep = [l for l in open(out / "train_log.jsonl") if json.loads(l)["epoch"] < start_epoch]
            open(out / "train_log.jsonl", "w").writelines(keep)

    ev = cfg["eval"]
    eval_epochs = sorted({min(epochs, max(1, round(epochs * f * ev["periodic_every_frac"])))
                          for f in range(1, int(round(1 / ev["periodic_every_frac"])) + 1)}) \
        if ev.get("periodic_rollouts", 0) > 0 else []
    # refresh_every_frac (if set) makes the refresh schedule a fraction of the run, so it survives budget changes
    rf = cfg["depth"].get("refresh_every_frac")
    refresh_every = max(1, round(epochs * rf)) if rf else cfg["depth"]["refresh_every"]
    warm = sampler.warmup_epochs
    pool = None
    if eval_epochs and any(e > start_epoch for e in eval_epochs):
        from .rollout import EnvPool
        pool = EnvPool(env_meta(data_path(cfg)), cfg["obs_keys"], ev["n_envs"])
    log_f = open(out / "train_log.jsonl", "a")
    t_train = 0.0
    model.train()
    try:
        for epoch in range(start_epoch, epochs):
            t0 = time.time()
            idx_all, diag = sampler.indices(epoch, depth, depth_prev_refresh)
            sums = {"l1": np.zeros(K), "mse": np.zeros(K)}
            nb = 0
            for b in range(spe):
                idx = idx_all[b * t["batch_size"]:(b + 1) * t["batch_size"]]
                if len(idx) == 0:
                    break
                obs, act = tr.batch(idx)
                preds, l1, mse = train_step(model, opt, sched, obs, act, autocast, t.get("grad_clip"))
                with torch.no_grad():                          # free difficulty signal from this forward pass
                    depth[idx] = exit_depth([p.detach() for p in preds], tau).cpu()
                    depth_epoch[idx] = epoch
                sums["l1"] += l1; sums["mse"] += mse; nb += 1
            if dev.type == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - t0
            t_train += dt
            rec = {"epoch": epoch, "step": (epoch + 1) * spe, "lr": sched.get_last_lr()[0], "time_s": dt,
                   "train_l1": (sums["l1"] / nb).tolist(), "train_mse": (sums["mse"] / nb).tolist(),
                   "depth_hist": hist(depth, K), "mean_depth": depth.float().mean().item(),
                   "depth_age_mean": float((epoch - depth_epoch).float().mean()),
                   "depth_age_p90": float(torch.quantile((epoch - depth_epoch).float(), 0.9)),
                   "depth_never_seen": int((depth_epoch < 0).sum()),
                   "sampled_near_gripper_share": tr.near_share(idx_all),
                   "sampled_worse_share": tr.worse_share(idx_all),
                   "unique_frac": float(len(torch.unique(idx_all)) / tr.N), **diag}
            # full refresh every `refresh_every` epochs and at the end of the adaptive warm-up
            if (epoch + 1) % refresh_every == 0 or (warm > 0 and epoch + 1 == warm) or epoch + 1 == epochs:
                t1 = time.time()
                r = refresh_pass(model, tr, tau, autocast=autocast)
                depth_prev_refresh = (last_refresh if last_refresh is not None else r["depth"]).clone()
                last_refresh = r["depth"].clone()
                depth = r["depth"].clone()
                depth_epoch[:] = epoch
                rec.update(refresh=True, refresh_depth_hist=hist(depth, K), refresh_time_s=time.time() - t1,
                           refresh_per_exit_l1=r["per_exit_l1"],
                           refresh_moved_mean=float((depth - depth_prev_refresh).abs().float().mean()))
            if (epoch + 1) % t["val_every_epochs"] == 0 or epoch + 1 == epochs:
                rec["val_l1"], rec["val_mse"] = val_losses(model, va, autocast)
            if epoch + 1 in eval_epochs:
                from .rollout import Policy, run_rollouts
                pr = run_rollouts(pool, Policy(model, tr.stats, dev, ("tau", 0.0)), ev["periodic_rollouts"],
                                  ev["horizon"][cfg["task"]], cfg["n_act"], cfg["T_obs"], ev["seed_base"] + 50_000)
                model.train()
                periodic.append({"epoch": epoch, "step": (epoch + 1) * spe, "success_rate": pr["success_rate"],
                                 "mean_blocks": pr["mean_blocks"], "seconds": pr["seconds"]})
                rec["periodic_success"] = pr["success_rate"]
                rec["periodic_eval_s"] = pr["seconds"]
            log_f.write(json.dumps(rec) + "\n"); log_f.flush()
            short = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()
                     if k in ("epoch", "time_s", "mean_depth", "ess_frac", "sampled_near_gripper_share",
                              "periodic_success", "refresh_time_s")}
            short["l1"] = [round(x, 4) for x in rec["train_l1"]]
            if "val_l1" in rec:
                short["val_l1"] = [round(x, 4) for x in rec["val_l1"]]
            print(json.dumps(short), flush=True)
            if (epoch + 1) % t["ckpt_every_epochs"] == 0 or epoch + 1 == epochs:
                atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                             "sampler": sampler.state_dict(), "torch_rng": torch.get_rng_state(),
                             "cuda_rng": torch.cuda.get_rng_state() if dev.type == "cuda" else None,
                             "depth": depth, "depth_epoch": depth_epoch, "depth_prev_refresh": depth_prev_refresh,
                             "last_refresh": last_refresh, "epoch": epoch, "periodic": periodic}, ck)
    finally:
        log_f.close()
        if pool is not None:
            pool.close()
    torch.save({"depth": depth, "depth_epoch": depth_epoch}, out / "depth_final.pt")
    write_json(periodic, out / "periodic_eval.json")
    atomic_save({"model": model.state_dict(), "stats": tr.stats, "obs_dim": tr.obs_dim, "act_dim": tr.act_dim,
                 "train_time_s": t_train}, out / "final.pt")
    if ck.exists() and not cfg.get("keep_ckpt", False):
        ck.unlink()


def load_cfg(path):
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    run(load_cfg(a.config))


if __name__ == "__main__":
    main()
