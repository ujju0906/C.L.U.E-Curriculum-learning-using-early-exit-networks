"""Phase 4: joint training of backbone + stop gates from scratch (GPU).

    python -m clue_v3.training.train_joint --config configs/generated/clue_v3_<sweep>/<run>.yaml

J = alpha * sum_k CE_k  +  beta * mean_i w_i(t) * sum_k p[i,k] * (CE[i,k] + lambda(t) * C[k])
- The alpha term is the unweighted v2 objective (sum over the 4 exits, as in v2/R0 = mean_k with alpha 4); it trains
  every exit regardless of routing (anti-starvation) and is identical in every arm.
- The beta term is the exact expected routing cost; its CE gradient reaches the backbone weighted by p, its p gradient
  reaches only the gates (gate inputs are detached: confidence / entropy / margin of exits <= k).
- w_i(t): curriculum weights on the beta term only (uniform | decision | ...), from FIXED scores computed on the
  45k training split with the v2 shuffled backbone of the same seed (training-side outputs; in-sample, documented).
- lambda(t): constant | warmup | step (clue_v3.training.objectives.cost_schedule).
Data / recipe identical to v2 R0: 45k/5k split (split_seed 0), crop+flip, SGD 0.1 nesterov, wd 5e-4, cosine, bs 128,
bf16 autocast. Gates: AdamW. Validation only (the test set is never loaded). Resumable; skips if eval.json exists.
"""
import argparse
import contextlib
import json
import os
import pathlib
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from cifar10_early_exit import data as D
from cifar10_early_exit.model import MultiExitResNet18, cumulative_flops
from cifar10_early_exit.train import _heads_macs, seed_all
from clue_v3.analysis.oracle import oracle_budget_frontier
from clue_v3.common import meta, write_json
from clue_v3.evaluation import routing as R
from clue_v3.models.halting import GateSet, HaltingResNet, stop_probs
from clue_v3.training import curriculum as CU
from clue_v3.training.objectives import cost_schedule
from clue_v3.training.train_gate import routing_diag


def atomic_save(obj, path):
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def loaders(cfg):
    d = cfg["data"]
    name = d["dataset"]
    n_total = len(D.IndexedCIFAR10(d["root"], True, None, name=name))
    tr_idx, va_idx = D.split_indices(n_total, d["val_size"], d["split_seed"])
    tr = D.IndexedCIFAR10(d["root"], True, D.transforms_for(True, name), d.get("train_subset"), name, tr_idx)
    va = D.IndexedCIFAR10(d["root"], True, D.transforms_for(False, name), d.get("val_subset"), name, va_idx)
    nw = d["num_workers"]
    common = dict(num_workers=nw, pin_memory=torch.cuda.is_available(), persistent_workers=nw > 0)
    g = torch.Generator().manual_seed(cfg["seed"])
    tl = torch.utils.data.DataLoader(tr, batch_size=cfg["train"]["batch_size"], shuffle=True, generator=g,
                                     drop_last=False, **common)
    vl = torch.utils.data.DataLoader(va, batch_size=d.get("eval_batch_size", 500), shuffle=False, **common)
    return tl, vl, tr, va, D.STATS[name][2]


@torch.no_grad()
def collect(net, loader, dev, autocast):
    net.eval()
    L, H, Y = [], [], []
    for _, x, y in loader:
        x = x.to(dev, non_blocking=True)
        if dev.type == "cuda":
            x = x.to(memory_format=torch.channels_last)
        with autocast():
            logits, sl = net(x)
        L.append(torch.stack([l.float() for l in logits], 1).cpu()); H.append(torch.sigmoid(sl.float()).cpu()); Y.append(y)
    net.train()
    return torch.cat(L).numpy(), torch.cat(H).numpy(), torch.cat(Y).numpy()


def curriculum_scores(cfg, tr_ds, C):
    cu = cfg["curriculum"]
    if cu["kind"] == "uniform":
        return None, {}
    z = np.load(pathlib.Path(cu["score_cache"]) / "train.npz")
    ids = np.asarray(tr_ds.indices)
    assert np.array_equal(z["sample_id"][: len(ids)], ids), "score cache / training split mismatch"
    corr, ce = z["correct"][: len(ids)], z["ce"][: len(ids)]
    return CU.make_scores(cu["kind"], corr, C, cu["lam_ref"], ce, cfg["seed"])


def run(cfg):
    out = pathlib.Path(cfg["out_dir"])
    if (out / "eval.json").exists():
        print(f"[skip] {out}/eval.json exists"); return
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    seed_all(cfg["seed"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16)  # noqa: E731
    else:
        autocast = contextlib.nullcontext
    tl, vl, tr_ds, va_ds, nc = loaders(cfg)
    backbone = MultiExitResNet18(num_classes=nc, exit_emb=128).to(dev)
    cum = cumulative_flops(backbone, dev)
    plain = cum[3] - _heads_macs(backbone, dev)
    C = np.asarray(cum, float) / plain
    Ct = torch.tensor(C, dtype=torch.float32, device=dev)
    gc = cfg["gate"]
    gates = GateSet((128, 128, 128), gc["hidden"], gc["use_feats"], gc.get("history", False)).to(dev)
    net = HaltingResNet(backbone, gates, detach_gate_inputs=True)
    if dev.type == "cuda":
        net = net.to(memory_format=torch.channels_last)
    t = cfg["train"]
    opt = torch.optim.SGD(backbone.parameters(), lr=t["lr"], momentum=t["momentum"], nesterov=t["nesterov"],
                          weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"])
    gopt = torch.optim.AdamW(gates.parameters(), lr=gc["lr"], weight_decay=gc["wd"])
    r, cdiag = curriculum_scores(cfg, tr_ds, C)
    cu, lc = cfg["curriculum"], cfg["loss"]
    E, steps_per_epoch = t["epochs"], len(tl)
    total = E * steps_per_epoch
    history, start = [], 0
    ck = out / "ckpt.pt"
    if ck.exists():
        st = torch.load(ck, map_location="cpu", weights_only=False)
        net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        gopt.load_state_dict(st["gopt"]); history, start = st["history"], st["epoch"] + 1
        torch.set_rng_state(st["torch_rng"]); tl.generator.set_state(st["gen"])
        print(f"[resume] from epoch {start}")
    m = {**meta(), "cum_macs": cum, "plain_macs": plain, "gate_macs": gates.macs(),
         "gate_macs_frac_of_plain": gates.macs() / plain, "curriculum_diag": cdiag, "n_train": len(tr_ds),
         "n_val": len(va_ds)}
    write_json(m, out / "metadata.json")
    full_target = cfg["target"]["acc"]
    t_start = time.time()
    for ep in range(start, E):
        t0 = time.time()
        w_np = CU.curriculum_weights(r, ep / E, cu.get("floor", 0.5), cu.get("ramp_end", 0.5))
        w_all = None if w_np is None else torch.as_tensor(w_np, dtype=torch.float32, device=dev)
        sums = np.zeros(4)
        for b, (idx, x, y) in enumerate(tl):
            step = ep * steps_per_epoch + b
            lam = cost_schedule(step / total, lc["lam_max"], lc["schedule"])
            x = x.to(dev, non_blocking=True); y = y.to(dev, non_blocking=True)
            if dev.type == "cuda":
                x = x.to(memory_format=torch.channels_last)
            with autocast():
                logits, sl = net(x)
            ce = torch.stack([F.cross_entropy(l.float(), y, reduction="none") for l in logits], 1)   # (B,4)
            p = stop_probs(torch.sigmoid(sl.float()))
            aux = ce.mean(0).sum()
            per = (p * (ce + lam * Ct[None])).sum(-1)
            route = per.mean() if w_all is None else (w_all[idx.to(dev)] * per).mean()
            loss = lc["alpha"] * aux + lc["beta"] * route
            opt.zero_grad(set_to_none=True); gopt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); gopt.step()
            sums += np.array([loss.item(), aux.item(), route.item(), 1.0])
        sched.step()
        tt = time.time() - t0
        L, H, Y = collect(net, vl, dev, autocast)
        corr = L.argmax(-1) == Y[:, None]
        diag = routing_diag(H, corr, C)
        pV = stop_probs(torch.from_numpy(H)).numpy()
        rec = {"epoch": ep, "lr": opt.param_groups[0]["lr"], "lam": cost_schedule((ep + 1) / E, lc["lam_max"], lc["schedule"]),
               "time_s": tt, "loss": sums[0] / sums[3], "aux_ce_sum": sums[1] / sums[3], "route": sums[2] / sums[3],
               "weight_ess": CU.ess_frac(w_np), "val_per_exit_acc": corr.mean(0).tolist(),
               "val_expected_exit_dist": pV.mean(0).tolist(), "val_tau05": diag,
               "collapse_now": bool(diag["exit_frac"][0] > 0.9 and diag["acc"] < corr[:, 3].mean() - 0.05)}
        history.append(rec)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if k != "val_tau05"}),
              flush=True)
        with open(out / "metrics.jsonl", "w") as f:
            f.writelines(json.dumps(x) + "\n" for x in history)
        if (ep + 1) % cfg["ckpt_every"] == 0 or ep + 1 == E:
            atomic_save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                         "gopt": gopt.state_dict(), "history": history, "epoch": ep,
                         "torch_rng": torch.get_rng_state(), "gen": tl.generator.get_state()}, ck)
    # ---- final evaluation on validation ----
    L, H, Y = collect(net, vl, dev, autocast)
    corr = L.argmax(-1) == Y[:, None]
    lt = torch.from_numpy(L).double()
    conf = lt.softmax(-1).amax(-1).float().numpy()
    np.savez(out / "val_predictions.npz", sample_id=np.asarray(va_ds.indices), label=Y, logits=L.astype(np.float16),
             h=H.astype(np.float32))
    ev = {"run": cfg["name"], "arm": cfg["arm"], "seed": cfg["seed"], "backbone_seed": cfg["seed"], "gate_seed": 0,
          "lam_max": lc["lam_max"], "schedule": lc["schedule"], "curriculum": cu["kind"],
          "val_per_exit_acc": corr.mean(0).tolist(), "full_depth_acc_V": float(corr[:, 3].mean()), "target_V": full_target,
          "gate": R.frontier_summary(H, corr, C, full_target), "gate_tau05": routing_diag(H, corr, C),
          "baseline_conf": R.frontier_summary(conf, corr, C, full_target),
          "C_norm": C.tolist(), "gate_macs_frac_of_plain": gates.macs() / plain,
          "collapse_evals": sum(h["collapse_now"] for h in history),
          "collapse_operational": any(all(history[j]["collapse_now"] for j in range(i, i + 3))
                                      for i in range(len(history) - 2)),
          "train_time_s": sum(h["time_s"] for h in history), "wall_s": time.time() - t_start}
    oa, oc = oracle_budget_frontier(corr, C)
    ev["oracle_cost_at_target"] = R.min_cost_at_acc(oa, oc, full_target)[0]
    for k in ("gate", "baseline_conf"):
        ev[k]["area_0.30_1.00"] = R.frontier_area(ev[k]["pareto"], 0.30, 1.00)
    cg, cb = ev["gate"]["cost_at_target"], ev["baseline_conf"]["cost_at_target"]
    if cg is not None and cb is not None:
        ev["rel_saving_vs_conf_pct"] = 100 * (cb - cg) / cb
    torch.save({"net": net.state_dict(), "config": cfg}, out / "checkpoint.pt")
    write_json({"train_time_s": ev["train_time_s"], "wall_s": ev["wall_s"]}, out / "runtime.json")
    write_json(ev, out / "eval.json")
    if ck.exists():
        ck.unlink()
    print(f"[done] {cfg['name']}: val acc {ev['val_per_exit_acc']} gate cost@target {cg} conf {cb}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", required=True)
    a = ap.parse_args()
    for c in a.config:
        run(yaml.safe_load(open(c)))


if __name__ == "__main__":
    main()
