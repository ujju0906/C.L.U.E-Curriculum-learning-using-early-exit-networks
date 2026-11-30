"""Phase 2/3: train stop gates on a FROZEN backbone from cached exit outputs (CPU is enough).

    python -m clue_v3.training.train_gate --config configs/generated/<sweep>/<run>.yaml

Data: the cached 5k validation split of one v2 backbone, split once (fixed seed, same for every arm and seed) into
  G = gate-training half (2.5k)  and  V = selection/report half (2.5k).
The backbone never saw either half, so gate targets are not in-sample (the 45k train outputs are: exits 3-4 at 99%).
This script never opens test.npz. Skips itself if <out_dir>/eval.json exists.
"""
import argparse
import json
import pathlib
import time

import numpy as np
import torch
import yaml

from clue_v3.analysis.oracle import oracle_budget_frontier
from clue_v3.common import meta, write_json
from clue_v3.evaluation import routing as R
from clue_v3.evaluation.metrics import ece
from clue_v3.models.halting import GateSet, stop_probs
from clue_v3.training import curriculum as CU
from clue_v3.training.objectives import cost_schedule, expected_objective, masked_bce, oracle_stop_targets


def gate_split(n, seed=2026):
    perm = np.random.default_rng(seed).permutation(n)
    return np.sort(perm[: n // 2]), np.sort(perm[n // 2:])


def load_cache(cache_dir, split="val"):
    assert split in ("val", "train"), "gate training never reads the test split"
    p = pathlib.Path(cache_dir) / f"{split}.npz"
    z = np.load(p)
    d = {k: z[k] for k in z.files}
    d["C"] = d["cum_macs"].astype(float) / float(d["plain_macs"])
    return d


def tensors(d, idx):
    feats = [torch.from_numpy(d[f"feat{k + 1}"][idx].astype(np.float32)) for k in range(3)]
    stats = torch.from_numpy(np.stack([d["conf"][idx], d["entropy"][idx], d["margin"][idx]], -1)[:, :3].astype(np.float32))
    preds = torch.from_numpy(d["pred"][idx][:, :3].astype(np.int64))
    return feats, stats, preds


@torch.no_grad()
def gate_probs(gates, feats, stats, preds):
    gates.eval()
    h = torch.sigmoid(gates(feats, stats, preds))
    gates.train()
    return h


def routing_diag(h, correct, C, tau=0.5):
    """Behaviour at a fixed threshold: exit distribution, premature stops, rescue recall, collapse indicators."""
    hp = np.concatenate([h, np.ones((len(h), 1))], 1)
    k = R.route_by_conf(hp, [tau] * 3)
    r = R.evaluate_route(k, correct, C)
    N = len(k)
    later_ok = np.stack([correct[:, j + 1:].any(1) for j in range(3)], 1)            # (N,3)
    wrong_here = ~correct[:, :3]
    shallow = k < 3
    prem = shallow & wrong_here[np.arange(N), np.minimum(k, 2)] & later_ok[np.arange(N), np.minimum(k, 2)]
    resc = ~correct[:, 0] & correct[:, 1:].any(1)
    hist = np.asarray(r["exit_hist"], float) / N
    return {"tau": tau, "acc": r["acc"], "cost": r["cost"], "exit_frac": hist.tolist(),
            "exit_entropy": float(-(hist[hist > 0] * np.log(hist[hist > 0])).sum()),
            "premature_stop_rate": float(prem.mean()),
            "rescue_recall": float((k[resc] > 0).mean()) if resc.any() else None,
            "mean_h": h.mean(0).tolist()}


def run(cfg):
    out = pathlib.Path(cfg["out_dir"])
    if (out / "eval.json").exists():
        print(f"[skip] {out}/eval.json exists"); return
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    t0 = time.time()
    seed = cfg["seed"]
    torch.manual_seed(seed); np.random.seed(seed)
    d = load_cache(cfg["backbone"]["cache_dir"])
    C = d["C"]; Ct = torch.tensor(C, dtype=torch.float32)
    G, V = gate_split(len(d["label"]), cfg["split"]["gate_split_seed"])
    corrV = d["correct"][V]
    fV, sV, pV_ = tensors(d, V)
    src = cfg["split"].get("source", "val_half")
    if src == "train":     # ablation: gate trained on the backbone's own (in-sample) 45k training outputs
        dG = load_cache(cfg["backbone"]["cache_dir"], "train")
        G = np.arange(len(dG["label"]))
    else:
        dG = d
    corrG = dG["correct"][G]
    fG, sG, pG = tensors(dG, G)
    g, lc, cu, tr = cfg["gate"], cfg["loss"], cfg["curriculum"], cfg["train"]
    gates = GateSet((128, 128, 128), g["hidden"], g["use_feats"], g.get("history", False))
    opt = torch.optim.AdamW(gates.parameters(), lr=tr["lr"], weight_decay=tr["wd"])
    LG = torch.from_numpy((1.0 - corrG.astype(np.float32)) if lc["L"] == "zero_one" else dG["ce"][G].astype(np.float32))
    lam_max, sched = cfg["lam"]["max"], cfg["lam"]["schedule"]
    lam_ref = cu.get("lam_ref") if cu.get("lam_ref") is not None else lam_max
    r, cdiag = CU.make_scores(cu["kind"], corrG, C, lam_ref, dG["ce"][G], seed)
    if lc["kind"] == "bce":
        tgt, msk, kstar = oracle_stop_targets(corrG, C, lam_max)
    n, bs, E = len(G), tr["batch_size"], tr["epochs"]
    steps_per_epoch = int(np.ceil(n / bs)); total = steps_per_epoch * E
    gen = torch.Generator().manual_seed(seed)
    meta_d = {**meta(), "n_gate_train": int(n), "n_select": int(len(V)), "gate_macs": gates.macs(),
              "gate_macs_per_gate": gates.macs_per_gate(), "curriculum_diag": cdiag,
              "gate_train_source": src, "G_ids_head": dG["sample_id"][G][:5].tolist(), "V_ids_head": d["sample_id"][V][:5].tolist()}
    write_json(meta_d, out / "metadata.json")
    step, log = 0, []
    for ep in range(E):
        w_np = CU.curriculum_weights(r, ep / E, cu.get("floor", 0.5), cu.get("ramp_end", 0.5))
        w_all = CU.to_tensor(w_np)
        perm = torch.randperm(n, generator=gen)
        tot = 0.0
        for b in range(steps_per_epoch):
            ib = perm[b * bs:(b + 1) * bs]
            lam = cost_schedule(step / total, lam_max, sched)
            logits = gates([f[ib] for f in fG], sG[ib], pG[ib])
            w = None if w_all is None else w_all[ib]
            if lc["kind"] == "expected":
                p = stop_probs(torch.sigmoid(logits))
                loss = expected_objective(p, LG[ib], Ct, lam, w)
            else:
                loss = masked_bce(logits, tgt[ib], msk[ib], w)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(ib); step += 1
        hV = gate_probs(gates, fV, sV, pV_).numpy()
        rec = {"epoch": ep, "lam": cost_schedule(step / total, lam_max, sched), "train_loss": tot / n,
               "weight_ess": CU.ess_frac(w_np),
               "weighted_continue_frac": None if w_np is None else
               float((w_np * (corrG[:, 0] == 0) * corrG[:, 1:].any(1)).sum() / w_np.sum()),
               "val": routing_diag(hV, corrV, C)}
        log.append(rec)
    with open(out / "metrics.jsonl", "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in log)
    torch.save({"gates": gates.state_dict(), "config": cfg}, out / "checkpoint.pt")
    # ---- evaluation on V (selection half) ----
    hV = gate_probs(gates, fV, sV, pV_).numpy()
    hG = gate_probs(gates, fG, sG, pG).numpy()
    np.savez(out / "val_predictions.npz", sample_id=d["sample_id"][V], h=hV.astype(np.float32))
    full = float(corrV[:, 3].mean())
    target = full - cfg["target"]["drop"]
    pV = stop_probs(torch.from_numpy(hV)).numpy()
    ev = {"run": cfg["name"], "arm": cfg["arm"], "seed": seed, "backbone_seed": cfg.get("backbone_seed", seed),
          "gate_seed": cfg.get("gate_seed", 0), "lam_max": lam_max, "schedule": sched,
          "curriculum": cu["kind"], "loss": lc, "use_feats": g["use_feats"], "history": g.get("history", False),
          "full_depth_acc_V": full, "target_V": target,
          "gate": R.frontier_summary(hV, corrV, C, target),
          "gate_tau05": routing_diag(hV, corrV, C),
          "gate_tau05_G": routing_diag(hG, corrG, C),
          "expected_exit_dist_V": pV.mean(0).tolist(),
          "expected_acc_V": float((pV * corrV).sum(1).mean()), "expected_cost_V": float((pV * C).sum(1).mean()),
          "baseline_conf": R.frontier_summary(d["conf"][V], corrV, C, target),
          "gate_macs_frac_of_plain": gates.macs() / float(d["plain_macs"])}
    oa, oc = oracle_budget_frontier(corrV, C)
    ev["oracle_cost_at_target"] = R.min_cost_at_acc(oa, oc, target)[0]
    for k in ("gate", "baseline_conf"):
        ev[k]["area_0.30_1.00"] = R.frontier_area(ev[k]["pareto"], 0.30, 1.00)
    cg, cb, co = ev["gate"]["cost_at_target"], ev["baseline_conf"]["cost_at_target"], ev["oracle_cost_at_target"]
    if cg is not None and cb is not None:
        ev["rel_saving_vs_conf_pct"] = 100 * (cb - cg) / cb
        ev["oracle_gap_closed"] = (cb - cg) / (cb - co) if cb > co else None
    # calibration of routed predictions at tau = 0.5 (confidence of the exit actually used)
    k05 = R.route_by_conf(np.concatenate([hV, np.ones((len(hV), 1))], 1), [0.5] * 3)
    ar = np.arange(len(k05))
    ev["routed_ece15_tau05"] = ece(d["conf"][V][ar, k05], corrV[ar, k05].astype(float))
    write_json({"train_s": time.time() - t0}, out / "runtime.json")
    write_json(ev, out / "eval.json")
    print(f"[done] {cfg['name']}: gate cost@target {cg} conf {cb} oracle {co}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", required=True)
    a = ap.parse_args()
    for c in a.config:
        run(yaml.safe_load(open(c)))


if __name__ == "__main__":
    main()
