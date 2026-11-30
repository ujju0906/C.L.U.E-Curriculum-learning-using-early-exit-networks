"""Real conditional execution: simulated-vs-real routing agreement, batch-1 latency, and compacted-batch throughput.

    python -m clue_v3.evaluation.latency --runs results/clue_v3/joint/pilot/A/s0 ... --out results/clue_v3/latency.json

For each joint run: thresholds = the cheapest validation policy reaching the frozen target (gate frontier and the
confidence-threshold frontier on the same model), then on the GPU, bf16 autocast, channels_last:
  full depth (all 4 exits) | learned-gate early exit | confidence early exit,
batch size 1 over the first n_latency val images (median / p95 ms, after warmup, cuda-synchronised), and batch-500
throughput with active-batch compaction. Agreement: real early-exit predictions/exits vs simulated routing from the
cached val outputs (same precision; near-threshold bf16 jitter can flip a few decisions, so this is reported, not asserted).
"""
import argparse
import json
import pathlib
import time

import numpy as np
import torch
import yaml

from cifar10_early_exit.model import MultiExitResNet18
from clue_v3.common import meta, write_json
from clue_v3.evaluation import routing as R
from clue_v3.models.halting import GateSet, HaltingResNet
from clue_v3.training.train_joint import loaders


class ConfGates:
    """Stand-in for GateSet: 'stop' iff max-softmax confidence of exit k >= theta_k (used with tau = 0.5)."""

    def __init__(self, thetas):
        self.t = thetas

    def gate(self, k, feat, stats, preds):
        return (stats[:, k, 0] - self.t[k]) * 1e4


def build(run_dir, dev):
    cfg = yaml.safe_load(open(pathlib.Path(run_dir) / "config.yaml"))
    gc = cfg["gate"]
    net = HaltingResNet(MultiExitResNet18(num_classes=100), GateSet((128, 128, 128), gc["hidden"], gc["use_feats"],
                                                                     gc.get("history", False)))
    net.load_state_dict(torch.load(pathlib.Path(run_dir) / "checkpoint.pt", map_location="cpu", weights_only=False)["net"])
    return net.to(dev).to(memory_format=torch.channels_last).eval(), cfg


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def time_fn(fn, xs, dev, warmup=50):
    for x in xs[:warmup]:
        fn(x)
    sync(dev)
    ts = []
    for x in xs:
        t0 = time.perf_counter(); fn(x); sync(dev); ts.append(1000 * (time.perf_counter() - t0))
    return {"median_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95)), "n": len(ts)}


def run_one(run_dir, dev, n_lat, autocast):
    net, cfg = build(run_dir, dev)
    z = np.load(pathlib.Path(run_dir) / "val_predictions.npz")
    L, H, Y = z["logits"].astype(np.float32), z["h"], z["label"]
    corr = L.argmax(-1) == Y[:, None]
    C = np.asarray(json.load(open(pathlib.Path(run_dir) / "eval.json"))["C_norm"])
    target = cfg["target"]["acc"]
    conf = torch.from_numpy(L).double().softmax(-1).amax(-1).float().numpy()
    fg, fc = R.frontier_summary(H, corr, C, target), R.frontier_summary(conf, corr, C, target)
    tau_g, th_c = fg["policy_at_target"], fc["policy_at_target"]
    cfg["data"]["num_workers"] = 4
    _, vl, _, _, _ = loaders(cfg)
    xs_all, ys = [], []
    for _, x, y in vl:
        xs_all.append(x); ys.append(y)
    X = torch.cat(xs_all).to(dev).to(memory_format=torch.channels_last)
    res = {"run": str(run_dir), "target": target, "gate_tau": tau_g, "conf_theta": th_c,
           "sim_gate": {"cost": fg["cost_at_target"], "acc": fg["acc_at_target_policy"]},
           "sim_conf": {"cost": fc["cost_at_target"], "acc": fc["acc_at_target_policy"]}}
    conf_net = HaltingResNet(net.backbone, ConfGates(th_c), True) if th_c else None
    # agreement + real accuracy/cost with compaction (batch 500)
    for name, model, tau in (("gate", net, tau_g), ("conf", conf_net, [0.5] * 3)):
        if model is None or tau is None:
            continue
        P, K = [], []
        with autocast():
            for i in range(0, len(X), 500):
                p, k = model.forward_early(X[i:i + 500], tau)
                P.append(p.cpu()); K.append(k.cpu())
        P, K = torch.cat(P).numpy(), torch.cat(K).numpy()
        score = H if name == "gate" else conf
        thr = tau if name == "gate" else th_c
        ksim = R.route_by_conf(np.concatenate([score, np.ones((len(score), 1))], 1), thr)
        res[f"real_{name}"] = {"acc": float((P == Y).mean()), "cost": float(C[K].mean()),
                               "exit_agreement_with_sim": float((K == ksim).mean())}
    # batch-1 latency
    xs = [X[i:i + 1] for i in range(min(n_lat, len(X)))]
    with autocast():
        res["latency_full_depth"] = time_fn(lambda x: net.backbone(x), xs, dev)
        if tau_g:
            res["latency_gate"] = time_fn(lambda x: net.forward_early(x, tau_g), xs, dev)
        if conf_net:
            res["latency_conf"] = time_fn(lambda x: conf_net.forward_early(x, [0.5] * 3), xs, dev)
        # batch-500 throughput
        for name, fn in (("full_depth", lambda x: net.backbone(x)),
                         ("gate", (lambda x: net.forward_early(x, tau_g)) if tau_g else None),
                         ("conf", (lambda x: conf_net.forward_early(x, [0.5] * 3)) if conf_net else None)):
            if fn is None:
                continue
            for _ in range(3):
                fn(X[:500])
            sync(dev); t0 = time.perf_counter()
            for i in range(0, len(X), 500):
                fn(X[i:i + 500])
            sync(dev)
            res[f"throughput_{name}_img_per_s"] = len(X) / (time.perf_counter() - t0)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="results/clue_v3/latency.json")
    ap.add_argument("--n-latency", type=int, default=1000)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    autocast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if dev.type == "cuda" else \
        (lambda: torch.autocast("cpu", enabled=False))
    out = {"meta": meta(), "precision": "bf16 autocast, channels_last", "runs": []}
    for r in a.runs:
        res = run_one(r, dev, a.n_latency, autocast)
        print(json.dumps(res), flush=True)
        out["runs"].append(res)
    write_json(out, a.out)


if __name__ == "__main__":
    main()
