"""Frozen-backbone gate pilot (Phases 2-3), CPU only. Two stages, all decisions on the selection half V:

F1  lambda pilot: arm A (uniform weights, constant lambda) + ablations (features+logits, history, CE surrogate,
    supervised oracle BCE, gate trained on in-sample train outputs) at lambda in {0, 0.1, 0.3, 0.5}.
    lambda* = argmin over lambda of A's mean cost@target (ties -> smaller lambda).
F2  curriculum arms at lambda*: A uniform/constant, B decision/constant, C uniform/warmup, D decision/warmup,
    E permuted/constant, F classification-difficulty/constant, G reverse-decision/constant,
    C_step uniform/step (exposure-matched diagnostic for C), B_ce decision margin from CE (ablation).

Backbones: e40 shuffled seeds 0-2 (R0). Gate-init seeds 0-2 per backbone in F2 (paired by backbone seed).

    python -m clue_v3.scripts.frozen_pilot --cache results/clue_v3/cache --out results/clue_v3/frozen_pilot
"""
import argparse
import copy
import json
import pathlib

import numpy as np
import yaml

from clue_v3.common import write_json
from clue_v3.evaluation.aggregate import aggregate
from clue_v3.training.train_gate import run

BASE = {"split": {"gate_split_seed": 2026, "source": "val_half"},
        "gate": {"use_feats": False, "history": False, "hidden": 64},
        "loss": {"kind": "expected", "L": "zero_one"},
        "lam": {"max": 0.3, "schedule": "constant"},
        "curriculum": {"kind": "uniform", "floor": 0.5, "ramp_end": 0.5, "lam_ref": None},
        "train": {"epochs": 100, "batch_size": 128, "lr": 0.003, "wd": 0.0001},
        "target": {"drop": 0.01}}
F1_ARMS = {"A": {}, "A_feats": {"gate": {"use_feats": True}}, "A_hist": {"gate": {"history": True}},
           "A_ce": {"loss": {"L": "ce"}}, "A_bce": {"loss": {"kind": "bce"}}, "A_trainsrc": {"split": {"source": "train"}}}
F2_ARMS = {"A": {}, "B": {"curriculum": {"kind": "decision"}}, "C": {"lam": {"schedule": "warmup"}},
           "D": {"curriculum": {"kind": "decision"}, "lam": {"schedule": "warmup"}},
           "E": {"curriculum": {"kind": "permuted"}}, "F": {"curriculum": {"kind": "classification"}},
           "G": {"curriculum": {"kind": "reverse"}}, "C_step": {"lam": {"schedule": "step"}},
           "B_ce": {"curriculum": {"kind": "decision_ce"}}}
LAMBDAS = [0.0, 0.1, 0.3, 0.5]


def merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = merge(out.get(k, {}), v) if isinstance(v, dict) else v
    return out


def make(cache, out, stage, arm, over, lam, bseed, gseed):
    c = merge(BASE, over)
    c["lam"]["max"] = lam
    tag = f"{arm}_lam{lam}"
    c.update({"name": f"{stage}/{tag}/b{bseed}_g{gseed}", "arm": arm if stage == "F2" else tag,
              "seed": 1000 * bseed + gseed, "backbone_seed": bseed, "gate_seed": gseed,
              "backbone": {"cache_dir": f"{cache}/e40/shuffled/s{bseed}"},
              "out_dir": f"{out}/{stage}/{tag}/b{bseed}_g{gseed}"})
    return c


def _run1(c):
    import torch
    torch.set_num_threads(1)              # tiny MLPs: single-threaded is fastest, and avoids oversubscribed nodes
    run(c)


def run_all(cfgs, gen_dir, workers=1):
    gen_dir.mkdir(parents=True, exist_ok=True)
    for c in cfgs:
        (gen_dir / (c["name"].replace("/", "__") + ".yaml")).write_text(yaml.safe_dump(c, sort_keys=False))
    if workers <= 1:
        for c in cfgs:
            _run1(c)
    else:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers) as pool:
            pool.map(_run1, cfgs, chunksize=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="results/clue_v3/cache")
    ap.add_argument("--out", default="results/clue_v3/frozen_pilot")
    ap.add_argument("--backbones", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--gate-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--f1-arms", nargs="+", default=list(F1_ARMS))
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    gen = pathlib.Path("configs/generated/clue_v3_frozen_pilot")
    # ---- F1 ----
    f1 = [make(a.cache, out, "F1", arm, F1_ARMS[arm], lam, b, 0)
          for arm in a.f1_arms for lam in LAMBDAS for b in a.backbones]
    run_all(f1, gen, a.workers)
    aggregate(out / "F1")
    costs = {}
    for lam in LAMBDAS:
        v = [json.load(open(f"{out}/F1/A_lam{lam}/b{b}_g0/eval.json"))["gate"]["cost_at_target"] for b in a.backbones]
        costs[lam] = float(np.mean([x if x is not None else np.inf for x in v]))
    lam_star = min(LAMBDAS, key=lambda l: (costs[l], l))
    write_json({"A_mean_cost_at_target_by_lambda": costs, "lambda_star": lam_star,
                "rule": "argmin mean cost@target of arm A on V over backbones 0-2 (ties -> smaller lambda)"},
               out / "lambda_selection.json")
    print(f"lambda* = {lam_star}  ({costs})", flush=True)
    # ---- F2 ----
    f2 = [make(a.cache, out, "F2", arm, over, lam_star, b, g)
          for arm, over in F2_ARMS.items() for b in a.backbones for g in a.gate_seeds]
    run_all(f2, gen, a.workers)
    table, comps = aggregate(out / "F2", ref="A")
    for r in table:
        print(f"{r['arm']:8s} cost@target {r['gate_cost']:.4f} (conf {r['conf_cost']:.4f}) area {r['gate_area']:.4f}")
    for c in comps:
        print(f"{c['comparison']:45s} {c['mean']:+.4f} [{c['ci_lo']}, {c['ci_hi']}]")


if __name__ == "__main__":
    main()
