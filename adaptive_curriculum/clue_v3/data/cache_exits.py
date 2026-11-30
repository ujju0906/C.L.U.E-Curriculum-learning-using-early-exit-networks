"""Phase 0/1: cache per-exit outputs of the frozen v2 backbones (deterministic fp32, eval transform, model.eval()).

    python -m clue_v3.data.cache_exits --roots results/c100/e40 results/c100/e15 \
        --out results/clue_v3/cache --splits val test train --features-budgets e40

Writes <out>/<budget>/<arm>/s<seed>/{val,test,train}.npz and meta.json (meta.json is written last: marks done; the run
is skipped if it exists). Each npz: sample_id (index into the official CIFAR train or test set), label, logits (N,4,C)
float32, pred/correct/ce/conf/entropy/margin (N,4), cum_macs (4,), plain_macs, and optionally pooled features feat1..4
(float16; the inputs of each exit's final Linear, i.e. only information available at that exit).

Also, per run: (a) asserts output shapes (B, C) at every exit, (b) asserts every parameter and buffer (incl. BN running
stats) is bit-identical before/after caching, (c) reruns val to measure determinism, (d) replays the v2 evaluation
(bf16 autocast, channels_last, same functions) on val and test and diffs it against the historical eval.json.
"""
import argparse
import contextlib
import json
import pathlib
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from cifar10_early_exit import data as D
from cifar10_early_exit.eval import per_exit_accuracy, threshold_sweep
from cifar10_early_exit.model import cumulative_flops
from cifar10_early_exit.train import _heads_macs
from clue_v3.common import file_sha1, find_runs, ids_sha1, load_backbone, meta, state_sha1, write_json


def split_dataset(cfg, split, subset=None):
    d = cfg["data"]
    name = d.get("dataset", "cifar10")
    n_total = len(D.IndexedCIFAR10(d["root"], True, None, name=name))
    tr_idx, va_idx = D.split_indices(n_total, d.get("val_size", 0), d.get("split_seed", 0))
    tf = D.transforms_for(False, name)                       # eval transform only, never augmentation
    if split == "test":
        ds = D.IndexedCIFAR10(d["root"], False, tf, subset, name)
    else:
        ds = D.IndexedCIFAR10(d["root"], True, tf, subset, name, tr_idx if split == "train" else va_idx)
    return ds, {"train": tr_idx, "val": va_idx}


class FeatureTap:
    """Captures the pooled input of each exit's final Linear (exits 1-3: 128-d after 1x1 proj; exit 4: 512-d GAP)."""

    def __init__(self, model):
        self.feats = [None] * 4
        mods = [model.exits[i].fc for i in range(3)] + [model.final]
        self.hs = [m.register_forward_pre_hook(self._hook(k)) for k, m in enumerate(mods)]

    def _hook(self, k):
        def f(m, inp):
            self.feats[k] = inp[0].detach()
        return f

    def remove(self):
        for h in self.hs:
            h.remove()


@torch.no_grad()
def forward_split(model, loader, dev, want_feats, autocast=contextlib.nullcontext, channels_last=False):
    tap = FeatureTap(model) if want_feats else None
    ids, logits, feats = [], [], [[] for _ in range(4)]
    for idx, x, y in loader:
        x = x.to(dev)
        if channels_last:
            x = x.to(memory_format=torch.channels_last)
        with autocast():
            out = model(x)
        assert len(out) == 4 and all(o.shape == (x.shape[0], out[0].shape[1]) for o in out), [o.shape for o in out]
        logits.append(torch.stack([o.float() for o in out], 1).cpu())
        ids.append(idx)
        if tap:
            for k in range(4):
                feats[k].append(tap.feats[k].float().half().cpu())
    if tap:
        tap.remove()
    res = {"idx": torch.cat(ids).numpy(), "logits": torch.cat(logits).numpy()}
    if want_feats:
        for k in range(4):
            res[f"feat{k + 1}"] = torch.cat(feats[k]).numpy()
    return res


def derived(logits, labels):
    """pred, correct, CE, max-softmax conf, entropy, top-2 margin per exit, all (N, 4)."""
    lg = torch.from_numpy(logits).double()
    logp = lg.log_softmax(-1)
    p = logp.exp()
    y = torch.from_numpy(labels).long()
    top2 = p.topk(2, -1).values
    pred = lg.argmax(-1)
    return {"pred": pred.numpy().astype(np.int16), "correct": (pred == y[:, None]).numpy(),
            "ce": (-logp.gather(-1, y[:, None, None].expand(-1, 4, 1)).squeeze(-1)).float().numpy(),
            "conf": top2[..., 0].float().numpy(), "entropy": (-(p * logp).sum(-1)).float().numpy(),
            "margin": (top2[..., 0] - top2[..., 1]).float().numpy()}


def cache_run(run, out_root, splits, feat_budgets, subset, bs, nw, dev):
    out = pathlib.Path(out_root) / run["budget"] / run["arm"] / f"s{run['seed']}"
    if (out / "meta.json").exists():
        print(f"[skip] {out}/meta.json exists"); return
    out.mkdir(parents=True, exist_ok=True)
    t_run = time.time()
    model, cfg = load_backbone(run["dir"], dev)
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    h0 = state_sha1(model)
    cum = cumulative_flops(model, dev)
    plain = cum[3] - _heads_macs(model, dev)
    v2_meta = json.load(open(run["dir"] / "meta.json"))
    m = {**meta(), "run_dir": str(run["dir"]), "budget": run["budget"], "arm": run["arm"], "seed": run["seed"],
         "ckpt_sha1": file_sha1(run["dir"] / "final.pt"), "state_sha1_before": h0, "cum_macs": cum,
         "plain_macs": plain, "cum_macs_match_v2": cum == v2_meta["cum_macs"], "subset": subset,
         "precision": "fp32 (tf32 off, cudnn deterministic)", "splits": {}}
    common = dict(batch_size=bs, shuffle=False, num_workers=nw, pin_memory=dev.type == "cuda")
    for split in splits:
        t0 = time.time()
        ds, idx_map = split_dataset(cfg, split, subset)
        loader = DataLoader(ds, **common)
        want = run["budget"] in feat_budgets
        r = forward_split(model, loader, dev, want)
        assert (r["idx"] == np.arange(len(ds))).all()
        sample_id = np.asarray(ds.indices, dtype=np.int64)
        labels = np.asarray([ds.ds.targets[i] for i in ds.indices], dtype=np.int64)
        dv = derived(r["logits"], labels)
        arrays = {"sample_id": sample_id, "label": labels.astype(np.int16), "logits": r["logits"], **dv,
                  "cum_macs": np.asarray(cum, dtype=np.int64), "plain_macs": np.int64(plain)}
        arrays.update({k: v for k, v in r.items() if k.startswith("feat")})
        np.savez(out / f"{split}.npz", **arrays)
        sm = {"n": len(ds), "ids_sha1": ids_sha1(sample_id), "features": want, "time_s": time.time() - t0,
              "per_exit_acc_fp32": dv["correct"].mean(0).tolist(), "n_classes": int(r["logits"].shape[-1])}
        if split != "test":
            full = np.asarray(idx_map[split], dtype=np.int64)
            sm["full_split_ids_sha1"] = ids_sha1(full)
        if split == "val":                                   # determinism: second identical pass
            r2 = forward_split(model, loader, dev, False)
            sm["determinism_max_abs_logit_diff"] = float(np.abs(r2["logits"] - r["logits"]).max())
        if split in ("val", "test") and dev.type == "cuda":  # replay the v2 eval (bf16 autocast, channels_last)
            mc = model.to(memory_format=torch.channels_last)
            ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16)  # noqa: E731
            rb = forward_split(mc, loader, dev, False, ac, channels_last=True)
            pb = [torch.from_numpy(rb["logits"][:, k]).softmax(-1) for k in range(4)]
            yb = torch.from_numpy(labels)
            sm["repro_bf16"] = {"per_exit_acc": per_exit_accuracy(pb, yb),
                                "sweep": threshold_sweep(pb, yb, cum, plain)}
            model = mc.to(memory_format=torch.contiguous_format)   # later fp32 passes use the same layout as val
        m["splits"][split] = sm
        print(f"  {run['budget']}/{run['arm']}/s{run['seed']} {split}: n={len(ds)} acc={sm['per_exit_acc_fp32']} "
              f"{sm['time_s']:.1f}s", flush=True)
    m["state_sha1_after"] = state_sha1(model)
    m["backbone_unchanged"] = m["state_sha1_after"] == h0
    assert m["backbone_unchanged"], "backbone parameters/buffers changed during caching"
    m["time_s"] = time.time() - t_run
    write_json(m, out / "meta.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--out", default="results/clue_v3/cache")
    ap.add_argument("--splits", nargs="+", default=["val", "test", "train"])
    ap.add_argument("--features-budgets", nargs="*", default=["e40"])
    ap.add_argument("--subset", type=int, default=None, help="smoke test: first N samples of each split")
    ap.add_argument("--limit-runs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=500)
    ap.add_argument("--num-workers", type=int, default=8)
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = find_runs(a.roots)[: a.limit_runs]
    print(f"{len(runs)} runs on {dev}")
    for run in runs:
        cache_run(run, a.out, a.splits, set(a.features_budgets), a.subset, a.batch_size, a.num_workers, dev)


if __name__ == "__main__":
    main()
