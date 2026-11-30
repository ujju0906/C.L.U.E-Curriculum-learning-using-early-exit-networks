"""Shared helpers for C.L.U.E. v3: paths, run metadata, hashing, checkpoint loading."""
import hashlib
import json
import os
import pathlib
import platform
import socket

import numpy as np
import torch

PKG = pathlib.Path(__file__).resolve().parent
REPO = PKG.parent


def code_sha1():
    """sha1 over clue_v3/**/*.py and the v2 package it reuses (the enclosing git repo is $HOME, so no git hash)."""
    h = hashlib.sha1()
    for root in (PKG, REPO / "cifar10_early_exit"):
        for p in sorted(root.rglob("*.py")):
            if "tests" in p.parts:
                continue
            h.update(str(p.relative_to(REPO)).encode()); h.update(p.read_bytes())
    return h.hexdigest()[:12]


def file_sha1(path, chunk=1 << 20):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[:16]


def ids_sha1(ids):
    return hashlib.sha1(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest()[:16]


def state_sha1(model):
    """Hash of every parameter AND buffer (BN running stats, num_batches_tracked)."""
    h = hashlib.sha1()
    for k, v in model.state_dict().items():
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def meta():
    m = {"host": socket.gethostname(), "python": platform.python_version(), "torch": torch.__version__,
         "numpy": np.__version__, "code_sha1": code_sha1(),
         "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
         "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    try:
        import torchvision
        m["torchvision"] = torchvision.__version__
    except Exception:
        pass
    return m


def write_json(obj, path):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_np_default)
    os.replace(tmp, path)


def _np_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def find_runs(roots, marker="final.pt"):
    """v2 run dirs (contain `marker` + config.json), as (budget, arm, seed, path) sorted."""
    out = []
    for r in roots:
        r = pathlib.Path(r)
        for p in sorted(r.glob(f"*/s*/{marker}")):
            d = p.parent
            cfg = json.load(open(d / "config.json"))
            out.append({"budget": r.name, "arm": cfg["arm"], "seed": int(cfg["seed"]), "dir": d, "cfg": cfg})
    return out


def load_backbone(run_dir, device):
    from cifar10_early_exit.data import STATS
    from cifar10_early_exit.model import MultiExitResNet18
    cfg = json.load(open(pathlib.Path(run_dir) / "config.json"))
    nc = STATS[cfg["data"].get("dataset", "cifar10")][2]
    model = MultiExitResNet18(num_classes=nc, exit_emb=cfg["model"]["exit_emb"])
    try:
        st = torch.load(pathlib.Path(run_dir) / "final.pt", map_location="cpu", weights_only=True)
    except TypeError:                                   # very old torch
        st = torch.load(pathlib.Path(run_dir) / "final.pt", map_location="cpu")
    model.load_state_dict(st["model"])
    return model.to(device).eval(), cfg
