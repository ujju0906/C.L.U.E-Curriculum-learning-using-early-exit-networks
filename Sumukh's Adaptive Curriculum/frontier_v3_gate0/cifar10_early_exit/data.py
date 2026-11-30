"""CIFAR-100 data: fixed split, GPU-resident tensors, deterministic augmentation.

Pairing design (brief section 3.0): every random quantity in the data stream is a
pure function of (run seed, epoch, sample index):
  * the per-epoch permutation (uniform, without replacement, drop_last=False)
  * each sample's random-crop offset and horizontal flip
So all arms with the same seed see identical batches and identical augmented
tensors, independent of arm name, num_workers, concurrency or checkpoint/resume.
No randomness here is drawn from global RNG state.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from .split import DEFAULT_SPLIT, REPO_ROOT, load_split, split_checksums  # noqa: F401

CIFAR100_MEAN = (0.5071, 0.4865, 0.4409)
CIFAR100_STD = (0.2673, 0.2564, 0.2762)
PAD = 4

_STREAM_PERM = "perm"
_STREAM_AUG = "aug"


# ----------------------------------------------------------------------------- seeding
def derive_seed(*parts) -> int:
    """Deterministic 63-bit seed from arbitrary parts (no global RNG involved)."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:8], "little") & ((1 << 63) - 1)


def epoch_permutation(seed: int, epoch: int, n: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(derive_seed(seed, epoch, _STREAM_PERM))
    return torch.randperm(n, generator=g)


def epoch_aug_params(seed: int, epoch: int, n: int):
    """Per-sample (dy, dx, flip) for an epoch, indexed by sample position 0..n-1."""
    g = torch.Generator().manual_seed(derive_seed(seed, epoch, _STREAM_AUG))
    dy = torch.randint(0, 2 * PAD + 1, (n,), generator=g)
    dx = torch.randint(0, 2 * PAD + 1, (n,), generator=g)
    flip = torch.randint(0, 2, (n,), generator=g).bool()
    return dy, dx, flip


def batch_slices(n: int, batch_size: int):
    """drop_last=False: every position appears exactly once, last batch may be short."""
    return [(s, min(s + batch_size, n)) for s in range(0, n, batch_size)]


# ----------------------------------------------------------------------------- tensors
class Normalizer:
    def __init__(self, device):
        self.mean = torch.tensor(CIFAR100_MEAN, device=device).view(1, 3, 1, 1) * 255.0
        self.std = torch.tensor(CIFAR100_STD, device=device).view(1, 3, 1, 1) * 255.0

    def __call__(self, x_uint8: torch.Tensor) -> torch.Tensor:
        x = (x_uint8.float() - self.mean) / self.std
        return x.contiguous(memory_format=torch.channels_last)


def augment(x_uint8: torch.Tensor, dy: torch.Tensor, dx: torch.Tensor, flip: torch.Tensor) -> torch.Tensor:
    """Random crop 32 with zero padding 4, then horizontal flip. x: (B,3,32,32) uint8.

    Equivalent to torchvision RandomCrop(32, padding=4) + RandomHorizontalFlip applied
    to the uint8 image, with the random draws supplied explicitly.
    """
    b, c, h, w = x_uint8.shape
    padded = torch.nn.functional.pad(x_uint8, (PAD, PAD, PAD, PAD))  # zeros, like torchvision
    dev = x_uint8.device
    ar_h = torch.arange(h, device=dev)
    ar_w = torch.arange(w, device=dev)
    rows = (dy.to(dev)[:, None] + ar_h[None, :])[:, :, None]  # B,h,1
    cols = (dx.to(dev)[:, None] + ar_w[None, :])[:, None, :]  # B,1,w
    bidx = torch.arange(b, device=dev)[:, None, None]
    out = padded.permute(0, 2, 3, 1)[bidx, rows, cols]  # B,h,w,C
    out = out.permute(0, 3, 1, 2)
    out = torch.where(flip.to(dev)[:, None, None, None], out.flip(3), out)
    return out.contiguous()


class TensorSet:
    """A split held as uint8 tensors on one device."""

    def __init__(self, images_nhwc: np.ndarray, labels: np.ndarray, device):
        self.x = torch.from_numpy(np.ascontiguousarray(images_nhwc)).permute(0, 3, 1, 2).contiguous().to(device)
        self.y = torch.from_numpy(np.asarray(labels, dtype=np.int64)).to(device)
        self.n = int(self.y.shape[0])


def train_batches(ds: TensorSet, seed: int, epoch: int, batch_size: int, norm: Normalizer):
    """Yield (idx, x, y) for one epoch; idx are sample positions (0..n-1) in the train set."""
    perm = epoch_permutation(seed, epoch, ds.n)
    dy, dx, flip = epoch_aug_params(seed, epoch, ds.n)
    dev = ds.x.device
    perm_d = perm.to(dev)
    dy, dx, flip = dy.to(dev), dx.to(dev), flip.to(dev)
    for s, e in batch_slices(ds.n, batch_size):
        idx = perm_d[s:e]
        x = augment(ds.x[idx], dy[idx], dx[idx], flip[idx])
        yield idx, norm(x), ds.y[idx]


def eval_batches(ds: TensorSet, batch_size: int, norm: Normalizer):
    for s, e in batch_slices(ds.n, batch_size):
        yield norm(ds.x[s:e]), ds.y[s:e]


# ----------------------------------------------------------------------------- loading
def load_cifar100(root: str, split_path=DEFAULT_SPLIT, train_subset=None):
    """Return numpy arrays for train/val/test following the fixed split.

    download=False always: the dataset must be fetched once by scripts/download_data.py.
    """
    from torchvision.datasets import CIFAR100

    tr = CIFAR100(root, train=True, download=False)
    te = CIFAR100(root, train=False, download=False)
    split = load_split(split_path)
    xtr, ytr = np.asarray(tr.data), np.asarray(tr.targets, dtype=np.int64)
    xte, yte = np.asarray(te.data), np.asarray(te.targets, dtype=np.int64)
    train_idx = split["train"]
    if train_subset:
        train_idx = train_idx[: int(train_subset)]
    out = {
        "train": (xtr[train_idx], ytr[train_idx]),
        "val": (xtr[split["val"]], ytr[split["val"]]),
        "test": (xte[split["test"]], yte[split["test"]]),
    }
    return out, split
