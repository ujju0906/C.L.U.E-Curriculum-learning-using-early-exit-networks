"""Indexed CIFAR-10, transforms, and the adaptive (frontier + uniform floor) sampler."""
import math

import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler, Sampler, WeightedRandomSampler
from torchvision import datasets, transforms

STATS = {"cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616), 10),
         "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762), 100)}


class IndexedCIFAR10(Dataset):
    """CIFAR-10/100 whose __getitem__ returns (idx, image, label); idx is the position in `indices`, so per-sample
    state arrays are indexed 0..len-1 even when the split is a subset of the underlying training set."""

    def __init__(self, root, train, transform, subset=None, name="cifar10", indices=None):
        cls = datasets.CIFAR100 if name == "cifar100" else datasets.CIFAR10
        self.ds = cls(root=root, train=train, transform=transform, download=False)
        idx = list(range(len(self.ds))) if indices is None else list(indices)
        self.indices = idx if subset is None else idx[:subset]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        img, label = self.ds[self.indices[idx]]
        return idx, img, label


def transforms_for(train, name="cifar10"):
    mean, std, _ = STATS[name]
    norm = [transforms.ToTensor(), transforms.Normalize(mean, std)]
    if train:
        return transforms.Compose([transforms.RandomCrop(32, padding=4),
                                   transforms.RandomHorizontalFlip()] + norm)
    return transforms.Compose(norm)


class MutableWeightedSampler(WeightedRandomSampler):
    """WeightedRandomSampler whose weights can be replaced between epochs.

    Sampling happens in the main process, so swapping weights here works with persistent
    DataLoader workers (no need to rebuild the DataLoader every epoch).
    """

    def set_weights(self, w):
        self.weights = torch.as_tensor(w, dtype=torch.double).clone()


class SystematicSampler(Sampler):
    """N draws per epoch by systematic resampling of `weights` (v3), then shuffled.

    Sample i appears floor(N*w_i) or ceil(N*w_i) times (the minimum-variance way to realise the weights). With uniform
    weights every sample appears exactly once, i.e. this reduces to the `shuffled` permutation, so the
    with-replacement noise that confounded v2 is gone by construction."""

    def __init__(self, n, generator):
        self.n, self.generator = n, generator
        self.weights = torch.full((n,), 1.0 / n, dtype=torch.double)

    def set_weights(self, w):
        self.weights = torch.as_tensor(w, dtype=torch.double).clone()

    def draw(self):
        c = torch.cumsum(self.weights / self.weights.sum() * self.n, 0)
        c[-1] = self.n + 1e-9                               # guard against round-off at the top
        u0 = torch.rand(1, generator=self.generator, dtype=torch.double)
        idx = torch.searchsorted(c, u0 + torch.arange(self.n, dtype=torch.double), right=True)
        return idx[torch.randperm(self.n, generator=self.generator)]

    def __iter__(self):
        return iter(self.draw().tolist())

    def __len__(self):
        return self.n


def split_indices(n_total, val_size, split_seed):
    """Fixed train/val split of the official training set (same for every run seed)."""
    if not val_size:
        return list(range(n_total)), []
    perm = torch.randperm(n_total, generator=torch.Generator().manual_seed(split_seed)).tolist()
    return sorted(perm[val_size:]), sorted(perm[:val_size])


def make_loaders(cfg, generator):
    """Returns train_loader, val_loader (None if val_size = 0), test_loader, sampler, N_train, num_classes,
    refresh_loader (None unless sampler.depth_source == "refresh")."""
    d = cfg["data"]
    name = d.get("dataset", "cifar10")
    n_total = len(IndexedCIFAR10(d["root"], True, None, name=name))
    tr_idx, va_idx = split_indices(n_total, d.get("val_size", 0), d.get("split_seed", 0))
    train_ds = IndexedCIFAR10(d["root"], True, transforms_for(True, name), d.get("train_subset"), name, tr_idx)
    val_ds = (IndexedCIFAR10(d["root"], True, transforms_for(False, name), d.get("test_subset"), name, va_idx)
              if va_idx else None)
    test_ds = IndexedCIFAR10(d["root"], False, transforms_for(False, name), d.get("test_subset"), name)
    n = len(train_ds)
    kind = cfg["sampler"]["kind"]
    if kind == "shuffled":
        sampler = RandomSampler(train_ds, generator=generator)  # permutation, no replacement
    elif kind == "systematic":
        sampler = SystematicSampler(n, generator)                # v3: weighted, minimum-variance, N draws
    else:
        sampler = MutableWeightedSampler(torch.full((n,), 1.0 / n, dtype=torch.double), num_samples=n,
                                         replacement=True, generator=generator)
    nw = d["num_workers"]
    common = dict(num_workers=nw, pin_memory=torch.cuda.is_available(), persistent_workers=nw > 0)
    train_loader = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"], sampler=sampler,
                              drop_last=False, **common)
    eb = d.get("eval_batch_size", 512)
    test_loader = DataLoader(test_ds, batch_size=eb, shuffle=False, **common)
    val_loader = DataLoader(val_ds, batch_size=eb, shuffle=False, **common) if val_ds is not None else None
    refresh_loader = None
    if cfg["sampler"].get("depth_source", "train") == "refresh":
        # v3: training images with the *test* transform, for a clean eval-mode depth pass at each epoch boundary
        ref_ds = IndexedCIFAR10(d["root"], True, transforms_for(False, name), d.get("train_subset"), name, tr_idx)
        refresh_loader = DataLoader(ref_ds, batch_size=eb, shuffle=False, **common)
    return train_loader, val_loader, test_loader, sampler, n, STATS[name][2], refresh_loader


def rank_percentile(x):
    """Average-tie rank of each element, scaled to [0, 1]."""
    s, _ = torch.sort(x)
    lo = torch.searchsorted(s, x, right=False).double()
    hi = torch.searchsorted(s, x, right=True).double() - 1
    return ((lo + hi) / 2) / max(x.numel() - 1, 1)


def adaptive_weights(depth, prev_depth, K, uniform_frac, beta, eps, frontier="absolute"):
    """Frontier score (mid-depth + movement) blended with a uniform floor. Returns probs summing to 1.

    frontier="absolute": mid peaks at depth (K+1)/2 (v1).
    frontier="rank": mid peaks at the median of the current depth distribution (v2), so a frontier exists
    even when most samples have drifted to depth 1."""
    n = depth.numel()
    if frontier == "rank":
        mid = 1.0 - (rank_percentile(depth) - 0.5).abs() / 0.5
    else:
        mid = (1.0 - (depth - (K + 1) / 2.0).abs() / (K / 2.0)).clamp(0.0, 1.0)
    moved = (depth - prev_depth).abs() / (K - 1)          # scaled to [0, 1]
    raw = mid + beta * moved + eps
    p_adapt = raw / raw.sum()
    w = uniform_frac / n + (1.0 - uniform_frac) * p_adapt
    return w / w.sum()


def weight_diagnostics(w):
    """Normalised entropy H(w)/log N and effective sample size ESS/N = 1/(N * sum w^2)."""
    w = w.double()
    n = w.numel()
    ent = -(w * (w.clamp_min(1e-300)).log()).sum().item()
    return {"weight_entropy_norm": ent / math.log(n), "ess_frac": (1.0 / (w * w).sum()).item() / n,
            "w_max_over_uniform": (w.max() * n).item(), "w_min_over_uniform": (w.min() * n).item()}
