"""robomimic low-dim hdf5 -> in-memory indexed dataset of (demo, t) samples.

Sample i = (demo d, timestep t). Input: obs at t-T_obs+1..t (left-padded by repeating the first frame).
Target: actions t..t+H-1 (right-padded by repeating the last action). Everything lives in a few flat tensors
that can sit on the GPU, and batches are gathered by index (no DataLoader).

Verified on the v1.5 MH files (2026-11-28): filter keys `train`/`valid` (270/30 demos), `better`/`okay`/`worse`
(100 each) and `<label>_operator_<1|2>` (50 each); actions are 7-D with gripper in {-1 (open), +1 (close)}.
"""
import json

import h5py
import numpy as np
import torch

LABELS = ("better", "okay", "worse")
LABEL_ID = {k: i for i, k in enumerate(LABELS)}


def _mask(f, key):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in f["mask"][key][:]]


def env_meta(path):
    with h5py.File(path, "r") as f:
        return json.loads(f["data"].attrs["env_args"])


class DemoData:
    """All demos of one split, concatenated. `stats` (normalization) must come from the train split."""

    def __init__(self, path, obs_keys, split="train", T_obs=2, H=8, gripper_window=5, stats=None,
                 max_demos=None):
        self.path, self.obs_keys, self.split, self.T_obs, self.H = path, list(obs_keys), split, T_obs, H
        with h5py.File(path, "r") as f:
            demos = _mask(f, split)
            demos = sorted(demos, key=lambda s: int(s.split("_")[-1]))
            if max_demos:                      # smoke tests: keep a label-balanced subset
                demos = demos[:: max(1, len(demos) // max_demos)][:max_demos]
            label, operator = {}, {}
            for lab in LABELS:
                for d in _mask(f, lab):
                    label[d] = LABEL_ID[lab]
                for op in (1, 2):
                    k = f"{lab}_operator_{op}"
                    if k in f["mask"]:
                        for d in _mask(f, k):
                            operator[d] = LABEL_ID[lab] * 2 + (op - 1)   # 0..5
            obs, act, lens = [], [], []
            for d in demos:
                g = f["data"][d]
                obs.append(np.concatenate([g["obs"][k][:].astype(np.float32) for k in self.obs_keys], 1))
                act.append(g["actions"][:].astype(np.float32))
                lens.append(len(act[-1]))
        self.demos = demos
        self.demo_label = np.array([label.get(d, -1) for d in demos], dtype=np.int64)
        self.demo_operator = np.array([operator.get(d, -1) for d in demos], dtype=np.int64)
        obs_raw, act_raw = np.concatenate(obs), np.concatenate(act)
        lens = np.array(lens)
        starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
        self.obs_dim, self.act_dim = obs_raw.shape[1], act_raw.shape[1]

        if stats is None:
            stats = {"obs_mean": obs_raw.mean(0), "obs_std": np.maximum(obs_raw.std(0), 1e-2),
                     "act_min": act_raw.min(0), "act_max": act_raw.max(0)}
        self.stats = {k: np.asarray(v, dtype=np.float32) for k, v in stats.items()}

        # per-sample metadata
        demo_id = np.repeat(np.arange(len(demos)), lens)
        t = np.concatenate([np.arange(n) for n in lens])
        dist = np.concatenate([self._dist_to_gripper_event(a) for a in act])
        self.meta = {"demo_id": demo_id, "t": t, "demo_len": lens[demo_id],
                     "label": self.demo_label[demo_id], "operator": self.demo_operator[demo_id],
                     "dist_to_gripper_event": dist, "near_gripper_event": dist <= gripper_window}
        self.N = len(t)
        self._obs = torch.from_numpy(self.norm_obs(obs_raw))
        self._act = torch.from_numpy(self.norm_act(act_raw))
        self._pos = torch.from_numpy(starts[demo_id] + t)
        self._first = torch.from_numpy(starts[demo_id])
        self._last = torch.from_numpy(starts[demo_id] + lens[demo_id] - 1)
        self._near = torch.from_numpy(self.meta["near_gripper_event"])
        self._worse = torch.from_numpy(self.meta["label"] == LABEL_ID["worse"])
        self.device = torch.device("cpu")

    @staticmethod
    def _dist_to_gripper_event(a, big=10 ** 6):
        """Steps to the nearest gripper open/close (sign change of the last action dim) within the demo."""
        s = np.sign(a[:, -1])
        ev = np.nonzero(s[1:] != s[:-1])[0] + 1
        T = len(a)
        if len(ev) == 0:
            return np.full(T, big, dtype=np.int64)
        return np.abs(np.arange(T)[:, None] - ev[None, :]).min(1)

    # ---- normalization ----
    def norm_obs(self, o):
        return ((o - self.stats["obs_mean"]) / self.stats["obs_std"]).astype(np.float32)

    def norm_act(self, a):
        lo, hi = self.stats["act_min"], self.stats["act_max"]
        return (2 * (a - lo) / np.maximum(hi - lo, 1e-6) - 1).astype(np.float32)

    def unnorm_act(self, a):
        lo, hi = self.stats["act_min"], self.stats["act_max"]
        return (a + 1) / 2 * np.maximum(hi - lo, 1e-6) + lo

    # ---- batches ----
    def to(self, device):
        self.device = torch.device(device)
        for k in ("_obs", "_act", "_pos", "_first", "_last", "_near", "_worse"):
            setattr(self, k, getattr(self, k).to(self.device))
        return self

    def batch(self, idx):
        """idx: LongTensor of sample indices -> (obs (B,T_obs,D), act (B,H,A)), on self.device."""
        idx = idx.to(self.device)
        p = self._pos[idx][:, None]
        oi = torch.maximum(p + torch.arange(-self.T_obs + 1, 1, device=self.device), self._first[idx][:, None])
        ai = torch.minimum(p + torch.arange(self.H, device=self.device), self._last[idx][:, None])
        return self._obs[oi], self._act[ai]

    def near_share(self, idx):
        return self._near[idx.to(self.device)].float().mean().item()

    def worse_share(self, idx):
        return self._worse[idx.to(self.device)].float().mean().item()

    def subset_by_demos(self, demo_ids):
        """Sample indices belonging to the given demo ids (positions in self.demos)."""
        return np.nonzero(np.isin(self.meta["demo_id"], np.asarray(demo_ids)))[0]
