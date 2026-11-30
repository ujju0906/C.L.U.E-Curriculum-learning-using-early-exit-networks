"""Fast CPU unit checks: batched early-exit selection == sequential early exit; sampler maths; data windows.
    PYTHONPATH=src python scripts/selftest.py"""
import math
import sys

import numpy as np
import torch

sys.path.insert(0, "src")
from cluerobo.data import DemoData
from cluerobo.depth import exit_depth
from cluerobo.model import EarlyExitPolicy, analytic_macs
from cluerobo.rollout import Policy
from cluerobo.samplers import EpochSampler, adaptive_probs, ess_frac

torch.manual_seed(0)
# 1. batched selection in rollout.Policy == true sequential early exit (actions and block counts)
m = EarlyExitPolicy(19, 7, 2, 8, d=64, n_blocks=4, heads=4).eval()
stats = {"obs_mean": np.zeros(19, np.float32), "obs_std": np.ones(19, np.float32),
         "act_min": -np.ones(7, np.float32), "act_max": np.ones(7, np.float32)}
obs = torch.randn(512, 2, 19)
for tau in [0.0, 0.05, 0.3, 0.6, 1.0, 2.0]:
    a_seq, k_seq = m.early_exit(obs, tau)
    a_bat, k_bat = Policy(m, stats, "cpu", ("tau", tau))(obs.numpy())
    assert (k_seq.numpy() == k_bat).all(), tau
    assert np.allclose(a_seq.clamp(-1, 1).numpy(), a_bat, atol=1e-5), tau
    print(f"tau {tau}: blocks hist {np.bincount(k_bat, minlength=5)[1:]} OK")
a, k = Policy(m, stats, "cpu", ("tau", math.inf))(obs.numpy()); assert (k == 1).all()
a, k = Policy(m, stats, "cpu", ("exit", 3))(obs.numpy()); assert (k == 3).all()
assert np.allclose(a, m(obs)[2].detach().clamp(-1, 1).numpy(), atol=1e-5)
# forward_until(k) == first k heads of forward
assert all(torch.allclose(x, y) for x, y in zip(m.forward_until(obs, 2), m(obs)[:2]))
print("macs per exit", analytic_macs(m, 19))

# 2. exit depth definition
p4 = torch.zeros(3, 8, 7)
preds = [p4 + 1.0, p4 + 0.05, p4 + 0.01, p4]
d = exit_depth(preds, 0.1)  # dists: sqrt(7)*1, sqrt(7)*.05=.13, sqrt(7)*.01=.026, 0 -> depth 3
assert (d == 3).all(), d

# 3. adaptive probabilities
N = 1000
depth = torch.randint(1, 5, (N,)); prev = torch.randint(1, 5, (N,))
for floor in (0.0, 0.5, 1.0):
    p = adaptive_probs(depth, prev, floor)
    assert abs(p.sum().item() - 1) < 1e-9 and (p >= floor / N - 1e-15).all()
    print(f"floor {floor}: ess {ess_frac(p):.3f}")
p = adaptive_probs(torch.full((N,), 4), torch.full((N,), 4), 0.0)
assert abs(ess_frac(p) - 1) < 1e-9          # degenerate depth -> uniform
s = EpochSampler("adaptive", N, 100, 0, 64, floor=0.5)
idx, diag = s.indices(50, depth, prev)
assert len(idx) == N and diag["ess_frac"] < 1
idx, diag = s.indices(5, depth, prev); assert diag.get("warmup")   # warm-up = uniform
for kind in ("shuffled", "uniform_wr"):
    idx, _ = EpochSampler(kind, N, 100, 0, 64).indices(0)
    assert len(idx) == N
assert len(torch.unique(EpochSampler("shuffled", N, 100, 0, 64).indices(0)[0])) == N
order = np.arange(N)
s = EpochSampler("fixed_e2h", N, 100, 0, 64, order=order)
idx, diag = s.indices(0); assert idx.max() < 0.26 * N and abs(diag["ess_frac"] - 0.25) < 0.01
idx, diag = s.indices(50); assert diag["ess_frac"] == 1.0

# 4. data windows (padding at episode boundaries) and gripper-event distance
D = DemoData("data/lift/mh/low_dim_v15.hdf5", ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object"],
             "train", max_demos=4)
t, dem = D.meta["t"], D.meta["demo_id"]
i0 = int(np.nonzero((t == 0) & (dem == 1))[0][0])
o, a = D.batch(torch.tensor([i0]))
assert torch.equal(o[0, 0], o[0, 1])                     # left pad repeats frame 0
last = int(np.nonzero(dem == 1)[0][-1])
o, a = D.batch(torch.tensor([last]))
assert all(torch.equal(a[0, j], a[0, 0]) for j in range(8))   # right pad repeats last action
o, a = D.batch(torch.tensor([i0 + 3]))
assert torch.equal(o[0, 0], D._obs[D._pos[i0 + 2]]) and torch.equal(a[0, 0], D._act[D._pos[i0 + 3]])
assert D._act.min() >= -1 - 1e-6 and D._act.max() <= 1 + 1e-6
print("near-gripper share", D.meta["near_gripper_event"].mean(), "labels", np.bincount(D.demo_label))
print("ALL SELFTESTS PASSED")
