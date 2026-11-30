"""Rollout infrastructure checks (run on the target machine):
  1. soft vs hard reset give the same initial obs for the same seed, and repeated seeds are reproducible
  2. throughput: ms per env-step for 1 / n envs with a zero-action policy (reset cost included)
    PYTHONPATH=src python scripts/check_rollout.py --task can --n 8
"""
import argparse
import os
import time

import numpy as np

from cluerobo.data import env_meta
from cluerobo.rollout import EnvPool, run_rollouts

KEYS = ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="can")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--data_root", default="data")
    a = ap.parse_args()
    meta = env_meta(f"{a.data_root}/{a.task}/mh/low_dim_v15.hdf5")
    obs = {}
    for hard in (True, False):
        pool = EnvPool(meta, KEYS, 1, hard_reset=hard)
        c = pool.conns[0]
        o = []
        for seed in (5, 6, 5, 7, 5):
            t0 = time.time(); c.send(("reset", seed)); o.append(c.recv()); dt = time.time() - t0
        print(f"hard_reset={hard}: last reset {dt*1e3:.0f} ms; seed-5 repeats identical: "
              f"{np.allclose(o[0], o[2]) and np.allclose(o[0], o[4])}; seeds differ: {not np.allclose(o[0], o[1])}")
        obs[hard] = o
        pool.close()
    print("soft == hard initial obs for same seeds:", all(np.allclose(x, y, atol=1e-6) for x, y in zip(obs[True], obs[False])),
          "max abs diff", max(float(np.abs(x - y).max()) for x, y in zip(obs[True], obs[False])))
    pol = lambda o: (np.zeros((len(o), 8, 7), np.float32), np.full(len(o), 4))
    for n in sorted({1, a.n}):
        pool = EnvPool(meta, KEYS, n)
        run_rollouts(pool, pol, n, 3)
        t0 = time.time(); run_rollouts(pool, pol, 4 * n, 200); dt = time.time() - t0
        print(f"n_envs {n}: {dt / (4 * n * 200) * 1e3:.2f} ms per env-step (wall / total env-steps), "
              f"cpus {os.cpu_count()} affinity {len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else '?'}")
        pool.close()
