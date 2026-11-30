"""Simulator rollouts: a pool of robosuite envs in worker processes (CPU), stepped in lockstep, with one batched
policy call for every env that needs a new action chunk.

Early exit (spec 3.6). For efficiency all K blocks are computed for the batch, and the exit is then *selected*
per sample exactly as sequential DeeR-style inference would choose it (stop at the first k >= 2 with
chunk_dist(a_k, a_{k-1}) < tau, and execute a_k). Since block k never depends on whether we stopped earlier,
actions and block counts are identical to true early exit (checked against EarlyExitPolicy.early_exit in
tests). tau = inf is the spec's "always 1 block": exit 1, forced.

Every rollout r uses reset seed `seed_base + r`, so all arms and seeds see the same initial states
(this is what makes the paired bootstrap over rollouts meaningful).
"""
import math
import multiprocessing as mp
import time

import numpy as np
import torch

from .depth import chunk_dist


_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS")


def _worker(conn, env_meta, obs_keys, hard_reset=False):
    import torch
    torch.set_num_threads(1)
    import robomimic.utils.env_utils as EnvUtils
    import robomimic.utils.obs_utils as ObsUtils
    ObsUtils.initialize_obs_modality_mapping_from_dict({"low_dim": list(obs_keys)})
    env = EnvUtils.create_env_from_metadata(env_meta, render=False, render_offscreen=False, use_image_obs=False)
    # Soft resets: robosuite's default hard reset recompiles the MuJoCo model every episode (~0.8 s). A soft reset
    # still re-samples object placements and robot init noise from the (seeded) RNGs; checked deterministic in
    # scripts/check_rollout.py.
    env.env.hard_reset = bool(hard_reset)
    flat = lambda o: np.concatenate([np.asarray(o[k], dtype=np.float32).ravel() for k in obs_keys])
    while True:
        cmd, arg = conn.recv()
        if cmd == "reset":
            np.random.seed(arg)                      # robosuite placement samplers use the global np.random
            if hasattr(env.env, "rng"):
                env.env.rng = np.random.default_rng(arg)
            conn.send(flat(env.reset()))
        elif cmd == "step":
            o, r, done, info = env.step(arg)
            conn.send((flat(o), bool(env.is_success()["task"])))
        elif cmd == "close":
            conn.close()
            return


class EnvPool:
    def __init__(self, env_meta, obs_keys, n, hard_reset=False):
        import os
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        # one BLAS/OpenMP thread per env worker: n workers x default thread pools oversubscribe the job's cores
        # (spawned children read these at import time, so set them in the parent around start())
        saved = {k: os.environ.get(k) for k in _THREAD_VARS}
        os.environ.update({k: "1" for k in _THREAD_VARS})
        for _ in range(n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, env_meta, obs_keys, hard_reset), daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.n = n

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()


class Policy:
    """Wraps model + normalization. mode: ('tau', value) or ('exit', k)."""

    def __init__(self, model, stats, device, mode):
        self.model, self.dev, self.mode = model, device, mode
        self.st = {k: torch.as_tensor(v, device=device) for k, v in stats.items()}

    @torch.no_grad()
    def __call__(self, obs_hist):
        x = torch.as_tensor(obs_hist, device=self.dev)
        x = (x - self.st["obs_mean"]) / self.st["obs_std"]
        self.model.eval()
        preds = [p.float() for p in self.model(x)]
        P = torch.stack(preds, 1)                                    # (B,K,H,A)
        B, K = P.shape[:2]
        kind, v = self.mode
        if kind == "exit":
            k = torch.full((B,), int(v), device=self.dev)
        elif math.isinf(v):
            k = torch.ones(B, dtype=torch.long, device=self.dev)
        else:
            d = torch.stack([chunk_dist(preds[i], preds[i - 1]) for i in range(1, K)], 1)   # (B,K-1): k=2..K
            ok = d < v
            k = torch.where(ok.any(1), ok.float().argmax(1) + 2, torch.full((B,), K, device=self.dev))
        a = P[torch.arange(B, device=self.dev), k - 1].clamp(-1, 1)
        lo, hi = self.st["act_min"], self.st["act_max"]
        a = (a + 1) / 2 * (hi - lo).clamp_min(1e-6) + lo
        return a.cpu().numpy(), k.cpu().numpy()


def run_rollouts(pool, policy, n_rollouts, horizon, n_act=4, T_obs=2, seed_base=100_000, record_trace=0):
    """Returns dict with per-rollout success/length/mean blocks, overall means, and up to `record_trace`
    per-replan block traces (for the 'exit used over time' figure)."""
    t0 = time.time()
    queue = list(range(n_rollouts))
    slots = [None] * pool.n
    res = {"success": [None] * n_rollouts, "length": [None] * n_rollouts, "blocks": [None] * n_rollouts}
    traces = {}
    tot_blocks = [0, 0]

    # Event-driven: each worker has at most one outstanding request (reset or step). A reset reloads the MuJoCo
    # model (slow), so it must not stall the other envs. After every batch of replies, all envs that are waiting for
    # an action get it, with ONE policy call for those whose action queue is empty.
    from multiprocessing.connection import wait
    conn_slot = {id(c): i for i, c in enumerate(pool.conns)}
    pending = set()                     # slot ids with an outstanding request

    def start(i):
        if not queue:
            slots[i] = None
            return
        r = queue.pop(0)
        slots[i] = {"r": r, "hist": None, "acts": [], "t": 0, "blocks": [], "resetting": True}
        pool.conns[i].send(("reset", seed_base + r))
        pending.add(i)

    for i in range(pool.n):
        start(i)
    while pending:
        for c in wait([pool.conns[i] for i in pending]):
            i = conn_slot[id(c)]
            pending.discard(i)
            s = slots[i]
            msg = c.recv()
            if s["resetting"]:
                s["resetting"] = False
                s["hist"] = [msg] * T_obs
                continue
            o, succ = msg
            s["hist"] = (s["hist"] + [o])[-T_obs:]
            s["t"] += 1
            if succ or s["t"] >= horizon:
                r = s["r"]
                res["success"][r], res["length"][r] = bool(succ), s["t"]
                res["blocks"][r] = float(np.mean(s["blocks"]))
                tot_blocks[0] += sum(s["blocks"])
                tot_blocks[1] += len(s["blocks"])
                if r < record_trace:
                    traces[r] = s["blocks"]
                start(i)
        ready = [i for i, s in enumerate(slots) if s is not None and i not in pending and not s["resetting"]]
        need = [i for i in ready if not slots[i]["acts"]]
        if need:
            obs = np.stack([np.stack(slots[i]["hist"]) for i in need]).astype(np.float32)
            acts, ks = policy(obs)
            for j, i in enumerate(need):
                slots[i]["acts"] = list(acts[j, :n_act])
                slots[i]["blocks"].append(int(ks[j]))
        for i in ready:
            pool.conns[i].send(("step", slots[i]["acts"].pop(0)))
            pending.add(i)
    # mean blocks per policy call over all control steps of all rollouts (each call covers n_act env steps)
    return {"success_rate": float(np.mean(res["success"])), "n": n_rollouts,
            "mean_blocks": tot_blocks[0] / max(1, tot_blocks[1]), "success": res["success"], "length": res["length"],
            "blocks_per_rollout": res["blocks"], "traces": traces, "seconds": time.time() - t0}
