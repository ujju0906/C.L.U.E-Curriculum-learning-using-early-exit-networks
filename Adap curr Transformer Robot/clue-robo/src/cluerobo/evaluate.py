"""Final evaluation of one run (spec 5): tau sweep + forced per-exit success on the FINAL checkpoint, written to
eval.json (written last: it marks the run done).

    python -m cluerobo.evaluate --run <out_dir>         # re-evaluate a finished run (e.g. in a CPU-only job)

Conditions (each `final_rollouts` rollouts, same reset seeds for every run):
    tau in eval.taus      (0 = always 4 blocks, inf = always exit 1)
    exit_k for k = 2..K-1 (forced exit; exit_1 == tau inf and exit_K == tau 0, so they are not re-run)
"""
import argparse
import json
import math
import pathlib

import numpy as np
import torch

from .data import env_meta


def _tau_key(t):
    return "inf" if math.isinf(t) else f"{t:g}"


def final_eval(cfg, out, model=None, dev=None):
    from .rollout import EnvPool, Policy, run_rollouts
    from .train import data_path, make_model, write_json
    out = pathlib.Path(out)
    dev = dev or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st = torch.load(out / "final.pt", map_location="cpu", weights_only=False)
    if model is None:
        model = make_model(cfg, st["obs_dim"], st["act_dim"])
        model.load_state_dict(st["model"])
    model = model.to(dev).eval()
    ev = cfg["eval"]
    K = cfg["model"]["n_blocks"]
    taus = [float(t) for t in ev["taus"]]
    meta = json.load(open(out / "meta.json")) if (out / "meta.json").exists() else {}
    macs = meta.get("macs_per_exit")
    flops = meta.get("fvcore_flops_per_exit")
    partial_path = out / "eval_partial.json"
    res = json.load(open(partial_path)) if partial_path.exists() else {}
    pool = EnvPool(env_meta(data_path(cfg)), cfg["obs_keys"], ev["n_envs"])
    conds = [("tau", t) for t in taus] + [("exit", k) for k in range(2, K)]
    try:
        for kind, v in conds:
            key = f"tau_{_tau_key(v)}" if kind == "tau" else f"exit_{v}"
            if key in res:
                continue
            r = run_rollouts(pool, Policy(model, st["stats"], dev, (kind, v)), ev["final_rollouts"],
                             ev["horizon"][cfg["task"]], cfg["n_act"], cfg["T_obs"], ev["seed_base"],
                             record_trace=ev.get("record_traces", 5))
            r["blocks_frac"] = r["mean_blocks"] / K
            # cost(k) = embed + k * (block + head) is linear in k, so the mean cost per policy call is exactly
            # the interpolation at the mean block count
            if macs:
                r["mean_macs"] = float(np.interp(r["mean_blocks"], range(1, K + 1), macs))
            if isinstance(flops, list):
                r["mean_fvcore_flops"] = float(np.interp(r["mean_blocks"], range(1, K + 1), flops))
            res[key] = r
            print(f"[eval] {key}: success {r['success_rate']:.3f} blocks {r['mean_blocks']:.3f} "
                  f"({r['seconds']:.0f}s)", flush=True)
            write_json(res, partial_path)
    finally:
        pool.close()
    per_exit = {f"exit_{k}": res[f"exit_{k}"]["success_rate"] for k in range(2, K)}
    per_exit["exit_1"] = res["tau_inf"]["success_rate"] if "tau_inf" in res else None
    per_exit[f"exit_{K}"] = res["tau_0"]["success_rate"] if "tau_0" in res else None
    periodic = json.load(open(out / "periodic_eval.json")) if (out / "periodic_eval.json").exists() else []
    log = [json.loads(l) for l in open(out / "train_log.jsonl")] if (out / "train_log.jsonl").exists() else []
    final = {
        "run": cfg.get("name"), "task": cfg["task"], "arm": cfg["arm"], "seed": cfg["seed"],
        "conditions": res,
        "success_by_tau": {k: v["success_rate"] for k, v in res.items() if k.startswith("tau_")},
        "blocks_by_tau": {k: v["mean_blocks"] for k, v in res.items() if k.startswith("tau_")},
        "per_exit_success": {f"exit_{k}": per_exit[f"exit_{k}"] for k in range(1, K + 1)},
        "periodic": periodic,
        "last3_periodic_mean": float(np.mean([p["success_rate"] for p in periodic[-3:]])) if periodic else None,
        "ess_trace": [r.get("ess_frac") for r in log],
        "depth_hist_trace": [r.get("depth_hist") for r in log],
        "refresh_depth_hist_trace": {r["epoch"]: r["refresh_depth_hist"] for r in log if r.get("refresh")},
        "near_gripper_share_trace": [r.get("sampled_near_gripper_share") for r in log],
        "worse_share_trace": [r.get("sampled_worse_share") for r in log],
        "train_time_s": st.get("train_time_s"), "macs_per_exit": macs, "fvcore_flops_per_exit": flops,
    }
    write_json(final, out / "eval.json")
    partial_path.unlink(missing_ok=True)
    print(f"[done] {out}: success@tau0 {final['success_by_tau'].get('tau_0')} per-exit {final['per_exit_success']}",
          flush=True)
    return final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    cfg = json.load(open(pathlib.Path(a.run) / "config.json"))
    final_eval(cfg, a.run)


if __name__ == "__main__":
    main()
