"""Gate 0 statistics (spec 2) and the shared statistics helpers (t CIs, paired bootstrap).

    python -m cluerobo.analysis gate0 --run results/gate0/can/shuffled/s0 [--taus 0.02 0.05 0.1 0.2 0.3 0.5]

Writes <run>/gate0.json. Depth is recomputed with a clean eval-mode pass over ALL training samples of the final
shuffled checkpoint, for every candidate tau_train. tau_train is calibrated on this (shuffled) run only: the tau with
the highest normalized entropy of the depth histogram (the least degenerate one). The verdict uses that tau.

Verdict rules (spec 2, Gate 0), operationalized:
  A  near-gripper mean depth >= 3 AND 1 <= far mean depth <= 2      (near = within +-5 steps of an open/close)
  B  Spearman rho(depth, final per-step action error) >= 0.3         (error = mean over chunk of L2, normalized)
  PASS    A and B
  PIVOT   not PASS, and depth separates operators more than it separates near/far gripper steps:
          Cohen's d(worse vs better) > max(Cohen's d(near vs far), 0.2)
  PARTIAL exactly one of A, B (spec does not define this case: report and let the team decide)
  FAIL    neither A nor B (and no PIVOT)
"""
import argparse
import json
import math
import pathlib

import numpy as np
import torch


# ---------------------------------------------------------------- stats helpers
def t_ci(x, conf=0.95):
    """Mean and half-width of the t-distribution CI over seeds. Half-width is nan for n < 2."""
    from scipy import stats
    x = np.asarray([v for v in x if v is not None], dtype=float)
    n = len(x)
    if n == 0:
        return float("nan"), float("nan")
    if n < 2:
        return float(x.mean()), float("nan")
    return float(x.mean()), float(stats.t.ppf(0.5 + conf / 2, n - 1) * x.std(ddof=1) / math.sqrt(n))


def paired_bootstrap(a, b, n_boot=10_000, seed=0):
    """a, b: arrays (n_seeds, n_rollouts) of per-rollout success (0/1), same rollout reset seeds in both arms and
    seeds matched by index. Resample seeds, then rollouts, with replacement, using the SAME indices for both arms.
    Returns mean difference (a - b), 95% CI, and a two-sided bootstrap p-value."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, (a.shape, b.shape)
    S, R = a.shape
    rng = np.random.default_rng(seed)
    si = rng.integers(0, S, (n_boot, S))
    ri = rng.integers(0, R, (n_boot, S, R))
    da = a[si[:, :, None], ri].mean((1, 2))
    db = b[si[:, :, None], ri].mean((1, 2))
    d = da - db
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {"diff": float(a.mean() - b.mean()), "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "p": float(min(1.0, p))}


def cohen_d(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or len(y) < 2:
        return float("nan")
    s = math.sqrt(((len(x) - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1)) / (len(x) + len(y) - 2))
    return float((x.mean() - y.mean()) / s) if s > 0 else float("nan")


def norm_entropy(h):
    p = np.asarray(h, float)
    p = p[p > 0] / p.sum()
    return max(0.0, float(-(p * np.log(p)).sum() / math.log(len(h))))


# ---------------------------------------------------------------- Gate 0
def gate0(run_dir, taus, window=5, event_span=30, n_example=3):
    from scipy.stats import spearmanr
    from .data import LABEL_ID, DemoData
    from .depth import depth_from_dists, refresh_pass
    from .train import data_path, make_model
    run_dir = pathlib.Path(run_dir)
    cfg = json.load(open(run_dir / "config.json"))
    st = torch.load(run_dir / "final.pt", map_location="cpu", weights_only=False)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = DemoData(data_path(cfg), cfg["obs_keys"], "train", cfg["T_obs"], cfg["H"], window, stats=st["stats"],
                    max_demos=cfg.get("max_demos")).to(dev)
    model = make_model(cfg, st["obs_dim"], st["act_dim"]).to(dev)
    model.load_state_dict(st["model"])
    r = refresh_pass(model, data, tau=taus[0])
    D, err, err_l1 = r["dists"], r["final_l2"].numpy(), r["final_l1"].numpy()
    m = data.meta
    near, label = m["near_gripper_event"], m["label"]
    K = D.shape[1]
    out = {"run": str(run_dir), "task": cfg["task"], "N": int(data.N), "window": window,
           "per_exit_train_l1": r["per_exit_l1"], "near_share": float(near.mean()), "by_tau": {}}
    for tau in taus:
        dep = depth_from_dists(D.clone(), tau).numpy()
        h = np.bincount(dep, minlength=K + 1)[1:].tolist()
        rho = spearmanr(dep, err).correlation
        res = {"hist": h, "norm_entropy": norm_entropy(h), "mean_depth": float(dep.mean()),
               "near_mean": float(dep[near].mean()), "far_mean": float(dep[~near].mean()),
               "spearman_depth_err": float(rho) if rho == rho else float("nan"),
               "spearman_depth_err_l1": float(spearmanr(dep, err_l1).correlation),
               "d_near_vs_far": cohen_d(dep[near], dep[~near]),
               "d_worse_vs_better": cohen_d(dep[label == LABEL_ID["worse"]], dep[label == LABEL_ID["better"]]),
               "mean_by_label": {k: float(dep[label == v].mean()) for k, v in LABEL_ID.items()},
               "hist_by_label": {k: np.bincount(dep[label == v], minlength=K + 1)[1:].tolist()
                                 for k, v in LABEL_ID.items()}}
        A = res["near_mean"] >= 3 and 1 <= res["far_mean"] <= 2
        B = res["spearman_depth_err"] >= 0.3
        pivot = (res["d_worse_vs_better"] > max(res["d_near_vs_far"], 0.2))
        res["criterion_A_gripper"], res["criterion_B_spearman"] = bool(A), bool(B)
        res["verdict"] = "PASS" if A and B else ("PIVOT" if pivot else ("PARTIAL" if A or B else "FAIL"))
        out["by_tau"][f"{tau:g}"] = res
    # calibration: least degenerate histogram on this shuffled run
    best = max(out["by_tau"], key=lambda k: out["by_tau"][k]["norm_entropy"])
    out["tau_train_calibrated"] = float(best)
    out["verdict"] = out["by_tau"][best]["verdict"]
    dep = depth_from_dists(D.clone(), float(best)).numpy()
    # event-locked mean depth: offset from each gripper event (all events of all demos)
    offs = np.arange(-event_span, event_span + 1)
    acc, cnt = np.zeros(len(offs)), np.zeros(len(offs))
    for d_id in range(len(data.demos)):
        ii = np.nonzero(m["demo_id"] == d_id)[0]
        ev = np.nonzero(m["dist_to_gripper_event"][ii] == 0)[0]      # gripper open/close steps of this demo
        for e in ev:
            for j, o in enumerate(offs):
                if 0 <= e + o < len(ii):
                    acc[j] += dep[ii[e + o]]; cnt[j] += 1
    out["event_locked"] = {"offsets": offs.tolist(), "mean_depth": [float(a / c) if c > 0 else None for a, c in zip(acc, cnt)],
                           "count": cnt.tolist()}
    el = np.array([np.nan if v is None else v for v in out["event_locked"]["mean_depth"]], float)
    out["rises_at_grasp"] = bool(np.nanmean(el[np.abs(offs) <= window]) > np.nanmean(el[np.abs(offs) > 2 * window]))
    # example episodes: one demo per operator label (first with >= 2 gripper events)
    ex = []
    for lab, v in LABEL_ID.items():
        for d_id in np.nonzero(data.demo_label == v)[0]:
            ii = np.nonzero(m["demo_id"] == d_id)[0]
            ev = np.nonzero(m["dist_to_gripper_event"][ii] == 0)[0]
            if len(ev) >= 1:
                ex.append({"demo": data.demos[d_id], "label": lab, "depth": dep[ii].tolist(),
                           "err": err[ii].tolist(), "events": ev.tolist()})
                break
        if len(ex) >= n_example:
            break
    out["examples"] = ex
    # scatter subsample for the figure
    rng = np.random.default_rng(0)
    sub = rng.choice(data.N, min(5000, data.N), replace=False)
    out["scatter"] = {"depth": dep[sub].tolist(), "err": err[sub].tolist(), "label": label[sub].tolist()}
    # on-the-fly (training-pass, dropout on) depth vs clean depth at the same tau, if saved
    if (run_dir / "depth_final.pt").exists() and float(best) == cfg["depth"]["tau_train"]:
        live = torch.load(run_dir / "depth_final.pt", weights_only=False)["depth"].numpy()
        out["spearman_live_vs_clean"] = float(spearmanr(live, dep).correlation)
    json.dump(out, open(run_dir / "gate0.json", "w"), indent=1)
    b = out["by_tau"][best]
    print(f"[gate0] {cfg['task']}: tau_train* = {best}  verdict {out['verdict']}  hist {b['hist']}  "
          f"near {b['near_mean']:.2f} far {b['far_mean']:.2f}  rho {b['spearman_depth_err']:.3f}  "
          f"d(near,far) {b['d_near_vs_far']:.2f}  d(worse,better) {b['d_worse_vs_better']:.2f}  "
          f"rises_at_grasp {out['rises_at_grasp']}")
    for k, v in out["by_tau"].items():
        print(f"   tau {k:>5}: hist {v['hist']} H {v['norm_entropy']:.2f} near {v['near_mean']:.2f} "
              f"far {v['far_mean']:.2f} rho {v['spearman_depth_err']:.3f} -> {v['verdict']}")
    return out


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("gate0")
    g.add_argument("--run", required=True, nargs="+")
    g.add_argument("--taus", type=float, nargs="+", default=[0.02, 0.05, 0.1, 0.2, 0.3, 0.5])
    a = ap.parse_args()
    if a.cmd == "gate0":
        for r in a.run:
            gate0(r, a.taus)


if __name__ == "__main__":
    main()
