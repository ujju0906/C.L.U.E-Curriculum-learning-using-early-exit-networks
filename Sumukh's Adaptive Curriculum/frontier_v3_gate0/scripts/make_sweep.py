"""Expand configs/sweeps/frontier_v3.yaml into per-run configs and task lists.

Variants:
  main    45 runs -> configs/generated/frontier_v3/, tasks_phase1.txt (5 F0 then 30 joint, seed-major),
          tasks_phase2.txt (10 frozen)
  smoke   every arm, seed 0, 2 epochs, 2000 train images -> results/smoke/, tasks_smoke_phase{1,2}.txt
  timing  J_exit_f25, 2 epochs, full data, copies for max_parallel in {1,2,3} -> results/timing/

Task line format: <arm> <seed> <config path> <out dir>
"""
import argparse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def run_cfg(sw, arm, seed, epochs, out_dir, backbone_dir=None, subset=None):
    cfg = dict(sw["common"])
    cfg.update({"arm": arm["name"], "seed": seed, "regime": arm["regime"], "score": arm["score"],
                "phi": arm["phi"], "epochs": epochs, "out_dir": out_dir, "data_root": sw["data_root"],
                "split_path": sw["split_path"], "train_subset": subset})
    if arm["regime"] == "frozen":
        cfg["backbone_ckpt"] = f"{backbone_dir}/F0_backbone/s{seed}/final.pt"
    return cfg


def write(cfg, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=True))


def line(cfg, path):
    return f"{cfg['arm']} {cfg['seed']} {path.relative_to(ROOT)} {cfg['out_dir']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default=str(ROOT / "configs/sweeps/frontier_v3.yaml"))
    ap.add_argument("--variant", choices=["main", "smoke", "timing"], default="main")
    a = ap.parse_args()
    sw = yaml.safe_load(Path(a.sweep).read_text())
    arms = {x["name"]: x for x in sw["arms"]}
    joint = [x for x in sw["arms"] if x["regime"] == "joint"]
    frozen = [x for x in sw["arms"] if x["regime"] == "frozen"]

    if a.variant == "main":
        gen = ROOT / "configs/generated" / sw["name"]
        res = sw["results_root"]
        p1, p2 = [], []
        for s in sw["seeds"]:
            c = run_cfg(sw, arms["F0_backbone"], s, sw["epochs"]["backbone"], f"{res}/F0_backbone/s{s}")
            write(c, gen / f"F0_backbone_s{s}.yaml")
            p1.append(line(c, gen / f"F0_backbone_s{s}.yaml"))
        for s in sw["seeds"]:  # seed-major
            for arm in joint:
                c = run_cfg(sw, arm, s, sw["epochs"]["joint"], f"{res}/{arm['name']}/s{s}")
                write(c, gen / f"{arm['name']}_s{s}.yaml")
                p1.append(line(c, gen / f"{arm['name']}_s{s}.yaml"))
        for s in sw["seeds"]:
            for arm in frozen:
                c = run_cfg(sw, arm, s, sw["epochs"]["frozen"], f"{res}/{arm['name']}/s{s}", backbone_dir=res)
                write(c, gen / f"{arm['name']}_s{s}.yaml")
                p2.append(line(c, gen / f"{arm['name']}_s{s}.yaml"))
        (ROOT / "tasks_phase1.txt").write_text("\n".join(p1) + "\n")
        (ROOT / "tasks_phase2.txt").write_text("\n".join(p2) + "\n")
        print(f"phase1={len(p1)} phase2={len(p2)} total={len(p1) + len(p2)}")
        assert len(p1) == 35 and len(p2) == 10

    elif a.variant == "smoke":
        gen, res = ROOT / "configs/generated/smoke", "results/smoke"
        p1, p2 = [], []
        for arm in sw["arms"]:
            c = run_cfg(sw, arm, 0, 2, f"{res}/{arm['name']}/s0", backbone_dir=res, subset=2000)
            write(c, gen / f"{arm['name']}_s0.yaml")
            (p2 if arm["regime"] == "frozen" else p1).append(line(c, gen / f"{arm['name']}_s0.yaml"))
        (ROOT / "tasks_smoke_phase1.txt").write_text("\n".join(p1) + "\n")
        (ROOT / "tasks_smoke_phase2.txt").write_text("\n".join(p2) + "\n")
        print(f"smoke phase1={len(p1)} phase2={len(p2)}")

    else:
        gen, res = ROOT / "configs/generated/timing", "results/timing"
        for mp in (1, 2, 3):
            lines = []
            for j in range(mp):
                c = run_cfg(sw, arms["J_exit_f25"], 0, 2, f"{res}/mp{mp}/copy{j}")
                write(c, gen / f"mp{mp}_copy{j}.yaml")
                lines.append(line(c, gen / f"mp{mp}_copy{j}.yaml"))
            (ROOT / f"tasks_timing_mp{mp}.txt").write_text("\n".join(lines) + "\n")
        print("timing task lists written")


if __name__ == "__main__":
    main()
