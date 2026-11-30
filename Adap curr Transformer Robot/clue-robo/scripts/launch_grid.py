"""Map an array index to (task, arm, seed) of a grid and run it (spec 7).

    python scripts/launch_grid.py --grid configs/main_grid.yaml --list          # print the index mapping
    python scripts/launch_grid.py --grid configs/main_grid.yaml --index 7       # run one (skips if eval.json exists)
    python scripts/launch_grid.py --grid configs/main_grid.yaml --index 7 --set depth.tau_train=0.05

Order is task-major, then seed, then arm, so the first indices form complete comparisons (Can, Square, then Lift).
"""
import argparse
import copy
import pathlib
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def merge(a, b):
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def set_dotted(cfg, kv):
    k, v = kv.split("=", 1)
    d = cfg
    *path, last = k.split(".")
    for p in path:
        d = d[p]
    d[last] = yaml.safe_load(v)


def grid_runs(grid_path, sets=()):
    g = yaml.safe_load(open(grid_path))
    base = yaml.safe_load(open(ROOT / "configs/base.yaml"))
    runs = []
    for task in g["tasks"]:
        for seed in g["seeds"]:
            for arm, ov in g["arms"].items():
                cfg = merge(merge(base, g.get("overrides")), ov)
                cfg.update(task=task, arm=arm, seed=seed, grid=g["name"],
                           name=f"{g['name']}/{task}/{arm}/s{seed}",
                           out_dir=f"{g['results_root']}/{task}/{arm}/s{seed}")
                for kv in sets:
                    set_dotted(cfg, kv)
                runs.append(cfg)
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--index", type=int)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    runs = grid_runs(a.grid, a.set)
    if a.list or a.index is None:
        for i, c in enumerate(runs):
            done = (ROOT / c["out_dir"] / "eval.json").exists()
            print(f"{i:3d}  {c['task']:7s} {c['arm']:13s} s{c['seed']}  {'DONE' if done else ''}")
        print(f"{len(runs)} runs")
        return
    from cluerobo.train import run
    run(runs[a.index])


if __name__ == "__main__":
    main()
