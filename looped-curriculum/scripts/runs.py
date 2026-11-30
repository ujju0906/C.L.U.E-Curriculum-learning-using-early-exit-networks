"""Map a SLURM array index to (arm, seed, out_dir, overrides). Index = arm_i * n_seeds + seed_i.

Usage: python scripts/runs.py <index> [extra key=value ...]   -> prints one line for `read` in bash
       python scripts/runs.py list
"""
import sys

import yaml

SEEDS = [0, 1, 2]
ARMS = yaml.safe_load(open("configs/arms.yaml"))
NAMES = list(ARMS)


def run(idx: int, extra=()):
    arm, seed = NAMES[idx // len(SEEDS)], SEEDS[idx % len(SEEDS)]
    sets = [f"{k}={v}" for k, v in ARMS[arm].items()] + list(extra)
    tag = "" if not extra else "_" + "_".join(e.replace("=", "") for e in extra)
    return arm, seed, f"results/{arm}{tag}/seed{seed}", sets


if __name__ == "__main__":
    if sys.argv[1] == "list":
        for i in range(len(NAMES) * len(SEEDS)):
            print(i, *run(i)[:3])
    else:
        arm, seed, out, sets = run(int(sys.argv[1]), sys.argv[2:])
        print(arm, seed, out, " ".join(sets))
