"""Generate configs + Slurm array + launch.sh for a joint-training sweep. Does NOT submit (run launch.sh after the gate).

    python -m clue_v3.scripts.run_grid clue_v3/configs/joint_lam_pilot.yaml

Sweep YAML: name, results_root, seeds, time, runs_per_task, base (full run config), arms {arm: overrides}.
The matched-accuracy target of each seed is frozen from Phase 1: R0 (e40 shuffled, same seed) validation full-depth
accuracy minus `target_drop`, read from results/clue_v3/phase1/summary.csv.
"""
import copy
import csv
import pathlib
import sys

import yaml

WORK = "/work/pi_bashima_umass_edu/ukonanurvina_umass_edu/adaptive_curriculum"
SBATCH = """#!/bin/bash -l
#SBATCH -J c3-{name}
#SBATCH -p gpu-highvram,gpu-preempt-highvram
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s|a100
#SBATCH --exclude=gpu010,gpu035
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t {time}
#SBATCH --requeue
#SBATCH -A pi_bashima_umass_edu
#SBATCH -o {work}/logs/clue_v3/{name}/%x-%A_%a.out
set -euo pipefail
cd {work}
source /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/venvs/clue/bin/activate
export PYTHONPATH=$PWD PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
python -c 'import torch; assert torch.cuda.is_available(), "no CUDA"; torch.zeros(1).cuda(); print(torch.__version__, torch.cuda.get_device_name(0))'
CFGS=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" configs/generated/clue_v3_{name}/tasks.txt)
echo "task $SLURM_ARRAY_TASK_ID on $(hostname): $CFGS"
python -m clue_v3.training.train_joint --config $CFGS     # each run skips if eval.json exists, resumes from ckpt.pt
"""


def merge(a, b):
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = merge(out.get(k, {}), v) if isinstance(v, dict) else v
    return out


def targets(drop, path="results/clue_v3/phase1/summary.csv"):
    return {int(r["seed"]): float(r["full_depth_acc"]) - drop for r in csv.DictReader(open(path))
            if r["budget"] == "e40" and r["arm"] == "shuffled"}


def main(sweep_path):
    sw = yaml.safe_load(open(sweep_path))
    name = sw["name"]
    gen = pathlib.Path(f"configs/generated/clue_v3_{name}")
    gen.mkdir(parents=True, exist_ok=True)
    tg = targets(sw["base"]["target"]["drop"])
    paths = []
    for seed in sw["seeds"]:                                   # seed-major: a partial array still pairs arms
        for arm, over in sw["arms"].items():
            c = merge(sw["base"], over)
            c.update({"name": f"{name}/{arm}/s{seed}", "arm": arm, "seed": seed,
                      "out_dir": f"{sw['results_root']}/{arm}/s{seed}"})
            c["target"]["acc"] = tg[seed]
            if c["curriculum"]["kind"] != "uniform":
                c["curriculum"]["score_cache"] = f"results/clue_v3/cache/e40/shuffled/s{seed}"
            p = gen / f"{arm}_s{seed}.yaml"
            p.write_text(yaml.safe_dump(c, sort_keys=False))
            paths.append(str(p))
    k = sw.get("runs_per_task", 1)
    tasks = [" ".join(paths[i:i + k]) for i in range(0, len(paths), k)]
    (gen / "tasks.txt").write_text("\n".join(tasks) + "\n")
    (gen / "train_array.sbatch").write_text(SBATCH.format(name=name, time=sw["time"], work=WORK))
    (gen / "launch.sh").write_text(f"mkdir -p logs/clue_v3/{name}\n"
                                   f"sbatch --array=0-{len(tasks) - 1} {gen}/train_array.sbatch\n")
    print(f"{len(paths)} runs in {len(tasks)} array tasks -> {gen}/  (launch: bash {gen}/launch.sh)")


if __name__ == "__main__":
    main(sys.argv[1])
