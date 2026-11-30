#!/usr/bin/env python3
"""Expand a sweep YAML into run configs + a SLURM array (or a GNU-parallel job list).

    python scripts/launch_grid.py configs/sweeps/<name>.yaml            # write files, print commands
    python scripts/launch_grid.py configs/sweeps/<name>.yaml --local    # also write a joblist for GNU parallel

Writes, relative to the project root:
    configs/generated/<name>/run_XXXX.yaml   one per run
    configs/generated/<name>/tasks.txt       one line per array task (space-separated configs)
    configs/generated/<name>/score.sbatch    scoring pre-step (array, one task per scorer), if any
    configs/generated/<name>/train.sbatch    training array
    configs/generated/<name>/launch.sh       sbatch commands with afterok dependency
Nothing is submitted by this script. Runs whose eval.json exists skip themselves at run time.

Sweep YAML keys:
    name, base: {...fixed run keys...}, grid: {key: [values]}  (cartesian product),
    extra_runs: [ {...}, ... ]   (appended verbatim on top of base),
    scoring: [ {arch, seed, ref_epochs: [..]}, ... ],
    slurm: {partition, gres, constraint, exclude, cpus, mem, account, venv, code_root, runs_per_task,
            max_parallel, time, score_time, sec_per_epoch: {arch: s}}
"""
import argparse
import itertools
import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def expand(sw):
    base = sw.get("base", {})
    grid = sw.get("grid", {})
    runs = []
    if grid:
        keys = list(grid)
        for vals in itertools.product(*[grid[k] for k in keys]):
            r = dict(base); r.update(dict(zip(keys, vals)))
            runs.append(r)
    for e in sw.get("extra_runs", []) or []:
        r = dict(base); r.update(e); runs.append(r)
    # longest first so packed tasks have similar lengths and the long ones start first
    runs.sort(key=lambda r: (-r["budget"], r.get("arch", ""), r.get("arm", ""), r.get("seed", 0)))
    return runs


def hms(sec):
    sec = int(math.ceil(sec / 60.0) * 60)
    return f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:00"


def header(name, job, sl, time):
    lines = ["#!/bin/bash", f"#SBATCH -J {job}", f"#SBATCH -p {sl['partition']}",
             f"#SBATCH --gres={sl['gres']}", f"#SBATCH -c {sl['cpus']}", f"#SBATCH --mem={sl['mem']}",
             f"#SBATCH -t {time}", f"#SBATCH -A {sl['account']}",
             f"#SBATCH -o {sl['code_root']}/logs/{name}/%x-%A_%a.out"]
    if sl.get("constraint"):
        lines.append(f"#SBATCH --constraint={sl['constraint']}")
    if sl.get("exclude"):  # known-bad nodes, e.g. gpu010 ("CUDA-capable device(s) is/are busy or unavailable")
        lines.append(f"#SBATCH --exclude={sl['exclude']}")
    lines += ["set -euo pipefail", f"cd {sl['code_root']}", f"source {sl['venv']}/bin/activate",
              "export PYTHONPATH=$PWD/src PYTHONUNBUFFERED=1",
              "nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true",
              "python -c 'import torch; assert torch.cuda.is_available(), \"no CUDA\"; torch.zeros(1).cuda(); "
              "print(torch.__version__, torch.cuda.get_device_name(0))'"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep")
    ap.add_argument("--local", action="store_true", help="also write joblist.txt for GNU parallel")
    a = ap.parse_args()
    sw = yaml.safe_load(Path(a.sweep).read_text())
    name, sl = sw["name"], sw["slurm"]
    gen = ROOT / "configs" / "generated" / name
    gen.mkdir(parents=True, exist_ok=True)
    for old in gen.glob("run_*.yaml"):
        old.unlink()

    runs = expand(sw)
    paths = []
    for i, r in enumerate(runs):
        p = gen / f"run_{i:04d}.yaml"
        p.write_text(yaml.safe_dump(r, sort_keys=False))
        paths.append(p.relative_to(ROOT).as_posix())

    if sl.get("epochs_per_task"):  # greedy packing (runs are sorted longest first) up to N epochs per task
        cap = int(sl["epochs_per_task"])
        tasks, task_runs = [], []
        for p, r in zip(paths, runs):
            if tasks and sum(x["budget"] for x in task_runs[-1]) + r["budget"] <= cap:
                tasks[-1].append(p); task_runs[-1].append(r)
            else:
                tasks.append([p]); task_runs.append([r])
        k = f"<= {cap} epochs"
    else:
        k = int(sl.get("runs_per_task", 1))
        tasks = [paths[i:i + k] for i in range(0, len(paths), k)]
        task_runs = [runs[i:i + k] for i in range(0, len(runs), k)]
    (gen / "tasks.txt").write_text("\n".join(" ".join(t) for t in tasks) + "\n")

    # time limit: explicit, or estimated from sec_per_epoch (x1.5 margin + 10 min)
    spe = sl.get("sec_per_epoch") or {}
    est = [sum(r["budget"] * spe.get(r["arch"], 0) for r in tr) for tr in task_runs]
    time = sl.get("time") or hms(max(est) * 1.5 + 600)
    gpu_hours = sum(est) / 3600.0

    (ROOT / "logs" / name).mkdir(parents=True, exist_ok=True)
    tr = header(name, f"clue-{name}", sl, time)
    tr += f'CFGS=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" configs/generated/{name}/tasks.txt)\n'
    tr += 'echo "task $SLURM_ARRAY_TASK_ID: $CFGS"\npython -m clue.train --config $CFGS\n'
    (gen / "train.sbatch").write_text(tr)

    scoring = sw.get("scoring") or []
    launch = ["#!/bin/bash", "set -euo pipefail", f"cd {sl['code_root']}", f"mkdir -p logs/{name}"]
    dep = ""
    if scoring:
        lines = []
        for s in scoring:
            for E in s["ref_epochs"]:
                lines.append(f"--arch {s['arch']} --seed {s.get('seed', 0)} --ref-epochs {E} "
                             f"--dataset {sw['base'].get('dataset', 'cifar10')} "
                             f"--data-root {sw['base']['data_root']} --cache-root {sw['base']['cache_root']} "
                             f"--num-workers {sw['base'].get('num_workers', 4)}")
        (gen / "score_tasks.txt").write_text("\n".join(lines) + "\n")
        sc = header(name, f"clue-{name}-score", sl, sl.get("score_time", "01:00:00"))
        sc += f'ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" configs/generated/{name}/score_tasks.txt)\n'
        sc += 'echo "score task $SLURM_ARRAY_TASK_ID: $ARGS"\npython -m clue.scoring $ARGS\n'
        (gen / "score.sbatch").write_text(sc)
        launch.append(f"SJ=$(sbatch --parsable --array=0-{len(lines) - 1} configs/generated/{name}/score.sbatch)")
        launch.append('echo "scoring job $SJ"')
        if sw.get("score_dependency", True):
            dep = "--dependency=afterok:$SJ "
    mp = sl.get("max_parallel")
    arr = f"0-{len(tasks) - 1}" + (f"%{mp}" if mp else "")
    launch.append(f"TJ=$(sbatch --parsable {dep}--array={arr} configs/generated/{name}/train.sbatch)")
    launch.append('echo "train job $TJ"')
    (gen / "launch.sh").write_text("\n".join(launch) + "\n")

    if a.local:
        (gen / "joblist.txt").write_text("\n".join(f"PYTHONPATH=src python -m clue.train --config {p}"
                                                   for p in paths) + "\n")

    n_score = sum(len(s["ref_epochs"]) for s in scoring)
    print(f"[{name}] {len(runs)} runs -> {len(tasks)} array tasks ({k} per task), time limit {time}; "
          f"+ {n_score} scoring tasks")
    if spe:
        print(f"[{name}] estimated training GPU-hours (excl. scoring, margin): {gpu_hours:.1f}")
    print(f"  files: {gen.relative_to(ROOT)}/")
    print(f"  launch on Unity:  bash {sl['code_root']}/configs/generated/{name}/launch.sh")


if __name__ == "__main__":
    main()
