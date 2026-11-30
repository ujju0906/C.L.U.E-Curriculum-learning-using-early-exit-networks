"""Generate merged run configs, tasks.txt, an sbatch file and launch.sh for a sweep.

    python scripts/make_sweep.py configs/sweeps/main.yaml
"""
import copy
import pathlib
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent


def merge(a, b):
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def main(sweep_path):
    sw = yaml.safe_load(open(sweep_path))
    base = yaml.safe_load(open(ROOT / "configs/base.yaml"))
    name = sw["name"]
    gen = ROOT / "configs/generated" / name
    gen.mkdir(parents=True, exist_ok=True)
    paths = []
    for seed in sw["seeds"]:                      # seed-major: first tasks = one full comparison
        for arm, ov in sw["arms"].items():
            cfg = merge(merge(base, sw.get("overrides")), ov)
            run = f"{arm}_s{seed}"
            cfg.update(name=run, arm=arm, seed=seed, sweep=name, out_dir=f"{sw['results_root']}/{arm}/s{seed}")
            p = gen / f"{run}.yaml"
            yaml.safe_dump(cfg, open(p, "w"), sort_keys=False)
            paths.append(str(p.relative_to(ROOT)))
    k = sw.get("runs_per_task", 1)
    tasks = [" ".join(paths[i:i + k]) for i in range(0, len(paths), k)]
    (gen / "tasks.txt").write_text("\n".join(tasks) + "\n")
    tmpl = (ROOT / "slurm/train_array.sbatch.tmpl").read_text()
    sb = gen / "train_array.sbatch"
    sb.write_text(tmpl.replace("{SWEEP}", name).replace("{TIME}", sw["time"]))
    launch = gen / "launch.sh"
    launch.write_text("#!/bin/bash\nset -e\ncd /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/adaptive_curriculum\n"
                      f"mkdir -p logs/{name}\nsbatch --parsable --array=0-{len(tasks) - 1} {sb.relative_to(ROOT)}\n")
    print(f"{len(paths)} runs in {len(tasks)} tasks -> {gen}")
    print(f"launch on Unity: bash {launch.relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1])
