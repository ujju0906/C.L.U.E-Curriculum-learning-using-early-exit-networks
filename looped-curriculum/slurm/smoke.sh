#!/bin/bash -l
#SBATCH -J lc-smoke
#SBATCH -p gpu-highvram
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 01:00:00
#SBATCH -A pi_bashima_umass_edu
#SBATCH -o logs/%x-%j.out
# Tiny end-to-end run of the curriculum arm with real batch size, for timing + crash check.
set -euo pipefail
source $HOME/looped-curriculum/slurm/env.sh
rm -rf results/smoke
python -m lc.rl.grpo --config configs/base.yaml --seed 0 --out results/smoke \
  --set curriculum=adaptive_e2h lambda_schedule=linear_warmup steps=12 n_test=20 n_val=10 val_every=6 \
        "curriculum_kwargs={threshold: 0.5, frontier_frac: 0.75, window: 2, min_dwell: 3, max_dwell_frac: 0.25}"
nvidia-smi --query-gpu=memory.used --format=csv
