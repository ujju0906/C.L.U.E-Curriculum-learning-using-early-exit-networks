#!/bin/bash -l
#SBATCH -J lc-untrained
#SBATCH -p gpu-highvram
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 01:00:00
#SBATCH -A pi_bashima_umass_edu
#SBATCH -o logs/%x-%j.out
set -euo pipefail
source $HOME/looped-curriculum/slurm/env.sh
python scripts/eval_untrained.py configs/base.yaml
