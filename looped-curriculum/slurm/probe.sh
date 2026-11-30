#!/bin/bash -l
#SBATCH -J lc-probe
#SBATCH -p gpu-highvram
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 01:30:00
#SBATCH -A pi_bashima_umass_edu
#SBATCH -o logs/%x-%j.out
set -euo pipefail
source $HOME/looped-curriculum/slurm/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/probe.py ByteDance/Ouro-1.4B 150
