#!/bin/bash -l
#SBATCH -J clue3-latency
#SBATCH -p gpu-highvram,gpu-preempt-highvram
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --exclude=gpu010,gpu035
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -A pi_bashima_umass_edu
#SBATCH -o /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/adaptive_curriculum/logs/clue_v3/%x-%j.out
set -euo pipefail
cd /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/adaptive_curriculum
source /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/venvs/clue/bin/activate
export PYTHONPATH=$PWD PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name --format=csv,noheader
python -m clue_v3.evaluation.latency --runs results/clue_v3/joint/pilot/A/s0 results/clue_v3/joint/pilot/B/s0 results/clue_v3/joint/pilot/C/s0 results/clue_v3/joint/pilot/D/s0 --out results/clue_v3/joint/pilot/latency.json
