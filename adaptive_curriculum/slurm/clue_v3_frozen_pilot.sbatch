#!/bin/bash -l
#SBATCH -J clue3-frozen
#SBATCH -p cpu,cpu-preempt
#SBATCH -c 8
#SBATCH --mem=24G
#SBATCH -t 02:30:00
#SBATCH --requeue
#SBATCH -A pi_bashima_umass_edu
#SBATCH -o /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/adaptive_curriculum/logs/clue_v3/%x-%j.out
# Phase 2-3 frozen-gate pilot (CPU). Resumable: every run skips if its eval.json exists.
set -euo pipefail
cd /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/adaptive_curriculum
source /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/venvs/clue/bin/activate
export PYTHONPATH=$PWD PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
time python -m clue_v3.scripts.frozen_pilot --cache results/clue_v3/cache --out results/clue_v3/frozen_pilot --workers 8
echo "[done] $(date -u)"
