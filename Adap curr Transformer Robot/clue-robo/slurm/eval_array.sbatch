#!/bin/bash -l
# CPU-only re-evaluation of finished runs (final.pt present). One run dir per line of RUNS file.
#   ls -d results/main/*/*/s* > runs.txt; sbatch --array=0-44 --export=ALL,RUNS=runs.txt slurm/eval_array.sbatch
#SBATCH -J clue-eval
#SBATCH -p cpu
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 08:00:00
#SBATCH -A pi_bashima_umass_edu
#SBATCH -o /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/clue-robo/logs/%x-%A_%a.out
set -euo pipefail
cd /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/clue-robo
source /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/venvs/clue-robo/bin/activate
export PYTHONPATH=$PWD/src PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
RUN=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" "$RUNS")
python -m cluerobo.evaluate --run "$RUN"
