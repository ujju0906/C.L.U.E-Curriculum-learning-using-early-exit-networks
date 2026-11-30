#!/bin/bash -l
#SBATCH -J lc-grpo
#SBATCH -p gpu-highvram
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 08:00:00
#SBATCH -A pi_bashima_umass_edu
#SBATCH -o logs/%x-%A_%a.out
# Usage: sbatch --array=0-11 slurm/train_array.sh   (index -> arm x seed, see scripts/runs.py)
set -euo pipefail
source $HOME/looped-curriculum/slurm/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
read ARM SEED OUT SETS < <(python scripts/runs.py ${SLURM_ARRAY_TASK_ID} ${EXTRA_SET:-})
echo "arm=$ARM seed=$SEED out=$OUT sets=$SETS"
python -m lc.rl.grpo --config configs/base.yaml --seed $SEED --out $OUT --set $SETS
