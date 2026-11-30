#!/bin/bash -l
# One grid run per array task (skips itself if eval.json exists, resumes from ckpt.pt -> resubmit-safe).
#   sbatch --array=0-44%10 --export=ALL,GRID=configs/main_grid.yaml slurm/train_array.sbatch
#   optional: SETS="--set depth.tau_train=0.05"
#SBATCH -J clue-ee
#SBATCH -p gpu-highvram,gpu-preempt-highvram
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s|a100
#SBATCH --exclude=gpu010,gpu035
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 12:00:00
#SBATCH --requeue
#SBATCH -A pi_bashima_umass_edu
#SBATCH -o /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/clue-robo/logs/%x-%A_%a.out
set -euo pipefail
cd /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/clue-robo
source /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/venvs/clue-robo/bin/activate
export PYTHONPATH=$PWD/src PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYTHONWARNINGS=ignore
GRID=${GRID:-configs/main_grid.yaml}
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
python -c 'import torch; assert torch.cuda.is_available(), "no CUDA"; torch.zeros(1).cuda(); print(torch.__version__, torch.cuda.get_device_name(0))'
echo "task $SLURM_ARRAY_TASK_ID on $(hostname): grid $GRID ${SETS:-}"
python scripts/launch_grid.py --grid "$GRID" --list | sed -n "$((SLURM_ARRAY_TASK_ID+1))p"
python scripts/launch_grid.py --grid "$GRID" --index "$SLURM_ARRAY_TASK_ID" ${SETS:-}
