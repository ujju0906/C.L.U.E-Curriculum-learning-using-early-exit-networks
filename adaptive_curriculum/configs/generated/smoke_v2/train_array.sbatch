#!/bin/bash -l
#SBATCH -J cee-smoke_v2
#SBATCH -p gpu-highvram,gpu-preempt-highvram
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s|a100
#SBATCH --exclude=gpu010
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:20:00
#SBATCH --requeue
#SBATCH -A pi_bashima_umass_edu
#SBATCH -o /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/adaptive_curriculum/logs/smoke_v2/%x-%A_%a.out
set -euo pipefail
cd /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/adaptive_curriculum
source /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/venvs/clue/bin/activate
export PYTHONPATH=$PWD PYTHONUNBUFFERED=1

# Fail fast on a bad node instead of silently training on CPU.
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
python -c 'import torch; assert torch.cuda.is_available(), "no CUDA"; torch.zeros(1).cuda(); print(torch.__version__, torch.cuda.get_device_name(0))'

CFGS=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" configs/generated/smoke_v2/tasks.txt)
echo "task $SLURM_ARRAY_TASK_ID on $(hostname): $CFGS"
for c in $CFGS; do
  python -m cifar10_early_exit.train --config "$c"   # skips if eval.json exists, resumes from ckpt.pt
done
