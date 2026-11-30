#!/bin/bash
#SBATCH -J clue-vit_resnet_scorer
#SBATCH -p gpu-highvram,gpu-preempt-highvram
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -A pi_bashima_umass_edu
#SBATCH -o /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/clue-xarch/logs/vit_resnet_scorer/%x-%A_%a.out
#SBATCH --constraint=l40s|a40|a100|h100
#SBATCH --exclude=gpu010
set -euo pipefail
cd /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/clue-xarch
source /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/venvs/clue/bin/activate
export PYTHONPATH=$PWD/src PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
python -c 'import torch; assert torch.cuda.is_available(), "no CUDA"; torch.zeros(1).cuda(); print(torch.__version__, torch.cuda.get_device_name(0))'
CFGS=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" configs/generated/vit_resnet_scorer/tasks.txt)
echo "task $SLURM_ARRAY_TASK_ID: $CFGS"
python -m clue.train --config $CFGS
