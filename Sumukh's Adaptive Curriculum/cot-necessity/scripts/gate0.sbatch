#!/bin/bash -l
#SBATCH -J gate0
#SBATCH -p gpu-highvram
#SBATCH --gres=gpu:1
#SBATCH --constraint="l40s|a100-80g"
#SBATCH --exclude=gpu010
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -A pi_bashima_umass_edu
#SBATCH -o logs/%x-%j.out
# Submit from ~/cot-necessity:  sbatch scripts/gate0.sbatch
# Smoke run (10 questions) then full run, in one job. Every stage is resumable: resubmitting skips finished work.
set -euo pipefail
cd ~/cot-necessity
W=/work/pi_bashima_umass_edu/$USER
source "$W/venvs/cotnec/bin/activate"
export HF_HOME=$W/hf_cache PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1   # model + dataset are pre-downloaded by scripts/prefetch.sbatch

echo "job $SLURM_JOB_ID on $(hostname) at $(date -Is); code $(git rev-parse HEAD 2>/dev/null || echo no-git)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())"
python -c "import vllm, transformers; print('vllm', vllm.__version__, 'transformers', transformers.__version__)"

QWEN3_TOKENIZER=$HF_HOME/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c python -m pytest -q tests
python -m src.pipeline --config configs/gate0.yaml --smoke
python -m src.pipeline --config configs/gate0.yaml
echo "finished at $(date -Is)"
