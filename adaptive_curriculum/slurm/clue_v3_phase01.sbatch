#!/bin/bash -l
#SBATCH -J clue3-phase01
#SBATCH -p gpu-highvram,gpu-preempt-highvram
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s|a100
#SBATCH --exclude=gpu010
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 01:00:00
#SBATCH --requeue
#SBATCH -A pi_bashima_umass_edu
#SBATCH -o /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/adaptive_curriculum/logs/clue_v3/%x-%j.out
# C.L.U.E. v3 Phase 0 + Phase 1: cache frozen v2 backbones' exit outputs, audit, oracle/failure analysis. Resumable:
# cache_exits skips runs whose meta.json exists; phase0/phase1/plots are cheap and rerun from the cache.
set -euo pipefail
cd /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/adaptive_curriculum
source /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/venvs/clue/bin/activate
export PYTHONPATH=$PWD PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
python -c 'import torch; assert torch.cuda.is_available(), "no CUDA"; torch.zeros(1).cuda(); print(torch.__version__, torch.cuda.get_device_name(0))'
R=results/clue_v3
time python -m clue_v3.data.cache_exits --roots results/c100/e40 results/c100/e15 --out $R/cache \
    --splits val test train --features-budgets e40
time python -m clue_v3.analysis.phase0 --roots results/c100/e40 results/c100/e15 --cache $R/cache --out $R/phase0
time python -m clue_v3.analysis.phase1 --cache $R/cache --out $R/phase1
python -m clue_v3.evaluation.plots --phase1 $R/phase1
echo "[done] $(date -u)"
