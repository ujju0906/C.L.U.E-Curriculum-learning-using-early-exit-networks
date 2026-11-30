#!/bin/bash -l
# Phase 0: off-the-shelf robomimic BC-RNN (paper config) on <task>-MH low-dim.
#   sbatch --export=ALL,TASK=can slurm/baseline_bcrnn.sbatch
#SBATCH -J clue-bcrnn
#SBATCH -p gpu-highvram,gpu-preempt-highvram
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s|a100
#SBATCH --exclude=gpu010
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 1-00:00:00
#SBATCH --requeue
#SBATCH -A pi_bashima_umass_edu
#SBATCH -o /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/clue-robo/logs/%x-%j.out
set -euo pipefail
cd /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/clue-robo
source /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/venvs/clue-robo/bin/activate
export PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYTHONWARNINGS=ignore
TASK=${TASK:-can}
RM=$(python -c 'import robomimic,os;print(os.path.dirname(robomimic.__file__))')
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
python $RM/scripts/generate_paper_configs.py --config_dir $PWD/configs/robomimic_paper     --dataset_dir $PWD/data --output_dir $PWD/results/baseline > /dev/null
CFG=configs/robomimic_paper/core/$TASK/mh/low_dim/bc_rnn.json
# low-dim run: no video rendering (would need EGL + egl_probe); keep everything else as in the paper config
python - "$CFG" <<'PY'
import json, sys
p = sys.argv[1]; c = json.load(open(p))
c["experiment"]["render_video"] = False
json.dump(c, open(p, "w"), indent=4)
print("config:", p, "epochs", c["train"]["num_epochs"], "rollout", c["experiment"]["rollout"], "data", c["train"]["data"])
PY
# robomimic creates a new timestamped dir each start; a requeue therefore restarts from scratch (it has no resume)
python $RM/scripts/train.py --config "$CFG"
