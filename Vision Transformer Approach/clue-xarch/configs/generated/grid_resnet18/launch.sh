#!/bin/bash
set -euo pipefail
cd /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/clue-xarch
mkdir -p logs/grid_resnet18
TJ=$(sbatch --parsable --array=0-14%12 configs/generated/grid_resnet18/train.sbatch)
echo "train job $TJ"
