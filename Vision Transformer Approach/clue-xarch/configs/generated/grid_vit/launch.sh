#!/bin/bash
set -euo pipefail
cd /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/clue-xarch
mkdir -p logs/grid_vit
TJ=$(sbatch --parsable --array=0-20%12 configs/generated/grid_vit/train.sbatch)
echo "train job $TJ"
