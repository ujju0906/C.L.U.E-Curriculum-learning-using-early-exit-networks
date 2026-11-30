#!/bin/bash
set -euo pipefail
cd /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/clue-xarch
mkdir -p logs/step1_resnet_quick
SJ=$(sbatch --parsable --array=0-1 configs/generated/step1_resnet_quick/score.sbatch)
echo "scoring job $SJ"
TJ=$(sbatch --parsable --dependency=afterok:$SJ --array=0-2 configs/generated/step1_resnet_quick/train.sbatch)
echo "train job $TJ"
