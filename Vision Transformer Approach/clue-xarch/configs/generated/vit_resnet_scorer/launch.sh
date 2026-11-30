#!/bin/bash
set -euo pipefail
cd /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/clue-xarch
mkdir -p logs/vit_resnet_scorer
TJ=$(sbatch --parsable --array=0-10%12 configs/generated/vit_resnet_scorer/train.sbatch)
echo "train job $TJ"
