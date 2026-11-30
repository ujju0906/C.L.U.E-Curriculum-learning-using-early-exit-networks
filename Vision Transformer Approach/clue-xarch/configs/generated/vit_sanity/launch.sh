#!/bin/bash
set -euo pipefail
cd /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/clue-xarch
mkdir -p logs/vit_sanity
SJ=$(sbatch --parsable --array=0-4 configs/generated/vit_sanity/score.sbatch)
echo "scoring job $SJ"
TJ=$(sbatch --parsable --array=0-0 configs/generated/vit_sanity/train.sbatch)
echo "train job $TJ"
