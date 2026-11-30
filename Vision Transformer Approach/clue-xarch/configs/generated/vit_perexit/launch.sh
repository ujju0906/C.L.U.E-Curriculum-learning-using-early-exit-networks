#!/bin/bash
set -euo pipefail
cd /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/clue-xarch
mkdir -p logs/vit_perexit
TJ=$(sbatch --parsable --array=0-5%12 configs/generated/vit_perexit/train.sbatch)
echo "train job $TJ"
