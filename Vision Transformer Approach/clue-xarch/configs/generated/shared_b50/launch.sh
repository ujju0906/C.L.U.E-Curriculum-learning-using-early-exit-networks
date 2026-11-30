#!/bin/bash
set -euo pipefail
cd /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/clue-xarch
mkdir -p logs/shared_b50
TJ=$(sbatch --parsable --array=0-5%12 configs/generated/shared_b50/train.sbatch)
echo "train job $TJ"
