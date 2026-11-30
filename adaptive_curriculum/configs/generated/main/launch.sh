#!/bin/bash
set -e
cd /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/adaptive_curriculum
mkdir -p logs/main
sbatch --parsable --array=0-8 configs/generated/main/train_array.sbatch
