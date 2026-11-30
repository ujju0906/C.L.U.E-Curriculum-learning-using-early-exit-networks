#!/bin/bash
set -e
cd /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/adaptive_curriculum
mkdir -p logs/timing
sbatch --parsable --array=0-0 configs/generated/timing/train_array.sbatch
