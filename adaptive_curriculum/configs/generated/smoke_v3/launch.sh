#!/bin/bash
set -e
cd /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/adaptive_curriculum
mkdir -p logs/smoke_v3
sbatch --parsable --array=0-0 configs/generated/smoke_v3/train_array.sbatch
