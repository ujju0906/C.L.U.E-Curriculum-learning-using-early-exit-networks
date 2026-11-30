#!/bin/bash
set -e
cd /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/adaptive_curriculum
mkdir -p logs/c100_e15
sbatch --parsable --array=0-5 configs/generated/c100_e15/train_array.sbatch
