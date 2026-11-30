#!/bin/bash
# Unity Slurm job. Edit the partition, GPU type and account to match your access.
# Submit from the project folder:  sbatch job.sh
#SBATCH -J oracle-halting
#SBATCH -p gpu-highvram
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH -o logs/%x-%j.out

source ~/venvs/clue/bin/activate     # the project's venv on Unity
./run_all.sh
