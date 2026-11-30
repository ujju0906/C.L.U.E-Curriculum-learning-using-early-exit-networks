mkdir -p logs/clue_v3/joint_smoke
sbatch --array=0-0 configs/generated/clue_v3_joint_smoke/train_array.sbatch
