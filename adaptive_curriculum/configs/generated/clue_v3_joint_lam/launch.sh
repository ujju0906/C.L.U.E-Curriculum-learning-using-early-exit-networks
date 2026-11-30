mkdir -p logs/clue_v3/joint_lam
sbatch --array=0-3 configs/generated/clue_v3_joint_lam/train_array.sbatch
