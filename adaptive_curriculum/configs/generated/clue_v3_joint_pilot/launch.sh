mkdir -p logs/clue_v3/joint_pilot
sbatch --array=0-11 configs/generated/clue_v3_joint_pilot/train_array.sbatch
