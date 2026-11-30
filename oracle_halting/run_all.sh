#!/bin/bash
# Full pipeline. Step 1 needs a GPU (or is slow on CPU). Steps 2 and 3 run fine on CPU.
set -e
python collect_outputs.py --checkpoints checkpoints.txt --out_dir outputs
python oracle_analysis.py --inputs "outputs/*.npz" --results_dir results
python halting_head.py   --inputs "outputs/*.npz" --results_dir results
