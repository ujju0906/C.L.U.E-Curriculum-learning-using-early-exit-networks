# clue-robo: adaptive exit-depth curriculum for an early-exit robot policy

Implementation of `../early-exit-robot-implementation-spec.md`. NOTES.md is the running log (what ran, numbers, spec deviations); EXPECTATIONS.md holds the pre-registered pass/fail predictions.

## Layout
```
configs/   base.yaml (all defaults) · main_grid.yaml (45 runs) · gate0.yaml (shuffled, phases 1-2)
           smoke.yaml (Mac CPU) · gpu_smoke.yaml (Unity) · robomimic_paper/ (generated BC-RNN configs)
src/cluerobo/
  data.py      robomimic hdf5 -> in-memory (demo, t) samples, GPU-side batch gather, gripper-event metadata
  model.py     EarlyExitPolicy (4 pre-LN blocks, exit head per block), sequential early_exit(), MACs/FLOPs
  depth.py     exit depth + clean refresh pass
  samplers.py  shuffled / uniform_wr / fixed_e2h / adaptive, ESS
  scoring.py   2-fold teacher-loss scoring for fixed_e2h (cached, file-locked)
  train.py     one run -> train_log.jsonl, final.pt, then evaluate (eval.json = done marker)
  rollout.py   env pool (spawned CPU workers), lockstep batched rollouts, early-exit policy
  evaluate.py  tau sweep + forced exits, eval.json
  analysis.py  Gate 0 (gate0.json), t-CIs, paired bootstrap
scripts/   launch_grid.py · selftest.py · collect.py (summary.csv, criteria.md) · plots.py (figures 1-4)
slurm/     build_venv · train_array · eval_array · baseline_bcrnn
results/<grid>/<task>/<arm>/s<seed>/{config.json, meta.json, train_log.jsonl, final.pt, eval.json, ...}
```

## Commands
```bash
# local CPU checks
PYTHONPATH=src python scripts/selftest.py
python scripts/launch_grid.py --grid configs/smoke.yaml --index 0        # 0..4 = the 5 arms

# Unity (from /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/clue-robo)
sbatch slurm/build_venv.sbatch                                            # once
sbatch --export=ALL,TASK=can slurm/baseline_bcrnn.sbatch                  # phase 0
sbatch --array=0-2 --export=ALL,GRID=configs/gate0.yaml slurm/train_array.sbatch   # phase 1 (lift, can, square)
PYTHONPATH=src python -m cluerobo.analysis gate0 --run results/gate0/can/shuffled/s0   # phase 2 (GPU or CPU)
sbatch --array=0-44%10 --export=ALL,GRID=configs/main_grid.yaml,SETS="--set depth.tau_train=<frozen>" \
       slurm/train_array.sbatch                                           # phase 3 (0-29 = Can+Square)
python scripts/collect.py results/main --gate0 results/gate0              # phase 4
python scripts/plots.py results/main --gate0 results/gate0
```
Every run skips itself if `eval.json` exists and resumes from `ckpt.pt`, so a partly failed array can be resubmitted unchanged.
