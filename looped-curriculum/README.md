# looped-curriculum

Does an easy-to-hard curriculum stop a looped LM (Ouro-1.4B) from going "lazy" (always 1 loop) when RL charges
for each loop? Baseline vs curriculum GRPO, same budget, evaluated on a held-out test set.

## Layout
```
src/lc/data/      countdown.py, arith.py (generators + ast verifiers), tasks.py (splits, prompts), curriculum.py
src/lc/models/    ouro_wrap.py (run exactly k loops, loop head, log-probs)
src/lc/rl/        grpo.py (training entry point: python -m lc.rl.grpo --config ... --seed ... --out ...)
src/lc/eval/      evaluate.py (acc + loops per level, answers at every forced k)
scripts/          probe.py, eval_untrained.py, runs.py (array index -> arm/seed), analyze.py (verdict + figures)
slurm/            setup_env.sh, probe.sh, smoke.sh, train_array.sh, env.sh
configs/          base.yaml (shared), arms.yaml (the 4 arms)
```

## Reproduce on Unity
```bash
rsync -a --exclude results --exclude logs ./ unity:~/looped-curriculum/
ssh unity
cd ~/looped-curriculum && mkdir -p logs
sbatch slurm/setup_env.sh                      # venv in /work (once)
sbatch slurm/probe.sh                          # zero-shot table, picks the task
sbatch slurm/smoke.sh                          # 12-step crash/timing test
sbatch --array=0-11 slurm/train_array.sh       # 4 arms x 3 seeds
sbatch slurm/untrained.sh                      # fixed-k reference on the test set
python scripts/analyze.py results              # results/verdict.md, summary.csv, figures/
```
Tests (CPU): `PYTHONPATH=src python tests/test_data.py`
