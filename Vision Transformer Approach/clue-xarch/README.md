# clue-xarch: curriculum learning for early-exit networks, across architectures

Does the friend's ResNet-18 finding (easy-to-hard helps exit 1, hurts exits 2-4) also hold for other
architectures, mainly a from-scratch ViT? See `CLAUDE.md` for the full spec and `NOTES.md` for the log.

**Credit:** the ResNet-18 early-exit model, data pipeline, 2-fold difficulty scoring, root pacing /
sampler, evaluation and MAC counting are ported unchanged from a friend's notebooks, kept in
`friend-notebooks/` (`curriculum_early_exit_exp_2-2.ipynb`, `sigma_sweep.ipynb`,
`per-exit-sampling-cl.ipynb`).

## Layout
- `src/clue/` — `data.py`, `models/{resnet_ee,vit_ee}.py` (msdnet/convnext are stubs), `scoring.py`,
  `pacing.py`, `train.py`, `evaluate.py`, `flops.py`, `weighting.py`
- `configs/sweeps/*.yaml` — sweep definitions; `configs/generated/<sweep>/` — expanded runs + sbatch files
- `scripts/launch_grid.py`, `scripts/collect.py`, `scripts/plots.py`
- `results/<dataset>/<arch>/<arm>/b<budget>_s<seed>/{eval.json,test_logits.npy}`
- `cache/difficulty_<dataset>_<arch>_seed<s>_ref<E>.npy` (+ `_meta.json`, `_exitcorrect.npy`, `_pd.npy`)

## Reproduce (Unity)
```bash
# from the Mac
rsync -aP --exclude results/ --exclude cache/ --exclude logs/ ./ unity:/work/pi_bashima_umass_edu/ukonanurvina_umass_edu/clue-xarch/
# on Unity (venv: /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/venvs/clue)
python3 scripts/launch_grid.py configs/sweeps/<sweep>.yaml     # (or run locally, then rsync)
bash configs/generated/<sweep>/launch.sh                       # scoring array -> afterok -> train array
python scripts/collect.py --repro                              # results/summary.csv, runs.csv
python scripts/plots.py
```
One run by hand: `PYTHONPATH=src python -m clue.train --config configs/generated/<sweep>/run_0000.yaml`.
Difficulty only: `PYTHONPATH=src python -m clue.scoring --arch vit_small --ref-epochs 10 20`.
MACs: `PYTHONPATH=src python -m clue.flops --arch vit_small`.
