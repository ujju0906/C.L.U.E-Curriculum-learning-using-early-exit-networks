# Oracle Diagnostic + Frozen Halting Head: Agent Spec

Instructions for a coding agent (Claude Code, Codex, etc.). Read this whole file before doing anything.

## 1. Context

This is a COMPSCI682 course project. We trained a 4-exit ResNet-18 on CIFAR-10 and CIFAR-100 with shuffled training and several curriculum variants (3 seeds, 15 and 40 epoch budgets). Curriculum did not beat shuffled training, and the accuracy-compute curves almost overlap.

The final write-up is due 12/2. This phase adds two cheap experiments that explain why, using the checkpoints we already have. **Do not retrain the backbone. Do not start any new research direction.**

## 2. The two experiments in plain words

**Oracle diagnostic.** For every test image, look at the answers from all 4 exits. The oracle cheats: it picks the cheapest exit that is correct. This gives the best possible accuracy-compute point. We compare it against the confidence rule (stop when top-1 prob >= 0.9) and against always using the final exit. We also sort images into groups:

| Group | Meaning |
|---|---|
| always_correct | correct at every exit |
| rescued | wrong at exit 1, correct at the final exit |
| never_correct | wrong at every exit |
| overthinking | correct at some earlier exit, wrong at the final exit |
| unstable | correct at exit 1 and the final exit, wrong somewhere in between |

If shuffled and curriculum models have nearly the same groups and curves, curriculum did not change how the network uses depth, which explains our results.

**Frozen halting head.** A tiny MLP (one hidden layer, 32 units) decides "stop or continue" at each exit using cheap features: top-1 prob, top-1 minus top-2, normalized entropy, whether the prediction agrees with the previous exit, and the exit index. The backbone is untouched. The label is "stop" if the current exit is correct or no deeper exit would fix it. We compare the head against the confidence rule at the same compute budget.

## 3. Files

| File | Purpose | Agent edits? |
|---|---|---|
| `config.py` | exit costs, thresholds, seeds | yes: set `EXIT_COSTS` (Step 2) |
| `adapter.py` | loads our models and test data | yes: implement both functions (Step 1) |
| `checkpoints.txt` | list of checkpoints to analyze | yes: fill in real paths (Step 3) |
| `collect_outputs.py` | runs checkpoints, saves per-exit logits to `outputs/*.npz` | no |
| `common.py` | shared helpers (policies, oracle, buckets, features) | no |
| `oracle_analysis.py` | oracle diagnostic, CSVs and plots | no |
| `halting_head.py` | trains and evaluates the halting head | no |
| `make_fake_outputs.py` | synthetic data to test scripts without checkpoints | no |
| `run_all.sh` | runs the full pipeline | no |
| `job.sh` | Slurm job for Unity | yes: account, venv path |
| `requirements.txt` | dependencies | no |

Put all of these in a new folder `oracle_halting/` inside the repo. Do not modify existing experiment code or results.

## 4. Steps

### Step 0: Sanity test (no GPU needed)

```sh
pip install -r requirements.txt
python make_fake_outputs.py --out_dir outputs_fake
python oracle_analysis.py --inputs "outputs_fake/*.npz" --results_dir results_fake
python halting_head.py   --inputs "outputs_fake/*.npz" --results_dir results_fake
```
All three must finish without errors. Delete `outputs_fake/` and `results_fake/` afterwards.

### Step 1: Implement `adapter.py`

Inspect the repo to find the model class, checkpoint format and test data pipeline. Then implement:

- `load_model(checkpoint_path, dataset, device)`: returns the model in eval mode. `model(images)` must return a list of 4 logit tensors, shallowest exit first. Write a small wrapper if the repo model returns another format.
- `get_test_loader(dataset, batch_size)`: the standard test set with the same normalization as training, no augmentation, `shuffle=False`.

Reuse repo code by importing it. Do not copy or rewrite the model.

### Step 2: Set exit costs

Measure cumulative MACs up to and including each exit's classifier (use `fvcore`, `thop`, `ptflops`, or forward hooks; or reuse numbers already in the repo). Normalize so the final exit is 1.0, and write them into `EXIT_COSTS` in `config.py`. Record the raw numbers in NOTES.md. If measurement fails, keep the default `[0.25, 0.5, 0.75, 1.0]` and say so in NOTES.md.

### Step 3: Fill in `checkpoints.txt`

One line per checkpoint: `<name> <dataset> <path>`. Names must follow `<dataset>_<method>_s<seed>`, for example `c100_shuffled_s0`, `c100_adaptive_s1`, `c10_curriculum_s2`. The scripts group seeds by dropping the `_s<seed>` suffix.

Priority order (do the first group fully before adding more):
1. CIFAR-100, 40 epochs: shuffled and the main adaptive curriculum, all 3 seeds.
2. CIFAR-100, 15 epochs: same methods.
3. CIFAR-10 and any other curriculum variants.

### Step 4: Collect outputs (GPU)

```sh
python collect_outputs.py --checkpoints checkpoints.txt --out_dir outputs
```
Check that the printed per-exit accuracies match the accuracies already reported in the repo (within about 0.1 pp). If they don't match, the adapter is wrong (normalization, eval mode, exit order). Fix it before continuing.

On Unity, use `sbatch job.sh` after editing the account and venv lines. Never run this on a login node.

### Step 5: Oracle diagnostic (CPU, seconds)

```sh
python oracle_analysis.py --inputs "outputs/*.npz" --results_dir results
```

### Step 6: Halting head (CPU, a few minutes)

```sh
python halting_head.py --inputs "outputs/*.npz" --results_dir results
```
The test set is split in half with a fixed seed. The head and its stop threshold are chosen on the calibration half; all reported numbers come from the evaluation half. Do not tune anything on the evaluation half.

## 5. Outputs

| File | Contents |
|---|---|
| `results/oracle_per_model.csv` | per-exit accuracy, groups, oracle, confidence θ=0.9, per model |
| `results/oracle_by_group.csv` | mean and std over seeds |
| `results/halting_per_run.csv` | confidence vs halting head at 5 budgets, per model and head seed |
| `results/halting_by_group.csv` | mean and std over seeds |
| `results/plots/tradeoff_by_group.png` | accuracy-compute curves with oracle points, per method |
| `results/plots/buckets_by_group.png` | group percentages per method |
| `results/plots/halting_<name>.png` | confidence vs halting head vs oracle |

## 6. How to read the results

Oracle:
- `oracle_acc - exit4_acc` is the accuracy we could gain with perfect exiting.
- `oracle_cost` versus `conf_cost` shows how much compute perfect exiting would save.
- A big gap means the exit rule is the bottleneck, not the training order. A small gap means exiting is already near its limit.
- Compare shuffled and curriculum on the group percentages. Differences smaller than the seed std mean curriculum did not change depth usage.

Halting head:
- `acc_diff > 0` at similar `halt_cost` means the learned rule beats the confidence rule at that budget.
- Count it as a win only if the mean `acc_diff` is larger than its std across seeds and checkpoints.
- A loss or tie is still a valid result: it means the confidence rule is a strong baseline for this setup.

## 7. Rules

- Do not retrain or fine-tune the backbone.
- Do not overwrite existing checkpoints, results or notebooks.
- Use only the calibration half to train or tune anything.
- Report every result, including negative ones. Do not cherry-pick seeds or thresholds.
- Keep code simple. No new frameworks or abstractions.
- Keep `NOTES.md` in `oracle_halting/` with: what was run, adapter decisions, measured exit costs, the accuracy sanity check from Step 4, errors hit, and a short summary of the main numbers.

## 8. Final report back to the team

When done, give a short summary with:
1. A table per method (mean ± std over seeds): final exit acc, confidence θ=0.9 acc and cost, oracle acc and cost, and the 5 group percentages.
2. One sentence on whether shuffled and curriculum differ in group percentages beyond seed noise.
3. A table of halting head vs confidence at each budget (mean ± std of `acc_diff` and `cost_diff`).
4. Two or three sentences we can adapt for the write-up's analysis section.

## 9. Prompt to give the agent

```
Read oracle_halting/ORACLE_HALTING_SPEC.md completely and follow it step by step.
Start with Step 0 (sanity test on fake data), then implement adapter.py by reusing
the existing model and data code in this repo. Do not retrain anything. Verify the
per-exit accuracies in Step 4 match our earlier results before running the analyses.
Keep NOTES.md updated and finish with the summary described in Section 8.
```
