# Brief for Claude Code: Curriculum RL for looped models that know when to stop

You are helping a 5-person student team (UMass neural networks course) run a research project. Read this whole file before writing code. Work in small, verified steps. After each phase, write a short note in `NOTES.md` saying what ran, what the numbers were, and what broke.

---

## 0. The project in one paragraph

A **looped model** reuses the same block of layers several times ("loops") and can stop early. We train it with **reinforcement learning (RL)**. The reward is +1 for a correct answer, minus λ × (number of loops used). The risk is that with a loop cost, the model learns to be **lazy**: it stops after 1 loop on everything and accuracy collapses. Our hypothesis is that an **easy-to-hard curriculum** fixes this. If the model sees easy problems first (where 1 loop is enough), then harder ones, it learns to stop early only when that is safe.

**Research question:** with the same reward and the same number of training steps, does a curriculum give **equal or better accuracy with fewer loops**, and do loops **increase with problem difficulty**?

**What's new:** RL with a per-loop cost already exists ([LoopRPT, arXiv 2603.19714](https://arxiv.org/abs/2603.19714)). Curricula for RL on reasoning also exist ([Pant et al., arXiv 2610.39056](https://arxiv.org/abs/2610.39056), on Countdown). Nobody has combined the two or studied the lazy-model collapse. Cite both papers. Do not claim the loop-cost reward as ours.

We run **three tracks** that share one codebase:

| Track | Model | Task | Purpose |
| --- | --- | --- | --- |
| **A-lite** (do first) | Tiny looped transformer trained from scratch (about 5 to 20M params) | Countdown and arithmetic puzzles | Fast, guaranteed-to-run version of the full pipeline. Debug everything here. |
| **A** (main result) | Ouro-1.4B (open looped LLM) + LoRA | Countdown, then GSM8K | The headline experiment on a modern model |
| **B** (robotics) | Looped policy network (Looped Actor style) | OGBench robot manipulation | Shows the idea works beyond text, and gives the video demo |

Plus a **demo** (section 8): an interactive Countdown app that shows the model's answer at every loop and where it stops, and robot videos with the loop count drawn on each frame.

---

## 1. Ground rules

- **Check everything this brief says about outside code or models before you rely on it.** Repo names, config fields and APIs below are from memory or from paper abstracts and may be wrong. Open the actual repo or model card, read it, and adapt. If something doesn't exist, tell the user and propose the closest alternative. Don't invent it.
- **One config-driven entry point per track.** Every experiment setting is a config field: track, model, task, curriculum, λ schedule, seed, steps, and so on. No hardcoded experiment logic.
- **Reproducible:** set seeds and log the full config, git commit hash and package versions with every run.
- **Fair comparisons:** every arm in a comparison uses the same number of optimizer steps, the same batch size, the same max loops and the same evaluation set.
- **Seeds:** at least 3 per setting for any number that goes in the report. RL is noisy. Pant et al. saw about ±14 points spread across seeds.
- **Ask the user** before anything costly or irreversible, such as launching more than about 20 GPU jobs or downloading over 50GB. Also ask for details you can't find: GPU type and count, whether the cluster uses SLURM, and where to log (Weights & Biases account or local CSV).
- Keep secrets (W&B keys, HF tokens) in environment variables, never in the repo.

---

## 2. Repo layout to create

```
looped-curriculum/
  README.md                 # how to install, run, reproduce
  NOTES.md                  # running log of what happened (you write this)
  pyproject.toml / requirements.txt
  configs/
    alite/*.yaml            # Track A-lite experiments
    ouro/*.yaml             # Track A experiments
    robot/*.yaml            # Track B experiments
  src/lc/
    data/countdown.py       # puzzle generator + verifier
    data/gsm8k.py           # loader + answer checker
    data/curriculum.py      # all samplers (random, static, adaptive, ...)
    models/tiny_looped.py   # Track A-lite model
    models/ouro_wrap.py     # Track A wrapper: run k loops, read answer per loop
    models/loop_head.py     # small policy head that picks the number of loops
    rl/grpo.py              # minimal GRPO with loop-count action
    rl/rewards.py           # correctness - lambda * loops
    eval/evaluate.py        # accuracy + loops per difficulty, per-loop answers
    eval/plots.py           # all report figures
    robot/                  # Track B code (wraps the Looped Actor / OGBench code)
    demo/app.py             # Gradio demo
  scripts/
    launch_grid.py          # writes a job list / SLURM array from a sweep config
    slurm_array.sh
  results/<run_id>/         # config.yaml, metrics.jsonl, eval.json, checkpoints/
```

---

## 3. Shared pieces

### 3.1 Countdown data (`data/countdown.py`)

- **Task:** given n numbers and a target, write an expression using each number **exactly once** with + − × ÷ and parentheses that equals the target.
- **Generator:** for n in {2, 3, 4, 5}, draw n numbers from 1 to 99 (configurable). Build a random expression tree over them, evaluate it, and keep it if the result is a positive integer at most 999 and there's no division by zero. That guarantees a solution exists. Store `{numbers, target, n, reference_solution}`.
- **Splits:** train 50k per n, val 500 per n, test 1000 per n, with a fixed seed. Make sure no (numbers, target) pair appears in both train and test.
- **Verifier:** parse the model's expression with Python `ast` and never `eval`. Allow only numbers, + − × ÷ and parentheses. Check the multiset of numbers used equals the given multiset, evaluate with `fractions.Fraction`, and compare to the target. Unit-test it with at least 20 hand-written cases, both correct and incorrect.
- **Difficulty label:** `n`, the number of operands. Optionally also a secondary score such as reference-tree depth.

### 3.2 Answer format

The prompt asks for the final answer inside `<answer> ... </answer>`. The reward parser takes the last such tag. A missing tag or a parse failure counts as wrong. Track A-lite uses a fixed token format instead, since it's trained from scratch.

### 3.3 Reward (`rl/rewards.py`)

```
r = correct(answer) - lambda_t * k        # k = loops used, 1..K_max
```
- `lambda_t` follows a schedule: `const`, or `linear_warmup` (0 for the first W steps, then a linear rise to λ_max).
- Log the correctness and loop-cost parts separately.
- Start with λ_max in {0.0, 0.05, 0.15}, scaled so that 1 extra loop costs less than a correct answer is worth. Tune on Track A-lite first.

### 3.4 How the loop count is learned (`models/loop_head.py`)

Per-token exits are hard to train with RL, so we start with one loop count per answer:
- Run the model's first loop on the prompt. A small MLP **loop head** reads the mean-pooled hidden state and outputs a categorical distribution over k ∈ {1, …, K_max}. K_max is 4 for Ouro and 8 for A-lite.
- During RL rollouts, **sample** k from it. At eval, take the **argmax**. Also report a "confidence-threshold" variant.
- Generate the answer with the model running exactly k loops.
- The policy-gradient loss covers both the generated tokens (LoRA or full weights) and log p(k) from the loop head, using the same advantage.
- Log the entropy of the loop head. If it collapses to one value early, that's the lazy-model failure we're studying, so record it rather than "fixing" it in the baseline arms.
- **Stretch goal, after the main results:** per-token exits using the model's built-in exit gate, if it has one. See 5.1.

### 3.5 Minimal GRPO (`rl/grpo.py`)

Write a small, readable GRPO loop yourself instead of forcing a looped custom model into a library trainer. Read TRL's GRPOTrainer for reference.
- For each prompt, sample a group of G = 8 completions, each with its own sampled k.
- Advantage = (r − group mean) / (group std + 1e-6). Groups where every reward is identical give zero advantage. Count and log how many there are (the "dead groups" rate). Curricula should reduce it.
- Loss: clipped policy-gradient objective (PPO-style clip ε = 0.2) plus an optional small KL to the reference model (β = 0 to 0.02, configurable).
- Use bf16, gradient checkpointing for Ouro, and LoRA rank 16 to 64 on attention and MLP for Ouro.
- Log per step: mean reward, accuracy, mean k, k histogram, dead-group rate, loop-head entropy, KL, and current curriculum level.

### 3.6 Curricula (`data/curriculum.py`)

All samplers share one interface: `sample_batch(step, stats) -> list[example]`, where `stats` holds recent per-difficulty accuracy from training rollouts.

| Name | Behaviour |
| --- | --- |
| `random` | Uniform over all difficulties. **This is the main baseline.** |
| `static_e2h` | Fixed schedule: n=2 for the first 25% of steps, then n ≤ 3, then n ≤ 4, then all. Earlier levels stay mixed in at 20%. |
| `adaptive_e2h` | Start at n=2 and unlock the next level when rolling accuracy on the current hardest level passes 60% (configurable). Sample mostly from the frontier level plus some replay. Pant et al. use a similar closed-loop Gaussian sampler. |
| `anti` | Hardest first (a control). |
| `random_lambda_warmup` | `random` data plus λ warmup (a curriculum on the loop cost, not on the data). |
| `adaptive_e2h_lambda_warmup` | **Our main method:** adaptive data curriculum plus λ warmup. |

### 3.7 Evaluation (`eval/evaluate.py`)

For every checkpoint, on the fixed test split:
- Accuracy, overall and per difficulty n.
- Mean loops used, overall and per difficulty.
- The answer at **every** loop count 1..K_max, run with k forced, saved per example. The demo and the analysis need this.
- **Lazy-collapse metric:** fraction of test problems answered with k = 1.
- For GSM8K: exact-match accuracy on the final number.

---

## 4. Track A-lite: tiny looped transformer (do this first, today)

**Goal:** the whole pipeline (data, model, loop head, GRPO, curricula, eval, plots, demo) working end to end in under a day on one GPU.

- **Model (`models/tiny_looped.py`):** decoder-only transformer. Embedding, then 1 "prelude" block, then 1 to 2 **shared** blocks applied k times (feed the prelude output back in at every loop, "input injection", for stability), then 1 "coda" block and the LM head. d_model 256 to 512, about 5 to 20M params. A character- or digit-level tokenizer is enough.
- **Stage 1, supervised warmup:** train on reference solutions for all n, with k sampled uniformly from 1..K_max each batch, so every loop count produces sensible outputs. Stop when val accuracy at k = K_max plateaus. Save the accuracy-per-loop-count table, which is already a nice figure.
- **Stage 2, RL:** run the GRPO and curriculum arms from 3.6 starting from the Stage 1 checkpoint.
- **Sweep:** 6 curricula × 3 λ_max values × 3 seeds = 54 short runs. Each should take minutes to an hour. Confirm the timing with one run before launching the sweep.
- **Done when:** the headline plot (section 7) exists for A-lite, with error bars.

---

## 5. Track A: Ouro-1.4B

### 5.1 Before writing training code: investigate the model

1. Find the official Ouro model on Hugging Face. The paper is "Scaling Latent Reasoning via Looped Language Models", [arXiv 2510.25741](https://arxiv.org/abs/2510.25741). I believe the repos are under the ByteDance organization (something like `ByteDance/Ouro-1.4B` and `ByteDance/Ouro-1.4B-Thinking`), but **verify**. It likely needs `trust_remote_code=True`.
2. Read the model's custom modeling code. Find out: (a) how the number of loops is set (a config field or forward argument), (b) whether it has a built-in exit gate and how it's used at inference, and (c) whether you can get logits after each loop. Write what you find in `NOTES.md`.
3. Build `models/ouro_wrap.py` with `generate(prompt, k)` (run exactly k loops) and `per_loop_answers(prompt)`.
4. **Zero-shot probe:** on 200 Countdown test problems per n, and 200 GSM8K problems, record accuracy at each forced k = 1..4 for both the base and Thinking variants. Choose the variant and prompt that gives clearly non-zero accuracy at n = 2 or 3. If the Thinking variant's reasoning is too long, cap max_new_tokens (start at 512) and measure the cost. **Report this table to the user before starting RL.** It's the first real result: do harder problems need more loops?

### 5.2 Training

- LoRA (rank 32) plus the loop head, using the GRPO from 3.5 and the curricula from 3.6.
- Arms: `random`, `static_e2h`, `adaptive_e2h`, `random_lambda_warmup`, `adaptive_e2h_lambda_warmup`, each with λ_max ∈ {0, chosen value from A-lite}, × 3 seeds = 30 runs on Countdown.
- Then repeat the two most interesting arms on GSM8K (difficulty = number of solution steps in the reference answer), or on MATH (levels 1 to 5).
- Time a 50-step trial first and estimate total GPU-hours for the grid. **Tell the user before launching.**

### 5.3 Baselines (all evaluated on the same test set)

| Baseline | How |
| --- | --- |
| **Main: no-curriculum RL** | `random` arm, same reward and steps |
| Untrained Ouro, fixed k | the zero-shot probe from 5.1 |
| Ouro's built-in exit | the model's own stopping rule, if it has one |
| Accuracy-only RL | λ = 0, k = K_max always |
| Simple stop rule | accuracy-only model; stop when the answer is unchanged for 2 consecutive loops |
| Curriculum without loop cost | `adaptive_e2h` with λ = 0 |
| LoopRPT (stretch) | only if their code is public and runs |

---

## 6. Track B: robot manipulation with a looped policy

**Idea in plain words:** a robot policy that thinks once while moving through free space and thinks more while grasping or placing. We test whether an easy-to-hard task curriculum plus a loop cost teaches that behavior.

### 6.1 Base code

- Start from **Looped Actor** ("Looped Actor: Depth-Recurrent Reasoning Models for Reinforcement Learning", [arXiv 2609.37432](https://arxiv.org/abs/2609.37432)). The paper lists code at `github.com/camail-official/LoopedActor`; verify that link. It uses a shared looped block, halts when KL(p_{l-1} ‖ p_l) < τ, and is evaluated on **OGBench** manipulation tasks: cube-double, cube-triple, puzzle-3x3, scene. Their models are tiny (about 0.5M params), so this is cheap.
- Install OGBench (`pip install ogbench`, verify) and confirm that one of their training commands reproduces a number from the paper before changing anything.

### 6.2 Our changes

1. **Learned halting with loop cost:** add a halting head, as in 3.4 but per timestep. Add −λ × loops to the reward (online RL) or a matching penalty term (offline RL). Read their training code first and pick whichever fits it.
2. **Task curriculum:** order tasks from easy to hard, for example cube-single → cube-double → cube-triple, or puzzle 3x3 → 4x4 if available. Compare `random` (all tasks mixed), `static_e2h` and `adaptive_e2h` (unlock the next task when the current success rate passes a threshold), with and without λ warmup.
3. **Measure:** success rate (at least 50 evaluation episodes per checkpoint, 3 seeds), mean loops per timestep, and **loops over time within an episode**. We expect more loops near contact, grasp and place.
4. If OGBench or Looped Actor code doesn't work, the fallback is **robomimic** (Lift, Can; low-dim states) with a looped behavior-cloning policy. Its "multi-human" datasets have demos labeled better, okay or worse, which you can use as an extra difficulty or noise axis. Tell the user before switching.

### 6.3 Robot demo output

- Record rollout videos for the best curriculum model and the no-curriculum model on the same seeds.
- Draw the current loop count on each frame, as a number plus a colored bar (green = 1 loop, red = max).
- Make a side-by-side video and a plot of loops vs timestep with the gripper open/close events marked.

---

## 7. Figures for the report (`eval/plots.py`)

1. **Headline: accuracy vs mean loops.** One point per (arm, λ) with seed error bars, and a line for the fixed-k untrained baseline. Up and to the left is better. Make one per track.
2. **Loops vs difficulty:** mean k per difficulty level for each arm. We hope to see rising lines for the curriculum and flat ones for the lazy baseline.
3. **Lazy collapse over training:** fraction of k = 1 and accuracy vs training step, curriculum vs `random`.
4. **Dead-group rate over training:** shows why curricula help RL.
5. **Accuracy at each forced loop count, per difficulty:** the zero-shot probe and final models.
6. **Robot:** loops over time within an episode, plus success rate per arm.

Save every figure as PNG and PDF, along with the CSV data behind it.

---

## 8. Demo (`demo/app.py`, Gradio)

- **Countdown tab:** the user enters numbers and a target, or clicks "random puzzle (n = 2..5)". Show a table with one row per loop k = 1..K_max: the model's answer at that loop, ✓/✗ from the verifier, and the loop head's probability for k. Highlight where the model chose to stop. Add a toggle to compare the curriculum and no-curriculum checkpoints side by side.
- **Overthinking showcase:** a pre-computed gallery of test puzzles where the answer is right at an early loop and wrong at a later one, found from the per-loop answers saved in 3.7.
- **Robot tab:** embed the side-by-side videos and the loops-over-time plot from 6.3.
- It must run with one command (`python -m lc.demo.app --ckpt ...`) and work on CPU for the A-lite model.

---

## 9. Running many jobs

- `scripts/launch_grid.py` takes a sweep YAML (lists of values per field), expands the cartesian product, writes one config per run, and writes either a SLURM array script or a plain job list for `xargs -P`/GNU parallel. Ask the user which scheduler they have.
- Each run writes to `results/<run_id>/` and skips itself if `eval.json` already exists, so the sweep can be re-launched safely.
- `scripts/collect.py` merges all `eval.json` files into one `results/summary.csv` for the plots.

---

## 10. Order of work and checkpoints with the user

1. Countdown generator + verifier + tests. *(show tests passing)*
2. Track A-lite: supervised warmup and per-loop accuracy table. *(show table)*
3. Track A-lite: GRPO + loop head + one curriculum, one seed, as a smoke test. *(show reward and k curves)*
4. Track A-lite: full sweep and headline plots. *(show plots)*
5. Demo working on A-lite. *(share run command)*
6. Track A: Ouro investigation and zero-shot probe. *(report findings and table; get a go-ahead before RL)*
7. Track A: timing trial, GPU-hour estimate, then the grid. *(get a go-ahead before launching)*
8. Track B: reproduce Looped Actor, then add halting cost and curricula, then videos.
9. Final plots, demo with all tabs, README with exact reproduce commands.

## 11. Honest-reporting rules

- Report every arm you ran, including ones that lost.
- Show seed spread. Don't call a gap of under about 1 standard deviation a win.
- If the curriculum doesn't help, say so clearly. A careful negative result is still a valid project.
- Keep test sets untouched until final evaluation. Tune thresholds and λ on the validation split.

## 12. Optional extensions: the same recipe in other efficient-ML settings

The recipe has three parts: **(1) a compute knob the model controls, (2) a cost for using it in the reward, (3) a curriculum.** Every row below swaps in a different compute knob. Do these only after Tracks A-lite and A have results, and ask the user which ones to try.

| Domain | Compute knob | Difficulty for the curriculum | Starting point (verify) |
| --- | --- | --- | --- |
| Vision | Looped ViT block count, or how many image tokens to keep (adaptive tokens) | Image classes or augmentation strength; ImageNet-100 or Tiny-ImageNet | A-ViT, https://arxiv.org/abs/2112.07658 |
| LLM routing | Mixture-of-Depths: which tokens skip a layer | Problem difficulty, as in Track A | https://arxiv.org/abs/2404.02258 |
| LLM decoding | Exit layer for speculative-decoding drafts | Prompt difficulty or domain | LayerSkip https://arxiv.org/abs/2404.16710, LEDE https://arxiv.org/abs/2606.03113 |
| Diffusion / image generation | Number of denoising steps per image | Prompt complexity (number of objects or attributes) | Any small open diffusion model; the reward is a quality score minus a cost per step |
| Graphs / algorithms | Rounds of message passing in a looped GNN | Graph size (shortest path, connectivity) | PonderNet-style halting, https://arxiv.org/abs/2107.05407 |
| Robot VLA | Layers of a VLA run per control step | Task difficulty | DeeR-VLA, https://arxiv.org/abs/2411.02359 (needs large GPUs) |
| Speech | Exit layer per audio chunk in a small speech recognizer | Noise level or utterance length | Any small open speech model with exits added |

For each one, the same three plots apply: accuracy vs compute, compute vs difficulty, and the lazy-collapse curve. Keep the curriculum vs no-curriculum comparison as the core test.

## 13. Key references

- Ouro / LoopLM: https://arxiv.org/abs/2510.25741
- LoopRPT (RL with loop cost on Ouro): https://arxiv.org/abs/2603.19714
- Curriculum for GRPO on Countdown: https://arxiv.org/abs/2610.39056
- AdaRFT (adaptive curriculum for RL fine-tuning): https://arxiv.org/abs/2504.05520
- Online Difficulty Filtering: https://arxiv.org/abs/2504.03380
- Looped Actor (robotics, OGBench): https://arxiv.org/abs/2609.37432
- ELGO (GRPO on Ouro-1.4B-Thinking): https://arxiv.org/abs/2611.31939
- Recurrent-depth LM (Geiping et al.): https://arxiv.org/abs/2502.05171
- Early-exit rule for recurrent depth: https://arxiv.org/abs/2509.23314
- When do curricula work? (why supervised curricula rarely help): https://arxiv.org/abs/2012.03107
- Inkling 2 Mini (looped, open weights) and its variable-loop research checkpoint: https://huggingface.co/thinkingmachines/TML-d24-varloop-research (stretch option after Ouro works)
