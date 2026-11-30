# System Design: Curriculum RL for Looped Models That Know When to Stop

Source spec: [`looped-curriculum-brief.md`](looped-curriculum-brief.md). Cluster context: [`UNITY.md`](UNITY.md).
Status: design, nothing built yet (2026-11-26).

---

## 1. Problem and hypothesis

A **looped model** reuses one block of layers *k* times and can stop early. We train it with RL using

```
r = correct(answer) − λ_t · k        k ∈ {1, …, K_max}
```

**Failure mode we study:** with a loop cost, the policy learns to be **lazy**. It picks k = 1 for everything and accuracy collapses.

**Hypothesis:** an **easy-to-hard curriculum** prevents the collapse. On easy problems, one loop is correct, so the model learns that stopping early pays. Harder problems then teach it when more loops are worth the cost.

**Research question:** with the same reward and the same number of steps, does a curriculum give **equal or better accuracy with fewer loops**? Do loops **rise with difficulty**?

**Prior work (cite, don't claim):** the loop-cost reward is from LoopRPT (arXiv 2603.19714). Curriculum GRPO on Countdown is from Pant et al. (arXiv 2610.39056). What's new here is combining them and studying the lazy collapse.

---

## 2. Tracks

| Track | Model | Task | K_max | Role | Scale |
|---|---|---|---|---|---|
| **A-lite** | Tiny looped transformer from scratch, 5–20M params | Countdown | 8 | Gets the full pipeline working end to end. Runs first. | 54 runs, minutes to ~1 h each |
| **A** | Ouro-1.4B + LoRA r32 | Countdown → GSM8K | 4 | Headline result | 30 runs + 2 arms on GSM8K |
| **B** | Looped Actor policy (~0.5M params) | OGBench manipulation | per paper | Shows the idea beyond text; video demo | Small |

```mermaid
flowchart LR
    subgraph Shared["Shared codebase: src/lc"]
        D[data: countdown, gsm8k, curriculum]
        M[models: loop_head]
        R[rl: grpo, rewards]
        E[eval: evaluate, plots]
    end
    Shared --> AL["Track A-lite<br/>tiny looped transformer"]
    Shared --> A["Track A<br/>Ouro-1.4B + LoRA"]
    Shared --> B["Track B<br/>Looped Actor on OGBench"]
    AL -->|validated pipeline,<br/>chosen λ_max| A
    AL --> DEMO[Gradio demo]
    A --> DEMO
    B --> DEMO
```

---

## 3. End-to-end architecture

```mermaid
flowchart TD
    CFG["Config YAML<br/>track, model, task, curriculum,<br/>λ schedule, seed, steps"] --> TRAIN

    subgraph DATA["Data layer"]
        GEN["Countdown generator<br/>n ∈ {2,3,4,5}, numbers 1–99,<br/>random expression tree"]
        GSM[GSM8K loader]
        VER["Verifier<br/>ast parse, multiset check,<br/>Fraction arithmetic"]
        SPL["Splits: train 50k/n,<br/>val 500/n, test 1000/n"]
        GEN --> SPL
    end

    subgraph TRAIN["Training loop"]
        CUR["Curriculum sampler<br/>sample_batch(step, stats)"]
        ROLL["GRPO rollouts<br/>G = 8 per prompt"]
        REW["Reward<br/>correct − λ_t·k"]
        ADV["Group advantage<br/>(r − mean)/(std + 1e-6)"]
        LOSS["Clipped PG loss ε=0.2<br/>+ optional KL β ≤ 0.02"]
        CUR --> ROLL --> REW --> ADV --> LOSS
        REW -->|per-difficulty accuracy| CUR
    end

    SPL --> CUR
    GSM --> CUR
    VER --> REW

    LOSS --> OUT["results/run_id/<br/>config.yaml, metrics.jsonl,<br/>eval.json, checkpoints/"]
    OUT --> EVAL["evaluate.py<br/>acc and loops per n,<br/>answers at every forced k"]
    EVAL --> COL["collect.py → summary.csv"]
    COL --> PLOT["plots.py → PNG + PDF + CSV"]
    EVAL --> APP["demo/app.py (Gradio)"]
```

---

## 4. Model and loop-count policy

### 4.1 Tiny looped transformer (Track A-lite)

```mermaid
flowchart LR
    X[tokens] --> EMB[Embedding]
    EMB --> PRE[Prelude block]
    PRE --> H0((h₀))
    H0 --> S["Shared block(s)<br/>applied k times"]
    S -->|loop i < k| INJ["⊕ input injection<br/>(add prelude output)"]
    INJ --> S
    S -->|after loop k| CODA[Coda block]
    CODA --> LM[LM head]
    PRE -.->|after loop 1,<br/>mean-pooled hidden| LH["Loop head MLP<br/>Categorical over 1..K_max"]
    LH -.->|k| S
```

- d_model 256–512, digit- or character-level tokenizer, fixed output format (no `<answer>` tags).
- **Stage 1, supervised warmup:** train on reference solutions with k ~ Uniform(1..K_max) each batch, until val accuracy at K_max plateaus. Save the accuracy-per-k table.
- **Stage 2, RL:** start GRPO from the Stage 1 checkpoint.

### 4.2 Loop head (all tracks)

- Reads the mean-pooled hidden state after loop 1 and outputs a distribution over k.
- **Rollouts:** sample k. **Eval:** argmax. Also report a confidence-threshold variant.
- The gradient flows into both the generated tokens and log p(k), with the same advantage.
- Log loop-head entropy. An early collapse is **the phenomenon we're measuring**, so the baseline arms don't patch it.

### 4.3 Ouro wrapper (Track A)

Investigate the model before writing any training code:

1. Verify the HF repo IDs (assumed `ByteDance/Ouro-1.4B`, `-Thinking`) and whether `trust_remote_code` is needed.
2. Find how the loop count is set, whether there's a built-in exit gate, and whether per-loop logits are available.
3. Build `generate(prompt, k)` and `per_loop_answers(prompt)`.

---

## 5. One GRPO step

```mermaid
sequenceDiagram
    participant C as Curriculum
    participant P as Policy (model + loop head)
    participant V as Verifier
    participant G as GRPO
    participant L as Logger

    C->>P: batch of prompts (level from stats)
    loop for each prompt, G = 8 times
        P->>P: run loop 1, sample k ~ loop head
        P->>P: generate answer with exactly k loops
        P->>V: answer
        V-->>G: correct ∈ {0,1}
    end
    G->>G: r = correct − λ_t·k
    G->>G: advantage per group, mark dead groups (std = 0)
    G->>P: clipped PG update on tokens + log p(k)
    G->>C: rolling per-difficulty accuracy
    G->>L: reward, acc, mean k, k histogram, dead-group rate,<br/>loop-head entropy, KL, curriculum level
```

---

## 6. Curricula

All samplers share `sample_batch(step, stats) -> list[example]`.

| Name | Behaviour | Role |
|---|---|---|
| `random` | Uniform over n | **Main baseline** |
| `static_e2h` | n=2 for the first 25% of steps → n≤3 → n≤4 → all; 20% replay of earlier levels | Fixed schedule |
| `adaptive_e2h` | Unlock the next n when rolling accuracy on the frontier passes 60%; sample mostly from the frontier plus replay | Closed loop |
| `anti` | Hardest first | Control |
| `random_lambda_warmup` | `random` data + λ warmup | Curriculum on the cost, not the data |
| `adaptive_e2h_lambda_warmup` | Adaptive data + λ warmup | **Our method** |

### 6.1 `adaptive_e2h` state machine

```mermaid
stateDiagram-v2
    [*] --> N2
    N2: Frontier n=2
    N3: Frontier n=3 (+ replay n=2)
    N4: Frontier n=4 (+ replay n≤3)
    N5: Frontier n=5 (+ replay n≤4)
    N2 --> N3: rolling acc on n=2 > 60%
    N3 --> N4: rolling acc on n=3 > 60%
    N4 --> N5: rolling acc on n=4 > 60%
    N5 --> N5: train until step budget
```

### 6.2 λ schedules

```mermaid
xychart-beta
    title "λ_t: linear_warmup vs const (illustrative)"
    x-axis "training step (% of budget)" [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    y-axis "λ_t" 0 --> 0.16
    line [0, 0, 0, 0.05, 0.10, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15]
    line [0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15]
```

λ_max ∈ {0.0, 0.05, 0.15}, scaled so one extra loop costs less than a correct answer is worth. We tune it on A-lite and carry the result to Ouro.

---

## 7. Experiment grid

```mermaid
flowchart LR
    subgraph AL["A-lite: 54 runs"]
        AL1["6 curricula"] --- AL2["× 3 λ_max"] --- AL3["× 3 seeds"]
    end
    subgraph AO["Ouro Countdown: 30 runs"]
        AO1["5 arms"] --- AO2["× 2 λ_max<br/>(0, best from A-lite)"] --- AO3["× 3 seeds"]
    end
    subgraph AG["Ouro GSM8K or MATH"]
        AG1["2 most interesting arms × 3 seeds"]
    end
    AL -->|pick λ_max| AO --> AG
```

**Fairness rules:** every arm in a comparison uses the same optimizer steps, batch size, K_max and eval set. At least 3 seeds per reported number. A gap under ~1 std is not a win.

### 7.1 Ouro baselines (same test set)

| Baseline | How |
|---|---|
| No-curriculum RL (**main**) | `random` arm |
| Untrained, fixed k | zero-shot probe |
| Built-in exit | Ouro's own stopping rule, if it has one |
| Accuracy-only RL | λ = 0, k = K_max |
| Simple stop rule | stop when the answer is unchanged for 2 consecutive loops |
| Curriculum without cost | `adaptive_e2h`, λ = 0 |
| LoopRPT (stretch) | only if their code is public and runs |

---

## 8. Track B: robotics

```mermaid
flowchart TD
    R0["Verify github.com/camail-official/LoopedActor<br/>+ pip install ogbench"] --> R1{"Reproduce one<br/>paper number?"}
    R1 -->|yes| R2["Add per-timestep halting head<br/>+ −λ·loops penalty"]
    R1 -->|no| FB["Fallback: robomimic Lift/Can<br/>looped BC policy<br/>(ask user before switching)"]
    FB --> R2
    R2 --> R3["Task curriculum<br/>cube-single → double → triple"]
    R3 --> R4["Arms: random, static_e2h, adaptive_e2h<br/>± λ warmup, 3 seeds, ≥ 50 eval episodes"]
    R4 --> R5["Measure: success, loops per step,<br/>loops over time near grasp and place"]
    R5 --> R6["Videos with loop-count overlay<br/>green = 1 loop … red = max"]
```

---

## 9. Evaluation and figures

For every checkpoint, on the untouched test split:

- accuracy and mean loops, overall and per n
- the answer at **every forced k** (1..K_max), saved per example
- **lazy-collapse metric:** fraction of problems answered with k = 1
- GSM8K: exact match on the final number

| # | Figure | What we hope to see |
|---|---|---|
| 1 | **Accuracy vs mean loops** (one point per arm × λ, error bars, fixed-k baseline line) | Curriculum arms up and to the left |
| 2 | Mean k vs difficulty | Rising lines for curricula, flat for the lazy baseline |
| 3 | Fraction of k = 1 and accuracy over training | `random` collapses, curriculum doesn't |
| 4 | Dead-group rate over training | Lower with curricula |
| 5 | Accuracy at forced k, per difficulty | Harder n needs more loops |
| 6 | Robot loops over time + success per arm | Loop spikes at contact |

---

## 10. Deployment on Unity

```mermaid
flowchart LR
    subgraph MAC["Mac (dev)"]
        CODE[looped-curriculum repo]
        LOCAL["unit tests,<br/>CPU smoke runs,<br/>plots + demo"]
    end

    subgraph UNITY["Unity HPC (Slurm, account pi_bashima_umass_edu)"]
        LOGIN["login node<br/>edit, sbatch, rsync only"]
        subgraph GPU["gpu-highvram partition"]
            L40S["L40S 48 GB<br/>A-lite, Track B"]
            A100["A100 80 GB / L40S<br/>Ouro LoRA, bf16"]
        end
        subgraph WORK["/work/pi_bashima_umass_edu/$USER"]
            HF[hf_cache]
            DS[datasets]
            RES["results/run_id/"]
        end
        HOME["~/looped-curriculum<br/>code + venv"]
    end

    CODE -->|rsync push| HOME
    LOGIN -->|sbatch array| GPU
    HOME --> GPU
    GPU --> RES
    GPU --> HF
    RES -->|rsync pull| LOCAL
```

- **Environment:** no conda or uv on Unity, so `module load` Python + CUDA, then a venv. Build it on an x86_64 GPU node. Avoid the ppc64le V100 and aarch64 GH200 nodes.
- **Jobs:** pin a GPU model (`--gres=gpu:l40s:1`), set `-t` close to the real runtime, and never train on login nodes.
- **Storage:** home has about 58 GB free. `HF_HOME`, datasets and checkpoints go under `/work`.
- **Sweeps:** `launch_grid.py` turns a sweep YAML into one config per run plus a SLURM array. Runs skip themselves if `eval.json` exists, so relaunching is safe.

### 10.1 Job lifecycle

```mermaid
stateDiagram-v2
    [*] --> Configured: launch_grid.py writes config
    Configured --> Skipped: eval.json exists
    Configured --> Queued: sbatch array
    Queued --> Running
    Running --> Evaluated: train + evaluate.py
    Running --> Failed: OOM / timeout / error
    Failed --> Queued: fix + relaunch (idempotent)
    Evaluated --> Collected: collect.py → summary.csv
    Skipped --> Collected
    Collected --> [*]
```

---

## 11. Repo layout

```
looped-curriculum/
  README.md  NOTES.md  DESIGN.md  pyproject.toml
  configs/{alite,ouro,robot}/*.yaml
  src/lc/
    data/{countdown,gsm8k,curriculum}.py
    models/{tiny_looped,ouro_wrap,loop_head}.py
    rl/{grpo,rewards}.py
    eval/{evaluate,plots}.py
    robot/
    demo/app.py
  scripts/{launch_grid.py,slurm_array.sh,collect.py}
  results/<run_id>/{config.yaml,metrics.jsonl,eval.json,checkpoints/}
```

Every run logs its full config, git commit hash, package versions and seed.

---

## 12. Plan and checkpoints

```mermaid
flowchart TD
    S1["1. Countdown generator + verifier + ≥ 20 tests<br/>(Mac)"] --> C1{{show tests passing}}
    C1 --> S2["2. A-lite supervised warmup<br/>(first Unity job)"] --> C2{{show per-k accuracy table}}
    C2 --> S3["3. A-lite GRPO smoke test<br/>1 curriculum, 1 seed"] --> C3{{show reward + k curves}}
    C3 --> G1{{"approval: 54-job sweep"}}
    G1 --> S4["4. A-lite full sweep + headline plots"] --> S5["5. Demo on A-lite"]
    S5 --> S6["6. Ouro investigation + zero-shot probe"] --> C6{{"report table, go-ahead for RL"}}
    C6 --> S7["7. Ouro 50-step timing trial → GPU-hour estimate"] --> G2{{"approval: Ouro grid"}}
    G2 --> S8["8. Track B: reproduce → halting + curricula → videos"]
    S8 --> S9["9. Final plots, full demo, README"]
```

User approval is required before launching more than ~20 GPU jobs, downloading more than 50 GB, or switching Track B to the fallback.

---

## 13. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Outside repos, model IDs or APIs differ from the brief | Verify each one before relying on it; log findings in `NOTES.md`; propose the closest alternative |
| Loop head collapses in every arm | That's a valid finding. Report it; tune λ_max on A-lite, not on test. |
| Ouro zero-shot accuracy ≈ 0 on Countdown | Try the Thinking variant and other prompts; restrict to n=2–3; cap max_new_tokens at 512 |
| RL seed variance (±14 points seen by Pant et al.) | ≥ 3 seeds and error bars everywhere; no claims under ~1 std |
| Queue priority on a shared lab account | Short `-t`, pinned GPU type, small arrays, idempotent runs |
| Home quota | All caches and checkpoints in `/work` |

## 14. Open decisions

1. Logging: Weights & Biases or local CSV/JSONL only?
2. Scope for the first session: steps 1–3, or continue through the A-lite sweep after approval?
