# Design: Adaptive Exit-Depth Curriculum (multi-exit ResNet-18, CIFAR-10)

This explains how the code in `cifar10_early_exit/` implements `implementation_details.md`, and why it is built the way it is.
Numbers marked *measured* come from the Unity timing job 2387776 (L40S, 2026-11-29).

**Question being tested:** each training image gets a running "how deep does the network need to go to agree with itself" score.
If the sampler then favours images at the frontier (medium depth, or whose depth is still changing), does the model learn
better early exits, or a better accuracy-vs-compute curve, than plain shuffled training? And does removing the uniform floor
starve the model of diversity?

---

## 1. The whole system at a glance

```mermaid
flowchart LR
    subgraph Mac["Mac (local)"]
        SPEC["implementation_details.md"] --> CODE["cifar10_early_exit/*.py"]
        YAML["configs/base.yaml<br/>configs/sweeps/*.yaml"] --> GEN["scripts/make_sweep.py"]
        GEN --> RUNS["configs/generated/&lt;sweep&gt;/<br/>run YAMLs · tasks.txt · sbatch · launch.sh"]
        SMOKE["CPU smoke test<br/>1k images · 2 epochs"]
        CODE --> SMOKE
    end

    subgraph Unity["Unity HPC"]
        Q["Slurm array<br/>gpu-highvram + preempt<br/>L40S / A100"]
        T["train.py<br/>one run per task"]
        R[("results/main/&lt;arm&gt;/s&lt;seed&gt;/")]
        Q --> T --> R
    end

    CODE -- rsync --> Unity
    RUNS -- rsync --> Unity
    R -- rsync --> COL["scripts/collect.py<br/>summary.csv · sweep.csv"]
    COL --> PLOT["plots.py<br/>figures/*.png"]
```

Every run is described entirely by one YAML file. The code never reads command-line hyperparameters, so a run can be
reproduced from its `config.json` alone.

---

## 2. Model: ResNet-18 with four exits

```mermaid
flowchart LR
    X["image<br/>3×32×32"] --> STEM["stem<br/>conv3×3, 64 · BN · ReLU"]
    STEM --> S1["stage 1<br/>2 BasicBlocks, 64 ch<br/>32×32"]
    S1 --> S2["stage 2<br/>2 blocks, 128 ch<br/>16×16"]
    S2 --> S3["stage 3<br/>2 blocks, 256 ch<br/>8×8"]
    S3 --> S4["stage 4<br/>2 blocks, 512 ch<br/>4×4"]

    S1 --> E1["exit 1 head"] --> L1(["logits₁"])
    S2 --> E2["exit 2 head"] --> L2(["logits₂"])
    S3 --> E3["exit 3 head"] --> L3(["logits₃"])
    S4 --> F["GAP · Linear 512→10"] --> L4(["logits₄ (final)"])

    subgraph HEAD["each exit head (exit 1–3)"]
        direction LR
        P["1×1 conv → 128"] --> BN["BN · ReLU"] --> GAP["global avg pool"] --> FC["Linear 128→10"]
    end
```

- `forward(x)` returns `[logits₁, logits₂, logits₃, logits₄]`, each `(B, 10)`, as the spec asks.
- The heads are deliberately small: about **62 k of 11.2 M parameters**. That way an exit's accuracy mostly reflects how
  good the backbone's features are at that depth, not how much capacity the head adds.
- Cost of deciding at each exit, counting every head evaluated on the way (*measured* with forward hooks):

| decide at | MACs (M) | vs plain ResNet-18 (555 M) |
|---|---|---|
| exit 1 | 161 | 29% |
| exit 2 | 300 | 54% |
| exit 3 | 436 | 78% |
| exit 4 | 570 | 103% (the three extra heads cost about 3%) |

---

## 3. One training step

```mermaid
sequenceDiagram
    autonumber
    participant DL as DataLoader
    participant M as MultiExitResNet18
    participant O as SGD optimizer
    participant D as depth[N] (CPU)

    DL->>M: batch (idx, x, y)
    M->>M: forward in bf16 → logits₁..₄
    M->>O: L = CE₁ + CE₂ + CE₃ + CE₄ (equal weights)
    O->>M: backward · opt.step()
    Note over M,D: no extra forward or backward pass:<br/>reuse the logits already computed
    M->>D: d_new = exit_depth(logits)
    D->>D: depth[idx] ← 0.5·d_new + 0.5·depth[idx]  (EMA)
```

The per-exit loss and accuracy are accumulated and logged every epoch, so you can see which exits are learning.

### The exit-depth signal

```mermaid
flowchart TD
    A["logits₁..₄ for one sample"] --> M{"depth_mode"}
    M -->|"agree (default)"| AG["okₖ = argmax(logitsₖ) == argmax(logits₄)"]
    M -->|conf| CF["okₖ = max softmax(logitsₖ) ≥ conf_thresh (0.9)"]
    AG --> FB["force ok₄ = True (fallback to K = 4)"]
    CF --> FB
    FB --> K["d_new = first k with okₖ  →  1, 2, 3 or 4"]
```

`depth` starts at 4.0 for every sample (assume everything is hard). The EMA keeps a single noisy batch from swinging a
sample's weight.

---

## 4. The adaptive sampler (runs once per epoch boundary)

```mermaid
flowchart TD
    START(["start of epoch e"]) --> ARM{"arm"}
    ARM -->|shuffled| RS["RandomSampler<br/>permutation · no replacement"]
    ARM -->|"adaptive, e = 0"| U0["w = 1/N (uniform)"]
    ARM -->|"adaptive, e ≥ 1"| MID

    subgraph SCORE["adaptive_weights(depth, prev_depth)"]
        MID["mid = clamp(1 − |depth − 2.5| / 2, 0, 1)<br/>peaks at depth 2.5, 0.25 at depth 1 or 4"]
        MOV["moved = |depth − prev_depth| / 3"]
        RAW["raw = mid + β·moved + ε<br/>(β = 1, ε = 1e-3)"]
        PA["p_adapt = raw / Σ raw"]
        BL["w = u · 1/N + (1 − u) · p_adapt<br/>u = uniform_frac (0.5 or 0.0)"]
        MID --> RAW
        MOV --> RAW
        RAW --> PA --> BL
    end

    U0 --> SET
    BL --> SET["sampler.set_weights(w)<br/>WeightedRandomSampler, N draws, with replacement"]
    SET --> DIAG["log: entropy / log N, ESS / N, w_max·N, w_min·N"]
    DIAG --> SNAP["prev_depth ← depth.clone()"]
    RS --> SNAP
    SNAP --> TRAIN(["train epoch e → depth updates"])
```

What the weights look like as a function of a sample's depth (no movement term):

```mermaid
xychart-beta
    title "mid score vs exit depth (K = 4)"
    x-axis "depth" [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    y-axis "mid" 0 --> 1
    line [0.25, 0.5, 0.75, 1.0, 0.75, 0.5, 0.25]
```

Design choices here:
- **Swap the weights instead of rebuilding the DataLoader.** `MutableWeightedSampler` subclasses `WeightedRandomSampler`
  and replaces its `weights` tensor. Sampling happens in the main process, so the 8 persistent workers keep running across
  epochs. Rebuilding the DataLoader would re-spawn them every epoch, which costs several seconds per epoch.
- **`prev_depth` is snapshotted after the weights are computed**, so `moved` always means "how much did this sample's depth
  change during the previous epoch", as the spec describes.
- **Diagnostics are logged for every arm**, including shuffled (ESS = 1), so all three arms appear on the same plots.

---

## 5. A run's life cycle: resumable and idempotent

```mermaid
stateDiagram-v2
    [*] --> CheckDone
    CheckDone --> Skip: eval.json exists
    CheckDone --> CheckCkpt: no eval.json
    CheckCkpt --> Resume: ckpt.pt exists
    CheckCkpt --> Fresh: no ckpt
    Resume --> Epoch: restore model, opt, sched,<br/>depth, prev_depth, history, RNG
    Fresh --> Epoch
    Epoch --> Epoch: every 5 epochs → atomic ckpt.pt
    Epoch --> Preempted: Slurm preempts the job
    Preempted --> CheckDone: --requeue restarts the job
    Epoch --> FinalEval: last epoch
    FinalEval --> Done: write final.pt, depth.pt,<br/>then eval.json LAST · delete ckpt
    Skip --> [*]
    Done --> [*]
```

- **`eval.json` is the "done" marker** and is written last, with an atomic rename. A half-failed array can simply be
  resubmitted, and only the missing runs train again.
- **Checkpoints matter** because the jobs also use `gpu-preempt-highvram`. A preempted run loses at most 5 epochs.
- Every run records host, GPU, torch version, Slurm job and task IDs, and a sha1 of the code in `meta.json`.

---

## 6. Evaluation: early exiting at test time

```mermaid
flowchart LR
    TEST["10k test images"] --> FWD["one forward pass<br/>softmax of all 4 exits"]
    FWD --> PE["per-exit accuracy<br/>(exits 1, 2, 3, 4)"]
    FWD --> SW["for θ in 0 … 1.01"]
    SW --> RULE["exit at first k with<br/>max prob ≥ θ (else exit 4)"]
    RULE --> OUT["accuracy · avg exit ·<br/>avg MACs / plain ResNet-18 ·<br/>exit histogram"]
    PE --> EJ[("eval.json")]
    OUT --> EJ
```

All four exits are computed once and the θ sweep is replayed offline. This gives exactly the same result as stopping early,
and it costs one pass instead of 16. θ = 0 means everything exits at exit 1; θ = 1.01 means everything goes to the final
head. The points in between trace the speed-vs-accuracy curve the spec asks for.

---

## 7. Experiment grid and how it ran on Unity

```mermaid
flowchart TD
    subgraph ARMS["3 arms × 3 seeds = 9 runs (40 epochs each)"]
        A1["shuffled<br/>uniform permutation"]
        A2["adaptive_floor_0.5<br/>half uniform, half frontier"]
        A3["adaptive_floor_0.0<br/>frontier only"]
    end
    ARMS --> ORDER["seed-major task order<br/>tasks 0–2 = seed 0 of every arm"]
    ORDER --> ARR["sbatch --array=0-8 · -t 20 min<br/>--constraint l40s|a100 · --exclude gpu010"]
    ARR --> PRE["CUDA preflight<br/>fail in seconds on a bad node"]
    PRE --> RUN["python -m cifar10_early_exit.train --config …"]
```

| item | value |
|---|---|
| optimizer | SGD, lr 0.1, momentum 0.9, Nesterov, wd 5e-4 |
| schedule | cosine over 40 epochs, batch 128, bf16 autocast, channels-last |
| speed (*measured*) | 9.5 s/epoch shuffled, 9.7–10.0 s/epoch adaptive on L40S |
| per run | about 7–8 min including warm-up and evaluation |
| total compute | about 1.2 GPU-hours |
| jobs | timing 2387776 · main grid 2387905 |

**Why 40 epochs and not 100:** you asked for results within an hour. 40 epochs still gets ResNet-18 to roughly 93–94% on
CIFAR-10, which is enough to compare samplers. Going back to 100 is a one-line change in `configs/sweeps/main.yaml`.

---

## 8. File map

| file | responsibility |
|---|---|
| `cifar10_early_exit/data.py` | `IndexedCIFAR10`, transforms, `MutableWeightedSampler`, `adaptive_weights`, `weight_diagnostics` |
| `cifar10_early_exit/model.py` | `MultiExitResNet18`, `ExitHead`, `exit_depth`, `cumulative_flops` |
| `cifar10_early_exit/train.py` | run loop, EMA depth, sampler update, logging, checkpoint and resume, final eval |
| `cifar10_early_exit/eval.py` | collect probs, per-exit accuracy, θ sweep |
| `cifar10_early_exit/plots.py` | acc vs MACs, per-exit bars, ESS / unique / depth over epochs |
| `scripts/make_sweep.py` | sweep YAML → merged configs, tasks.txt, sbatch, launch.sh |
| `scripts/collect.py` | eval.json files → summary.csv and sweep.csv, mean ± std per arm |
| `configs/` | `base.yaml`, `sweeps/{smoke,timing,main}.yaml`, `generated/` |
| `slurm/train_array.sbatch.tmpl` | Slurm template |
| `NOTES.md` | running log: what ran, job IDs, numbers, issues |

---

## 9. Caveats to keep in mind when reading results

1. **Replacement confound.** Shuffled sees every image once per epoch. The adaptive arms draw with replacement, so even at
   uniform weights they only see about 63% of distinct images per epoch. A gap between them mixes the frontier weighting
   with with-replacement sampling. The clean control is `uniform_replacement` (adaptive sampler with `uniform_frac = 1.0`),
   which is three more runs.
2. **Floor 0.0 is milder than it sounds.** With K = 4, `mid` ranges only from 0.25 to 1.0, so the weights differ by at
   most about 4× before the `moved` term. Any diversity collapse should show up in the logged `ess_frac` and `unique_frac`.
3. **`agree` measures agreement, not correctness.** An image that every exit gets wrong in the same way gets depth 1
   ("easy"). The `conf` mode is available as an alternative.
4. **The optional `fixed_easy_to_hard` arm is not built.** It needs a difficulty scorer, run as a separate job first.
5. **Three seeds.** A difference smaller than the spread across seeds should be read as "no effect".
