# CLAUDE.md — Curriculum learning for early-exit networks, across architectures

Put this file at the root of a new, empty project folder. If the user also gives you the friend's notebooks (`exp1_curriculum_early_exit.ipynb`, `exp3_sigma_sweep.ipynb`), put them in `friend-notebooks/`. They are the source of truth. The key code is also copied below, so you can work without them.

Read this whole file before writing code. Work in small steps, verify each one, and keep a running log in `NOTES.md`: what you ran, the numbers, and what broke.

---

## 1. What this project is

A **multi-exit network** has small classifier heads partway through, so an easy image can be answered early and save compute. **Curriculum learning** means training on easy examples first, then harder ones.

A friend ran this on a **ResNet-18 with 4 exits** on CIFAR-10 and compared three training orders:

- `baseline`: random order
- `curriculum`: easy to hard
- `anti`: hard to easy

**Friend's result (1 seed):** easy-to-hard **helped exit 1 by about 1 point but hurt exits 2 to 4 by 1 to 3 points**. Anti-curriculum did roughly the reverse. Separately, weighting each exit's loss toward a different difficulty band hurt every exit at σ = 0.3 and was neutral at σ = 1.0. The damage tracked effective sample size.

**Our question:** is that shallow-vs-deep trade-off specific to ResNets, or does it appear in other architectures too? We keep **everything identical except the architecture**, and add controls the original lacked: 3 seeds and a random-order arm with the same pacing.

---

## 2. Project layout to create

```
clue-xarch/
  CLAUDE.md  NOTES.md  README.md  requirements.txt
  configs/                    # one YAML per experiment or sweep
  src/clue/
    data.py                   # CIFAR-10/100, augmentation, scoreset, IndexedDataset
    models/resnet_ee.py       # friend's EarlyExitResNet18 (unchanged)
    models/vit_ee.py          # early-exit ViT (section 5)
    models/msdnet_ee.py       # wrapper around an existing MSDNet implementation
    models/convnext_ee.py     # optional
    scoring.py                # 2-fold difficulty scoring + caching + prediction depth
    pacing.py                 # root pacing + per-epoch samplers for every arm
    train.py                  # one run: (arch, dataset, arm, budget, seed) -> eval.json
    evaluate.py               # per-exit accuracy, tau sweep, compute curve
    flops.py                  # cumulative MACs to reach each exit
    weighting.py              # per-exit Gaussian weighting (optional arm)
  scripts/
    launch_grid.py            # expand a sweep YAML into run configs + a job list / SLURM array
    collect.py                # merge all eval.json -> results/summary.csv
    plots.py                  # all figures in section 9
  results/<dataset>/<arch>/<arm>/b<budget>_s<seed>/eval.json
  cache/difficulty_<dataset>_<scorer-arch>_seed<s>_ref<E>.npy
```

Make every run come from a config. A run skips itself if its `eval.json` already exists, so sweeps can be re-launched safely. Log the config, git hash and package versions with each run.

---

## 3. The friend's code: keep this logic exactly

Port it into the modules above **without changing the logic**. Then reproduce the friend's ResNet-18 numbers (section 8, step 1) before adding anything new.

### 3.1 Hyperparameters (ResNet-18)

```python
BATCH = 128; LR = 0.1; WEIGHT_DECAY = 5e-4; MOMENTUM = 0.9   # SGD, nesterov=True
# OneCycleLR(max_lr=LR, total_steps=epochs * (N // BATCH)); AMP on GPU
REF_EPOCHS = 4        # quick; 6 for full runs. Scorer is deliberately UNDER-trained
LAMBDA0 = 0.25        # curriculum starts with the easiest 25%
GROW_FRAC = 0.5       # full data reached halfway through training
NUM_EXITS = 4
```

### 3.2 Data

```python
MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
train_tf = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(),
                      T.ToTensor(), T.Normalize(MEAN, STD)])
test_tf  = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])
trainset = torchvision.datasets.CIFAR10("./data", train=True,  download=True, transform=train_tf)
# same training images, NO augmentation — used only for difficulty scoring
scoreset = torchvision.datasets.CIFAR10("./data", train=False, download=True, transform=test_tf)
scoreset.data, scoreset.targets = trainset.data, trainset.targets
testset  = torchvision.datasets.CIFAR10("./data", train=False, download=True, transform=test_tf)
```
(For CIFAR-100, use the CIFAR-100 mean/std and `NUM_CLASSES = 100`.)

### 3.3 Friend's model

```python
class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False);     self.bn2 = nn.BatchNorm2d(cout)
        self.short = nn.Sequential()
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
    def forward(self, x):
        o = F.relu(self.bn1(self.conv1(x))); o = self.bn2(self.conv2(o))
        return F.relu(o + self.short(x))

class ExitHead(nn.Module):          # deliberately cheap: pool + linear
    def __init__(self, cin, ncls):
        super().__init__(); self.pool = nn.AdaptiveAvgPool2d(1); self.fc = nn.Linear(cin, ncls)
    def forward(self, x): return self.fc(torch.flatten(self.pool(x), 1))

class EarlyExitResNet18(nn.Module):
    def __init__(self, ncls=10):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(True))
        self.layer1 = nn.Sequential(BasicBlock(64, 64, 1),   BasicBlock(64, 64))
        self.layer2 = nn.Sequential(BasicBlock(64, 128, 2),  BasicBlock(128, 128))
        self.layer3 = nn.Sequential(BasicBlock(128, 256, 2), BasicBlock(256, 256))
        self.layer4 = nn.Sequential(BasicBlock(256, 512, 2), BasicBlock(512, 512))
        self.exit1, self.exit2 = ExitHead(64, ncls), ExitHead(128, ncls)
        self.exit3, self.exit4 = ExitHead(256, ncls), ExitHead(512, ncls)
    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x); e1 = self.exit1(x)
        x = self.layer2(x); e2 = self.exit2(x)
        x = self.layer3(x); e3 = self.exit3(x)
        x = self.layer4(x); e4 = self.exit4(x)
        return [e1, e2, e3, e4]
```
**Every model in this project must return a list of 4 exit logits, shallowest first.** The rest of the code depends on that.

### 3.4 Difficulty scoring (2-fold cross-validated)

```python
def compute_difficulty(seed, make_model, ref_epochs):
    set_seed(seed); perm = np.random.permutation(N); diff = np.zeros(N, dtype=np.float32)
    for tr, te in [(perm[:N//2], perm[N//2:]), (perm[N//2:], perm[:N//2])]:
        ref = train_reference(make_model, tr, ref_epochs, seed)   # same loss as main training
        diff[te] = score_losses(ref, te)   # per-sample CE at the FINAL exit, on scoreset (no aug)
    return diff                            # low loss = easy
order_easy_first = np.argsort(difficulty)
```
A model scoring data it trained on would rank by memorization, so the two folds must stay separate. **Saturation check:** print loss percentiles (1, 10, 25, 50, 75, 90, 99). If the 25th percentile is about 0, the scorer is over-trained and the ordering is close to random, so lower `ref_epochs`. Cache the result to `cache/`.

### 3.5 Pacing and sampler (identical steps for every arm)

```python
def pace(epoch, epochs):
    t = min(1.0, epoch / max(1, GROW_FRAC * epochs))
    return min(1.0, math.sqrt(LAMBDA0**2 + (1 - LAMBDA0**2) * t))     # root pacing

def epoch_loader(arm, epoch, epochs):
    if arm == "baseline":
        return DataLoader(trainset, batch_size=BATCH, shuffle=True, drop_last=True, ...)
    order = {"curriculum": order_easy_first,
             "anti": order_easy_first[::-1],
             "random_pacing": RANDOM_ORDER}[arm]      # RANDOM_ORDER = fixed random permutation per seed
    k = max(BATCH, int(pace(epoch, epochs) * N))
    w = torch.zeros(N); w[torch.as_tensor(order[:k].copy())] = 1.0
    sampler = WeightedRandomSampler(w, num_samples=N, replacement=True)   # N draws -> same steps
    return DataLoader(trainset, batch_size=BATCH, sampler=sampler, drop_last=True, ...)
```
`random_pacing` is **new**. It's the friend's sampler with a random order instead of a difficulty order. It tells us whether "easy first" matters or only "a growing subset" does.

### 3.6 Loss

Uniform average over exits: `loss = sum(F.cross_entropy(o, y) for o in outs) / NUM_EXITS`.

Optional per-exit weighting arm (friend's experiment 3):
```python
MU = torch.linspace(0, 1, NUM_EXITS)            # exit k targets difficulty rank MU[k]
def exit_weights(r, sigma):                     # r = difficulty rank in [0,1] per sample
    return torch.exp(-((r[:, None] - MU[None, :])**2) / (2 * sigma**2))
w = exit_weights(r, sigma); w = w / w.sum(0, keepdim=True).clamp_min(1e-8)
loss = sum((w[:, k] * F.cross_entropy(o, y, reduction="none")).sum() for k, o in enumerate(outs)) / NUM_EXITS
```
Use σ = 1.0. This needs an indexed dataset that returns `(x, y, idx)`.

### 3.7 Evaluation

```python
def evaluate(logits, labels, exit_macs, taus=(0.0,0.3,0.5,0.6,0.7,0.8,0.85,0.9,0.925,0.95,0.97,0.99,0.995,0.999,1.01)):
    probs = torch.softmax(logits, -1); conf, pred = probs.max(-1)    # logits: [N, exits, classes]
    correct = (pred == labels[:, None])
    per_exit = correct.float().mean(0)                              # accuracy if everyone used exit k
    curve = []
    for tau in taus:
        passes = conf >= tau; passes[:, -1] = True                  # final exit always accepts
        chosen = passes.float().argmax(1)                           # first exit clearing tau
        acc = correct[torch.arange(len(labels)), chosen].float().mean().item()
        macs = exit_macs[chosen.numpy()].mean()
        curve.append({"tau": tau, "acc": acc, "macs": float(macs),
                      "frac_of_full": float(macs / exit_macs[-1]),
                      "exit_rates": np.bincount(chosen.numpy(), minlength=NUM_EXITS).tolist()})
    return {"per_exit_acc": per_exit.tolist(), "curve": curve}
```
**Also add** `agree_with_final[k]`: the fraction of test images where exit k's prediction equals exit 4's. It's cheap and it matters for a possible speculative-decoding follow-up.

### 3.8 Compute

The friend used cumulative multiply-accumulates (MACs) to reach each exit, counting conv and linear layers with forward hooks, and including the cost of every earlier head. Keep that for CNNs. **For ViT, also count the attention matmuls** (QKᵀ and attention × V, about 2 · tokens² · width per block), which aren't `nn.Linear`. Or use `fvcore`/`ptflops` and cross-check one block by hand.

---

## 4. Arms

| Arm | Order | Purpose |
| --- | --- | --- |
| `baseline` | Random, full data each epoch | Control |
| `curriculum` | Easy to hard, root pacing | Hypothesis |
| `anti` | Hard to easy, root pacing | Ordering control |
| `random_pacing` | Random order, same root pacing | Is it the order or the pacing? |
| `perexit_sigma1` (optional) | Per-exit weighting, σ = 1.0 | Friend's best weighting variant |

---

## 5. Architectures

Every model has **4 exits at about 25 / 50 / 75 / 100% of depth**, with cheap heads.

### 5.1 `resnet18`: the friend's model (section 3.3), unchanged.

### 5.2 `vit_small` (main new architecture), trained **from scratch**

No ImageNet pretraining, because a pretrained model already knows which images are easy and that muddies the curriculum effect.

```python
class EarlyExitViT(nn.Module):
    # patch 4 -> 8x8 = 64 tokens; 8 pre-norm transformer blocks; width 256; 8 heads; MLP ratio 2
    # learned positional embedding; no CLS token (mean-pool instead)
    # exits after blocks 2, 4, 6, 8; each exit = LayerNorm -> mean over tokens -> Linear(256, ncls)
    def forward(self, x):
        h = self.patch_embed(x) + self.pos            # [B, 64, 256]
        outs = []
        for i, blk in enumerate(self.blocks, 1):
            h = blk(h)
            if i in (2, 4, 6, 8): outs.append(self.heads[str(i)](h))
        return outs
```
**ViT training recipe** (ViTs need different settings from ResNets): AdamW, lr 1e-3, wd 0.05, cosine schedule with 5 warmup epochs, batch 128, label smoothing 0.1, gradient clip 1.0, the same augmentation as the friend. If you add RandAugment, add it identically for **every** arm. Sanity target: at the largest budget, baseline final-exit accuracy should reach at least about 75 to 80% on CIFAR-10. If it doesn't, stop and tell the user before running the grid. The reference scorer for ViT will need more epochs than ResNet's 4; pick it with the saturation check in 3.4.

### 5.3 `msdnet`, built for early exits

Don't write it from scratch. Use an existing CIFAR implementation, either the original MSDNet code or the one in Han et al.'s L2W-DEN repo (https://github.com/LeapLabTHU/L2W-DEN). **Verify the link and that it runs.** Use 4 of its classifiers, the ones nearest 25 / 50 / 75 / 100% depth, and keep its own training recipe. Write the exact choice in `NOTES.md`.

### 5.4 `convnext_atto` (optional): a modern small CNN from scratch, with exits after each of its 4 stages.

---

## 6. Difficulty scorers

1. **Own-architecture scorer (main):** each architecture scores the data with its own under-trained reference model.
2. **ResNet scorer for all (secondary):** reuse the ResNet-18 ranking for every architecture.
3. Report the **Spearman correlation** between the ResNet and ViT rankings, with a scatter plot. Whether different architectures agree on what's "easy" is a result in its own right.
4. Optional: **prediction depth** from the reference models, meaning the first exit whose prediction is correct and stays correct at every later exit. Report its correlation with the loss score.

---

## 7. Experiment grid

- **Dataset:** CIFAR-10 first. CIFAR-100 later, same code.
- **Budgets (epochs):**
  - ResNet-18: {6, 12, 24, 40} to match the friend
  - ViT: {25, 50, 100}
  - MSDNet: {12, 24, 40}
  - plus **one shared budget for all architectures** (for example 50) for a like-for-like table
- **Seeds:** {0, 1, 2}.
- **Arms:** the 4 main arms from section 4, with `perexit_sigma1` only if time allows.
- **Size:** about 130 to 150 runs on CIFAR-10. **Before launching any sweep, time one run per architecture, estimate total GPU-hours, and show the user.**
- **Launching:** `scripts/launch_grid.py` expands a sweep YAML. Ask the user whether their GPUs use SLURM (`sbatch --array`) or plain local runs (a job list for GNU parallel).

---

## 8. Order of work, with check-ins

1. **Port and reproduce.** Port the friend's code, then run ResNet-18 QUICK (seed 0, budgets 6/12/24, arms baseline/curriculum/anti). Compare per-exit accuracy with the friend's notebook output. *Show the user the table.*
2. Add `random_pacing` and 3 seeds. Run the full ResNet-18 grid.
3. **ViT:** get a sane baseline, run the ViT scorer and its saturation check. *Show the user baseline accuracy and loss percentiles.* Then the ViT grid.
4. MSDNet grid, then the shared-budget runs.
5. Scorer comparison (section 6).
6. CIFAR-100 for the main arms if time allows.
7. Plots, `summary.csv`, and a README with exact reproduce commands.

---

## 9. Outputs for the report

1. **Headline figure:** one panel per architecture. x = exit 1 to 4, y = curriculum − baseline (points), one line per budget, with seed error bars. It shows at a glance whether "helps exit 1, hurts deep exits" repeats.
2. **Delta table:** for each architecture × budget × exit: curriculum − baseline, anti − baseline, random_pacing − baseline, as mean ± std.
3. **Accuracy vs compute curves** from the τ sweep, one plot per architecture, all arms, at the shared budget.
4. **Budget plot:** does the curriculum effect shrink as the budget grows?
5. **Scorer agreement:** Spearman correlation and a scatter plot of ResNet vs ViT difficulty.
6. **Exit agreement:** `agree_with_final[k]` per arm. Does a curriculum make shallow exits agree more with the final exit?

Save figures as PNG and PDF, with the CSV data behind each one.

---

## 10. Rules

- In any comparison, every arm uses identical steps, batch size, optimizer, augmentation and evaluation.
- Treat gaps smaller than about 1 standard deviation across seeds as **no effect**. Report arms that lose, too.
- Never tune on the test set. If you need a validation set, hold out 5k training images the same way for every arm.
- Ask the user before anything expensive: more than about 20 GPU jobs, or large downloads.
- Check any outside repo, package or API before relying on it. If something in this file turns out to be wrong, say so and propose a fix. Don't silently work around it.
- Credit the friend's original code in the README.

## 11. References

- Wu, Dyer, Neyshabur 2021, *When do curricula work?*: https://arxiv.org/abs/2012.03107
- Hacohen & Weinshall 2019 (root pacing): https://arxiv.org/abs/1904.03626
- Bakhtiarnia et al. 2021, curriculum for multi-exit networks: https://arxiv.org/abs/2104.10461
- Han et al. 2022, L2W-DEN, per-exit sample weighting (ECCV): https://arxiv.org/abs/2209.08310
- Huang et al. MSDNet: https://arxiv.org/abs/1703.09844
- Bakhtiarnia et al. 2021, Multi-Exit Vision Transformer: https://arxiv.org/abs/2106.15183
- Baldock et al. 2021, prediction depth: https://arxiv.org/abs/2106.09647
- Kwok et al. 2024, difficulty depends on architecture: https://arxiv.org/abs/2401.01867
