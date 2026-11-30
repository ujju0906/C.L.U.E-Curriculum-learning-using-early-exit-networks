# High-Level Implementation Spec: Adaptive Exit-Depth Curriculum on ResNet + CIFAR-10

## 1. Objective
Build a clean, reproducible PyTorch training and evaluation pipeline for a **multi-exit ResNet on CIFAR-10** where a **per-sample exit-depth signal** updates a **data sampler between epochs**, keeping a configurable uniform sampling floor (`uniform_frac`) to preserve sample diversity.

Use this setup as a fast sandbox to test sampler stability, effective sample diversity, and accuracy-vs-compute trade-offs before porting the sampler pattern to a control policy.

---

## 2. Dataset & Index-Aware Loader
* **Dataset:** `torchvision.datasets.CIFAR10` (50,000 train images, 10,000 test images, 10 classes).
* **Index tracking:** Wrap or subclass the dataset so `__getitem__(self, idx)` returns `(idx, image, label)`. Every training sample `idx` in `[0, N-1]` needs a stable index to read/write its running exit-depth state.
* **Standard augmentations:** Random horizontal flip + random crop (with padding) on train; deterministic tensor normalization on test/val.
* **Sampler update:** Recreate `WeightedRandomSampler` (or update weights and rebuild `DataLoader`) at the start of each epoch using the updated depth array.

---

## 3. Multi-Exit ResNet Architecture
* **Backbone:** CIFAR-style ResNet (e.g., `ResNet-18` or `ResNet-32`) modified with `K = 4` exits (3 intermediate exit branches + 1 final classifier head).
* **Exit placement:** Attach lightweight exit branches after 3 intermediate stage boundaries and keep the final classification head at the end of the backbone.
  * Each intermediate branch should pool/project spatial features to a compact embedding and apply a linear layer producing 10 logits.
* **Forward pass output:** `forward(x)` returns a list/tuple of 4 logit tensors `[logits_1, logits_2, logits_3, logits_4]`, each of shape `(batch_size, 10)`.

---

## 4. Training Loss & Exit-Depth Definition
* **Training loss:** Sum of cross-entropy losses across all 4 exits:
  $$\mathcal{L} = \sum_{k=1}^{4} \text{CE}(\text{logits}_k, y)$$
  (Keep equal weights by default as a clean baseline; log each exit's loss and accuracy separately.)
* **Per-sample exit depth (`depth[idx]`):**
  * Initialize `depth = torch.full((N,), float(K))` and `prev_depth = depth.clone()` before epoch 0.
  * During training, after `opt.step()`, compute a lightweight depth proxy from the already-computed logits without extra backward passes:
    * Let `pred_final = logits_4.argmax(dim=-1)`.
    * For each sample in the batch, find the **first (shallowest) exit `k` in `1..4`** whose predicted class matches `pred_final` (or whose top-1 probability exceeds a confidence threshold `conf_thresh`, with fallback to `K` if none qualify).
    * Optionally smooth updates with an exponential moving average (EMA) across epochs (e.g., `depth[idx] = alpha * d_new + (1 - alpha) * depth[idx]`) so single-step noise does not whip-saw weights.

---

## 5. Adaptive Sampler (Frontier + Uniform Floor)
At the start of each epoch `e` (after epoch 0, or using initial uniform weights on epoch 0):
1. **Mid-depth / frontier score:** Higher weight for samples near the middle of the exit range rather than already-trivial or stuck extremes, e.g.:
   * `mid = 1.0 - |depth - (K + 1) / 2.0| / (K / 2.0)` (clamped to `[0, 1]`)
   * `moved = |depth - prev_depth|` (normalized or scaled)
   * Combine into raw score `raw_w = mid + beta * moved + eps` (`eps > 0` for numerical safety).
2. **Normalize & blend uniform floor:**
   * Normalize `p_adapt = raw_w / raw_w.sum()`.
   * Blend with a uniform floor `u = uniform_frac` (e.g., `0.5` vs. `0.0` ablation):
     `weights = u * (1.0 / N) + (1.0 - u) * p_adapt`
3. **Sample:** Pass `weights` to `WeightedRandomSampler(weights, num_samples=N, replacement=True)`.
4. Snapshot `prev_depth = depth.clone()` at the epoch boundary before collecting new depth updates.

---

## 6. Required Comparison Arms & Metrics
Run each arm across **3 random seeds** with identical optimizer, schedule, and batch size:
1. **`shuffled`**: Standard uniform random sampling every epoch.
2. **`adaptive_floor_0.5`**: Adaptive sampler with `uniform_frac = 0.5`.
3. **`adaptive_floor_0.0`**: Adaptive sampler with `uniform_frac = 0.0` (no uniform floor—tests diversity collapse/starvation).
4. *(Optional)* **`fixed_easy_to_hard`**: Static curriculum baseline for direct comparison against your prior notes.

### Test-Time Early Exiting & Logging
* **Test exit rule:** At evaluation time, exit at the earliest layer `k` where confidence (e.g., max softmax probability) meets a threshold `theta` (sweep `theta` across values to trace the speed-accuracy curve).
* **Log per run:**
  * Overall test accuracy and **average layers/FLOPs used** across `theta` sweep.
  * Per-exit accuracy on the full test set (exits 1, 2, 3, and 4) to check whether shallow or deep exits gain or lose accuracy.
  * Sampler diagnostics per epoch: weight entropy / effective sample size and mean exit depth across epochs.

---

## 7. Suggested Repo Layout for the Agent
```text
cifar10_early_exit/
├── data.py          # Indexed CIFAR-10 wrapper + train/test transforms + sampler builder
├── model.py         # ResNet backbone with 4 early-exit heads + exit-depth helper
├── train.py         # Multi-seed training loop, EMA depth tracking, checkpointing
├── eval.py          # Threshold sweep, average exit depth / compute, per-exit accuracy
└── plots.py         # Accuracy vs. avg layers curves & per-exit comparison plots