# NOTES: running log

## 2026-11-26: setup

**Ouro investigation** (read `modeling_ouro.py` from `ByteDance/Ouro-1.4B` on HF):
- Loop count = attribute `OuroModel.total_ut_steps` (config default 4), read on every forward → set at runtime.
- KV cache index = `current_ut * 24 + layer_idx`, sized for 4 loops → any k ≤ 4 is safe.
- Built-in per-token exit gate (`early_exit_gate`, `early_exit_threshold`, config 1.0 = always 4 loops).
  We set `early_exit_threshold=None` so logits always come from loop k.
- README says `transformers<4.56`, but the current modeling code (with the merged KV-cache fix) crashes on 4.54.1 (`key_cache` has no setter). It works with 4.56.2. We use 4.56.2, peft 0.17.0, torch 2.5.1.
- No vLLM: it ignores variable loops. Generation is HF `generate`.

**Design decisions** (simplified from the brief at the user's request: one model, one task, baseline vs curriculum):
- Model: Ouro-1.4B base + LoRA r=32 (all linear layers) + loop head (MLP on loop-1 query hidden state, zero-init → uniform k).
- Task: picked after the zero-shot probe (Countdown n∈{2,3,4} vs direct-answer arithmetic ops∈{1..4}).
- Answers are one line after `Answer:` / `=` (few-shot, base model), not `<answer>` tags.
- GRPO: 16 prompts × 8 rollouts, one on-policy step per batch (clip inactive), β=0 (no KL), 200 steps.
- Reward r = correct − λ_t·k, λ_max = 0.1, K = 4.
- 2×2 arms: {random, adaptive_e2h} × {const λ, λ warmup}, 3 seeds each = 12 runs. All on Unity, same GPU type
  (L40S), same software, so cluster differences can't explain any gap.
- Curriculum `adaptive_e2h`: frontier starts at the easiest level; batch = 75% frontier + 25% replay of easier levels;
  unlock when the last 4 steps' frontier rollout accuracy averages ≥ 0.5 (after ≥ 8 steps), or forced after 20% of
  training; once all levels are unlocked, sampling is uniform (same as baseline). So the arms differ only in order.
- λ warmup: 0 for the first 25% of steps, linear to λ_max at 50%.
- Logging: local JSONL (no W&B key needed).

**Pre-registered decision rule** (written before any training result): see the docstring of `scripts/analyze.py`.
Primary metric S = test acc − λ_max·mean k with the learned k. H1 is supported if `curriculum_full` beats
`baseline` on S by more than 1 pooled SD without losing more than 1 SD of accuracy.

**Bug found and fixed (2026-11-26):** with transformers 4.56, Ouro's cached `generate()` ignores the padding mask, so
left-padded rows decode garbage (identical nonsense across rows) while unpadded rows are fine. Fix: our own KV-cached
decode loop in `ouro_wrap.generate` that passes an explicit 4D additive mask as `{"full_attention": mask}` and uses
Ouro's `UniversalTransformerCache`. Check (`scripts/selftest.py`): batched greedy == HF single-prompt greedy on 12/12
prompts at k=1 and k=4. torch 2.5's mem-efficient SDPA kernel is disabled (rejected the mask layout).

## 2026-11-26: zero-shot probe (untrained Ouro-1.4B, greedy, 150 VAL problems per level)

Countdown (level = #numbers):
| k | L2 | L3 | L4 | all |
|---|---|---|---|---|
| 1 | 0.627 | 0.147 | 0.027 | 0.267 |
| 2 | 0.740 | 0.180 | 0.033 | 0.318 |
| 3 | 0.800 | 0.193 | 0.040 | 0.344 |
| 4 | 0.773 | 0.187 | 0.040 | 0.333 |

Arithmetic (level = #operators):
| k | L1 | L2 | L3 | L4 | all |
|---|---|---|---|---|---|
| 1 | 0.987 | 0.260 | 0.047 | 0.007 | 0.325 |
| 2 | 1.000 | 0.580 | 0.193 | 0.060 | 0.458 |
| 3 | 1.000 | 0.687 | 0.280 | 0.067 | 0.508 |
| 4 | 1.000 | 0.693 | 0.307 | 0.060 | 0.515 |

**Decision: task = arith, levels 1–4.** Harder problems clearly need more loops (L2: 0.26 → 0.69 from k=1 to 4), and
1 loop is enough for L1, which is exactly the structure the hypothesis needs. On Countdown, loops barely help.

**Decision: λ_max = 0.05** (was 0.1). Best k per level on the probe: at λ=0.1 → 1/2–3/2/1, with a tiny gap between
"lazy" and "adaptive" (expected S 0.29 vs 0.23). At λ=0.05 → 1/3/3/3, with lazy-everywhere S ≈ 0.28 vs best adaptive
≈ 0.39, a gap large enough to measure. Chosen on validation data, before any training run.

## 2026-11-26: smoke test (adaptive_e2h + λ warmup, 12 steps)
- Runs end to end; ~11 s/step on L40S (128 rollouts), peak memory well under 48 GB.
- The curriculum unlocked L2 at step 3 (ready), L3/L4 by max-dwell, as designed.
- Loop-head entropy moved only 1.386 → 1.383 in 12 steps → head_lr 3e-4 → 1e-3; steps 200 → 300.
- Note: with λ > 0, a group where every rollout is wrong still gets advantages from the loop cost alone
  (fewer loops = higher reward). That is exactly the push toward lazy k=1 on problems that are too hard.

## 2026-11-26: launched 12 runs (4 arms × seeds 0,1,2) + untrained test reference, all on Unity L40S.

## 2026-11-27: v1 grid results (12/12 runs, full table in results/verdict.md, figures in results/figures/)

| arm | acc | mean k | S | verdict vs baseline (pre-registered 1-SD rule) |
|---|---|---|---|---|
| untrained best (k=3) | 0.537 | 3 | 0.387 | reference |
| baseline | 0.458 ± 0.009 | 1.00 | 0.408 ± 0.009 | — |
| lam_warmup | 0.597 ± 0.001 | 3.33 | 0.430 ± 0.029 | "SUPPORTED", but ΔS = +0.023 vs pooled SD 0.021, Welch p = 0.30 → marginal |
| data_curr | 0.452 ± 0.007 | 1.00 | 0.403 ± 0.007 | inconclusive (no difference) |
| curriculum_full | 0.588 ± 0.022 | 3.67 | 0.405 ± 0.014 | inconclusive (no difference) |

- H1 (curriculum_full beats baseline on S): **not supported**, ΔS = −0.003.
- H2: the data curriculum does not stop the k=1 collapse (3/3 seeds collapse, same as baseline). λ warmup stops k=1 collapse
  but replaces it with a collapse to a fixed k=3–4 (loops are free while the head commits).
- H3 (loops rise with difficulty): **no arm**. Every loop head picks one k for all problems; k(L4) − k(L1) = 0 everywhere.
- Every trained arm beats the untrained reference (S 0.40–0.43 vs 0.387): training improves the LM itself.
- Why: the loop head commits to one global k within ~10–20 steps (entropy → 0), then never explores again. ~85% of
  GRPO groups are "dead" (all 8 rollouts equally right/wrong at the same k), so learning signal is sparse.
  One curriculum_full seed did move from k=4 to k=3 at step ~200 once λ was high: the only head change seen after lock-in.
- Conclusion: v1 tests "which k does the head lock onto", not adaptive compute. A fair test of the hypothesis
  needs a loop head that keeps exploring (lower head lr, entropy bonus), i.e. a v2.
