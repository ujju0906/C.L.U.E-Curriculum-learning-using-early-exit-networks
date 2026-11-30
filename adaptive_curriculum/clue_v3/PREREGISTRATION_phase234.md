# C.L.U.E. v3: pre-registration for the Phase 2–4 pilot (Gate C, Gate D)

Written 2026-11-29 before the pilot jobs ran. **Disclosure.** While developing the code, I already looked at these
runs, all on the selection half V of backbone seed 0 (seeds 1–2 for the input-variant check):
- gate input variants (features / history / confidence-only), epochs and learning rate, at λ = 0.1 and 0.3, arm A;
- one F2 smoke run (all 9 arms, backbone 0, one gate seed).
From these I froze the primary gate: confidence + entropy + margin of the current exit only (no pooled features, no
history), MLP 3→64→1, AdamW lr 3e-3, wd 1e-4, 100 epochs, batch 128. **These results are exploratory.**

## Protocol (fixed now)
- **Frozen (Phases 2–3).** Backbones R0 = e40 shuffled seeds 0–2. The 5k val split is split once (seed 2026) into
  G = 2.5k gate-training and V = 2.5k selection/report. λ* = argmin over {0, 0.1, 0.3, 0.5} of arm A's mean
  cost@target on V. F2 runs 9 arms at λ* × 3 backbones × 3 gate-init seeds. Pairing is by backbone, with gate seeds
  averaged first.
- **Joint (Phase 4).** From scratch, v2 recipe plus gates and the β expected-cost term (α = β = 1, CE in β), 40 epochs.
  - λ pilot: arm A at λ ∈ {0.5, 1, 2, 4}, seed 0.
  - λ* = argmin of val gate cost@target (ties → smaller λ).
  - Then arms A, B, C, D × seeds 0–2 at λ*. Curriculum scores are fixed, from the v2 shuffled same-seed backbone's
    outputs on the 45k train split. These are in-sample: exits 3–4 are 99% correct there. λ_ref is 0.3.
- **Target** per seed: R0 val full-depth accuracy − 1 pp (5k val for joint, V for frozen: same-backbone full-depth − 1 pp).
- **Primary metric:** min mean compute (fraction of plain ResNet-18 MACs) reaching the target, over the gate's
  τ frontier (a global sweep plus a per-exit quantile grid). Also reported: frontier area over [0.30, 1.00],
  behaviour at τ = 0.5, premature stops, rescue recall.
- **Collapse:** more than 90% exit-1 routing at τ = 0.5 together with an accuracy loss of more than 5 pp vs full depth,
  for 3 consecutive epochs.
- **No test-set access** anywhere in the pilot.

## Expectations

| id | expectation | pass rule | prediction |
|---|---|---|---|
| P1 | λ* (frozen) | report | 0.3 or 0.5 |
| GC1 | Gate C: learned frozen gate A vs confidence threshold (same V) | mean paired Δcost@target ≤ −0.02 → gate better; ≥ +0.02 → worse; else tie | tie |
| GC2 | feature gate overfits | A_feats cost > A cost on every backbone | pass |
| GC3 | in-sample gate training hurts | A_trainsrc cost > A cost + 0.03 (mean) | pass |
| GC4 | supervised-oracle BCE vs expected loss | \|A_bce − A\| < 0.02 | pass |
| H3a | decision curriculum (frozen) B vs A | B better if paired CI of Δcost excludes 0 and mean ≤ −0.01 | not supported (\|Δ\| < 0.01) |
| H3b | B vs permuted E and conventional F | same rule | not supported |
| H2f | warmup on frozen gates C vs A | same rule | not supported |
| J1 | joint training keeps accuracy | A (λ*) val full-depth within 1.5 pp of R0, same seed | pass (expect ≈ −0.5 pp) |
| J2 | collapse exists at high cost | λ = 4 pilot meets the collapse definition | uncertain (~50%) |
| J3 | no collapse at λ* | A, B, C, D at λ* never meet the collapse definition | pass |
| H2 | warmup reduces premature stopping (joint) | C premature-stop rate < A on all 3 seeds and cost@target not worse by > 0.01 | not supported |
| H1 | decision curriculum improves the joint frontier | D vs A: mean Δcost@target ≤ −0.01 with paired CI excluding 0 | not supported |
| H4 | interaction | D − B − C + A on cost@target, report with CI | ≈ 0 |
| J4 | joint training improves early exits | joint A confidence-baseline cost@target < R0's confidence-baseline cost (same seed) on all seeds | likely (~65%) |
| L1 | logistics | joint run ≤ 12 min; whole pilot ≤ 3 GPU-h; ≤ 20 GPU jobs | pass |

## Gate D (hard stop)
Report all pilot arms and the GPU-hours used. A confirmation run (5+ seeds, and the one-time test evaluation of
operating points chosen on validation) needs explicit approval. The endpoint, the target and λ are frozen at the
values above.
