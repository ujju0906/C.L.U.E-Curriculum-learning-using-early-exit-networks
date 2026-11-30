# C.L.U.E. v3 --- Curriculum-Guided Adaptive Computation

**COMPSCI 682 \| Research and coding-agent implementation specification**

Status: proposed extension, not an implemented or validated method. Read this entire document before modifying code. The objective is a rigorous, reproducible investigation, not manufacturing a positive result.

## 1. Mission and existing evidence

We investigate whether curriculum learning (CL) helps multi-exit neural networks allocate computation. Previous experiments on supervised sample ordering have yielded small, inconsistent gains. Pivot from ordering classification examples to learning stop/continue decisions under explicit compute costs. Preserve the earlier work as the empirical motivation and reference baseline.

Current v2 setup (EXPECTATIONS.md): CIFAR-100, four-exit ResNet-18, fixed 45k train / 5k validation / 10k test, 15 and 40 epochs, seeds 0, 1, 2. Arms: shuffled, uniform_replacement, adaptive_floor_0.5, adaptive_floor_0.0. Strict depth uses the first exit from which all subsequent predictions agree and the final prediction is correct; otherwise depth 4. Rank frontier uses average-tie percentile r and weight 1 - \|r - 0.5\| / 0.5.

Observed adaptive floor 0.5 minus shuffled accuracy differences (percentage points):

  Metric                               15 epochs   40 epochs
  ---------------------------------- ----------- -----------
  Exit 1                                   +0.09       +0.43
  Exit 2                                   +0.55       -0.32
  Exit 3                                   -0.18       -0.10
  Exit 4                                   -0.41       -0.23
  Early-exit accuracy at theta=0.9         -0.33       -0.17

Reported confidence intervals cross zero for these comparisons. Three seeds do not establish equivalence or absence of an effect. Adaptive training loss sometimes falls faster but sampled losses need not be comparable. ESS/N falls to roughly 71% with floor 0 and 91% with floor 0.5; ESS measures concentration, not unique examples. Accuracy--compute curves nearly overlap. Do not claim CL universally fails.

### Inputs to inspect

-   `EXPECTATIONS.md`, `convergence.csv`, `effect_sizes.csv`, `1_convergence.png` through `4_sampler_behaviour.png`: v2 evidence.
-   `curriculum_early_exit_exp_2-2.ipynb`, `per-exit-sampling-cl.ipynb`, `sigma_sweep.ipynb`, original project proposal if available: earlier experiments.
-   `DESIGN.md`, `looped-curriculum-brief.md`: separate proposed looped-model RL direction, not evidence of completed experiments.
-   Locate actual training code, configs, split indices, checkpoints, MAC profiling and cluster instructions. Do not assume notebooks and v2 checkpoints share architecture or dataset. If unavailable, request them or reproduce the shuffled reference before proceeding.

## 2. Research questions and hypotheses

Primary H1: a curriculum over stopping-decision difficulty and/or computational cost improves the held-out accuracy--compute frontier compared with learned halting trained without curriculum.

H2: a compute-penalty warmup reduces premature stopping during joint training relative to a constant penalty at the same final cost coefficient.

H3: marginal benefit of additional depth is a more useful curriculum signal than conventional classification difficulty for learning stopping decisions.

H4: combining decision curriculum and penalty warmup yields an additional benefit beyond either alone. Treat this as uncertain; an interaction is not guaranteed.

Null: no reproducible practical gain over tuned non-curriculum learned halting or calibrated confidence thresholds. A learned gate beating a threshold alone is not evidence that CL helps.

Primary endpoint: relative reduction in mean inference MACs at a preselected matched accuracy target. Secondary: accuracy at matched compute, frontier area over common support, premature stopping, exit distribution, calibration, training cost, latency. Aspirational targets: 10--15% relative compute reduction or 1--2 percentage points accuracy gain; not predictions or pass guarantees.

## 3. Agent operating rules

1.  Audit existing repository before edits; record git commit, dependencies, hardware, data split hashes, model structure, preprocessing, training schedule and checkpoint availability in `NOTES.md`.
2.  Preserve existing code and results. Add a separate v3 module/config directory. Never overwrite historical checkpoints or CSVs. Use config-driven runs and unique run IDs.
3.  Work in phases, run unit tests and smoke tests before sweeps. Report evidence, failures, runtime and next decision at each gate. Ask approval before launching more than 20 GPU jobs, large downloads (\>50 GB), or changing research track. Do not assume cluster credentials or GPU access.
4.  Never tune on test data. Existing test plots have already been viewed; acknowledge this exploratory history. Use validation for all new decisions and, if feasible, an independent dataset or held-out confirmation split for final claims. No repeated test-driven selection.
5.  Match backbone initialization, optimizer, data augmentations, training examples/steps, split, gate capacity and final penalty across comparable arms. Log extra scoring passes and actual training time. Equal steps do not imply equal compute.
6.  Use seeds 0,1,2 for pilot; paired seeds 0--4 or more for confirmation if affordable. Report individual values, paired differences and uncertainty; do not treat images as independent training runs. Never discard losing arms or silently change hypotheses.
7.  Verify literature before claiming novelty. Learned halting, adaptive computation, cost scheduling and oracle routing are established ideas; the proposed contribution is their controlled interaction with curriculum learning. No literature novelty check has yet been performed.

## 4. Phase 0 --- Audit and reproduce

-   Verify checkpoint loading and output shapes `[B,100]` for each of four exits on CIFAR-100 (10 classes for CIFAR-10).
-   Confirm cumulative exit MACs C1 \< C2 \< C3 \< C4, including intermediate heads and later gate overhead. Record absolute MACs and normalization relative to plain ResNet-18; do not assume equally spaced costs.
-   Reproduce existing full-depth accuracy and confidence sweep from one checkpoint within numerical tolerance; if retraining, report seed variability rather than demanding exact reproduction.
-   Audit validation/test distinction in historical artifacts and ensure fixed evaluation transforms, model.eval(), no augmentation leakage.
-   Recompute effect-size CSV summaries; distinguish Welch intervals used historically from paired analysis proposed here.

Gate A: report checkpoint availability, reproduction table, hardware/time estimate, and any mismatches. Stop if model/data pipeline is broken.

## 5. Phase 1 --- Oracle and failure analysis (no backbone retraining)

For each validation image, save sample ID, label, four logits, four predicted labels, correctness vector, per-exit CE, confidence, entropy, top-two margin, and cumulative MACs. Save pooled features only if storage permits. Use deterministic inference. Cache training features separately; never use validation labels to train a gate evaluated on that same validation set.

Compute: - first-exit correct rate; all-exits correct; all-exits wrong; earliest correct exit distribution; - rescued: exit 1 wrong and any later exit correct; - overthinking: any earlier exit correct and a later exit wrong; separately report early correct/final wrong; - strict prediction depth vs earliest correct exit vs CE ranking; report disagreement and classwise distribution; - baseline implicit learning dynamics if epoch checkpoints exist: accuracy by fixed difficulty quantile and forgetting events (correct -\> wrong).

Oracle: for each image and lambda, select k maximizing `correct[k] - lambda * C[k]`, ties favor cheaper exit. Sweep lambda to trace a label-aware upper bound; optionally solve a discrete budget allocation or convexified frontier for exact matched budgets. Also report cheapest-correct oracle (all-wrong examples use cheapest exit). Oracle uses true labels and future outputs; it is NOT deployable and its compute is counterfactual. Do not confuse oracle union accuracy with final-exit accuracy.

Compare to global confidence threshold and validation-tuned per-exit thresholds. Report gap at common accuracy/compute points. Include a random routing baseline matched to exit proportions if useful.

Gate B: if oracle gap is practically negligible (suggested screening: \<5% relative MAC savings and \<1 pp accuracy improvement at relevant budgets), reconsider learned routing. If gap is large, proceed; it is an upper bound, not proof a gate can realize it. Select target accuracy from validation (e.g. baseline full-depth accuracy minus 1 pp) and freeze it before confirmation.

## 6. Phase 2 --- Learned halting on frozen backbone

### Architecture

Keep four classifiers. Add small MLPs at exits 1--3 (e.g. pooled feature projection + confidence, entropy, margin -\> Linear(64) -\> ReLU -\> Linear(1) -\> sigmoid). Exit 4 always stops. Only information available at the current or earlier exits may enter a gate. No true labels, future logits, or oracle scores at inference. Freeze backbone and classifiers, including BatchNorm running statistics; train gate modules only. Compare logits-only vs features+logits if resources allow.

For conditional stop probabilities h1,h2,h3, define p1=h1, p2=(1-h1)h2, p3=(1-h1)(1-h2)h3, p4=(1-h1)(1-h2)(1-h3). Assert probabilities sum to one. Train with exact differentiable expected objective across all four exits; no RL is required for this discrete small action space.

`J = mean_i sum_k p[i,k] * (loss[i,k] + lambda * C[k])`

Primary frozen-gate loss can use `loss=1-correct` to align with accuracy; compare CE surrogate as an ablation, noting different scales. Detach classification losses and features when frozen. Use normalized measured costs. Suggested lambda pilot grid: 0, 0.1, 0.3, 0.5; extend only on validation if no meaningful trade-off. Do not force collapse with unreasonable penalties. Optionally train one gate per lambda or a lambda-conditioned gate; use same approach across arms.

### Supervised oracle gate alternative

Generate per-sample optimal exit labels using the oracle reward. Train conditional stop/continue BCE on states up to the oracle exit, or use cost-sensitive expected loss above. Do not label unreachable later states as mandatory continue. Oracle labels are training targets only. Use held-out or out-of-fold predictions for gate training where feasible to avoid overly optimistic in-sample classifier correctness; a dedicated gate-training split is acceptable if all arms share it and backbone training data is matched. Document any unavoidable in-sample bias.

### Inference

Sequentially evaluate each stage; stop if h_k \>= tuned threshold, else continue. Tune threshold(s) on validation. Simulated routing from cached outputs is valid for accuracy/MAC estimates but not wall-clock latency. Implement actual active-batch compaction or batch-size-one early return for latency tests. Include gate and all visited classifier costs.

Gate C: compare learned gate to calibrated confidence baselines. Report oracle gap closed, matched-budget accuracy, calibration, and any failure. If learned gate cannot improve despite oracle gap, inspect gate features and label generalization before joint training.

## 7. Phase 3 --- Decision-difficulty curriculum (proposed method)

Conventional difficulty is not the same as usefulness of extra computation. A sample wrong at all exits is difficult but not rescued by depth. A sample correct early and wrong late may benefit from stopping.

For sample i at exit k\<4 define:

`G[i,k] = max_{j>k} (L[i,k] - L[i,j] - lambda_ref*(C[j]-C[k]))`

Use fixed `lambda_ref` within a curriculum comparison to avoid conflating score drift with cost warmup. For accuracy-aligned targets L=1-correct; for finer ranking use CE (separate ablation). G\>0 means a later exit has better cost-adjusted utility in hindsight. Decision margin `abs(G)` measures how obvious the decision is; small margins are ambiguous. Use the margin rather than signed gain for easy-to-ambiguous pacing. Ties and all-wrong cases require explicit handling; report their prevalence. Compute from training-only outputs; never expose future predictions to the inference gate.

Initial implementation: cache fixed scores from frozen backbone. Rank by margin within exit and optionally within class; ensure both stop and continue targets remain represented. Use soft weights rather than excluding all ambiguous samples:

`w_i(t) = floor + (1-floor)*[a(t)+(1-a(t))*rank_margin_i]`

where rank_margin is in \[0,1\], higher means clearer decision, floor=0.5 initially, a(t) increases from 0 to 1 over first half of training. Normalize weights to mean 1. For expected-loss training, define a sample score from reachable states (e.g. minimum margin along oracle path) and document aggregation; for per-state BCE use per-state margins. Keep full shuffled batches and equal updates. Log weight ESS `(sum w)^2/sum(w^2)`, class balance and stop/continue balance.

Controls: uniform weights; randomly permuted difficulty weights (same distribution and schedule); conventional classification difficulty curriculum; reverse decision curriculum (ambiguous first). If using sampling rather than weighting, match replacement scheme and number of draws with uniform replacement control. Dynamic score refresh is optional after fixed-score results; detach and refresh every 2--5 epochs, account for scoring overhead.

## 8. Phase 4 --- Computational cost curriculum and joint training

Cost schedule: for normalized progress u, lambda=0 for u\<=0.2, linear ramp to lambda_max by u=0.7, constant thereafter. Compare to constant lambda_max. Also include a delayed step penalty or matched integrated penalty as a diagnostic if warmup wins; warmup otherwise changes cumulative regularization exposure as well as ordering.

Joint objective:

`J = alpha * mean_k CE_k + beta * mean_i sum_k p[i,k]*(CE[i,k]+lambda(t)*C[k])`

Use alpha=1, beta=1 as pilot defaults, tune on validation. The auxiliary CE term trains all exits even if gate favors shallow exit, reducing starvation. Keep identical auxiliary losses in all joint arms. Compare a shared pretrained checkpoint vs from-scratch only as separate experiments. Start gates identically; optionally freeze then unfreeze backbone with lower LR. Do not use nondifferentiable correctness as sole backbone training signal. Exact expectation computes all exits during training; claim inference savings only unless measured training savings exist.

Premature collapse hypothesis must be tested, not assumed. Log mean stop probability, actual routed exit distribution, entropy, per-exit accuracy, fraction of shallow stops that are wrong but rescuable, and rescue opportunity recall. A high Exit-1 rate is not inherently collapse if accuracy remains high. Define collapse operationally before confirmation (e.g. \>90% Exit-1 routing with \>5 pp accuracy loss vs full depth for several evaluations). Report if no collapse occurs under reasonable costs; then H2 is unsupported and focus on H1/H3.

## 9. Experiment matrix and execution order

  --------------------------------------------------------------------------------------------------
  ID                Data/decision schedule        Cost schedule     Purpose
  ----------------- ----------------------------- ----------------- --------------------------------
  R0                Existing shuffled backbone    none              full-depth reference

  R1                same backbone                 threshold sweep   calibrated confidence baseline

  A                 uniform                       constant          learned halting baseline

  B                 decision curriculum           constant          isolate decision curriculum

  C                 uniform                       warmup            isolate compute curriculum

  D                 decision curriculum           warmup            combined proposed method

  E                 permuted score curriculum     constant          control for weighting schedule

  F                 conventional difficulty       constant          test H3

  G                 reverse decision curriculum   constant          order control
  --------------------------------------------------------------------------------------------------

Run frozen-gate A/B/E/F first (one seed smoke, then three paired seeds); warmup can be tested on frozen gates but collapse mechanism is most relevant to joint training. Then joint A/B/C/D with same backbone and training budget. Use 40 epochs as primary backbone budget, 15 as secondary. Gate-only epochs may be shorter (pilot 10--20, same across arms). Select 1--2 lambda values from validation pilot before full sweep; avoid huge Cartesian grid. Confirm promising comparisons with five or more paired seeds if budget permits. Secondary CIFAR-10 replication only after primary pipeline is stable. Optional label-noise or distribution-shift evaluation must use separately specified data and no test tuning.

Gate D: report all pilot arms and estimated GPU-hours. Ask before expensive sweep. Freeze primary endpoint, target accuracy, lambda choices, seed list and analysis before confirmation. Do not redefine success after seeing test results.

## 10. Evaluation and statistical analysis

-   Per-exit accuracy, final accuracy, routed accuracy, mean absolute MACs and normalized compute, exit histogram, calibration (ECE with fixed bins, Brier score), premature stop and overthinking rates.
-   Sweep global and per-exit confidence thresholds and gate thresholds; calibrate temperature on validation only. Compare frontiers over common support, not arbitrary identical thresholds. Use non-dominated points; specify interpolation or randomized mixture if used. Choose deployable operating points on validation and report their test accuracy and cost without retuning.
-   Relative compute saving = `(C_baseline-C_method)/C_baseline * 100`; distinguish relative percent from percentage points of normalized compute. Include gate overhead.
-   Report mean ± SD and per-seed paired deltas with 95% intervals; paired bootstrap over seeds or paired t intervals with explicit small-n limitations. Image-level bootstrap can quantify conditional test uncertainty but not replace seed variation. Multiple secondary comparisons are exploratory or adjusted (e.g. Holm). Do not equate p\>0.05 with equivalence. Predefine practical effect and uncertainty requirements.
-   Latency: same hardware, precision, batch size, warmup, synchronization; report median/p95 and throughput; distinguish cached simulation from real conditional execution. Training: total GPU-hours, scoring overhead, memory and convergence on fixed validation set.
-   Primary comparison D vs A and tuned R1; B vs A and C vs A isolate components; D-B-C+A estimates interaction at a common operating point. If D wins R1 but not A, report learned routing benefit, not curriculum benefit.

## 11. Outputs and implementation layout

Adapt to existing repository conventions rather than blindly creating duplicates.

    v3/
      configs/                 # dataset, split, seed, gate, lambda, curriculum
      models/halting.py
      data/cache_exits.py
      analysis/oracle.py
      analysis/learning_dynamics.py
      training/objectives.py
      training/curriculum.py
      training/train_gate.py
      training/train_joint.py
      evaluation/routing.py
      evaluation/metrics.py
      evaluation/plots.py
      scripts/run_grid.py
      tests/
      NOTES.md
      PREREGISTRATION.md
    results/v3/<run_id>/
      config.yaml
      metadata.json
      metrics.jsonl
      checkpoint.pt
      val_predictions.npz
      eval.json
      runtime.json

Provide CLI commands in README for cache, oracle, train, evaluate and aggregate; verify commands actually run. Each run records seed, git hash, split hash, versions, hardware, checkpoint source, cost convention, and failure status. Resume safely and do not silently skip incomplete jobs.

Required figures (PNG + underlying CSV, optionally PDF): oracle vs threshold vs learned frontier; final matched-budget paired effects with intervals; exit distribution and premature stop over epochs; cost schedule; decision margin and rescue distributions; curriculum ESS; per-exit and routed accuracy; training overhead/latency. Clearly mark validation vs test, measured vs illustrative. No fabricated plots.

Required tests: probability normalization and extreme gates; final exit forced; hand-calculated expected objective; oracle ties/all-wrong/overthinking; cumulative MAC accounting; no future features in gate; curriculum endpoints and mean-one weights; deterministic splits; frozen backbone unchanged including BN; simulated and real routing prediction agreement; no test access during training; resume integrity. Smoke test on small subset before full run.

## 12. Alternative track --- looped reasoning models (only if approved)

If oracle headroom is insufficient or vision routing remains unpromising, use the existing `DESIGN.md` and `looped-curriculum-brief.md` as the starting specification, not as completed work. Do not start Ouro or robotics automatically.

First build a tiny shared-block transformer (5--20M parameters, Kmax=8) for Countdown. Generate solvable problems with 2--5 operands and disjoint canonical `(sorted numbers,target)` splits. Verify expressions using AST allowlist, exact Fraction arithmetic and operand multiset; no eval. Unit-test malformed expressions, division by zero, duplicate operands, split leakage. Operand count is a proxy for difficulty, not ground truth. Supervised warmup on reference solutions with uniformly sampled loop count; verify every forced k on validation. Proceed only if extra loops improve accuracy on a meaningful subset and harder groups show measurable benefit. If not, debug architecture/task before RL.

Then add a categorical loop-count head after loop 1, or explicitly implement sequential halting as a separate variant. Reward `correct - lambda*k` (or normalized measured compute, documented). Pilot random vs easy-to-hard vs adaptive curriculum, with constant vs warmup cost, and anti-curriculum control. Use same warmup checkpoint and optimizer steps, log actual token/loop compute. GRPO groups of 8 as proposed; ensure log-probability of loop action and generated tokens are correctly included, old policy and clipping are implemented consistently, and zero-variance groups are handled. Log entropy, dead groups, accuracy, loop distribution, and collapse. All-wrong groups with varying k may still have nonzero reward variance, so do not assume dead groups capture all failures. Use fixed-k and no-curriculum baselines, simple stopping rules, and forced-k oracle. Tune on validation; test only at final evaluation. Verify external model IDs, APIs and cited papers before using them. Start one seed/one arm; estimate runtime before grid. Ouro/LoRA and robotics are stretch goals requiring explicit approval.

## 13. Final deliverables and research narrative

Deliver runnable code, configs, tests, logs, raw results, figures, and a concise report with methods, hypotheses, controls, results, uncertainty, limitations and negative findings. Report what changed from original proposal. The narrative is: supervised curricula gave limited gains; diagnose whether compute allocation has exploitable headroom; test decision and cost curricula against strong learned and non-learned baselines; establish where they help or fail. Do not claim a positive result before experiments.

### First agent response / checkpoint

Before implementing a full method, return: (1) repository inventory and missing inputs, (2) exact v2 architecture and split audit, (3) proposed files to add, (4) checkpoint and oracle diagnostic plan, (5) expected compute and risks. Then execute Phase 0 and Phase 1 if local resources allow. Stop at Gate B and present measured results and recommendation. No large sweep until approval.
