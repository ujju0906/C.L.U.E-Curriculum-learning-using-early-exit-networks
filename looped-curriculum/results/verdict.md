# Results and verdict

lambda_max = 0.05; score S = acc - 0.05 * mean_k; mean ± sample SD over seeds; test set = [1, 2, 3, 4] x 500 problems.

## Untrained Ouro-1.4B, fixed k (reference)

| k | acc | acc L1 | acc L2 | acc L3 | acc L4 | S |
|---|---|---|---|---|---|---|
| 1 | 0.326 | 0.996 | 0.240 | 0.046 | 0.022 | 0.276 |
| 2 | 0.483 | 1.000 | 0.628 | 0.230 | 0.074 | 0.383 |
| 3 | 0.537 | 1.000 | 0.728 | 0.322 | 0.100 | 0.387 |
| 4 | 0.532 | 1.000 | 0.708 | 0.320 | 0.100 | 0.332 |

## Trained arms (learned k, greedy)

| arm | seeds | acc | mean k | frac k=1 | **S** | k@L1 | k@L2 | k@L3 | k@L4 |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 3 | 0.458 ± 0.009 | 1.000 ± 0.000 | 1.000 ± 0.000 | **0.408 ± 0.009** | 1.00 | 1.00 | 1.00 | 1.00 |
| lam_warmup | 3 | 0.597 ± 0.001 | 3.333 ± 0.577 | 0.000 ± 0.000 | **0.430 ± 0.029** | 3.33 | 3.33 | 3.33 | 3.33 |
| data_curr | 3 | 0.452 ± 0.007 | 1.000 ± 0.000 | 1.000 ± 0.000 | **0.403 ± 0.007** | 1.00 | 1.00 | 1.00 | 1.00 |
| curriculum_full | 3 | 0.588 ± 0.022 | 3.667 ± 0.577 | 0.000 ± 0.000 | **0.405 ± 0.014** | 3.67 | 3.67 | 3.67 | 3.67 |

## Hypothesis tests vs baseline

| arm | ΔS | pooled SD | Welch p | Δacc | verdict |
|---|---|---|---|---|---|
| lam_warmup | +0.023 | 0.021 | 0.296 | +0.140 | SUPPORTED |
| data_curr | -0.005 | 0.008 | 0.487 | -0.005 | INCONCLUSIVE (within 1 SD) |
| curriculum_full | -0.003 | 0.012 | 0.806 | +0.131 | INCONCLUSIVE (within 1 SD) |

## H2 lazy collapse (frac k=1 >= 0.9) and H3 loops vs difficulty

| arm | collapsed seeds | k(L4) - k(L1) | loops rise with difficulty? |
|---|---|---|---|
| baseline | 3/3 | 0.000 ± 0.000 | no |
| lam_warmup | 0/3 | 0.000 ± 0.000 | no |
| data_curr | 3/3 | 0.000 ± 0.000 | no |
| curriculum_full | 0/3 | 0.000 ± 0.000 | no |
