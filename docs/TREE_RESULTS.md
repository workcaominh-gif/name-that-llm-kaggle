# Tree / cascade experiments on SLM features (Name That LLM)

StratifiedGroupKFold(5, shuffle, rs=0) grouped by prompt_id on train.csv (2,699 rows); metric balanced accuracy. CPU only; script `tree_cascade.py`.
Features: relative per-token NLL (NLL_l - min), gain (base - NLL_l, per token), ranks, log length, base NLL; style = 38 EDA typography feats; probes = 20 HF probe classifier outputs.


Flat LR reference from analyze.py (A_scores.txt): 0.458, lab 0.790, within-lab 0.580.

## Results

| variant | bal acc | lab acc | within-lab | gpt-5.6 trio | gemini 3.6/3.7/3.8 | glm pair | opus 4-6/4-8 | glm vs claude |
|---|---|---|---|---|---|---|---|---|
| flat LR analyze.py (reference) | 0.458 | 0.790 | 0.580 | 0.296 | 0.411 | 0.190 | 0.550 | 0.426 |
| flat LR (our rel/gain/rank feats), slm | 0.468 | 0.792 | 0.591 | 0.320 | 0.462 | 0.257 | 0.553 | 0.436 |
| tree depth3, slm | 0.301 | 0.741 | 0.407 | 0.000 | 0.476 | 0.000 | 0.000 | 0.235 |
| tree depth4, slm | 0.352 | 0.732 | 0.481 | 0.109 | 0.484 | 0.063 | 0.327 | 0.300 |
| tree depth5, slm | 0.388 | 0.721 | 0.538 | 0.187 | 0.489 | 0.330 | 0.283 | 0.340 |
| tree depth6, slm | 0.409 | 0.755 | 0.541 | 0.296 | 0.449 | 0.297 | 0.473 | 0.378 |
| random forest, slm | 0.459 | 0.782 | 0.586 | 0.336 | 0.504 | 0.253 | 0.533 | 0.417 |
| LightGBM, slm | 0.458 | 0.778 | 0.589 | 0.331 | 0.473 | 0.277 | 0.533 | 0.430 |
| cascade lab->model (LR), slm | 0.472 | 0.789 | 0.599 | 0.349 | 0.482 | 0.190 | 0.557 | 0.425 |
| flat LR, slm+style | 0.479 | 0.799 | 0.599 | 0.327 | 0.444 | 0.243 | 0.580 | 0.441 |
| tree depth3, slm+style | 0.301 | 0.741 | 0.407 | 0.000 | 0.476 | 0.000 | 0.000 | 0.235 |
| tree depth4, slm+style | 0.352 | 0.732 | 0.482 | 0.109 | 0.487 | 0.063 | 0.327 | 0.300 |
| tree depth5, slm+style | 0.386 | 0.724 | 0.533 | 0.191 | 0.484 | 0.330 | 0.257 | 0.332 |
| tree depth6, slm+style | 0.413 | 0.756 | 0.547 | 0.302 | 0.473 | 0.303 | 0.490 | 0.376 |
| random forest, slm+style | 0.475 | 0.790 | 0.602 | 0.344 | 0.496 | 0.277 | 0.577 | 0.441 |
| LightGBM, slm+style | 0.489 | 0.791 | 0.619 | 0.356 | 0.500 | 0.270 | 0.563 | 0.439 |
| cascade lab->model (LR), slm+style | 0.482 | 0.802 | 0.601 | 0.360 | 0.464 | 0.200 | 0.577 | 0.421 |
| flat LR, slm+style+probes | 0.408 | 0.763 | 0.535 | 0.280 | 0.376 | 0.267 | 0.480 | 0.396 |
| tree depth3, slm+style+probes | 0.301 | 0.741 | 0.407 | 0.000 | 0.476 | 0.000 | 0.000 | 0.235 |
| tree depth4, slm+style+probes | 0.351 | 0.732 | 0.479 | 0.109 | 0.491 | 0.063 | 0.327 | 0.300 |
| tree depth5, slm+style+probes | 0.386 | 0.720 | 0.536 | 0.191 | 0.502 | 0.337 | 0.257 | 0.329 |
| tree depth6, slm+style+probes | 0.407 | 0.754 | 0.539 | 0.300 | 0.464 | 0.303 | 0.483 | 0.369 |
| random forest, slm+style+probes | 0.480 | 0.789 | 0.608 | 0.336 | 0.491 | 0.270 | 0.553 | 0.440 |
| LightGBM, slm+style+probes | 0.493 | 0.796 | 0.620 | 0.364 | 0.493 | 0.277 | 0.577 | 0.455 |
| cascade lab->model (LR), slm+style+probes | 0.459 | 0.768 | 0.597 | 0.331 | 0.469 | 0.213 | 0.543 | 0.404 |
| rule-out cascade, slm | 0.379 | 0.745 | 0.509 | 0.376 | 0.469 | 0.337 | 0.290 | 0.307 |
| rule-out cascade, slm+style | 0.380 | 0.747 | 0.509 | 0.384 | 0.449 | 0.307 | 0.290 | 0.296 |

Best variant: **LightGBM, slm+style+probes** = 0.493 (vs flat LR 0.458).

## Per-label recall (best variant vs flat LR reference)

| label | flat LR (A_scores) | LightGBM, slm+style+probes |
|---|---|---|
| claude-fable-5 | 0.161 | 0.174 |
| claude-opus-4-6 | 0.673 | 0.627 |
| claude-opus-4-8 | 0.427 | 0.527 |
| claude-opus-5 | 0.800 | 0.747 |
| claude-sonnet-5 | 0.540 | 0.553 |
| gemini-3.1-pro-preview | 0.813 | 0.800 |
| gemini-3.6-flash | 0.413 | 0.607 |
| gemini-3.7-flash | 0.293 | 0.360 |
| gemini-3.8-flash | 0.527 | 0.513 |
| glm-5.3 | 0.120 | 0.260 |
| glm-5.3-flash | 0.260 | 0.293 |
| gpt-5.5 | 0.440 | 0.427 |
| gpt-5.6-luna | 0.467 | 0.433 |
| gpt-5.6-sol | 0.167 | 0.293 |
| gpt-5.6-terra | 0.253 | 0.367 |
| gpt-6-astra | 0.820 | 0.847 |
| kimi-k3 | 0.447 | 0.400 |
| qwen3.8-max | 0.627 | 0.653 |

## Rule-out cascade: passages decided per step (OvR LR, threshold chosen in-fold by inner 3-fold CV for precision >= 0.85; counts pooled over 5 outer folds)

### features: slm

| step | decided | accuracy of decided |
|---|---|---|
| gpt-6-astra | 91 | 0.824 |
| gemini-3.1-pro-preview | 116 | 0.862 |
| claude-opus-5 | 21 | 0.810 |
| qwen3.8-max | 10 | 0.800 |
| claude-opus-4-6 | 0 | nan |
| rest (multiclass LR) | 2461 | 0.335 |

### features: slm+style

| step | decided | accuracy of decided |
|---|---|---|
| gpt-6-astra | 106 | 0.868 |
| gemini-3.1-pro-preview | 112 | 0.804 |
| claude-opus-5 | 13 | 0.769 |
| qwen3.8-max | 11 | 0.818 |
| claude-opus-4-6 | 0 | nan |
| rest (multiclass LR) | 2457 | 0.335 |

## Readable decision trees (fit on all 2,699 rows, class_weight=balanced, min_leaf 10; features are per-token NLL differences, so 'rel_X <= v' means X is within v nats/token of the best-fitting adapter)

### depth 3, slm
```
|--- rank_gemini-3.6-flash <= 3.50
|   |--- rel_gemini-3.1-pro-preview <= 0.00
|   |   |--- rel_gemini-3.7-flash <= 0.04
|   |   |   |--- class: gemini-3.1-pro-preview
|   |   |--- rel_gemini-3.7-flash >  0.04
|   |   |   |--- class: gemini-3.1-pro-preview
|   |--- rel_gemini-3.1-pro-preview >  0.00
|   |   |--- rel_gemini-3.6-flash <= 0.01
|   |   |   |--- class: gemini-3.6-flash
|   |   |--- rel_gemini-3.6-flash >  0.01
|   |   |   |--- class: gemini-3.8-flash
|--- rank_gemini-3.6-flash >  3.50
|   |--- rank_gpt-5.5 <= 6.50
|   |   |--- rel_gpt-6-astra <= 0.00
|   |   |   |--- class: gpt-6-astra
|   |   |--- rel_gpt-6-astra >  0.00
|   |   |   |--- class: gpt-5.5
|   |--- rank_gpt-5.5 >  6.50
|   |   |--- rel_claude-opus-5 <= 0.00
|   |   |   |--- class: claude-opus-5
|   |   |--- rel_claude-opus-5 >  0.00
|   |   |   |--- class: claude-sonnet-5
```

### depth 4, slm
```
|--- rank_gemini-3.6-flash <= 3.50
|   |--- rel_gemini-3.1-pro-preview <= 0.00
|   |   |--- rel_gemini-3.7-flash <= 0.04
|   |   |   |--- gain_gpt-5.5 <= 0.18
|   |   |   |   |--- class: gemini-3.1-pro-preview
|   |   |   |--- gain_gpt-5.5 >  0.18
|   |   |   |   |--- class: gemini-3.6-flash
|   |   |--- rel_gemini-3.7-flash >  0.04
|   |   |   |--- gain_gpt-6-astra <= 0.45
|   |   |   |   |--- class: gemini-3.1-pro-preview
|   |   |   |--- gain_gpt-6-astra >  0.45
|   |   |   |   |--- class: gemini-3.1-pro-preview
|   |--- rel_gemini-3.1-pro-preview >  0.00
|   |   |--- rel_gemini-3.6-flash <= 0.01
|   |   |   |--- logN <= 4.57
|   |   |   |   |--- class: gemini-3.6-flash
|   |   |   |--- logN >  4.57
|   |   |   |   |--- class: gemini-3.6-flash
|   |   |--- rel_gemini-3.6-flash >  0.01
|   |   |   |--- rel_gemini-3.6-flash <= 0.03
|   |   |   |   |--- class: gemini-3.7-flash
|   |   |   |--- rel_gemini-3.6-flash >  0.03
|   |   |   |   |--- class: gemini-3.8-flash
|--- rank_gemini-3.6-flash >  3.50
|   |--- rank_gpt-5.5 <= 6.50
|   |   |--- rel_gpt-6-astra <= 0.00
|   |   |   |--- rel_kimi-k3 <= 0.10
|   |   |   |   |--- class: gpt-6-astra
|   |   |   |--- rel_kimi-k3 >  0.10
|   |   |   |   |--- class: gpt-6-astra
|   |   |--- rel_gpt-6-astra >  0.00
|   |   |   |--- rel_qwen3.8-max <= 0.01
|   |   |   |   |--- class: qwen3.8-max
|   |   |   |--- rel_qwen3.8-max >  0.01
|   |   |   |   |--- class: gpt-5.6-sol
|   |--- rank_gpt-5.5 >  6.50
|   |   |--- rel_claude-opus-5 <= 0.00
|   |   |   |--- rel_glm-5.3-flash <= 0.04
|   |   |   |   |--- class: claude-opus-5
|   |   |   |--- rel_glm-5.3-flash >  0.04
|   |   |   |   |--- class: claude-opus-5
|   |   |--- rel_claude-opus-5 >  0.00
|   |   |   |--- rank_claude-opus-4-6 <= 1.50
|   |   |   |   |--- class: claude-opus-4-6
|   |   |   |--- rank_claude-opus-4-6 >  1.50
|   |   |   |   |--- class: claude-sonnet-5
```

### depth 3, slm+style
```
|--- rank_gemini-3.6-flash <= 3.50
|   |--- rel_gemini-3.1-pro-preview <= 0.00
|   |   |--- rel_gemini-3.7-flash <= 0.04
|   |   |   |--- class: gemini-3.1-pro-preview
|   |   |--- rel_gemini-3.7-flash >  0.04
|   |   |   |--- class: gemini-3.1-pro-preview
|   |--- rel_gemini-3.1-pro-preview >  0.00
|   |   |--- rel_gemini-3.6-flash <= 0.01
|   |   |   |--- class: gemini-3.6-flash
|   |   |--- rel_gemini-3.6-flash >  0.01
|   |   |   |--- class: gemini-3.8-flash
|--- rank_gemini-3.6-flash >  3.50
|   |--- rank_gpt-5.5 <= 6.50
|   |   |--- rel_gpt-6-astra <= 0.00
|   |   |   |--- class: gpt-6-astra
|   |   |--- rel_gpt-6-astra >  0.00
|   |   |   |--- class: gpt-5.5
|   |--- rank_gpt-5.5 >  6.50
|   |   |--- rel_claude-opus-5 <= 0.00
|   |   |   |--- class: claude-opus-5
|   |   |--- rel_claude-opus-5 >  0.00
|   |   |   |--- class: claude-sonnet-5
```

### depth 4, slm+style
```
|--- rank_gemini-3.6-flash <= 3.50
|   |--- rel_gemini-3.1-pro-preview <= 0.00
|   |   |--- rel_gemini-3.7-flash <= 0.04
|   |   |   |--- gain_gpt-5.5 <= 0.18
|   |   |   |   |--- class: gemini-3.1-pro-preview
|   |   |   |--- gain_gpt-5.5 >  0.18
|   |   |   |   |--- class: gemini-3.6-flash
|   |   |--- rel_gemini-3.7-flash >  0.04
|   |   |   |--- gain_gpt-5.6-luna <= 0.47
|   |   |   |   |--- class: gemini-3.1-pro-preview
|   |   |   |--- gain_gpt-5.6-luna >  0.47
|   |   |   |   |--- class: gemini-3.1-pro-preview
|   |--- rel_gemini-3.1-pro-preview >  0.00
|   |   |--- rel_gemini-3.6-flash <= 0.01
|   |   |   |--- ttr <= 0.91
|   |   |   |   |--- class: gemini-3.6-flash
|   |   |   |--- ttr >  0.91
|   |   |   |   |--- class: gemini-3.7-flash
|   |   |--- rel_gemini-3.6-flash >  0.01
|   |   |   |--- rel_gemini-3.6-flash <= 0.03
|   |   |   |   |--- class: gemini-3.7-flash
|   |   |   |--- rel_gemini-3.6-flash >  0.03
|   |   |   |   |--- class: gemini-3.8-flash
|--- rank_gemini-3.6-flash >  3.50
|   |--- rank_gpt-5.5 <= 6.50
|   |   |--- rel_gpt-6-astra <= 0.00
|   |   |   |--- rel_kimi-k3 <= 0.10
|   |   |   |   |--- class: gpt-6-astra
|   |   |   |--- rel_kimi-k3 >  0.10
|   |   |   |   |--- class: gpt-6-astra
|   |   |--- rel_gpt-6-astra >  0.00
|   |   |   |--- rel_qwen3.8-max <= 0.01
|   |   |   |   |--- class: qwen3.8-max
|   |   |   |--- rel_qwen3.8-max >  0.01
|   |   |   |   |--- class: gpt-5.6-sol
|   |--- rank_gpt-5.5 >  6.50
|   |   |--- rank_claude-opus-5 <= 0.50
|   |   |   |--- rel_glm-5.3-flash <= 0.04
|   |   |   |   |--- class: claude-opus-5
|   |   |   |--- rel_glm-5.3-flash >  0.04
|   |   |   |   |--- class: claude-opus-5
|   |   |--- rank_claude-opus-5 >  0.50
|   |   |   |--- rank_claude-opus-4-6 <= 1.50
|   |   |   |   |--- class: claude-opus-4-6
|   |   |   |--- rank_claude-opus-4-6 >  1.50
|   |   |   |   |--- class: claude-sonnet-5
```
