# Training experiment: GRPO perturbed (ours) vs GRPO clean (ToolRL recipe)

## Pooled over seeds (per-item scores averaged over seeds; bootstrap over items)

| preset | base 1.5B | recipe | ours | ours - recipe | 95% CI | recipe drop | ours drop | DiD | 95% CI |
|---|---|---|---|---|---|---|---|---|---|
| clean | 32.7 | 55.7 | 54.8 | -0.9 | [-2.4, +0.6] | | | | |
| eval_heldout | 45.1 | 51.5 | 51.3 | -0.2 | [-1.3, +1.0] | -4.2 | -3.4 | +0.8 | [-0.8, +2.3] |
| eval_seen | 27.6 | 50.6 | 49.5 | -1.1 | [-2.7, +0.4] | -5.1 | -5.3 | -0.2 | [-1.9, +1.6] |
| only_tool_synonym | 30.3 | 57.0 | 55.2 | -1.8 | [-3.3, -0.3] | +1.3 | +0.4 | -0.8 | [-1.9, +0.3] |
| only_tool_opaque | 27.1 | 57.4 | 56.5 | -0.8 | [-2.5, +0.8] | +1.7 | +1.8 | +0.1 | [-1.8, +1.9] |
| only_param_rename | 34.2 | 53.4 | 52.8 | -0.7 | [-2.3, +0.9] | -2.3 | -2.0 | +0.3 | [-1.1, +1.7] |
| only_shuffle | 32.5 | 56.9 | 54.9 | -1.9 | [-3.4, -0.4] | +1.2 | +0.2 | -1.0 | [-2.5, +0.5] |
| only_paraphrase | 32.2 | 55.6 | 54.6 | -1.0 | [-2.4, +0.4] | -0.1 | -0.2 | -0.1 | [-0.8, +0.6] |
| only_distractors | 29.0 | 51.9 | 50.4 | -1.5 | [-2.8, -0.2] | -3.8 | -4.4 | -0.6 | [-2.3, +1.0] |
| only_python_style | 52.1 | 54.8 | 54.5 | -0.3 | [-1.6, +1.1] | -0.9 | -0.3 | +0.7 | [-0.8, +2.2] |

DiD = (ours drop) - (recipe drop): positive means ours loses less under the perturbation.

## Per seed

### kaggle_train_s0

| preset | recipe | ours | ours - recipe | 95% CI | McNemar p | recipe drop | ours drop | DiD | 95% CI |
|---|---|---|---|---|---|---|---|---|---|
| clean | 54.3 | 55.6 | +1.3 | [-0.5, +3.4] | 0.229 | | | | |
| eval_heldout | 50.6 | 50.8 | +0.2 | [-1.3, +1.7] | 1 | -3.7 | -4.9 | -1.2 | [-3.4, +1.0] |
| eval_seen | 49.2 | 49.4 | +0.2 | [-2.0, +2.3] | 1 | -5.0 | -6.2 | -1.2 | [-3.7, +1.2] |
| only_tool_synonym | 54.4 | 55.4 | +1.0 | [-0.8, +3.0] | 0.405 | +0.2 | -0.2 | -0.3 | [-1.7, +1.0] |
| only_tool_opaque | 55.6 | 56.6 | +1.0 | [-1.2, +3.2] | 0.451 | +1.3 | +1.0 | -0.3 | [-2.7, +2.0] |
| only_param_rename | 51.6 | 53.3 | +1.7 | [-0.3, +3.9] | 0.154 | -2.7 | -2.3 | +0.3 | [-1.7, +2.3] |
| only_shuffle | 55.6 | 55.1 | -0.5 | [-2.5, +1.5] | 0.743 | +1.3 | -0.5 | -1.8 | [-3.9, +0.2] |
| only_paraphrase | 53.8 | 55.1 | +1.3 | [-0.5, +3.2] | 0.215 | -0.5 | -0.5 | +0.0 | [-1.0, +1.0] |
| only_distractors | 50.9 | 50.3 | -0.7 | [-2.5, +1.2] | 0.608 | -3.4 | -5.4 | -2.0 | [-4.4, +0.3] |
| only_python_style | 54.3 | 54.3 | +0.0 | [-1.8, +1.8] | 1 | +0.0 | -1.3 | -1.3 | [-3.2, +0.5] |

### kaggle_train_s1

| preset | recipe | ours | ours - recipe | 95% CI | McNemar p | recipe drop | ours drop | DiD | 95% CI |
|---|---|---|---|---|---|---|---|---|---|
| clean | 57.1 | 53.9 | -3.2 | [-5.4, -1.0] | 0.0054 | | | | |
| eval_heldout | 52.4 | 51.9 | -0.5 | [-2.3, +1.2] | 0.711 | -4.7 | -2.0 | +2.7 | [+0.3, +5.0] |
| eval_seen | 51.9 | 49.6 | -2.3 | [-4.5, -0.2] | 0.0595 | -5.2 | -4.4 | +0.8 | [-1.7, +3.4] |
| only_tool_synonym | 59.5 | 54.9 | -4.5 | [-6.7, -2.3] | 4.19e-05 | +2.3 | +1.0 | -1.3 | [-3.2, +0.5] |
| only_tool_opaque | 59.1 | 56.4 | -2.7 | [-4.9, -0.3] | 0.0293 | +2.0 | +2.5 | +0.5 | [-2.0, +3.2] |
| only_param_rename | 55.3 | 52.3 | -3.0 | [-5.2, -0.8] | 0.00956 | -1.8 | -1.7 | +0.2 | [-1.7, +2.0] |
| only_shuffle | 58.1 | 54.8 | -3.4 | [-5.5, -1.2] | 0.00453 | +1.0 | +0.8 | -0.2 | [-2.3, +2.2] |
| only_paraphrase | 57.5 | 54.1 | -3.4 | [-5.5, -1.3] | 0.00222 | +0.3 | +0.2 | -0.2 | [-1.2, +0.8] |
| only_distractors | 52.9 | 50.6 | -2.3 | [-4.4, -0.5] | 0.0243 | -4.2 | -3.4 | +0.8 | [-1.5, +3.2] |
| only_python_style | 55.3 | 54.8 | -0.5 | [-2.5, +1.5] | 0.743 | -1.8 | +0.8 | +2.7 | [+0.5, +5.0] |

## Training
- kaggle_train_s0 grpo_clean: 500 steps, mean reward first 10% 0.15, last 10% 1.62
- kaggle_train_s0 grpo_perturb: 483 steps, mean reward first 10% -0.51, last 10% 1.58
- kaggle_train_s1 grpo_clean: 462 steps, mean reward first 10% -0.30, last 10% 1.76
- kaggle_train_s1 grpo_perturb: 500 steps, mean reward first 10% 0.20, last 10% 1.79
