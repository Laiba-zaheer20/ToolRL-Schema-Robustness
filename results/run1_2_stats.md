## 1. Clean vs perturbed, per model (paired over items)

| model | preset | clean | perturbed | delta | 95% CI | lost / gained | McNemar p |
|---|---|---|---|---|---|---|---|
| ToolRL-7B | eval_heldout | 65.2 | 60.6 | -4.5 | [-7.0, -2.2] | 42 / 15 | 0.00046 |
| ToolRL-7B | eval_seen | 65.2 | 61.5 | -3.7 | [-5.9, -1.5] | 34 / 12 | 0.00164 |
| ToolRL-7B | only_distractors | 65.2 | 62.0 | -3.2 | [-5.2, -1.3] | 27 / 8 | 0.00188 |
| ToolRL-7B | only_param_rename | 65.2 | 65.0 | -0.2 | [-1.7, +1.5] | 12 / 11 | 1 |
| ToolRL-7B | only_paraphrase | 65.2 | 64.0 | -1.2 | [-2.3, +0.0] | 10 / 3 | 0.0923 |
| ToolRL-7B | only_python_style | 65.2 | 61.5 | -3.7 | [-5.7, -1.7] | 30 / 8 | 0.000472 |
| ToolRL-7B | only_shuffle | 65.2 | 64.2 | -1.0 | [-2.8, +0.8] | 20 / 14 | 0.392 |
| ToolRL-7B | only_tool_opaque | 65.2 | 62.5 | -2.7 | [-4.7, -0.7] | 28 / 12 | 0.0166 |
| ToolRL-7B | only_tool_synonym | 65.2 | 64.3 | -0.8 | [-2.3, +0.7] | 14 / 9 | 0.405 |
| Qwen2.5-1.5B | eval_heldout | 32.7 | 45.1 | +12.4 | [+8.0, +16.9] | 53 / 127 | 3.43e-08 |
| Qwen2.5-1.5B | eval_seen | 32.7 | 27.6 | -5.0 | [-9.2, -0.8] | 95 / 65 | 0.0216 |
| Qwen2.5-1.5B | only_distractors | 32.7 | 29.0 | -3.7 | [-7.5, +0.2] | 80 / 58 | 0.0735 |
| Qwen2.5-1.5B | only_param_rename | 32.7 | 34.2 | +1.5 | [-1.8, +5.0] | 49 / 58 | 0.439 |
| Qwen2.5-1.5B | only_paraphrase | 32.7 | 32.2 | -0.5 | [-2.8, +1.8] | 27 / 24 | 0.78 |
| Qwen2.5-1.5B | only_python_style | 32.7 | 52.1 | +19.4 | [+15.4, +23.6] | 32 / 148 | 4.95e-19 |
| Qwen2.5-1.5B | only_shuffle | 32.7 | 32.5 | -0.2 | [-3.2, +2.8] | 43 / 42 | 1 |
| Qwen2.5-1.5B | only_tool_opaque | 32.7 | 27.1 | -5.5 | [-9.4, -1.3] | 94 / 61 | 0.00993 |
| Qwen2.5-1.5B | only_tool_synonym | 32.7 | 30.3 | -2.3 | [-5.5, +0.8] | 55 / 41 | 0.184 |
| Qwen2.5-3B | eval_heldout | 36.2 | 36.7 | +0.5 | [-3.5, +4.5] | 75 / 78 | 0.872 |
| Qwen2.5-3B | eval_seen | 36.2 | 35.0 | -1.2 | [-4.7, +2.5] | 62 / 55 | 0.579 |
| Qwen2.5-7B | eval_heldout | 58.1 | 55.4 | -2.7 | [-5.4, +0.0] | 40 / 24 | 0.0599 |
| Qwen2.5-7B | eval_seen | 58.1 | 54.1 | -4.0 | [-6.5, -1.5] | 43 / 19 | 0.00316 |
| Qwen2.5-7B | only_distractors | 58.1 | 56.1 | -2.0 | [-4.7, +0.7] | 38 / 26 | 0.169 |
| Qwen2.5-7B | only_param_rename | 58.1 | 55.9 | -2.2 | [-4.2, -0.3] | 23 / 10 | 0.0351 |
| Qwen2.5-7B | only_paraphrase | 58.1 | 56.8 | -1.3 | [-2.7, +0.0] | 13 / 5 | 0.0963 |
| Qwen2.5-7B | only_python_style | 58.1 | 55.1 | -3.0 | [-5.4, -0.7] | 35 / 17 | 0.0175 |
| Qwen2.5-7B | only_shuffle | 58.1 | 58.6 | +0.5 | [-1.8, +3.0] | 25 / 28 | 0.784 |
| Qwen2.5-7B | only_tool_opaque | 58.1 | 56.1 | -2.0 | [-4.4, +0.3] | 30 / 18 | 0.111 |
| Qwen2.5-7B | only_tool_synonym | 58.1 | 57.1 | -1.0 | [-3.0, +0.8] | 20 / 14 | 0.392 |

## 2. ToolRL gain over base (paired over items)

| preset | gain | 95% CI | McNemar p (ToolRL vs base) |
|---|---|---|---|
| clean | +7.0 | [+4.2, +9.9] | 3.71e-06 |
| eval_heldout | +5.2 | [+2.3, +7.9] | 0.00045 |
| eval_seen | +7.4 | [+4.4, +10.6] | 6.34e-06 |
| only_distractors | +5.9 | [+3.0, +8.7] | 6.49e-05 |
| only_param_rename | +9.0 | [+6.4, +11.7] | 4.18e-11 |
| only_paraphrase | +7.2 | [+4.4, +10.1] | 1.27e-06 |
| only_python_style | +6.4 | [+3.5, +9.2] | 1.48e-05 |
| only_shuffle | +5.5 | [+2.8, +8.4] | 0.000142 |
| only_tool_opaque | +6.4 | [+3.9, +9.0] | 1.88e-06 |
| only_tool_synonym | +7.2 | [+4.4, +9.9] | 8.91e-07 |

Difference-in-differences: (gain on perturbed) - (gain on clean). Negative = ToolRL loses more than base.

| preset | DiD | 95% CI |
|---|---|---|
| eval_heldout | -1.8 | [-5.2, +1.5] |
| eval_seen | +0.3 | [-2.7, +3.5] |
| only_distractors | -1.2 | [-4.4, +2.0] |
| only_param_rename | +2.0 | [-0.3, +4.5] |
| only_paraphrase | +0.2 | [-1.7, +2.0] |
| only_python_style | -0.7 | [-3.7, +2.3] |
| only_shuffle | -1.5 | [-4.4, +1.2] |
| only_tool_opaque | -0.7 | [-3.7, +2.3] |
| only_tool_synonym | +0.2 | [-2.2, +2.7] |

## 3. Output format diagnostics (% of items)

| model | preset | has `<tool_call>` | parsed calls | `<tool name=` style | empty/no call | acc |
|---|---|---|---|---|---|---|
| ToolRL-7B | clean | 97.5 | 97.5 | 0.0 | 2.5 | 65.2 |
| ToolRL-7B | eval_heldout | 97.2 | 97.0 | 0.0 | 3.0 | 60.6 |
| ToolRL-7B | eval_seen | 97.2 | 97.2 | 0.0 | 2.8 | 61.5 |
| ToolRL-7B | only_distractors | 97.0 | 97.0 | 0.0 | 3.0 | 62.0 |
| ToolRL-7B | only_param_rename | 97.2 | 97.2 | 0.0 | 2.8 | 65.0 |
| ToolRL-7B | only_paraphrase | 97.7 | 97.7 | 0.0 | 2.3 | 64.0 |
| ToolRL-7B | only_python_style | 97.8 | 97.7 | 0.0 | 2.3 | 61.5 |
| ToolRL-7B | only_shuffle | 97.3 | 97.3 | 0.0 | 2.7 | 64.2 |
| ToolRL-7B | only_tool_opaque | 97.3 | 97.3 | 0.0 | 2.7 | 62.5 |
| ToolRL-7B | only_tool_synonym | 97.2 | 97.2 | 0.0 | 2.8 | 64.3 |
| Qwen2.5-1.5B | clean | 4.2 | 48.1 | 8.5 | 44.4 | 32.7 |
| Qwen2.5-1.5B | eval_heldout | 0.7 | 75.0 | 10.2 | 22.9 | 45.1 |
| Qwen2.5-1.5B | eval_seen | 5.7 | 47.2 | 7.5 | 43.6 | 27.6 |
| Qwen2.5-1.5B | only_distractors | 9.7 | 46.9 | 7.5 | 46.1 | 29.0 |
| Qwen2.5-1.5B | only_param_rename | 4.2 | 47.7 | 6.9 | 40.7 | 34.2 |
| Qwen2.5-1.5B | only_paraphrase | 5.2 | 47.2 | 7.9 | 43.6 | 32.2 |
| Qwen2.5-1.5B | only_python_style | 0.8 | 72.5 | 12.7 | 22.1 | 52.1 |
| Qwen2.5-1.5B | only_shuffle | 4.5 | 50.9 | 7.4 | 43.6 | 32.5 |
| Qwen2.5-1.5B | only_tool_opaque | 3.5 | 41.2 | 4.4 | 49.1 | 27.1 |
| Qwen2.5-1.5B | only_tool_synonym | 5.7 | 47.7 | 7.9 | 44.7 | 30.3 |
| Qwen2.5-3B | clean | 84.9 | 69.8 | 0.0 | 30.2 | 36.2 |
| Qwen2.5-3B | eval_heldout | 84.6 | 72.2 | 0.0 | 27.6 | 36.7 |
| Qwen2.5-3B | eval_seen | 84.3 | 71.7 | 0.0 | 28.0 | 35.0 |
| Qwen2.5-7B | clean | 96.8 | 99.3 | 0.0 | 0.7 | 58.1 |
| Qwen2.5-7B | eval_heldout | 98.7 | 98.5 | 0.0 | 1.5 | 55.4 |
| Qwen2.5-7B | eval_seen | 97.3 | 99.7 | 0.0 | 0.3 | 54.1 |
| Qwen2.5-7B | only_distractors | 98.3 | 99.2 | 0.0 | 0.8 | 56.1 |
| Qwen2.5-7B | only_param_rename | 96.1 | 99.2 | 0.0 | 0.8 | 55.9 |
| Qwen2.5-7B | only_paraphrase | 96.5 | 99.0 | 0.0 | 1.0 | 56.8 |
| Qwen2.5-7B | only_python_style | 99.0 | 99.0 | 0.0 | 1.0 | 55.1 |
| Qwen2.5-7B | only_shuffle | 96.8 | 99.7 | 0.0 | 0.3 | 58.6 |
| Qwen2.5-7B | only_tool_opaque | 96.6 | 99.7 | 0.0 | 0.3 | 56.1 |
| Qwen2.5-7B | only_tool_synonym | 96.0 | 99.2 | 0.0 | 0.8 | 57.1 |
