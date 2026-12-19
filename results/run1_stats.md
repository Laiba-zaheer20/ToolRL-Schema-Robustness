## 1. Clean vs perturbed, per model (paired over items)

| model | preset | clean | perturbed | delta | 95% CI | lost / gained | McNemar p |
|---|---|---|---|---|---|---|---|
| ToolRL-7B | eval_heldout | 65.2 | 60.6 | -4.5 | [-7.0, -2.2] | 42 / 15 | 0.00046 |
| ToolRL-7B | eval_seen | 65.2 | 61.5 | -3.7 | [-5.9, -1.5] | 34 / 12 | 0.00164 |
| Qwen2.5-1.5B | eval_heldout | 32.7 | 45.1 | +12.4 | [+8.0, +16.9] | 53 / 127 | 3.43e-08 |
| Qwen2.5-1.5B | eval_seen | 32.7 | 27.6 | -5.0 | [-9.2, -0.8] | 95 / 65 | 0.0216 |
| Qwen2.5-3B | eval_heldout | 36.2 | 36.7 | +0.5 | [-3.5, +4.5] | 75 / 78 | 0.872 |
| Qwen2.5-3B | eval_seen | 36.2 | 35.0 | -1.2 | [-4.7, +2.5] | 62 / 55 | 0.579 |
| Qwen2.5-7B | eval_heldout | 58.1 | 55.4 | -2.7 | [-5.4, +0.0] | 40 / 24 | 0.0599 |
| Qwen2.5-7B | eval_seen | 58.1 | 54.1 | -4.0 | [-6.5, -1.5] | 43 / 19 | 0.00316 |

## 2. ToolRL gain over base (paired over items)

| preset | gain | 95% CI | McNemar p (ToolRL vs base) |
|---|---|---|---|
| clean | +7.0 | [+4.2, +9.9] | 3.71e-06 |
| eval_heldout | +5.2 | [+2.3, +7.9] | 0.00045 |
| eval_seen | +7.4 | [+4.4, +10.6] | 6.34e-06 |

Difference-in-differences: (gain on perturbed) - (gain on clean). Negative = ToolRL loses more than base.

| preset | DiD | 95% CI |
|---|---|---|
| eval_heldout | -1.8 | [-5.2, +1.5] |
| eval_seen | +0.3 | [-2.7, +3.5] |

## 3. Output format diagnostics (% of items)

| model | preset | has `<tool_call>` | parsed calls | `<tool name=` style | empty/no call | acc |
|---|---|---|---|---|---|---|
| ToolRL-7B | clean | 97.5 | 97.5 | 0.0 | 2.5 | 65.2 |
| ToolRL-7B | eval_heldout | 97.2 | 97.0 | 0.0 | 3.0 | 60.6 |
| ToolRL-7B | eval_seen | 97.2 | 97.2 | 0.0 | 2.8 | 61.5 |
| Qwen2.5-1.5B | clean | 4.2 | 48.1 | 8.5 | 44.4 | 32.7 |
| Qwen2.5-1.5B | eval_heldout | 0.7 | 75.0 | 10.2 | 22.9 | 45.1 |
| Qwen2.5-1.5B | eval_seen | 5.7 | 47.2 | 7.5 | 43.6 | 27.6 |
| Qwen2.5-3B | clean | 84.9 | 69.8 | 0.0 | 30.2 | 36.2 |
| Qwen2.5-3B | eval_heldout | 84.6 | 72.2 | 0.0 | 27.6 | 36.7 |
| Qwen2.5-3B | eval_seen | 84.3 | 71.7 | 0.0 | 28.0 | 35.0 |
| Qwen2.5-7B | clean | 96.8 | 99.3 | 0.0 | 0.7 | 58.1 |
| Qwen2.5-7B | eval_heldout | 98.7 | 98.5 | 0.0 | 1.5 | 55.4 |
| Qwen2.5-7B | eval_seen | 97.3 | 99.7 | 0.0 | 0.3 | 54.1 |
