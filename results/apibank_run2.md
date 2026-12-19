# API-Bank robustness: run 2, single perturbations (Kaggle, 2026-12-06)

Kaggle notebook `laibazaheer/toolrl-apibank-eval`, Version 2 ("run2: per-perturbation"). 1 h 36 min on 2x T4, all exit codes 0.
Same setup as run 1 (vLLM 0.34.0, fp16, greedy decoding, 597 items). Each `only_*` preset applies **one** perturbation, with held-out vocabulary where relevant.
Clean scores come from run 1 (identical prompts and decoding). Per-item paired tests: `python -I analysis/paired_stats.py results/kaggle_run1 results/kaggle_run2`
(full output in `results/run1_2_stats.md`).

## Accuracy (%) and drop from clean, paired 95% bootstrap CI

| perturbation | Qwen2.5-7B (clean 58.1) | ToolRL-7B (clean 65.2) | ToolRL gain | DiD [95% CI] | Qwen2.5-1.5B (clean 32.7) |
|---|---|---|---|---|---|
| tool synonym rename | 57.1 (-1.0) | 64.3 (-0.8) | +7.2 | +0.2 [-2.2, +2.7] | 30.3 |
| tool opaque rename (`func_xxxx`) | 56.1 (-2.0) | 62.5 (**-2.7**, p=0.02) | +6.4 | -0.7 [-3.7, +2.3] | 27.1 (-5.5) |
| param rename | 55.9 (**-2.2**, p=0.04) | 65.0 (-0.2) | +9.0 | +2.0 [-0.3, +4.5] | 34.2 |
| shuffle params/tools | 58.6 (+0.5) | 64.2 (-1.0) | +5.5 | -1.5 [-4.4, +1.2] | 32.5 |
| paraphrase descriptions | 56.8 (-1.3) | 64.0 (-1.2) | +7.2 | +0.2 [-1.7, +2.0] | 32.2 |
| distractor tools | 56.1 (-2.0) | 62.0 (**-3.2**, p=0.002) | +5.9 | -1.2 [-4.4, +2.0] | 29.0 |
| Python-signature style | 55.1 (**-3.0**, p=0.02) | 61.5 (**-3.7**, p=0.0005) | +6.4 | -0.7 [-3.7, +2.3] | 52.1 (+19.4, format artefact) |
| *combined: eval_heldout (run 1)* | 55.4 (-2.7) | 60.6 (**-4.5**) | +5.2 | -1.8 [-5.2, +1.5] | 45.1 |

DiD = (ToolRL gain on perturbed) - (ToolRL gain on clean). Negative means ToolRL loses more than its base model.

## Reading
- **What hurts ToolRL:**
  - distractor tools (-3.2), Python-signature style (-3.7) and opaque tool names (-2.7) are all significant;
  - synonym renames, paraphrase, shuffling and parameter renames each cost about 1 point or less.
  - The RL model is sensitive to *surface* changes in how tools look and to extra choices. It is not sensitive to the meaning-preserving wording changes (synonyms, paraphrase) we expected to matter.
- **Base vs ToolRL:**
  - The patterns differ. The base model is hurt by parameter renames (-2.2) and ToolRL isn't (-0.2), so RL training made parameter filling more schema-robust (DiD +2.0, borderline).
  - ToolRL loses somewhat more on distractors and shuffling (DiD about -1.2 to -1.5). None of the single-perturbation DiDs is significant.
- **Effects add up:** each single perturbation costs ToolRL 1-4 points, while the combined held-out preset costs 4.5. Robustness losses roughly accumulate.
- **1.5B:** the Python style alone gives +19.4. That confirms the run-1 diagnosis: the untrained small model's score depends on the output format. Its parsed-call rate goes from 48% to 73%; `<tool_call>` usage stays near 0%.

## Implications for the training experiment
- The training perturbations that matter most are distractors, opaque renames and rendering-style variation. They should get a larger share of the perturbation mix than synonym renames or paraphrase.
- The main evaluation should report the combined held-out set **plus** the per-perturbation breakdown. Single-perturbation effects are 1-4 points; with n=597, only effects of about 2.5 points or more reach significance.
- Small-model results need a format-trained baseline (SFT, or GRPO with the format reward) before robustness can be compared at all.
