# API-Bank robustness: run 1 (Kaggle, 2026-12-06)

Kaggle notebook `laibazaheer/toolrl-apibank-eval`, Version 1. 2x T4, vLLM 0.34.0, fp16, greedy decoding, max 1024 new tokens.
597 items (L1 399, L2 67, L3 131). Wall time 70 min. All runs exited with code 0; no prompts were too long.
Scoring is identical to ToolRL's `benchmarks/API-Bank/evaluate.py` (exact match on name and parameters).

## Overall accuracy (%)

| model | clean | eval_seen | eval_heldout | drop seen | drop heldout |
|---|---|---|---|---|---|
| Qwen2.5-7B-Instruct (base) | 58.12 | 54.10 | 55.44 | -4.02 | -2.68 |
| **ToolRL-7B (GRPO cold)** | **65.16** | 61.47 | 60.64 | -3.69 | **-4.52** |
| Qwen2.5-3B-Instruct | 36.18 | 35.01 | 36.68 | -1.17 | +0.50 |
| Qwen2.5-1.5B-Instruct | 32.66 | 27.64 | 45.06 | -5.02 | +12.40 (!) |

ToolRL gain over its base model: clean **+7.04**, seen +7.37, held-out **+5.20**.
On held-out schemas, ToolRL keeps about 74% of its clean gain.

## Per level (L1 / L2 / L3)

| model | clean | eval_seen | eval_heldout |
|---|---|---|---|
| Qwen2.5-7B | 65.7 / 41.8 / 43.5 | 63.9 / 34.3 / 34.4 | 65.2 / 38.8 / 34.4 |
| ToolRL-7B | 74.4 / 61.2 / 38.9 | 70.9 / 53.7 / 36.6 | 70.9 / 52.2 / 33.6 |
| Qwen2.5-3B | 44.9 / 22.4 / 16.8 | 45.1 / 22.4 / 10.7 | 46.1 / 22.4 / 15.3 |
| Qwen2.5-1.5B | 30.8 / 41.8 / 33.6 | 27.8 / 34.3 / 23.7 | 48.6 / 49.3 / 32.1 |

## Reading
- **Reproduction check:** ToolRL-7B scores 65.16 on clean API-Bank. That's consistent with the paper's reported ~64.7 for Qwen2.5-7B GRPO (figure from a summary of the paper; still to check against the PDF).
- **Paired tests** (`analysis/paired_stats.py`; full output in `results/run1_stats.md`; exact McNemar plus 10k-sample bootstrap over the 597 items):
  - ToolRL-7B drops significantly under perturbation: held-out -4.5 [95% CI -7.0, -2.2], p=0.0005; seen -3.7, p=0.002.
  - Base 7B: seen -4.0 (p=0.003); held-out -2.7 [-5.4, 0.0] (p=0.06, borderline).
  - ToolRL's gain over base is significant on every set: clean +7.0 [+4.2, +9.9], held-out +5.2 [+2.3, +7.9].
  - **Difference-in-differences** (does ToolRL lose *more* than base?): held-out -1.8 [-5.2, +1.5], seen +0.3. **Not significant.**
- **H1 (ToolRL relies partly on schema memorization): not supported at this sample size.** Both 7B models are hurt by schema changes. The trend (ToolRL loses 1.8 points more on held-out schemas) points the expected way, but a difference this small would need roughly 3-4x more items, or the single-perturbation breakdown, to detect. The effect we can actually claim is "schema perturbation costs both models about 3-5 points; RL training doesn't remove that cost". That's a motivation for perturbation-aware training.
- **1.5B anomaly explained: a format artefact.**
  - Qwen2.5-1.5B almost never emits ToolRL's `<tool_call>` format (4% of items on clean). On clean it mostly writes free-text `<tool> Name {...}` lines, `<response>` refusals, or repetition loops: 44% of items yield no parseable call.
  - Under the Python-signature schema style it switches to bare `{"name": ..., "parameters": ...}` JSON, which the (upstream-faithful) lenient parser accepts. Unparseable items fall to 23%. Of the 127 items gained, 103 had no parseable call on clean.
  - So the +12.4 is about the output format, not robustness. The 1.5B scores mean little until the model is trained on the format (SFT or GRPO); the 3B model shows the same problem in milder form (70% parsed).
- **Confound remains:** `eval_heldout` mixes held-out vocabulary with the Python style. Run 2 separates them.

## Next (done: see results/apibank_run2.md)
1. Run 2 (started 2026-12-06, Kaggle Version 2 "run2: per-perturbation"): `only_*` presets for both 7B models and the 1.5B model.
2. Look for the per-perturbation effects where DiD is largest (renaming vs paraphrase vs distractors vs style).
3. Use a larger eval set to power the DiD test: add BFCL (adapter still to build), or run several perturbation seeds per item.
