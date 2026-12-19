# Training experiment: does schema-perturbed GRPO make tool calling more robust? (Kaggle, 2026-12-07)

**Setup**
- Qwen2.5-1.5B-Instruct with LoRA (r=32), trained with GRPO and the unmodified ToolRL reward on rlla_4k: about 500 steps, 8 prompts × 4 rollouts per step, one T4 per run (about 9.5 h).
- **Recipe** = clean schemas, the ToolRL recipe. **Ours** = schema-perturbed prompts (`train` preset, fresh perturbations each epoch, gold answers remapped).
- Two seeds, one per Kaggle account: seed 0 on `laibazaheer/toolrl-grpo-train` Version 13, seed 1 on `researchgroup08/toolrl-grpo-train-seed1` Version 3.
- Evaluation: API-Bank, 597 items, greedy decoding, same pipeline as runs 1 and 2. `eval_heldout` uses perturbation vocabulary that wasn't seen in training.
- **SFT baseline** = the same model and LoRA, fine-tuned on ToolRL's 400 SFT examples (clean schemas): 3 epochs, lr 1e-4, 16 sequences per step (75 steps), with the loss on the assistant output only. Seeds 0 and 1 trained in parallel on `laibazaheer/toolrl-sft` Version 3 (24 min of training, 87 min in total); results in `results/kaggle_sft/`.
- Stats: `python -I analysis/train_stats.py results/kaggle_train_s0 results/kaggle_train_s1 --sft results/kaggle_sft --base results/kaggle_run1 results/kaggle_run2` (full output in `results/train_stats.md`; SFT seed k is paired with GRPO seed k).

## Pooled over the two seeds (accuracy %, paired bootstrap 95% CI over items)

| test | untrained 1.5B | recipe | ours | ours - recipe | recipe drop | ours drop | DiD [95% CI] |
|---|---|---|---|---|---|---|---|
| clean | 32.7 | 55.7 | 54.8 | -0.9 [-2.4, +0.6] | | | |
| **held-out perturbations** | 45.1* | 51.5 | 51.3 | -0.2 [-1.3, +1.0] | -4.2 | -3.4 | **+0.8 [-0.8, +2.3]** |
| seen perturbations | 27.6 | 50.6 | 49.5 | -1.1 [-2.7, +0.4] | -5.1 | -5.3 | -0.2 [-1.9, +1.6] |
| tool synonym | 30.3 | 57.0 | 55.2 | -1.8 [-3.3, -0.3] | +1.3 | +0.4 | -0.8 [-1.9, +0.3] |
| opaque tool names | 27.1 | 57.4 | 56.5 | -0.8 [-2.5, +0.8] | +1.7 | +1.8 | +0.1 [-1.8, +1.9] |
| param rename | 34.2 | 53.4 | 52.8 | -0.7 [-2.3, +0.9] | -2.3 | -2.0 | +0.3 [-1.1, +1.7] |
| shuffle | 32.5 | 56.9 | 54.9 | -1.9 [-3.4, -0.4] | +1.2 | +0.2 | -1.0 [-2.5, +0.5] |
| paraphrase | 32.2 | 55.6 | 54.6 | -1.0 [-2.4, +0.4] | -0.1 | -0.2 | -0.1 [-0.8, +0.6] |
| distractor tools | 29.0 | 51.9 | 50.4 | -1.5 [-2.8, -0.2] | -3.8 | -4.4 | -0.6 [-2.3, +1.0] |
| Python style | 52.1* | 54.8 | 54.5 | -0.3 [-1.6, +1.1] | -0.9 | -0.3 | +0.7 [-0.8, +2.2] |

\* The untrained model's score on these presets reflects its output format, not real skill (see run 1 and run 2).
DiD = (ours drop) - (recipe drop). Positive means ours loses less.

## SFT baseline vs both GRPO models (pooled over seeds, accuracy %)

| test | SFT | recipe | ours | recipe - SFT [95% CI] | ours - SFT [95% CI] | SFT drop | DiD recipe vs SFT | DiD ours vs SFT |
|---|---|---|---|---|---|---|---|---|
| clean | 49.7 | 55.7 | 54.8 | +6.0 [+2.7, +9.4] | +5.1 [+1.7, +8.5] | | | |
| **held-out perturbations** | 42.6 | 51.5 | 51.3 | +8.9 [+5.6, +12.1] | +8.7 [+5.4, +12.0] | -7.0 | +2.8 [-0.8, +6.4] | **+3.6 [+0.0, +7.2]** |
| seen perturbations | 41.2 | 50.6 | 49.5 | +9.4 [+6.2, +12.6] | +8.3 [+5.0, +11.6] | -8.5 | +3.4 [+0.0, +6.9] | +3.2 [-0.4, +6.9] |
| tool synonym | 48.4 | 57.0 | 55.2 | +8.5 | +6.8 | -1.3 | +2.5 [-0.3, +5.2] | +1.7 [-0.9, +4.3] |
| opaque tool names | 47.9 | 57.4 | 56.5 | +9.5 | +8.6 | -1.8 | +3.4 [+0.3, +6.6] | +3.5 [+0.3, +6.8] |
| param rename | 48.1 | 53.4 | 52.8 | +5.4 | +4.7 | -1.6 | -0.7 [-3.5, +2.2] | -0.4 [-3.3, +2.4] |
| shuffle | 47.1 | 56.9 | 54.9 | +9.8 | +7.9 | -2.6 | +3.8 [+0.8, +6.8] | +2.8 [+0.0, +5.5] |
| paraphrase | 48.9 | 55.6 | 54.6 | +6.7 | +5.7 | -0.8 | +0.7 [-1.5, +2.8] | +0.6 [-1.5, +2.7] |
| distractor tools | 43.6 | 51.9 | 50.4 | +8.3 | +6.8 | -6.0 | +2.3 [-0.8, +5.2] | +1.7 [-1.4, +4.7] |
| Python style | 49.4 | 54.8 | 54.5 | +5.4 | +5.1 | -0.3 | -0.7 [-3.5, +2.2] | +0.0 [-2.9, +2.9] |

Every pooled accuracy difference between GRPO and SFT is significant (CIs exclude 0). For seed 1, recipe vs SFT is significant by McNemar on every preset (p < 0.01). Per seed, clean SFT is 52.3 for seed 0 and 47.1 for seed 1; the seed 0 clean gap to GRPO (+2.0 recipe, +3.4 ours) is not significant on its own.

## Reading
- **GRPO beats SFT clearly, and the gap widens under perturbation.** On the same 1.5B model and LoRA, GRPO is 5–6 points better on clean API-Bank and about 9 points better on held-out perturbations. SFT loses 7.0 points under held-out perturbations; the GRPO models lose 3.4–4.2. This matches ToolRL's claim that RL generalises better than SFT, and extends it to schema changes.
- **Robustness comes mostly from GRPO itself, not from perturbing the schemas.** Against SFT, the perturbation-trained model has a borderline-significant held-out DiD (+3.6 [+0.0, +7.2]), while the clean recipe's is +2.8 [-0.8, +6.4]. The difference between those two is the ours-vs-recipe DiD of +0.8, which is not significant.
- **GRPO with the ToolRL reward works at Kaggle scale.** It raises 1.5B accuracy from 32.7% to about 55% on clean API-Bank, and from 45% to about 51% on held-out perturbations, in both seeds.
- **Schema-perturbed training didn't measurably improve robustness.** No pooled DiD is significant. The held-out DiD is +0.8 points, with a CI from -0.8 to +2.3.
- **Seed variance is as large as the effects.**
  - Seed 1 alone showed a significant robustness gain (held-out DiD +2.7 [+0.3, +5.0]), at a significant clean cost (-3.2, p=0.005).
  - Seed 0 showed the opposite pattern (held-out DiD -1.2, clean +1.3).
  - The same recipe scores 54.3 vs 57.1 on clean depending on the seed.
  - Single-seed conclusions are unreliable here.
- **Ours is slightly lower across the board** (by 0.2–1.9 points). It's significant only on synonym, shuffle and distractors, and those CIs come close to zero. Treat this as a possible small cost of training on perturbed prompts, not an established one.
- **Caveat on the CIs:** they reflect item sampling only. With two seeds, seed-to-seed variance can't be estimated formally, which is why the per-seed tables are reported too.

## What this means for the claim
At this scale (1.5B model, LoRA, about 500 steps, 2 seeds), schema perturbation during RL is **not** an effective robustness fix; the models end up about equally robust. The bigger robustness gain is switching from SFT to GRPO: both GRPO models are about 9 points more accurate than SFT on unseen perturbations, and lose roughly half as much accuracy under them.

Caveat on the SFT comparison: SFT trained on 400 examples for 75 steps (24 min), while GRPO trained on rlla_4k for about 500 steps (about 9.5 h). That follows the ToolRL setup (the paper's SFT baseline uses its 400 SFT examples), but it means SFT used much less compute. Possible reasons, all untested here:
- the step budget is too small;
- the 1.5B model already gets most of its robustness from GRPO itself;
- the perturbation mix doesn't match the perturbations that hurt most (distractors, rendering style).

Possible next step: a second benchmark (BFCL) to check that these results hold beyond API-Bank.
