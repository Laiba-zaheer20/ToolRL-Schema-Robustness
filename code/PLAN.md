# Project Plan: Schema-Robust ToolRL

**Base paper:** *ToolRL: Reward is All Tool Learning Needs*. Qian, Acikgoz, He, Wang, Chen, Hakkani-Tür, Tur & Ji. NeurIPS 2025. arXiv [2504.13958](https://arxiv.org/abs/2504.13958)
**Official code:** https://github.com/qiancheng0/ToolRL (Apache-2.0), cloned to `external/ToolRL/`
**Released models:** https://huggingface.co/collections/emrecanacikgoz/toolrl-680706679204ead5a6d44f58

**Research question:** Does ToolRL's gain over SFT (about 15%) come from real tool-use generalization, or from memorizing tool schemas? Can schema-perturbation training make it robust without lowering standard accuracy?

---

## 1. What ToolRL does (the part we build on)

| Component | Details |
|---|---|
| Output format | `<think>…</think>`, `<tool_call>{"name":…, "parameters":{…}}</tool_call>`, `<response>…</response>` |
| Format reward | 1 if the required tags appear in the correct order, else 0 |
| Correctness reward | in [-3, 3]: `6·r_match/S_max − 3`, where `r_match` = tool-name Jaccard + param-key Jaccard + exact param-value matches. Predicted calls are matched optimally to the ground-truth calls |
| Algorithm | GRPO with no KL penalty (main method); PPO as a baseline |
| Framework | Vendored veRL/TinyZero; vLLM rollouts; Ray |
| Base models | Qwen2.5-Instruct 1.5B / 3B / 7B; Llama-3.2-3B-Instruct |
| Training data | 4k mix: 2k ToolACE, 1k Hammer (masked names), 1k xLAM (`dataset/rlla_4k`) |
| Evaluation | BFCL v3, API-Bank (3 levels), Bamboogle |
| Compute (paper) | 2× A100 80GB per run; batch 512, LR 1e-6, 4 rollouts, 15 epochs |
| Reward code | `verl/utils/reward_score/rlla.py`; variants are toggled by env vars (`COARSEREWARD`, `SCHEDULEREWARD`, …) |

Reported BFCL overall, read directly from the paper: Qwen2.5-3B goes from 33.0 (raw) to 42.0 (SFT4k) to **53.0 (GRPO)**. Qwen2.5-1.5B goes from 19.4 to 40.7 to **46.2**.

> Note: ToolRL already includes Hammer's *masked-name* data. Our angle has to go beyond renaming: argument reordering, description paraphrase, type/format changes, and **held-out** perturbation types at test time. Name this overlap explicitly in the write-up.

---

## 2. Phases

### Phase 0: Setup (week 1)
- [ ] Get a Linux GPU environment. Windows will not run veRL/vLLM. Options: university cluster, RunPod/Lambda/Vast (A100 80GB), or Colab Pro+ only for 1.5B debugging. WSL2 with a local NVIDIA GPU of 24GB or more is fine for 1.5B experiments.
- [ ] Create a conda env following the repo README: torch 2.4.0 (cu121), vllm 0.6.3, ray, `pip install -e .`, flash-attn.
- [ ] Download Qwen2.5-1.5B/3B-Instruct and the released ToolRL checkpoints from HF.
- [ ] Set up W&B for logging. Pin seeds.

### Phase 1: Reproduction (weeks 2–3)
Goal: match the paper within about 2 points before changing anything.
- [ ] **Eval-only first.** Run the released ToolRL checkpoints and the raw base models on BFCL and API-Bank. This is cheap and checks the eval pipeline.
- [ ] Train the **SFT baseline** on the same 4k data (LLaMA-Factory or TRL `SFTTrainer`).
- [ ] Train **GRPO** with `train_grpo.sh` on Qwen2.5-1.5B (fast), then 3B (main model).
- [ ] Reproduction table: Raw / SFT / ToolRL-paper / ToolRL-ours. Record any gaps and possible causes.

### Phase 2: Schema-perturbation library (weeks 3–4), our main code contribution
A deterministic, seeded module `schema_perturb/` that rewrites **tool schema + gold call + conversation together**, so the reward stays consistent.

| ID | Perturbation | Example | Gold-label change |
|---|---|---|---|
| P1 | Tool rename (synonym) | `get_weather` → `fetch_forecast` | gold name remapped |
| P2 | Tool rename (opaque) | `get_weather` → `func_7a3` | gold name remapped |
| P3 | Param rename | `city` → `location_name` | gold keys remapped |
| P4 | Argument-order shuffle | reorder `properties` / `required` | none; reward is order-invariant already, so verify |
| P5 | Description paraphrase | LLM or back-translation paraphrase, checked for meaning | none |
| P6 | Distractor tools | add 2–5 similar-looking tools | none |
| P7 | Type/format change (held-out) | `date: "YYYY-MM-DD"` → `{day, month, year}` | value transformed |
| P8 | Schema style change (held-out) | OpenAI-JSON ↔ Python-signature docs | none |

- Split: **train perturbations = P1–P6**, **held-out test perturbations = P7, P8, plus unseen synonym/paraphrase vocabularies**.
- Unit tests: after perturbation, the gold call must still score the maximum reward under `rlla.py`, and an inverse-mapped prediction must score identically.
- The paraphrase step needs a validation pass (an LLM judge or manual sample of about 200) so meaning stays the same.

### Phase 3: Robustness diagnosis (week 5)
Answers the first research question before any new training.
- [ ] Build **BFCL-P** and **API-Bank-P**: perturbed versions of the test sets at severity levels (1 perturbation, 2, all).
- [ ] Evaluate Raw, SFT, and original ToolRL on them.
- [ ] Metric: **robustness gap** = clean acc − perturbed acc, reported per perturbation type.
- Hypothesis H1: ToolRL loses more than X points on perturbed schemas. If the SFT–RL gap also shrinks there, that points to memorization.

### Phase 4: Perturbation training, our method (weeks 6–7)
- [ ] Integrate perturbation into the veRL data pipeline: **on-the-fly** per rollout batch (preferred) or pre-generated augmented parquet.
- [ ] Perturbation probability `p` ∈ {0.25, 0.5, 0.75}. Keep the exact ToolRL reward, computed against the remapped gold.
- [ ] Optional extension: a curriculum (p ramps up during training) or **consistency reward** (same answer across two perturbed views of one query).
- [ ] Train on Qwen2.5-1.5B (sweep), then 3B (final). Use 3 seeds for the final runs.

### Phase 5: Evaluation and analysis (weeks 8–9)
Final comparison matrix (each cell: clean / perturbed-seen / perturbed-held-out):

| Model | BFCL | API-Bank | Bamboogle |
|---|---|---|---|
| Raw | | | |
| SFT | | | |
| SFT + perturbation aug. (fair baseline) | | | |
| ToolRL (original) | | | |
| **ToolRL + perturbation (ours)** | | | |

- H2: our method closes at least 50% of the robustness gap.
- H3: clean accuracy changes by no more than 1 point.
- Analyses: per-perturbation breakdown, ablation on p, error taxonomy (wrong tool, wrong key, wrong value, format), and whether `<think>` traces read descriptions or copy names.
- Statistics: mean ± std over 3 seeds; bootstrap CIs on benchmark accuracy.

### Phase 6: Write-up (week 10)
- NeurIPS-style report, code release, perturbed benchmark release.

---

## 3. Proposed repository layout

```
project/
├── PLAN.md
├── external/ToolRL/          # upstream code (unmodified; we patch via our own files)
├── schema_perturb/           # our perturbation library + tests
│   ├── perturbations.py      # P1–P8
│   ├── vocab/                # synonym lists (train vs held-out split)
│   ├── apply.py              # schema + gold + prompt rewriter
│   └── tests/
├── data/
│   ├── build_train_aug.py    # perturbed training data
│   └── build_eval_perturbed.py  # BFCL-P / API-Bank-P
├── training/
│   ├── train_grpo_perturb.sh
│   ├── sft/                  # SFT baseline configs
│   └── verl_dataset_hook.py  # on-the-fly perturbation in the dataloader
├── eval/
│   ├── run_bfcl.py
│   ├── run_apibank.py
│   └── robustness_report.py
├── results/                  # tables, plots
└── report/
```

## 4. Compute budget (estimate)

| Run | GPUs | Approx. time |
|---|---|---|
| GRPO 1.5B, 4k data, 15 epochs | 2× A100 80GB | ~4–6 h |
| GRPO 3B | 2× A100 80GB | ~8–12 h |
| SFT 3B | 1× A100 | ~1 h |
| Full matrix (3 seeds × 5 models × 2 sizes + sweeps) | | ~250–350 A100-hours |

To cut cost: do all sweeps at 1.5B, run final runs only at 3B, and skip 7B unless compute allows.

## 5. Risks and mitigations
- **Reproduction gap.** Start with the released checkpoints to separate eval bugs from training bugs.
- **Overlap with Hammer masking.** Make held-out perturbation types (P7/P8) the headline result.
- **Paraphrases changing meaning.** Validate them, and report results with and without P5.
- **Benchmark contamination.** The perturbed benchmarks partly address this. Discuss it.
- **Compute.** Use 1.5B as the main experimental model if needed. The claim is about relative gaps, not SOTA.

## 6. Findings from the cloned code (`external/ToolRL`, ~39 MB)

- **Data format** (`dataset/rlla_4k_raw/rlla_rl.json`): records of `{instruction, input, output}`. Tool schemas are **plain text inside `instruction`**, as numbered blocks of `Name: … / Description: … / Parameters: {json}`. The gold answer is the `output` string with `<think>…</think><tool_call>{json per line}</tool_call>` or `<response>`. Some samples need no tool and are answered directly.
  - So the perturbation library must parse each tool block, rewrite name, description and params, then rewrite the gold `<tool_call>` JSON with the **same mapping**. That is regex plus JSON work; no model is needed except for paraphrase.
  - `rlla_sft.json` holds the SFT version (R1-distilled thoughts). We can perturb it the same way for the "SFT + augmentation" baseline.
  - `dataset/rlla_4k/{train,test}.parquet` is the processed veRL input. Its build script is `dataset/rlla_4k_raw/rlla.py`, so we can regenerate perturbed parquet with it.
- **Reward** (`verl/utils/reward_score/rlla.py`, 305 lines): `compute_score` → `compute_tool_call_reward`. Since we remap the gold label, **no reward code change is needed**.
- **Training**: `train_grpo.sh` → `examples/grpo_trainer/run_grpo.sh`. Set `BASE_MODEL`, `EXPERIMENT_NAME` and `DATA_DIR`. It defaults to 2 GPUs. To use our data, point `DATA_DIR` at a perturbed parquet folder.
- **Benchmarks**:
  - `API-Bank/`: data plus `generate.py` and `evaluate.py` are included.
  - `Bamboogle/`: data plus `generate.py` are included.
  - `BFCL/`: **only a model handler** (`rlla_qwen.py`). Install the official Gorilla BFCL repo (`bfcl-eval`) and register this handler. For BFCL-P, perturb BFCL's function docs before they reach this handler.
- **Local machine**: no Python is installed, and it's Windows. Plan to install Python 3.10 locally for the perturbation library and its unit tests (these need no GPU). Training and eval go on the Linux GPU box.

## 7. Compute: Kaggle as the main platform (decided 2026-12-05)

The university cannot provide GPUs, so **Kaggle (free) is the main platform**: 2× T4 16GB (or 1× P100), about 30 GPU-hours per week, 12-hour sessions, ~20 GB of saved output. Over about 8 weeks that's roughly 240 GPU-hours.

### What changes in the method
| | Paper | Our setup on Kaggle |
|---|---|---|
| Models | Qwen2.5 1.5B / 3B / 7B, full fine-tune | **Qwen2.5-1.5B-Instruct** as the main model, **0.5B** for sweeps and debugging |
| Training | veRL, 2× A100, bf16 | **TRL `GRPOTrainer` + LoRA**, fp16 (T4 has no bf16 or flash-attn2) |
| Reward | `rlla.py` | Same function, imported unmodified into TRL |
| Data | `rlla_4k` | The same, plus our perturbed versions |

**The key fairness rule:** compare our method with a **ToolRL baseline we train ourselves in exactly the same Kaggle setup** (same model, LoRA, steps, seed). The only difference should be perturbation. The released ToolRL checkpoints serve as a reference and to check our eval, not as the main baseline.

### Run list (estimated GPU-hours on 2× T4, to be measured in week 1)
| Run | Approx. hours |
|---|---|
| Eval: base, SFT and released ToolRL checkpoints on clean + perturbed API-Bank/BFCL | ~10 |
| SFT and SFT + perturbation (1.5B LoRA) | ~2 × 2 |
| GRPO ToolRL-repro, 1.5B LoRA | ~10–15 each |
| GRPO + perturbation, p ∈ {0.25, 0.5, 0.75} at 0.5B (sweep) | ~5 each |
| Final: ToolRL-repro vs ours at 1.5B × 3 seeds | ~6 × 12 |
| **Total** | **~130–170 h** (fits in ~6 weeks of quota) |

If a run doesn't fit in 12 hours, save a checkpoint every N steps to `/kaggle/working` and resume in a new session.

### Kaggle workflow
1. Upload `schema_perturb/`, `data/` and ToolRL's `rlla.py` reward file as one **Kaggle Dataset** (private).
2. One notebook per job: `eval_*.ipynb`, `sft.ipynb`, `grpo.ipynb`. Turn on Internet (to download HF models) and the GPU T4×2 accelerator.
3. Save results JSON + LoRA adapters as notebook output, and copy the important ones into a Kaggle Dataset so they persist.
4. Optional extra quota: Google Colab free (T4, short sessions) for small evals.

### Still worth trying (no cost, in parallel)
Cloud research credits (Google Cloud, AWS, Azure for Students). If any arrive, use them for a 3B confirmation run with ToolRL's real veRL scripts. The project doesn't depend on it.

**Scale limitation to state in the report:** results are at 0.5B–1.5B with LoRA. The claim is about the *relative* robustness gap and how much of it closes, which doesn't need state-of-the-art scale.

> **Finding (2026-12-05):** the authors released **only one** checkpoint, `emrecanacikgoz/Qwen2.5-7B-Instruct-ToolRL-grpo-cold` (7B, F32). There are no 1.5B or 3B checkpoints. The Phase 3 diagnosis therefore compares **Qwen2.5-7B-Instruct with ToolRL-7B**, run in fp16 across both T4s (tensor parallel 2). Our own 1.5B training compares against a ToolRL baseline we retrain at the same scale.

## 8. Immediate next steps
1. ~~Install Python and build `schema_perturb/` with tests~~ (done).
2. ~~API-Bank adapter → API-Bank-P~~ (done: `schema_perturb/adapters/apibank.py`, 10 presets in `data/apibank_p/`). Upstream data has 6 level-2 items whose answer tool isn't in the prompt; they stay unperturbed.
3. ~~Kaggle eval notebook~~ (done: `kaggle/eval_apibank.ipynb`; rebuild with `python kaggle/build_upload.py`).
4. **You, on Kaggle:**
   - Upload `kaggle/upload/toolrl-schema-robust.zip` as a **private Dataset** named `toolrl-schema-robust`.
   - Import `kaggle/eval_apibank.ipynb`, set GPU T4 x2 and Internet On, and add the dataset as an input.
   - Run the smoke-test cell first, then the full evaluation. Download `apibank_results.zip`.
5. **Code:** TRL GRPO + LoRA notebook with the unmodified `rlla.py` reward. Measure hours per step on T4 to firm up the run list.
6. BFCL adapter → BFCL-P (after API-Bank works).
