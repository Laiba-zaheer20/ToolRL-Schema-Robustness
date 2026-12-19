# Reproducing and Stress-Testing ToolRL: Does Reinforcement-Learned Tool Calling Survive Tool-Schema Perturbations?

CSE 682 Reinforcement Learning, IBA Karachi, Fall 2026. Instructor: Syed Ali Raza.
Laiba Zaheer (33930) and Syeda Marjan Fatima (32939).

This repository holds the code, data, the results of every Kaggle run, the figures, and the project report and presentation (in `docs/`).

**What the project does:** it reproduces ToolRL (NeurIPS 2025) on the API-Bank benchmark, tests how tool-calling models hold up when tool schemas change (renamed tools and parameters, shuffled order, reworded descriptions, look-alike tools, a different format), and trains GRPO on changed schemas, comparing it with SFT and the original ToolRL recipe.

## Folder contents

| Folder / file | Contents |
|---|---|
| `code/schema_perturb/` | Schema-perturbation library, API-Bank adapter and evaluator, SFT/GRPO training script |
| `code/tests/` | 37 unit tests, including reward-invariance tests against ToolRL's unmodified reward |
| `code/analysis/` | Statistics (`paired_stats.py`, `train_stats.py`) and the figure generator (`make_figures.py`) |
| `code/kaggle/` | The Kaggle notebooks that were run (evaluation, GRPO seeds 0 and 1, SFT, live demo) and the scripts that generate them |
| `code/data/` | Perturbed API-Bank (`apibank_p/`, 10 schema versions) and perturbed training data |
| `code/external/ToolRL/` | Upstream ToolRL code and data (Apache-2.0): reward function, datasets, API-Bank benchmark |
| `code/PLAN.md` | Original project plan, including the Kaggle compute decision |
| `code/requirements.txt` | Python packages for running the library and tests locally |
| `docs/` | Project report (`RL_PROJECT_REPORT.pdf`) and presentation (`ToolRL_Presentation.pptx`) |
| `figures/` | 5 SVG figures from the analysis (open in a browser; hover a mark to see its value) |
| `results/` | Results of every Kaggle run: logs, run configs, model predictions, scores, and the statistics write-ups (`train_stats.md`, `run1_2_stats.md` and others) |

## Results folders

| Folder | Run | Kaggle notebook |
|---|---|---|
| `results/kaggle_run1/` | Evaluation: Qwen2.5 1.5B/3B/7B and ToolRL-7B on original and combined schema changes | `laibazaheer/toolrl-apibank-eval` v1 |
| `results/kaggle_run2/` | Evaluation: single schema changes (1.5B, 7B, ToolRL-7B) | `laibazaheer/toolrl-apibank-eval` v2 |
| `results/kaggle_train_s0/` | GRPO, original recipe and ours, seed 0: logs, configs, predictions, and the two LoRA adapter configs | `laibazaheer/toolrl-grpo-train` v13 |
| `results/kaggle_train_s1/` | GRPO, original recipe and ours, seed 1: logs, configs, predictions | `researchgroup08/toolrl-grpo-train-seed1` v3 |
| `results/kaggle_sft/` | SFT, seeds 0 and 1: logs, configs, predictions | `laibazaheer/toolrl-sft` v3 |

The trained LoRA adapter weights (about 148 MB each) are left out because they exceed GitHub's 100 MB file limit. They are saved in the Kaggle notebooks' outputs, and the logs, configs and predictions of every run are included here.

## Live demo

`code/kaggle/demo_live.ipynb` (Kaggle: `laibazaheer/toolrl-live-demo`, private) loads the base model and the SFT and GRPO adapters, then answers API-Bank requests live, side by side, with the original and the changed tool schemas. It can also run your own request and tools.

To run it, open the notebook on Kaggle, choose Edit, and run cells 1–4 (loading takes about 3–5 minutes). After that, run any example cell: GRPO answers in about 4–8 seconds, SFT in 15–35 seconds. The saved version's output on Kaggle shows the results without re-running.

## Re-running the analysis (from this folder, Python 3.11, standard library only)

```powershell
python -I code/analysis/train_stats.py results/kaggle_train_s0 results/kaggle_train_s1 --sft results/kaggle_sft --base results/kaggle_run1 results/kaggle_run2
```

```powershell
python -I code/analysis/make_figures.py .
```

The figure script takes about 12 minutes (10,000-sample bootstraps).

## Running the unit tests

Needs pytest (listed in `code/requirements.txt`):

```powershell
pip install -r code/requirements.txt
```

```powershell
python -m pytest code/tests -q
```

## Note on the data

One tool in the upstream ToolRL training data lists a GitHub-token-like string as an example default value for a "GitHub API token" parameter. To pass GitHub's secret scanning, that string is replaced with a same-length placeholder (`ghp_XXXX…`) in `code/external/ToolRL/dataset/rlla_4k/train.parquet`, `rlla_4k_raw/rlla_rl.json` and our perturbed copies in `code/data/`. Nothing else in the data is changed, and the placeholder doesn't affect the results.
