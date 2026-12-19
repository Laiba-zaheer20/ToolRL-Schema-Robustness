# schema_perturb

This library rewrites ToolRL training and eval examples so the **tool schema changes** while the **reward stays consistent**. See `../PLAN.md` (Phase 2) for the research context.

## What it does

Each perturbation edits the tool list in the system prompt and records a `Mapping` of old to new tool names and parameter names. The same mapping is applied to:
- the **gold answer** (`<tool_call>` JSON in `output`);
- **tool calls in the dialogue history** (`<tool_call>` blocks in `input`);
- **tool results** (`"name": ...` inside `<obs>` blocks);
- **free-text mentions** of distinctive tool names, for example `get_weather_info` in a `<think>`. Plain words like `advanced` are left alone.

Examples that can't be parsed come back unchanged and are flagged as `skipped`. Nothing is ever half-remapped.

| ID | Perturbation | Notes |
|---|---|---|
| P1 | tool rename, synonym | `get_weather` → `fetch_climate` / `retrieveWeather` |
| P2 | tool rename, opaque | `func_1a2b3c4d` |
| P3 | parameter rename | per tool; `required` lists are updated too |
| P4 | shuffle | parameter order and tool order (tools are renumbered) |
| P5 | description paraphrase | rule-based (`vocab/phrases.json`) or an LLM paraphrase cache |
| P6 | distractor tools | similar-looking tools drawn from the train split |
| P8 | Python-signature schema style | held-out, eval only |

**Train/held-out vocab split:** `vocab/synonyms.json` keeps a separate `train` list and `heldout` list for every word. A test enforces that the two never overlap, so held-out evaluation uses names the model has never seen.

## Usage

```powershell
pip install -r requirements.txt
```

Perturbed training data, keeping upstream's exact train/test split (needs pandas + pyarrow):

```powershell
python -m schema_perturb.cli --input external/ToolRL/dataset/rlla_4k --output data/rlla_4k_p50 --preset train --p 0.5 --seed 0
```

The same in JSON-only mode:

```powershell
python -m schema_perturb.cli --input external/ToolRL/dataset/rlla_4k_raw/rlla_rl.json --output data/rlla_rl_p50.json --preset train --p 0.5
```

Each run writes a `.stats.json` (which perturbations fired, and skip reasons) and a `.meta.json` (the mapping for each example).

Presets:
- `train`: the training mix.
- `eval_seen`: every perturbation, train vocab.
- `eval_heldout`: held-out vocab + Python style.
- `only_*`: one perturbation each, for the per-type breakdown.

## Tests

```powershell
python -m pytest tests -q
```

`tests/test_reward_invariance.py` loads ToolRL's **unmodified** reward from `external/ToolRL/verl/utils/reward_score/rlla.py`. It checks that:
1. the perturbed gold still gets the maximum correctness reward;
2. every wrong prediction gets the **same** reward before and after mapping;
3. copying the old (memorized) tool names onto a renamed example is penalized.

## This Windows laptop
Smart App Control blocks pandas' compiled files, so **parquet mode doesn't work here**. Use JSON mode locally, then convert to parquet on the GPU or Kaggle machine with the upstream `dataset/rlla_4k_raw/rlla.py`, pointed at the perturbed JSON. It shuffles with a fixed seed over a list of the same length, so the train/test split comes out identical to upstream's.

## Not done yet
- **Already-masked Hammer names** (for example `Qj4V2taaw`) only get case changes from synonym renaming. Consider forcing opaque renames for them.
- **P7** (type/format change, for example a date string turned into `{day, month, year}`): needs gold-value transforms.
- **LLM paraphrase cache generator**: the `--paraphrase-cache` input is supported, but the script that produces the cache isn't written.
- **Adapters for BFCL and API-Bank:** the core (`Tool`, `Mapping`, `perturb.*`) is format-agnostic, but the readers/writers for those benchmarks' formats aren't written.
- **On-the-fly perturbation inside veRL's dataloader:** for now, use `--copies N` for fresh variants.
