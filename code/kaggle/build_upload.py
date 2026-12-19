"""Build the Kaggle upload: a dataset zip + the evaluation notebook.

    python kaggle/build_upload.py

Creates
    kaggle/upload/toolrl-schema-robust.zip   -> upload as a private Kaggle Dataset
    kaggle/eval_apibank.ipynb                -> import into Kaggle (File > Import Notebook)
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = ROOT / "kaggle"
DATASET_SLUG = "toolrl-schema-robust"

INCLUDE = [
    "schema_perturb",
    "data/apibank_p",
    "data/rlla_rl_p50.json",
    "data/rlla_rl_eval_heldout.json",
    "external/ToolRL/verl/utils/reward_score/rlla.py",
    "external/ToolRL/dataset/rlla_4k_raw/rlla_rl.json",
    "external/ToolRL/dataset/rlla_4k_raw/rlla_sft.json",
    "PLAN.md",
]


def build_zip() -> Path:
    out = KAGGLE / "upload" / f"{DATASET_SLUG}.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for item in INCLUDE:
            p = ROOT / item
            files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file())
            for f in files:
                if "__pycache__" in f.parts or f.suffix == ".pyc":
                    continue
                z.write(f, f.relative_to(ROOT).as_posix())
    return out


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


CELLS = [
    md(f"""
# API-Bank schema-robustness evaluation (ToolRL project, Phase 3)

Evaluates models on **clean** API-Bank and on **schema-perturbed** versions (API-Bank-P).
The gap between them shows whether tool-use accuracy survives schema changes.

**Before running**
1. *Settings → Accelerator*: **GPU T4 x2**. *Settings → Internet*: **On** (phone-verified account needed).
2. *Add Input*: your private dataset **{DATASET_SLUG}** (the zip built by `kaggle/build_upload.py`).
3. Run all. Results are saved to `/kaggle/working/results/apibank/`. If the session ends,
   re-run: finished (model, preset) pairs are skipped.

| model | why |
|---|---|
| Qwen2.5-7B-Instruct | base model of the only released ToolRL checkpoint |
| **ToolRL 7B (GRPO cold start)** | the paper's model: does it lose more than the base under perturbation? |
| Qwen2.5-1.5B / 3B-Instruct | base models for our own Kaggle-scale training |
"""),
    code(f"""
import glob, os, shutil, subprocess, sys
src = glob.glob('/kaggle/input/**/schema_perturb', recursive=True)
assert src, 'Add the {DATASET_SLUG} dataset as an input (see the first cell).'
SRC = os.path.dirname(src[0])
PROJ = '/kaggle/working/proj'
if not os.path.exists(PROJ):
    shutil.copytree(SRC, PROJ)
os.chdir(PROJ)
print('project at', PROJ, os.listdir(PROJ))
!nvidia-smi --query-gpu=name,memory.total --format=csv
"""),
    md("""
## Install vLLM
T4 GPUs (compute capability 7.5) have no bfloat16, so models run in fp16. Kaggle's Python is too new
for old pinned vLLM releases (e.g. 0.8.5 needs Python < 3.13), so install the current release.
"""),
    code("""
!pip install -q -U vllm
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import vllm; print('vllm', vllm.__version__)
"""),
    md("## Settings"),
    code("""
OUT = '/kaggle/working/results/apibank'
# Most important presets first, so a short session still yields the headline numbers.
PRESETS = ['clean', 'eval_heldout', 'eval_seen',
           'only_tool_synonym', 'only_tool_opaque', 'only_param_rename',
           'only_shuffle', 'only_paraphrase', 'only_distractors', 'only_python_style']
MODELS = [  # (HF id, tensor-parallel size)
    ('Qwen/Qwen2.5-7B-Instruct', 2),
    ('emrecanacikgoz/Qwen2.5-7B-Instruct-ToolRL-grpo-cold', 2),
    ('Qwen/Qwen2.5-1.5B-Instruct', 1),
    ('Qwen/Qwen2.5-3B-Instruct', 1),
]
# Version 1 used PRESETS[:3] (all 4 models). Version 2 used PRESETS[3:] with MODELS[:3].
# Uncomment to repeat one of them:
# PRESETS = PRESETS[:3]
# PRESETS, MODELS = PRESETS[3:], MODELS[:3]

def run_eval(model, tp, presets=PRESETS, extra=()):
    cmd = [sys.executable, '-m', 'schema_perturb.eval_apibank', '--model', model, '--tp', str(tp),
           '--data-dir', 'data/apibank_p', '--out-dir', OUT, '--presets', *presets, *extra]
    print(' '.join(cmd))
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if any(k in line for k in ('[done]', '[skip]', 'Error', 'error', 'Traceback', 'out of memory')):
            print(line, end='')
    p.wait()
    print('exit code', p.returncode)
    return p.returncode

def free_disk(model):
    # The 7B checkpoints are ~15-30 GB each; delete after use so the next one fits.
    d = os.path.expanduser('~/.cache/huggingface/hub/models--' + model.replace('/', '--'))
    shutil.rmtree(d, ignore_errors=True)
"""),
    md("## Smoke test (2 minutes): 1.5B model, 5 items per level, clean only"),
    code("""
run_eval('Qwen/Qwen2.5-1.5B-Instruct', 1, presets=['clean'],
         extra=['--limit', '5', '--out-dir', '/kaggle/working/smoke', '--force'])
!python -m schema_perturb.eval_apibank --model x --out-dir /kaggle/working/smoke --table
"""),
    md("""
## Full evaluation
Rough timing on 2x T4 (to be confirmed): 1.5B about 5 min per preset, 7B about 20-30 min per preset.
The 7B models may need two sessions; just re-run this cell.
"""),
    code("""
for model, tp in MODELS:
    rc = run_eval(model, tp)
    if rc != 0 and tp == 2:
        print('retrying with --eager (less GPU memory)')
        run_eval(model, tp, extra=['--eager', '--gpu-mem', '0.92'])
    free_disk(model)
"""),
    md("## Results (overall accuracy %, and the robustness gap)"),
    code("""
!python -m schema_perturb.eval_apibank --model x --out-dir {OUT} --table
!python -m schema_perturb.eval_apibank --model x --out-dir {OUT} --table > {OUT}/table.md
shutil.make_archive('/kaggle/working/apibank_results', 'zip', OUT)
print('Download /kaggle/working/apibank_results.zip from the Output tab.')
"""),
]


def build_notebook() -> Path:
    nb = {"cells": CELLS,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"},
                       "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True}},
          "nbformat": 4, "nbformat_minor": 5}
    out = KAGGLE / "eval_apibank.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


if __name__ == "__main__":
    z = build_zip()
    nb = build_notebook()
    print(f"{z}  ({z.stat().st_size / 1e6:.1f} MB)")
    print(nb)
