"""Build the Kaggle SFT-baseline notebook (two SFT seeds in parallel, one T4 each, then API-Bank eval).

    python kaggle/build_sft.py        -> kaggle/train_sft.ipynb

Same dataset zip as the GRPO notebook (kaggle/build_upload.py builds it).
"""
from __future__ import annotations

import json
from pathlib import Path

from build_upload import DATASET_SLUG, code, md

KAGGLE = Path(__file__).resolve().parent

CELLS = [
    md(f"""
# ToolRL schema-robustness: SFT baseline, Qwen2.5-1.5B + LoRA

The SFT baseline the GRPO runs are compared against: supervised fine-tuning on ToolRL's 400 SFT examples
(`rlla_sft.json`, clean schemas). The loss covers only the assistant output.
Two seeds run at the same time, one per T4:
- **GPU 0: `sft_s0`** (seed 0)
- **GPU 1: `sft_s1`** (seed 1)

Each model is then merged and evaluated on API-Bank (clean + perturbed presets), with the same pipeline as the GRPO runs.

**Settings:** GPU T4 x2, Internet on, input dataset **{DATASET_SLUG}**.
**First run with `SMOKE = True`** (about 15 min): it checks the install. Then set `SMOKE = False` (about 2-3 h).
"""),
    code(f"""
import glob, os, shutil, subprocess, sys, json, time
src = glob.glob('/kaggle/input/**/schema_perturb', recursive=True)
assert src, 'Add the {DATASET_SLUG} dataset as an input.'
PROJ = '/kaggle/working/proj'
if not os.path.exists(PROJ):
    shutil.copytree(os.path.dirname(src[0]), PROJ)
os.chdir(PROJ)
assert 'completion_only_loss' in open('schema_perturb/train_grpo.py').read(), 'dataset is old: upload the new zip'
!nvidia-smi --query-gpu=name,memory.total --format=csv
"""),
    code("""
!pip install -q -U vllm trl peft
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import vllm, trl, peft, transformers, torch
print('vllm', vllm.__version__, '| trl', trl.__version__, '| peft', peft.__version__,
      '| transformers', transformers.__version__, '| torch', torch.__version__)
"""),
    md("## Settings"),
    code("""
SMOKE = True          # True: 3 steps + tiny eval, to check the install. Then False for the real run.
EPOCHS = 3            # passes over the 400 SFT examples (16 per step -> 75 steps)
HOURS = 5             # hard stop per run
BASE = 'Qwen/Qwen2.5-1.5B-Instruct'
CK = '/kaggle/working/ckpt_sft' + ('_smoke' if SMOKE else '')
RUNS = {'sft_s0': (0, 0), 'sft_s1': (1, 1)}  # name: (gpu, seed)
SFT_ARGS = ['--algo', 'sft', '--epochs', str(EPOCHS), '--lr', '1e-4', '--batch', '1', '--grad-accum', '16',
            '--max-prompt', '3584', '--max-completion', '512', '--save-steps', '25', '--hours', str(HOURS)]
if SMOKE:
    SFT_ARGS += ['--max-steps', '3']

def launch(name, gpu, seed, port):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), RANK='0', LOCAL_RANK='0', WORLD_SIZE='1',
               MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port), PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    cmd = [sys.executable, '-m', 'schema_perturb.train_grpo', '--model', BASE, '--out', f'{CK}/{name}',
           '--seed', str(seed), *SFT_ARGS]
    os.makedirs(CK, exist_ok=True)
    print(name, 'on GPU', gpu, ':', ' '.join(cmd))
    return subprocess.Popen(cmd, env=env, stdout=open(f'{CK}/{name}.log', 'w'), stderr=subprocess.STDOUT)

def tail(path, n=15, filt=None):
    lines = open(path, errors='replace').read().splitlines()
    if filt:
        lines = [l for l in lines if any(k in l for k in filt)]
    print('\\n'.join(lines[-n:]))
"""),
    md("## Train both seeds in parallel"),
    code("""
t0 = time.time()
procs = {name: launch(name, gpu, seed, 29500 + gpu) for name, (gpu, seed) in RUNS.items()}
while any(p.poll() is None for p in procs.values()):
    time.sleep(120 if not SMOKE else 30)
    print(f'--- {(time.time()-t0)/60:.0f} min')
    for name in procs:
        tail(f'{CK}/{name}.log', n=2, filt=("'loss'", 'Error', 'error', '%|', '[config]'))
for name, p in procs.items():
    print(name, 'exit code', p.returncode)
    tail(f'{CK}/{name}.log', n=40 if p.returncode else 8)
print(f'training wall time {(time.time()-t0)/60:.1f} min')
"""),
    md("## Training loss"),
    code("""
import re, ast
for name in RUNS:
    logs = []
    for line in open(f'{CK}/{name}.log', errors='replace'):
        m = re.search(r"\\{'loss'.*?\\}", line)
        if m:
            try: logs.append(ast.literal_eval(m.group(0)))
            except Exception: pass
    json.dump(logs, open(f'{CK}/{name}_logs.json', 'w'))
    loss = []
    for l in logs:  # transformers 5 may log values as strings
        try: loss.append(float(l['loss']))
        except (KeyError, TypeError, ValueError): pass
    if loss:
        k = max(1, len(loss)//10)
        print(name, 'steps', len(loss), '| mean loss per 10%:', [round(sum(loss[i:i+k])/len(loss[i:i+k]), 3) for i in range(0, len(loss), k)])
    else:
        print(name, 'no loss logs found')
"""),
    md("## Evaluate both models on API-Bank (one GPU each, in parallel)"),
    code("""
PRESETS = ['clean', 'eval_heldout', 'eval_seen', 'only_tool_synonym', 'only_tool_opaque', 'only_param_rename',
           'only_shuffle', 'only_paraphrase', 'only_distractors', 'only_python_style']
OUT = '/kaggle/working/results/sft_eval' + ('_smoke' if SMOKE else '')
os.makedirs(OUT, exist_ok=True)
evs = {}
for name, (gpu, _) in RUNS.items():
    model = f'{CK}/{name}/merged'
    if not os.path.exists(model):
        print('no merged model for', name); continue
    cmd = [sys.executable, '-m', 'schema_perturb.eval_apibank', '--model', model, '--tp', '1',
           '--data-dir', 'data/apibank_p', '--out-dir', f'{OUT}/{name}', '--presets', *PRESETS,
           '--gpu-mem', '0.85'] + (['--limit', '5'] if SMOKE else [])
    os.makedirs(f'{OUT}/{name}', exist_ok=True)
    evs[name] = subprocess.Popen(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)),
                                 stdout=open(f'{OUT}_{name}.log', 'w'), stderr=subprocess.STDOUT)
for name, p in evs.items():
    p.wait(); print(name, 'eval exit code', p.returncode); tail(f'{OUT}_{name}.log', n=12, filt=('[done]', 'Error', 'Traceback'))
summary = {}
for name in evs:
    f = f'{OUT}/{name}/summary.json'
    if os.path.exists(f):
        for model, res in json.load(open(f)).items():
            summary[name] = res
json.dump(summary, open(f'{OUT}/summary.json', 'w'), indent=2)
!python -m schema_perturb.eval_apibank --model x --out-dir {OUT} --table
"""),
    md("## Package results (adapters, logs, predictions; not the merged weights)"),
    code("""
PKG = '/kaggle/working/sft_results'
shutil.rmtree(PKG, ignore_errors=True); os.makedirs(PKG)
for name in RUNS:
    d = f'{CK}/{name}'
    if os.path.exists(f'{d}/run_config.json'): shutil.copy(f'{d}/run_config.json', f'{PKG}/{name}_run_config.json')
    for f in [f'{CK}/{name}.log', f'{CK}/{name}_logs.json', f'{OUT}_{name}.log']:
        if os.path.exists(f): shutil.copy(f, PKG)
    if os.path.exists(f'{d}/adapter'): shutil.copytree(f'{d}/adapter', f'{PKG}/{name}_adapter')
if os.path.exists(OUT): shutil.copytree(OUT, f'{PKG}/eval')
shutil.make_archive('/kaggle/working/sft_results', 'zip', PKG)
if not SMOKE:  # keep the output small
    for name in RUNS:
        shutil.rmtree(f'{CK}/{name}/merged', ignore_errors=True)
        for c in glob.glob(f'{CK}/{name}/checkpoint-*'): shutil.rmtree(c, ignore_errors=True)
print('Download /kaggle/working/sft_results.zip from the Output tab.')
"""),
]


def build() -> Path:
    nb = {"cells": CELLS,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"},
                       "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True}},
          "nbformat": 4, "nbformat_minor": 5}
    out = KAGGLE / "train_sft.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(build())
