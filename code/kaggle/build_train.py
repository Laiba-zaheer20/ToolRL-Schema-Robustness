"""Build the Kaggle training notebook (GRPO clean vs GRPO perturbed, one T4 each, in parallel).

    python kaggle/build_train.py        -> kaggle/train_grpo.ipynb

Uses the same private dataset as the evaluation notebook (rebuild it with kaggle/build_upload.py
so it contains schema_perturb/train_grpo.py).
"""
from __future__ import annotations

import json
from pathlib import Path

from build_upload import DATASET_SLUG, code, md

KAGGLE = Path(__file__).resolve().parent

CELLS = [
    md(f"""
# ToolRL schema-robustness: GRPO training (clean vs perturbed), Qwen2.5-1.5B + LoRA

Two runs at the same time, one per T4:
- **GPU 0: `grpo_clean`**: ToolRL baseline (ToolRL reward, clean rlla_4k)
- **GPU 1: `grpo_perturb`**: ours (same reward, schema-perturbed rlla_4k with fresh perturbations each epoch)

Both use the same step budget (`MAX_STEPS`). After training, each model is merged and evaluated on
API-Bank (clean + perturbed presets) with the same pipeline as the baseline runs.

**Settings:** GPU T4 x2, Internet on, input dataset **{DATASET_SLUG}**.
**First run with `SMOKE = True`** (~20 min): it checks the install and measures seconds per step.
"""),
    code(f"""
import glob, os, shutil, subprocess, sys, json, time
src = glob.glob('/kaggle/input/**/schema_perturb', recursive=True)
assert src, 'Add the {DATASET_SLUG} dataset as an input.'
PROJ = '/kaggle/working/proj'
if not os.path.exists(PROJ):
    shutil.copytree(os.path.dirname(src[0]), PROJ)
os.chdir(PROJ)
assert os.path.exists('schema_perturb/train_grpo.py'), 'dataset is old: re-upload the zip from kaggle/build_upload.py'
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
SMOKE = False         # True: a few steps + tiny eval, to check the install and time one step
MAX_STEPS = 500       # optimizer steps per run (8 prompts x 4 rollouts each); smoke: ~63 s/step on a T4 -> ~9 h
HOURS = 9.5           # hard stop per run (Kaggle limit is 12 h; leave time for merge + eval)
SEED = 0              # training seed: 0 on the main account, 1 on the second account
BASE = 'Qwen/Qwen2.5-1.5B-Instruct'
CK = f'/kaggle/working/ckpt_s{SEED}'
RUNS = {  # name: (gpu, extra args)
    'grpo_clean':   (0, ['--condition', 'clean']),
    'grpo_perturb': (1, ['--condition', 'perturb', '--preset', 'train']),
}
if SMOKE:
    MAX_STEPS, HOURS, CK = 3, 0.5, f'/kaggle/working/ckpt_smoke_s{SEED}'

def launch(name, gpu, extra, port):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), RANK='0', LOCAL_RANK='0', WORLD_SIZE='1',
               MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port), PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    cmd = [sys.executable, '-m', 'schema_perturb.train_grpo', '--model', BASE, '--out', f'{CK}/{name}',
           '--max-steps', str(MAX_STEPS), '--hours', str(HOURS), '--save-steps', '25', '--seed', str(SEED), *extra]
    os.makedirs(CK, exist_ok=True)
    log = open(f'{CK}/{name}.log', 'w')
    print(name, 'on GPU', gpu, ':', ' '.join(cmd))
    return subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)

def tail(path, n=15, filt=None):
    lines = open(path, errors='replace').read().splitlines()
    if filt:
        lines = [l for l in lines if any(k in l for k in filt)]
    print('\\n'.join(lines[-n:]))
"""),
    md("## Train both runs in parallel"),
    code("""
t0 = time.time()
procs = {name: launch(name, gpu, extra, 29500 + gpu) for name, (gpu, extra) in RUNS.items()}
while any(p.poll() is None for p in procs.values()):
    time.sleep(300 if not SMOKE else 30)
    print(f'--- {(time.time()-t0)/60:.0f} min')
    for name in procs:
        tail(f'{CK}/{name}.log', n=2, filt=("'reward'", 'Error', 'error', '%|', '[data]', '[config]'))
for name, p in procs.items():
    print(name, 'exit code', p.returncode)
    tail(f'{CK}/{name}.log', n=40 if p.returncode else 8)
print(f'training wall time {(time.time()-t0)/60:.1f} min')
"""),
    md("## Training curves (reward per step)"),
    code("""
import re, ast
train_minutes = (time.time() - t0) / 60
for name in RUNS:
    logs = []
    for line in open(f'{CK}/{name}.log', errors='replace'):
        m = re.search(r"\\{'loss'.*\\}", line) or re.search(r"\\{.*'reward'.*\\}", line)
        if m:
            try: logs.append(ast.literal_eval(m.group(0)))
            except Exception: pass
    json.dump(logs, open(f'{CK}/{name}_logs.json', 'w'))
    r = []
    for l in logs:  # transformers 5 may log values as strings
        try: r.append(float(l['reward']))
        except (KeyError, TypeError, ValueError): pass
    if r:
        k = max(1, len(r)//10)
        print(name, 'steps', len(r), '| mean reward per 10%:', [round(sum(r[i:i+k])/len(r[i:i+k]), 2) for i in range(0, len(r), k)])
        print(name, f'~{60 * train_minutes / len(r):.0f} s per step (incl. model load + merge)')
    else:
        print(name, 'no reward logs found')
"""),
    md("## Evaluate the trained models on API-Bank (one GPU each, in parallel)"),
    code("""
PRESETS = ['clean', 'eval_heldout', 'eval_seen', 'only_tool_synonym', 'only_tool_opaque', 'only_param_rename',
           'only_shuffle', 'only_paraphrase', 'only_distractors', 'only_python_style']
OUT = f'/kaggle/working/results/train_eval_s{SEED}' + ('_smoke' if SMOKE else '')
os.makedirs(OUT, exist_ok=True)
evs = {}
for name, (gpu, _) in RUNS.items():
    model = f'{CK}/{name}/merged'
    if not os.path.exists(model):
        print('no merged model for', name); continue
    cmd = [sys.executable, '-m', 'schema_perturb.eval_apibank', '--model', model, '--tp', '1',
           '--data-dir', 'data/apibank_p', '--out-dir', f'{OUT}/{name}', '--presets', *PRESETS,
           '--gpu-mem', '0.85'] + (['--limit', '5'] if SMOKE else [])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    os.makedirs(f'{OUT}/{name}', exist_ok=True)
    evs[name] = subprocess.Popen(cmd, env=env, stdout=open(f'{OUT}_{name}.log', 'w'), stderr=subprocess.STDOUT)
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
PKG = '/kaggle/working/train_results'
shutil.rmtree(PKG, ignore_errors=True); os.makedirs(PKG)
for name in RUNS:
    d = f'{CK}/{name}'
    for f in ['run_config.json']:
        if os.path.exists(f'{d}/{f}'): shutil.copy(f'{d}/{f}', f'{PKG}/{name}_{f}')
    for f in [f'{CK}/{name}.log', f'{CK}/{name}_logs.json']:
        if os.path.exists(f): shutil.copy(f, PKG)
    if os.path.exists(f'{d}/adapter'): shutil.copytree(f'{d}/adapter', f'{PKG}/{name}_adapter')
if os.path.exists(OUT): shutil.copytree(OUT, f'{PKG}/eval')
shutil.make_archive('/kaggle/working/train_results', 'zip', PKG)
# keep the output small: drop merged weights and checkpoints from /kaggle/working
if not SMOKE:
    for name in RUNS:
        shutil.rmtree(f'{CK}/{name}/merged', ignore_errors=True)
print('Download /kaggle/working/train_results.zip from the Output tab.')
"""),
]


def build() -> Path:
    nb = {"cells": CELLS,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"},
                       "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True}},
          "nbformat": 4, "nbformat_minor": 5}
    out = KAGGLE / "train_grpo.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(build())
