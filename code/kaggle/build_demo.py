"""Build the live demo notebook: the trained models answer API-Bank requests side by side, on clean and
perturbed tool schemas, in real time.

    python kaggle/build_demo.py        -> kaggle/demo_live.ipynb

Kaggle inputs: the toolrl-schema-robust dataset, plus the outputs of the notebooks
laibazaheer/toolrl-grpo-train (GRPO adapters, seed 0) and laibazaheer/toolrl-sft (SFT adapters).
"""
from __future__ import annotations

import json
from pathlib import Path

from build_upload import DATASET_SLUG, code, md

KAGGLE = Path(__file__).resolve().parent

# Plain Python (no GPU): data loading, perturbation, display and scoring. Tested locally by test_demo().
HELPERS = r'''
import json, random, re, textwrap
from schema_perturb.adapters.apibank import load_levels, to_rlla, from_rlla, extract_tool_calls, score_record
from schema_perturb.perturb import PerturbConfig, perturb_example, build_tool_pool
from schema_perturb.schema import parse_tool_prompt, Tool

DATA = 'data/apibank_p'
CLEAN = load_levels(f'{DATA}/clean')
POOL = build_tool_pool(to_rlla(r) for recs in CLEAN.values() for r in recs)
_cache = {}

def record(key, preset='clean'):
    """key like 'Level1_340'. Returns the stored record from the perturbed benchmark (seed 0)."""
    if preset not in _cache:
        _cache[preset] = load_levels(f'{DATA}/{preset}')
    lv, i = re.match(r'Level(\d)_(\d+)$', key).groups()
    return _cache[preset][lv][int(i)]

def live_perturb(key, preset, seed=None):
    """Perturb a clean record right now, with a fresh random seed (a schema no model has seen)."""
    seed = random.randrange(10**6) if seed is None else seed
    rec = record(key)
    res = perturb_example(to_rlla(rec), PerturbConfig.preset(preset), random.Random(seed), POOL)
    new = from_rlla(rec, res.example)
    new['perturb'] = {'applied': res.applied, 'mapping': res.mapping.to_json(), 'skipped': res.skipped}
    return new, seed

def custom_record(request, tools, answer=None, style='native'):
    """Your own request and tool list. tools: list of Tool(name, description, parameters)."""
    tp = parse_tool_prompt(record('Level1_0')['system'])
    for t in tools:  # same Python-dict style as API-Bank's own tool lists
        t.extra.setdefault('syntax', 'python')
    tp.tools = tools
    user = (f'**Dialogue Records History**\n<user>{request}</user>\n\n'
            '<user> Based on our conversation above, please only make one tool call to solve my need.</user>\n')
    return {'system': tp.render(style=style), 'user': user, 'answer': answer,
            'perturb': {'applied': ['custom'], 'mapping': {}, 'skipped': None}}

def tool_list(rec):
    """The tools as the model sees them: 'Name(param, param)'."""
    try:
        tools = parse_tool_prompt(rec['system']).tools
    except Exception:  # python-style rendering is not parsed back: show the raw block
        block = rec['system'].split('**Available Tools**')[1].split('**Steps for Each Turn**')[0]
        return [l.strip()[4:].rstrip(':') + '   [python format]' for l in block.splitlines()
                if l.strip().startswith('def ')]
    out = []
    for t in tools:
        p = t.parameters.get('properties', t.parameters) if isinstance(t.parameters, dict) else {}
        out.append(f"{t.name}({', '.join(p)})")
    return out

def show_request(rec, title):
    print(f'=== {title} ===')
    dialogue = rec['user'].replace('**Dialogue Records History**', '').strip()
    dialogue = dialogue.split('<user> Based on our conversation above')[0].strip()
    print(textwrap.indent(dialogue, '  '))
    print('  tools offered:')
    for t in tool_list(rec):
        print('    -', t)
    p = rec.get('perturb') or {}
    if p.get('applied'):
        print('  perturbations:', ', '.join(p['applied']))
    if p.get('mapping', {}).get('tools'):
        print('  renamed tools:', p['mapping']['tools'])
    if p.get('mapping', {}).get('params'):
        print('  renamed parameters:', {k: v for k, v in p['mapping']['params'].items() if v})
    if rec.get('answer') is not None:
        print('  correct call:', json.dumps(rec['answer'], ensure_ascii=False))

def judge(text, rec):
    calls = extract_tool_calls(text)
    ok = None if rec.get('answer') is None else bool(score_record(calls, rec['answer']))
    return calls, ok

def show_answer(name, text, rec, secs):
    calls, ok = judge(text, rec)
    mark = '?' if ok is None else ('RIGHT' if ok else 'WRONG')
    call = json.dumps(calls, ensure_ascii=False) if calls else '(no tool call)'
    print(f'  {mark:5s} | {name:28s} | {secs:4.1f}s | {call}')
    return ok
'''

# HTML cards (no GPU): built as strings so they can be tested locally. The notebook displays them.
VIEW = r'''
import html as _h

CSS = """<style>
.dm{font-family:-apple-system,'Segoe UI',Roboto,Arial,sans-serif;color:#1f2328;background:#fff;border:1px solid #d0d7de;
    border-radius:10px;padding:14px 18px;margin:10px 0;max-width:1100px;line-height:1.4}
.dm h3{margin:0 0 2px;font-size:18px;color:#1f2328}
.dm .sub{color:#57606a;font-size:13px;margin-bottom:10px}
.dm .req{background:#f6f8fa;border-radius:6px;padding:8px 12px;font-size:13.5px;margin-bottom:10px}
.dm .req div{margin:2px 0}.dm .who{color:#57606a;font-weight:600;margin-right:4px}
.dm .tools{display:flex;gap:12px;margin-bottom:10px}
.dm .tl{flex:1;border:1px solid #d0d7de;border-radius:8px;padding:8px 12px}
.dm .tl .h{font-size:11.5px;color:#57606a;text-transform:uppercase;letter-spacing:.05em;font-weight:700;margin-bottom:4px}
.dm .tl div.t{margin:3px 0}
.dm code{font-family:Consolas,Menlo,monospace;font-size:12.5px;color:#1f2328}
.dm mark{background:#ffe58f;padding:0 3px;border-radius:3px}
.dm .extra{background:#cfe8ff;padding:0 3px;border-radius:3px}
.dm .tag{font-size:11px;color:#0550ae;margin-left:6px}
.dm .chip{display:inline-block;background:#fff1c2;color:#7a4d00;border-radius:10px;padding:1px 9px;margin:4px 4px 0 0;font-size:11.5px}
.dm .gold{font-size:12px;color:#57606a;margin-top:6px}
.dm table{border-collapse:collapse;width:100%;font-size:13.5px}
.dm th{text-align:left;color:#57606a;font-weight:600;padding:6px 10px;border-bottom:2px solid #d0d7de;font-size:12.5px}
.dm td{padding:8px 10px;border-bottom:1px solid #eaeef2;vertical-align:top}
.dm td.m{font-weight:600;white-space:nowrap;width:210px}
.dm .ok{color:#1a7f37;font-weight:700;font-size:14.5px}.dm .bad{color:#cf222e;font-weight:700;font-size:14.5px}
.dm .wait{color:#9a6700;font-style:italic}.dm .na{color:#8c959f}
.dm .call{display:block;color:#57606a;margin-top:2px;word-break:break-all}
.dm .secs{color:#8c959f;font-size:11.5px;margin-left:6px;font-weight:400}
.dm .take{margin-top:12px;padding:9px 12px;border-left:4px solid #0969da;background:#f1f8ff;font-size:14.5px;border-radius:0 6px 6px 0}
.dm details{margin-top:8px;font-size:12.5px}.dm pre{white-space:pre-wrap;background:#f6f8fa;padding:8px;border-radius:6px}
.dm .bars div.r{display:flex;align-items:center;margin:7px 0;font-size:14px}
.dm .bars .lab{width:230px;font-weight:600}.dm .bars .bar{height:22px;border-radius:4px;margin-right:8px}
.dm .note{font-size:13.5px;margin-top:6px}
</style>"""

NAMES = {'base': 'Base (untrained)', 'sft': 'SFT', 'grpo_clean': 'GRPO (original ToolRL recipe)',
         'grpo_perturb': 'GRPO + perturbation (ours)'}
LABELS = {'distractors': 'extra look-alike tools', 'tool_rename': 'tools renamed', 'param_rename': 'parameters renamed',
          'shuffle_params': 'parameter order shuffled', 'shuffle_tools': 'tool order shuffled',
          'paraphrase': 'descriptions reworded', 'style_python': 'Python format'}

def _esc(s):
    return _h.escape(str(s))

def _dialogue(rec):
    d = rec['user'].replace('**Dialogue Records History**', '').split('<user> Based on our conversation above')[0]
    out = []
    for who, txt in re.findall(r'<(user|response)>(.*?)</\1>', d, re.S):
        out.append(f"<div><span class='who'>{'User' if who == 'user' else 'Assistant'}:</span>{_esc(txt.strip())}</div>")
    return ''.join(out)

def _tools_html(rec, clean_names=None):
    p = (rec.get('perturb') or {}).get('mapping') or {}
    new_tools = set((p.get('tools') or {}).values())
    inv = {v: k for k, v in (p.get('tools') or {}).items()}
    new_params = {n for d in (p.get('params') or {}).values() for n in d.values()}
    rows = []
    for t in tool_list(rec):
        t = t.replace('   [python format]', '')
        name = t.split('(')[0].strip()
        s = _esc(t)
        for n in sorted(new_tools | new_params, key=len, reverse=True):
            s = re.sub(rf'(?<![\w>])({re.escape(n)})(?![\w<])', r'<mark>\1</mark>', s)
        extra = clean_names is not None and inv.get(name, name) not in clean_names
        rows.append(f"<div class='t'><code{' class=extra' if extra else ''}>{s}</code>"
                    f"{'<span class=tag>extra tool</span>' if extra else ''}</div>")
    return ''.join(rows)

def _gold(rec):
    a = rec.get('answer')
    return '' if a is None else f"<div class='gold'>correct call: <code>{_esc(json.dumps(a, ensure_ascii=False))}</code></div>"

def _cell(r):
    if r is None:
        return "<span class='na'>—</span>"
    if r == 'wait':
        return "<span class='wait'>thinking…</span>"
    ok, calls, secs = r
    call = json.dumps(calls, ensure_ascii=False) if calls else '(no tool call)'
    mark = "<span class='na'>?</span>" if ok is None else ("<span class='ok'>✓ RIGHT</span>" if ok else "<span class='bad'>✗ WRONG</span>")
    return f"{mark}<span class='secs'>{secs:.1f}s</span><code class='call'>{_esc(call)}</code>"

def card(title, sub, clean, pert, res, models, takeaway='', texts=None):
    clean_names = {t.split('(')[0].strip() for t in tool_list(clean)}
    applied = [LABELS[a] for a in (pert.get('perturb') or {}).get('applied', []) if a in LABELS] if pert else []
    applied = list(dict.fromkeys(applied))
    tools = f"<div class='tl'><div class='h'>Original tools</div>{_tools_html(clean)}{_gold(clean)}</div>"
    if pert is not None:
        tools += (f"<div class='tl'><div class='h'>Changed tools</div>{_tools_html(pert, clean_names)}"
                  f"{''.join(f'<span class=chip>{_esc(a)}</span>' for a in applied)}{_gold(pert)}</div>")
    head = "<tr><th>Model</th><th>With original tools</th>" + ("<th>With changed tools</th>" if pert is not None else '') + "</tr>"
    rows = ''.join(f"<tr><td class='m'>{_esc(NAMES[m])}</td><td>{_cell(res['clean'].get(m))}</td>"
                   + (f"<td>{_cell(res['pert'].get(m))}</td>" if pert is not None else '') + "</tr>" for m in models)
    det = ''
    if texts:
        det = ''.join(f"<details><summary>{_esc(NAMES[m])}, {'changed' if c == 'pert' else 'original'} tools: full answer</summary>"
                      f"<pre>{_esc(t)}</pre></details>" for (c, m), t in texts.items())
    take = f"<div class='take'>{takeaway}</div>" if takeaway else ''
    return (f"{CSS}<div class='dm'><h3>{_esc(title)}</h3><div class='sub'>{_esc(sub)}</div>"
            f"<div class='req'>{_dialogue(clean)}</div><div class='tools'>{tools}</div>"
            f"<table>{head}{rows}</table>{det}{take}</div>")

def summary_card():
    drops = [('SFT', 7.0, '#8c959f'), ('GRPO (original ToolRL recipe)', 4.2, '#fb8f44'), ('GRPO + perturbation (ours)', 3.4, '#0969da')]
    bars = ''.join(f"<div class='r'><span class='lab'>{n}</span><span class='bar' style='width:{d * 55:.0f}px;background:{c}'></span>"
                   f"<b>−{d:.1f} points</b></div>" for n, d, c in drops)
    return (f"{CSS}<div class='dm'><h3>Full results: accuracy lost when tool schemas change</h3>"
            "<div class='sub'>All 597 API-Bank requests, unseen schema changes (eval_heldout), mean of 2 training seeds. Shorter bar = more robust.</div>"
            f"<div class='bars'>{bars}</div>"
            "<div class='note'>✓ <b>RL beats SFT under schema change:</b> both GRPO models are about 9 points more accurate than SFT "
            "on changed schemas and lose about half as much (significant).</div>"
            "<div class='note'>✓ <b>Ours vs SFT:</b> robustness gain +3.6 points [+0.0, +7.2]: the only borderline-significant robustness gain over SFT.</div>"
            "<div class='note'>✗ <b>Ours vs original recipe:</b> +0.8 points [−0.8, +2.3]: smallest drop, but the difference is not significant at our scale.</div>"
            "</div>")
'''

DEMO_FN = r'''
from IPython.display import HTML, display

def demo(key, preset, seed=None, models=('sft', 'grpo_clean', 'grpo_perturb'), takeaway='', title=None, show_text=False):
    """One request, answered live by each model: first with the original tools, then with the changed tools.
    seed=None uses the benchmark's version of the change; seed='new' (or a number) changes the tools live, right now."""
    clean = record(key)
    if seed is None:
        pert, how = record(key, preset), f'{preset}: the change used in our benchmark'
    else:
        pert, s = live_perturb(key, preset, None if seed == 'new' else seed)
        how = f'{preset}: tools changed live just now (random seed {s})'
    res = {'clean': {}, 'pert': {}}
    texts = {} if show_text else None
    sub = f'API-Bank {key} · {how} · every answer below is generated live'
    h = display(HTML(card(title or key, sub, clean, pert, res, models, takeaway)), display_id=True)
    for cond, rec in (('clean', clean), ('pert', pert)):
        for m in models:
            res[cond][m] = 'wait'
            h.update(HTML(card(title or key, sub, clean, pert, res, models, takeaway, texts)))
            t = time.time(); text = generate(m, rec)
            calls, ok = judge(text, rec)
            res[cond][m] = (ok, calls, time.time() - t)
            if texts is not None:
                texts[(cond, m)] = text
            h.update(HTML(card(title or key, sub, clean, pert, res, models, takeaway, texts)))
    return res

def try_own(rec, models=('sft', 'grpo_clean', 'grpo_perturb'), title='Your own request'):
    res = {'clean': {}, 'pert': {}}
    h = display(HTML(card(title, 'custom tools · generated live', rec, None, res, models)), display_id=True)
    for m in models:
        res['clean'][m] = 'wait'; h.update(HTML(card(title, 'custom tools · generated live', rec, None, res, models)))
        t = time.time(); text = generate(m, rec); calls, ok = judge(text, rec)
        res['clean'][m] = (ok, calls, time.time() - t)
        h.update(HTML(card(title, 'custom tools · generated live', rec, None, res, models)))

print('ready:', sum(len(r) for r in CLEAN.values()), 'API-Bank requests loaded')
'''

# Examples chosen from the saved seed-0 results (all three trained models right with the original tools).
# CHECK re-runs the candidates live, so examples that do not reproduce with plain HF generation can be swapped.
CANDIDATES = r'''
CHECK = False   # True: test every candidate live (about 10 minutes) and print which ones reproduce
PART1 = [('Level1_2', 'only_tool_opaque'), ('Level1_340', 'only_tool_opaque'), ('Level1_57', 'only_tool_opaque'),
         ('Level1_38', 'eval_heldout'), ('Level1_24', 'eval_heldout'), ('Level1_60', 'eval_heldout'),
         ('Level1_73', 'eval_heldout')]
PART2 = [('Level1_360', 'eval_heldout', s) for s in range(1, 7)]
PART3_GOOD = [('Level1_32', 'eval_heldout'), ('Level1_190', 'eval_heldout'), ('Level1_212', 'eval_heldout'),
              ('Level1_324', 'eval_heldout'), ('Level1_35', 'eval_seen'), ('Level1_96', 'eval_seen')]
PART3_BAD = [('Level1_52', 'only_distractors'), ('Level1_118', 'only_distractors'), ('Level1_153', 'only_distractors'),
             ('Level1_318', 'eval_heldout'), ('Level3_9', 'eval_heldout')]

def _ok(m, rec):
    return bool(judge(generate(m, rec), rec)[1])

if CHECK:
    G = ('grpo_clean', 'grpo_perturb')
    for k, p in PART1:
        c = all(_ok(m, record(k)) for m in ('sft',) + G); pr = record(k, p)
        print('PART1', k, p, 'clean all right:', c, '| SFT wrong:', not _ok('sft', pr), '| GRPO right:', [_ok(m, pr) for m in G])
    for k, p, s in PART2:
        pr = live_perturb(k, p, s)[0]
        print('PART2', k, p, 'seed', s, '| GRPO right:', [_ok(m, pr) for m in G])
    for name, lst in (('GOOD', PART3_GOOD), ('BAD', PART3_BAD)):
        for k, p in lst:
            c = [_ok(m, record(k)) for m in G]; pr = record(k, p)
            print('PART3', name, k, p, '| clean recipe/ours:', c, '| changed recipe/ours:', [_ok(m, pr) for m in G])
'''

CELLS = [
    md(f"""
# Live demo: does RL-trained tool calling survive changed tool schemas?

**Part 1: what the paper claims.** RL (GRPO) beats SFT. We show it still holds when the tools change.
**Part 2: the gap we filled.** Our perturbation library changes tool schemas live, without changing their meaning.
**Part 3: our modification.** GRPO trained on changed schemas: one case where it helps, one where it does not, then the full results.

| Model | What it is |
|---|---|
| SFT | fine-tuned on ToolRL's 400 SFT examples |
| GRPO (original ToolRL recipe) | ToolRL's GRPO recipe and reward, original schemas |
| GRPO + perturbation (ours) | same, but tool schemas are randomly changed during training |

All models are LoRA adapters on Qwen2.5-1.5B-Instruct: they load once and switch instantly. Answers are generated
live (greedy) and scored with ToolRL's own API-Bank check: right tool name and exact parameters.

**Settings:** GPU T4 x2, Internet on. **Inputs:** dataset **{DATASET_SLUG}**, plus the outputs of **toolrl-grpo-train** and **toolrl-sft**.
**Before presenting, run cells 1–4 about 10 minutes early** (loading takes 3–5 minutes). GRPO answers in about 3 seconds;
SFT writes long reasoning first and takes 20–40 seconds.
"""),
    md("## 1. Setup: project code"),
    code(f"""
import glob, os, shutil, sys, json, time, zipfile
src = glob.glob('/kaggle/input/**/schema_perturb', recursive=True)
assert src, 'Add the {DATASET_SLUG} dataset as an input.'
PROJ = '/kaggle/working/proj'
if not os.path.exists(PROJ):
    shutil.copytree(os.path.dirname(src[0]), PROJ)
os.chdir(PROJ); sys.path.insert(0, PROJ)
!pip install -q -U peft
import torch, transformers, peft
print('torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__)
!nvidia-smi --query-gpu=name,memory.total --format=csv
"""),
    md("""
## 2. Find the trained adapters
They come from the training notebooks' outputs, either as folders or inside `train_results.zip` / `sft_results.zip`.
Unknown keys in `adapter_config.json` (from a newer peft) are dropped, so any peft version can load them.
"""),
    code("""
import inspect
from peft import LoraConfig
WANT = {'sft': 'sft_s0', 'grpo_clean': 'grpo_clean', 'grpo_perturb': 'grpo_perturb'}
ADIR = '/kaggle/working/adapters'
os.makedirs(ADIR, exist_ok=True)
found = {}
for cfg in glob.glob('/kaggle/input/**/adapter_config.json', recursive=True):
    path = os.path.dirname(cfg)
    for key, run in WANT.items():
        if key not in found and (f'/{run}_adapter' in path or f'/{run}/adapter' in path):
            found[key] = path
for z in glob.glob('/kaggle/input/**/*_results.zip', recursive=True):
    with zipfile.ZipFile(z) as zf:
        for key, run in WANT.items():
            if key in found:
                continue
            members = [m for m in zf.namelist() if m.startswith(f'{run}_adapter/')]
            if members:
                zf.extractall(f'{ADIR}/raw', members)
                found[key] = f'{ADIR}/raw/{run}_adapter'
missing = set(WANT) - set(found)
assert not missing, f'adapters not found: {missing}. Add the toolrl-grpo-train and toolrl-sft outputs as inputs.'
allowed = set(inspect.signature(LoraConfig.__init__).parameters) | {'peft_type', 'task_type'}
for key, path in found.items():
    dst = f'{ADIR}/{key}'
    if not os.path.exists(dst):
        shutil.copytree(path, dst)
        c = json.load(open(f'{dst}/adapter_config.json'))
        json.dump({k: v for k, v in c.items() if k in allowed}, open(f'{dst}/adapter_config.json', 'w'))
    print(f'{key:13s} <- {path}')
"""),
    md("## 3. Load the base model once, then the three adapters on top"),
    code("""
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from contextlib import nullcontext
BASE = 'Qwen/Qwen2.5-1.5B-Instruct'
t0 = time.time()
tok = AutoTokenizer.from_pretrained(BASE)
base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16).to('cuda')
model = PeftModel.from_pretrained(base, f'{ADIR}/sft', adapter_name='sft')
model.load_adapter(f'{ADIR}/grpo_clean', adapter_name='grpo_clean')
model.load_adapter(f'{ADIR}/grpo_perturb', adapter_name='grpo_perturb')
model.eval()
MODELS = {'base': 'Base (untrained)', 'sft': 'SFT', 'grpo_clean': 'GRPO (original recipe)',
          'grpo_perturb': 'GRPO + perturbation (ours)'}
print(f'loaded in {time.time() - t0:.0f}s')

@torch.no_grad()
def generate(name, rec, max_new_tokens=1024):  # 1024 = the evaluation's limit
    msgs = [{'role': 'system', 'content': rec['system']}, {'role': 'user', 'content': rec['user']}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors='pt').to('cuda')
    if name == 'base':
        ctx = model.disable_adapter()
    else:
        model.set_adapter(name); ctx = nullcontext()
    with ctx:
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             temperature=None, top_p=None, top_k=None, pad_token_id=tok.eos_token_id,
                             stop_strings=['</tool_call>'], tokenizer=tok)  # stop once the call is written
    return tok.decode(out[0, enc['input_ids'].shape[1]:], skip_special_tokens=True).strip()
"""),
    md("## 4. Demo helpers (data, live schema changes, scoring, display)"),
    code(HELPERS + VIEW + DEMO_FN),
    md("""
---
# Part 1: what the paper claims: RL tool calling beats SFT
ToolRL's central claim is that reinforcement learning (GRPO) generalizes better than supervised fine-tuning.
We test it where the paper never did: **the tools change**. Each model answers the same request twice,
once with the original tools and once with the changed tools. A correct answer must use the *new* names.
"""),
    code("""demo('Level1_2', 'only_tool_opaque', title='Tool name replaced by a meaningless code',
     takeaway='When the tool name changes, SFT finds the new name but invents extra parameters. Both RL models call it exactly right.')"""),
    code("""demo('Level1_38', 'eval_heldout', title='Everything changed, with words never seen in training',
     takeaway='Renamed tools and parameters, reworded descriptions and a new format: SFT fails, both RL models adapt.')"""),
    md("""
---
# Part 2: the gap we filled: testing schema changes
Nobody had tested whether ToolRL survives tool-schema changes. We built a perturbation library that changes the
tool list **without changing its meaning**, and remaps the correct answer so ToolRL's own reward still scores it exactly.
The cell below changes the tools **live, right now** (`seed=1` is the tested change; `seed='new'` draws a fresh random one that no model has seen).
Highlighted = renamed, blue = extra look-alike tool.
"""),
    code("""demo('Level1_360', 'eval_heldout', seed=1, models=('grpo_clean', 'grpo_perturb'),
     title='Live schema change made by our perturbation library',
     takeaway='The same request, a tool list changed on the spot. Change seed=1 to seed="new" for a different change.')"""),
    md("""
---
# Part 3: our modification: GRPO trained on changed schemas
Our model is the same GRPO recipe, but during training the tool schemas are randomly changed.
Compared with the original recipe, the result is mixed: here is one request where ours wins and one where it loses,
then the full results.
"""),
    code("""demo('Level1_32', 'eval_heldout', models=('grpo_clean', 'grpo_perturb'), title='Where our model helps',
     takeaway='Under this unseen change, the original recipe adds made-up parameters; our model, trained on changed schemas, calls it exactly right.')"""),
    code("""demo('Level1_52', 'only_distractors', models=('grpo_clean', 'grpo_perturb'), title='Where our model does not help',
     takeaway='With an extra look-alike tool in the list, our model still picks the right tool but writes the wrong year (2022); the original recipe is right. Distractors stay the hardest change.')"""),
    code("display(HTML(summary_card()))"),
    md("""
---
## Try your own request
Write any request and any tool list. Give `answer` to have it scored; leave it `None` to just see the calls.
"""),
    code("""
tools = [
    Tool('zx_book_room', 'Reserves a meeting room for a time slot.',
         {'room': {'type': 'str', 'description': 'Room name.'},
          'start': {'type': 'str', 'description': 'Start time, format HH:MM.'},
          'hours': {'type': 'int', 'description': 'Length of the booking in hours.'}}),
    Tool('zx_cancel_room', 'Cancels an existing room reservation.',
         {'booking_id': {'type': 'str', 'description': 'The reservation id.'}}),
]
rec = custom_record('Please book the Orchid room at 14:00 for 2 hours.', tools,
                    answer={'name': 'zx_book_room', 'parameters': {'room': 'Orchid', 'start': '14:00', 'hours': 2}})
try_own(rec)
"""),
    md("## (Preparation only) Check that the examples reproduce live"),
    code(CANDIDATES),
]



def build() -> Path:
    nb = {"cells": CELLS,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"},
                       "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True}},
          "nbformat": 4, "nbformat_minor": 5}
    out = KAGGLE / "demo_live.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


def test_demo(project: Path, out_html: Path | None = None) -> None:
    """Run the GPU-free helpers and the HTML cards locally, with a fake model that answers with the gold call."""
    import os
    import sys
    import time as _time
    os.chdir(project)
    sys.path.insert(0, str(project))
    ns: dict = {'time': _time}
    exec(HELPERS + VIEW, ns)
    gold = lambda rec: '<think> x </think>\n<tool_call>\n' + json.dumps(
        rec['answer'][0] if isinstance(rec['answer'], list) else rec['answer']) + '\n</tool_call>'
    pages = []
    M = ('sft', 'grpo_clean', 'grpo_perturb')
    for key, preset, seed in [('Level1_2', 'only_tool_opaque', None), ('Level1_38', 'eval_heldout', None),
                              ('Level1_360', 'eval_heldout', 1), ('Level1_32', 'eval_heldout', None),
                              ('Level1_52', 'only_distractors', None), ('Level1_289', 'only_python_style', None)]:
        clean = ns['record'](key)
        pert = ns['record'](key, preset) if seed is None else ns['live_perturb'](key, preset, seed)[0]
        res = {'clean': {}, 'pert': {}}
        for cond, rec in (('clean', clean), ('pert', pert)):
            for i, m in enumerate(M):
                text = gold(rec) if i else gold(clean)   # 'sft' answers with the clean call: right on clean only
                calls, ok = ns['judge'](text, rec)
                assert ok is (cond == 'clean' or i > 0 or calls == [] or ok), (key, cond, m)
                res[cond][m] = (ok, calls, 1.0 + i)
        res['pert']['grpo_perturb'] = 'wait'
        pages.append(ns['card'](key, f'{preset} test', clean, pert, res, M, takeaway='Takeaway text.'))
    t = ns['Tool']
    rec = ns['custom_record']('Book Orchid at 14:00 for 2 hours.',
                              [t('zx_book_room', 'Reserves a room.', {'room': {'type': 'str', 'description': 'Room.'}})],
                              answer={'name': 'zx_book_room', 'parameters': {'room': 'Orchid'}})
    assert ns['judge'](gold(rec), rec)[1] is True
    pages.append(ns['card']('custom', 'custom', rec, None, {'clean': {'sft': (True, [rec['answer']], 2.0)}, 'pert': {}}, ('sft',)))
    pages.append(ns['summary_card']())
    if out_html:
        out_html.write_text('<html><body style="background:#f0f0f0">' + ''.join(pages) + '</body></html>', encoding='utf-8')
        print('wrote', out_html)


if __name__ == "__main__":
    import sys
    if "--test" in sys.argv:
        test_demo(KAGGLE.parent, Path(sys.argv[sys.argv.index("--test") + 1]) if len(sys.argv) > sys.argv.index("--test") + 1 else None)
    print(build())
