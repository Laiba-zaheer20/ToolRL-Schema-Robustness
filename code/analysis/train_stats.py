"""Paired statistics for the training experiment: GRPO on perturbed schemas (ours) vs GRPO on clean
schemas (the ToolRL recipe), per seed and pooled over seeds.

    python -I analysis/train_stats.py results/kaggle_train_s0 results/kaggle_train_s1 \
        [--sft results/kaggle_sft] [--base results/kaggle_run1 results/kaggle_run2]

Each train dir is an extracted train_results.zip: <dir>/eval/<run>/preds/<model>/<preset>.jsonl.
For every preset it reports:
  - accuracy of each model (and of the untrained base, if given)
  - ours - recipe on that preset (paired over items: bootstrap CI, exact McNemar p per seed)
  - robustness drop (preset - clean) of each model, and the difference in drops (DiD):
    positive DiD = ours loses less than the recipe under that perturbation.
Pooled over seeds: per item, scores are averaged over seeds; the bootstrap resamples items.
--sft: an extracted sft_results.zip (<dir>/eval/sft_s<k>/preds/...). Run sft_s<k> joins the k-th train dir
as model "sft", and the tables are repeated for ours vs SFT and recipe vs SFT.
Standard library only.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired_stats import boot_ci, mcnemar_exact  # noqa: E402

OURS, RECIPE, SFT = "grpo_perturb", "grpo_clean", "sft"
LABEL = {OURS: "ours", RECIPE: "recipe", SFT: "SFT"}
BASE_MODEL = "Qwen__Qwen2.5-1.5B-Instruct"
ORDER = ["clean", "eval_heldout", "eval_seen", "only_tool_synonym", "only_tool_opaque", "only_param_rename",
         "only_shuffle", "only_paraphrase", "only_distractors", "only_python_style"]


def _read(f: Path) -> dict[str, float]:
    return {r["key"]: float(r["score"]) for r in
            (json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip())}


def load_train(d: Path) -> dict[str, dict[str, dict[str, float]]]:
    """run name -> preset -> key -> score"""
    out: dict = {}
    for f in sorted((d / "eval").glob("*/preds/*/*.jsonl")):
        out.setdefault(f.parents[2].name, {})[f.stem] = _read(f)
    return out


def load_base(dirs: list[Path]) -> dict[str, dict[str, float]]:
    out: dict = {}
    for d in dirs:
        for f in sorted((d / "preds" / BASE_MODEL).glob("*.jsonl")):
            out[f.stem] = _read(f)
    return out


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def ci(d: list[float]) -> str:
    lo, hi = boot_ci(d)
    return f"[{100 * lo:+.1f}, {100 * hi:+.1f}]"


def mean(xs):
    return sum(xs) / len(xs)


def per_seed(name: str, runs: dict, a: str = OURS, b: str = RECIPE) -> list[str]:
    o, r = runs[a], runs[b]
    A, B = LABEL[a], LABEL[b]
    lines = [f"### {name}", "",
             f"| preset | {B} | {A} | {A} - {B} | 95% CI | McNemar p | {B} drop | {A} drop | DiD | 95% CI |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for p in [p for p in ORDER if p in o and p in r]:
        keys = sorted(set(o[p]) & set(r[p]) & set(o["clean"]) & set(r["clean"]))
        diff = [o[p][k] - r[p][k] for k in keys]
        b = sum(1 for k in keys if o[p][k] and not r[p][k])
        c = sum(1 for k in keys if r[p][k] and not o[p][k])
        row = f"| {p} | {pct(mean([r[p][k] for k in keys]))} | {pct(mean([o[p][k] for k in keys]))} | " \
              f"{100 * mean(diff):+.1f} | {ci(diff)} | {mcnemar_exact(b, c):.3g} |"
        if p == "clean":
            row += " | | | |"
        else:
            dr = [r[p][k] - r["clean"][k] for k in keys]
            do = [o[p][k] - o["clean"][k] for k in keys]
            did = [y - x for x, y in zip(dr, do)]
            row += f" {100 * mean(dr):+.1f} | {100 * mean(do):+.1f} | {100 * mean(did):+.1f} | {ci(did)} |"
        lines.append(row)
    return lines


def pooled(seeds: dict[str, dict], base: dict, a: str = OURS, b: str = RECIPE) -> list[str]:
    A, B = LABEL[a], LABEL[b]
    lines = [f"## {A} vs {B}: pooled over seeds (per-item scores averaged over seeds; bootstrap over items)", "",
             f"| preset | base 1.5B | {B} | {A} | {A} - {B} | 95% CI | {B} drop | {A} drop | DiD | 95% CI |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    runs = list(seeds.values())
    for p in ORDER:
        if not all(p in s[a] and p in s[b] for s in runs):
            continue
        keys = sorted(set.intersection(*[set(s[m][q]) for s in runs for m in (a, b) for q in (p, "clean")]))
        avg = lambda m, q: [mean([s[m][q][k] for s in runs]) for k in keys]
        o, r, oc, rc = avg(a, p), avg(b, p), avg(a, "clean"), avg(b, "clean")
        diff = [x - y for x, y in zip(o, r)]
        bs = pct(mean([base[p][k] for k in keys if k in base[p]])) if p in base else "-"
        row = f"| {p} | {bs} | {pct(mean(r))} | {pct(mean(o))} | {100 * mean(diff):+.1f} | {ci(diff)} |"
        if p == "clean":
            row += " | | | |"
        else:
            dr = [x - y for x, y in zip(r, rc)]
            do = [x - y for x, y in zip(o, oc)]
            did = [y - x for x, y in zip(dr, do)]
            row += f" {100 * mean(dr):+.1f} | {100 * mean(do):+.1f} | {100 * mean(did):+.1f} | {ci(did)} |"
        lines.append(row)
    lines += ["", f"DiD = ({A} drop) - ({B} drop): positive means {A} loses less under the perturbation."]
    return lines


def training(d: Path) -> list[str]:
    lines = []
    for m in (RECIPE, OURS):
        f = d / f"{m}_logs.json"
        if not f.exists():
            continue
        r = []
        for l in json.loads(f.read_text(encoding="utf-8")):
            try:
                r.append(float(l["reward"]))
            except (KeyError, TypeError, ValueError):
                pass
        if r:
            k = max(1, len(r) // 10)
            lines.append(f"- {d.name} {m}: {len(r)} steps, mean reward first 10% {mean(r[:k]):.2f}, "
                         f"last 10% {mean(r[-k:]):.2f}")
    return lines


def main() -> None:
    args = sys.argv[1:]
    base_dirs, sft_dir = [], None
    if "--base" in args:
        i = args.index("--base")
        base_dirs, args = [Path(a) for a in args[i + 1:]], args[:i]
    if "--sft" in args:
        i = args.index("--sft")
        sft_dir, args = Path(args[i + 1]), args[:i] + args[i + 2:]
    seeds = {Path(a).name: load_train(Path(a)) for a in args}
    if sft_dir:
        sft = load_train(sft_dir)
        for k, runs in enumerate(seeds.values()):
            runs[SFT] = sft[f"sft_s{k}"]
    base = load_base(base_dirs)
    pairs = [(OURS, RECIPE)] + ([(OURS, SFT), (RECIPE, SFT)] if sft_dir else [])
    out = ["# Training experiment: GRPO perturbed (ours) vs GRPO clean (ToolRL recipe)"
           + (" vs SFT" if sft_dir else ""), ""]
    for a, b in pairs:
        out += pooled(seeds, base, a, b) + [""]
    for a, b in pairs:
        out += [f"## Per seed: {LABEL[a]} vs {LABEL[b]}", ""]
        for name, runs in seeds.items():
            out += per_seed(name, runs, a, b) + [""]
    out += ["## Training"] + [l for a in args for l in training(Path(a))]
    if sft_dir:
        for k in range(len(seeds)):
            f = sft_dir / f"sft_s{k}_logs.json"
            if not f.exists():
                continue
            loss = []
            for l in json.loads(f.read_text(encoding="utf-8")):
                try:
                    loss.append(float(l["loss"]))
                except (KeyError, TypeError, ValueError):
                    pass
            if loss:
                n = max(1, len(loss) // 10)
                out.append(f"- sft_s{k}: {len(loss)} logged steps, mean loss first 10% {mean(loss[:n]):.3f}, "
                           f"last 10% {mean(loss[-n:]):.3f}")
    print("\n".join(out))


if __name__ == "__main__":
    main()
