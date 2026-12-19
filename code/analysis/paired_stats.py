"""Paired significance tests and format diagnostics on per-item API-Bank predictions.

    python -I analysis/paired_stats.py results/kaggle_run1 [results/kaggle_run2 ...]

Reads <run>/preds/<model>/<preset>.jsonl (one line per item: key, score, output, tool_calls)
and prints, as markdown:
  1. per model: clean vs each perturbed preset (accuracy drop, McNemar exact p, bootstrap 95% CI)
  2. ToolRL vs base: the RL gain on clean vs on each perturbed preset
     (difference-in-differences, paired over items, bootstrap CI)
  3. format diagnostics: how often outputs contain <tool_call>, parse to calls, etc.
Standard library only (pandas is blocked on the laptop).
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

BASE = "Qwen__Qwen2.5-7B-Instruct"
TOOLRL = "emrecanacikgoz__Qwen2.5-7B-Instruct-ToolRL-grpo-cold"
N_BOOT = 10000


def load(run: Path) -> dict[str, dict[str, dict[str, dict]]]:
    out: dict = {}
    for f in sorted((run / "preds").glob("*/*.jsonl")):
        recs = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        out.setdefault(f.parent.name, {})[f.stem] = {r["key"]: r for r in recs}
    return out


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value: b, c = discordant pair counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def boot_ci(diffs: list[float], seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(N_BOOT))
    return means[int(0.025 * N_BOOT)], means[int(0.975 * N_BOOT) - 1]


def short(m: str) -> str:
    return "ToolRL-7B" if "ToolRL" in m else m.split("__")[-1].replace("-Instruct", "")


def drops(data) -> list[str]:
    lines = ["## 1. Clean vs perturbed, per model (paired over items)", "",
             "| model | preset | clean | perturbed | delta | 95% CI | lost / gained | McNemar p |",
             "|---|---|---|---|---|---|---|---|"]
    for m, presets in data.items():
        if "clean" not in presets:
            continue
        clean = presets["clean"]
        for p, recs in presets.items():
            if p == "clean":
                continue
            keys = sorted(set(clean) & set(recs))
            a = [clean[k]["score"] for k in keys]
            b = [recs[k]["score"] for k in keys]
            d = [y - x for x, y in zip(a, b)]
            lost = sum(1 for x, y in zip(a, b) if x and not y)
            gained = sum(1 for x, y in zip(a, b) if y and not x)
            lo, hi = boot_ci(d)
            n = len(keys)
            lines.append(f"| {short(m)} | {p} | {100*sum(a)/n:.1f} | {100*sum(b)/n:.1f} | "
                         f"{100*sum(d)/n:+.1f} | [{100*lo:+.1f}, {100*hi:+.1f}] | {lost} / {gained} | "
                         f"{mcnemar_exact(lost, gained):.3g} |")
    return lines


def did(data) -> list[str]:
    if BASE not in data or TOOLRL not in data:
        return []
    lines = ["", "## 2. ToolRL gain over base (paired over items)", "",
             "| preset | gain | 95% CI | McNemar p (ToolRL vs base) |", "|---|---|---|---|"]
    base, rl = data[BASE], data[TOOLRL]
    gains = {}
    for p in rl:
        if p not in base:
            continue
        keys = sorted(set(base[p]) & set(rl[p]))
        g = {k: rl[p][k]["score"] - base[p][k]["score"] for k in keys}
        gains[p] = g
        b_ = sum(1 for k in keys if rl[p][k]["score"] and not base[p][k]["score"])
        c_ = sum(1 for k in keys if base[p][k]["score"] and not rl[p][k]["score"])
        lo, hi = boot_ci(list(g.values()))
        lines.append(f"| {p} | {100*sum(g.values())/len(keys):+.1f} | [{100*lo:+.1f}, {100*hi:+.1f}] | "
                     f"{mcnemar_exact(b_, c_):.3g} |")
    if "clean" in gains:
        lines += ["", "Difference-in-differences: (gain on perturbed) - (gain on clean). Negative = ToolRL "
                  "loses more than base.", "", "| preset | DiD | 95% CI |", "|---|---|---|"]
        for p, g in gains.items():
            if p == "clean":
                continue
            keys = sorted(set(g) & set(gains["clean"]))
            d = [g[k] - gains["clean"][k] for k in keys]
            lo, hi = boot_ci(d)
            lines.append(f"| {p} | {100*sum(d)/len(d):+.1f} | [{100*lo:+.1f}, {100*hi:+.1f}] |")
    return lines


def formats(data) -> list[str]:
    lines = ["", "## 3. Output format diagnostics (% of items)", "",
             "| model | preset | has `<tool_call>` | parsed calls | `<tool name=` style | empty/no call | acc |",
             "|---|---|---|---|---|---|---|"]
    for m, presets in data.items():
        for p, recs in presets.items():
            rs = list(recs.values())
            n = len(rs)
            outs = [r.get("output") or "" for r in rs]
            tc = sum("<tool_call>" in o for o in outs)
            parsed = sum(1 for r in rs if r.get("tool_calls") and all(isinstance(c, dict) and "name" in c
                                                                     for c in r["tool_calls"]))
            alt = sum("<tool name=" in o for o in outs)
            none = sum(1 for r in rs if not r.get("tool_calls"))
            acc = sum(r["score"] for r in rs)
            pct = lambda x: f"{100*x/n:.1f}"
            lines.append(f"| {short(m)} | {p} | {pct(tc)} | {pct(parsed)} | {pct(alt)} | {pct(none)} | {pct(acc)} |")
    return lines


def main() -> None:
    runs = [Path(a) for a in sys.argv[1:]] or [Path("results/kaggle_run1")]
    data: dict = {}
    for run in runs:  # later runs add presets (e.g. run 2's only_* presets, paired against run 1's clean)
        for m, presets in load(run).items():
            data.setdefault(m, {}).update(presets)
    print("\n".join(drops(data) + did(data) + formats(data)))


if __name__ == "__main__":
    main()
