"""API-Bank adapter: build perturbed API-Bank (API-Bank-P) and score predictions.

ToolRL's processed API-Bank files (external/ToolRL/benchmarks/API-Bank/
level-{1,2,3}-api_processed.json) hold records like

    {"system": <rlla-style prompt with tools>, "user": <dialogue history>,
     "answer": {"name": ..., "parameters": {...}}  or  [ {...} ],
     "other": {...}}

Perturbed files keep exactly this layout (plus a "perturb" field), so ToolRL's
own generate.py / evaluate.py run on them unchanged.

    python -m schema_perturb.adapters.apibank --apibank-dir external/ToolRL/benchmarks/API-Bank \\
        --out-dir data/apibank_p --presets clean eval_seen eval_heldout only_tool_synonym
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from ..perturb import PRESETS, PerturbConfig, build_tool_pool, example_rng, perturb_example
from ..schema import extract_gold_calls

LEVELS = ("1", "2", "3")


def level_file(apibank_dir: str | Path, level: str) -> Path:
    return Path(apibank_dir) / f"level-{level}-api_processed.json"


def load_levels(apibank_dir: str | Path) -> dict[str, list[dict[str, Any]]]:
    return {lv: json.loads(level_file(apibank_dir, lv).read_text(encoding="utf-8")) for lv in LEVELS}


def _answers(rec: dict[str, Any]) -> list[dict[str, Any]]:
    a = rec["answer"]
    return a if isinstance(a, list) else [a]


def to_rlla(rec: dict[str, Any]) -> dict[str, Any]:
    """View an API-Bank record as an rlla example so perturb_example can run on it."""
    calls = "\n".join(json.dumps(c, ensure_ascii=False) for c in _answers(rec))
    return {"instruction": rec["system"], "input": rec["user"],
            "output": f"<think> </think>\n<tool_call>\n{calls}\n</tool_call>"}


def from_rlla(rec: dict[str, Any], ex: dict[str, Any]) -> dict[str, Any]:
    new = dict(rec)
    new["system"] = ex["instruction"]
    new["user"] = ex["input"]
    calls = extract_gold_calls(ex["output"]) or []
    new["answer"] = calls if isinstance(rec["answer"], list) else calls[0]
    return new


def perturb_levels(levels: dict[str, list[dict[str, Any]]], cfg: PerturbConfig | None,
                   seed: int = 0) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """cfg=None returns the clean benchmark (with an empty "perturb" field)."""
    pool = build_tool_pool(to_rlla(r) for recs in levels.values() for r in recs)
    out: dict[str, list[dict[str, Any]]] = {}
    stats: dict[str, Any] = {}
    for lv, recs in levels.items():
        applied, skipped = Counter(), Counter()
        new_recs = []
        for i, rec in enumerate(recs):
            if cfg is None:
                new = dict(rec)
                new["perturb"] = {"applied": [], "mapping": {}, "skipped": None}
                new_recs.append(new)
                continue
            res = perturb_example(to_rlla(rec), cfg, example_rng(seed + int(lv) * 100_003, i), pool)
            new = from_rlla(rec, res.example)
            new["perturb"] = {"applied": res.applied, "mapping": res.mapping.to_json(),
                              "skipped": res.skipped}
            new_recs.append(new)
            applied.update(res.applied)
            applied["_perturbed"] += bool(res.applied)
            if res.skipped:
                skipped[res.skipped] += 1
        out[lv] = new_recs
        stats[f"level{lv}"] = {"n": len(recs), "applied": dict(applied), "skipped": dict(skipped)}
    return out, stats


def write_levels(levels: dict[str, list[dict[str, Any]]], out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for lv, recs in levels.items():
        level_file(out_dir, lv).write_text(json.dumps(recs, ensure_ascii=False, indent=1), encoding="utf-8")


# ------------------------------------------------------------------ scoring
# Both functions mirror ToolRL's benchmarks/API-Bank/{generate,evaluate}.py
# exactly, so our numbers are comparable with the paper's API-Bank table.

def extract_tool_calls(output: str) -> list[Any]:
    """Same parsing as ToolRL's API-Bank generate.py."""
    body = output.split("<tool_call>")[-1].split("</tool_call>")[0].strip()
    calls = []
    for line in body.strip().split("\n"):
        if line.strip() == "":
            continue
        try:
            calls.append(json.loads(line))
        except Exception:
            pass
    return calls


def score_record(tool_calls: list[Any], answer: Any) -> int:
    """Same soft match as ToolRL's API-Bank evaluate.py: 1 if any call matches exactly."""
    if isinstance(answer, list):
        answer = answer[0]
    for call in tool_calls:
        try:
            if isinstance(call, str):
                call = json.loads(call)
            if "name" not in call or "parameters" not in call:
                name, params = answer["name"], call
            else:
                name, params = call["name"], call["parameters"]
            if name == answer["name"] and params == answer["parameters"]:
                return 1
        except Exception:
            continue
    return 0


def summarize(scores: dict[str, list[int]]) -> dict[str, float]:
    """scores: level -> list of 0/1. Returns accuracies in %, like the paper's table."""
    out = {}
    total_c = total_n = 0
    for lv in LEVELS:
        s = scores.get(lv, [])
        out[f"lv{lv}_acc"] = round(100 * sum(s) / len(s), 2) if s else 0.0
        total_c += sum(s)
        total_n += len(s)
    out["overall_acc"] = round(100 * total_c / total_n, 2) if total_n else 0.0
    out["n"] = total_n
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apibank-dir", default="external/ToolRL/benchmarks/API-Bank")
    ap.add_argument("--out-dir", default="data/apibank_p")
    ap.add_argument("--presets", nargs="+",
                    default=["clean", "eval_seen", "eval_heldout", "only_tool_synonym", "only_tool_opaque",
                             "only_param_rename", "only_shuffle", "only_paraphrase", "only_distractors",
                             "only_python_style"],
                    help=f"'clean' or any of: {', '.join(sorted(PRESETS))}")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    levels = load_levels(args.apibank_dir)
    all_stats = {}
    for preset in args.presets:
        cfg = None if preset == "clean" else PerturbConfig.preset(preset)
        out, stats = perturb_levels(levels, cfg, args.seed)
        write_levels(out, Path(args.out_dir) / preset)
        all_stats[preset] = stats
        print(preset, {k: (v["n"], sum(v["skipped"].values())) for k, v in stats.items()})
    Path(args.out_dir, "stats.json").write_text(json.dumps(all_stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
