"""Build schema-perturbed ToolRL datasets.

Examples
--------
Raw JSON in, JSON out (no dependencies beyond the standard library):

    python -m schema_perturb.cli --input external/ToolRL/dataset/rlla_4k_raw/rlla_rl.json \\
        --output data/rlla_rl_p50.json --preset train --p 0.5 --seed 0

veRL parquet in, parquet out (keeps upstream's exact train/test split; needs pandas + pyarrow):

    python -m schema_perturb.cli --input external/ToolRL/dataset/rlla_4k \\
        --output data/rlla_4k_p50 --preset train --p 0.5 --seed 0

Then train with DATA_DIR=data/rlla_4k_p50 in train_grpo.sh.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .perturb import PRESETS, PerturbConfig, build_tool_pool, example_rng, perturb_example


def perturb_records(records: list[dict[str, Any]], cfg: PerturbConfig, seed: int,
                    copies: int = 1, pool_source: list[dict[str, Any]] | None = None
                    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Perturb rlla records ({instruction, input, output}).

    Returns (new_records, per-record metadata, summary stats).
    """
    pool = build_tool_pool(pool_source if pool_source is not None else records)
    out, meta = [], []
    applied, skipped = Counter(), Counter()
    for c in range(copies):
        for i, ex in enumerate(records):
            res = perturb_example(ex, cfg, example_rng(seed + 1_000_003 * c, i), pool)
            out.append(res.example)
            meta.append({"index": i, "copy": c, "applied": res.applied,
                         "mapping": res.mapping.to_json(), "skipped": res.skipped})
            applied.update(res.applied)
            if res.skipped:
                skipped[res.skipped.split(":")[0]] += 1
            if res.applied:
                applied["_perturbed_examples"] += 1
    stats = {"n_in": len(records), "n_out": len(out), "copies": copies,
             "applied": dict(applied), "skipped": dict(skipped),
             "config": {k: v for k, v in asdict(cfg).items()}, "seed": seed}
    return out, meta, stats


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def run_json(args, cfg: PerturbConfig) -> dict[str, Any]:
    records = json.loads(Path(args.input).read_text(encoding="utf-8"))
    out, meta, stats = perturb_records(records, cfg, args.seed, args.copies)
    out_path = Path(args.output)
    _write_json(out_path, out)
    _write_json(out_path.with_suffix(".meta.json"), meta)
    _write_json(out_path.with_suffix(".stats.json"), stats)
    return stats


def run_parquet(args, cfg: PerturbConfig) -> dict[str, Any]:
    try:
        import pandas as pd
    except ImportError:
        sys.exit("parquet mode needs pandas and pyarrow: pip install pandas pyarrow")

    in_dir, out_dir = Path(args.input), Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_stats = {}
    splits = {s: pd.read_parquet(in_dir / f"{s}.parquet") for s in ("train", "test")}
    # distractors come only from the training split, so test tools don't leak in
    train_records = [_row_to_record(r) for r in splits["train"].to_dict("records")]
    for split, df in splits.items():
        if split == "test" and not args.perturb_test:
            df.to_parquet(out_dir / "test.parquet")
            continue
        rows = df.to_dict("records")
        records = [_row_to_record(r) for r in rows]
        copies = args.copies if split == "train" else 1
        out, meta, stats = perturb_records(records, cfg, args.seed, copies, pool_source=train_records)
        new_rows = [_record_to_row(rows[m["index"]], rec) for rec, m in zip(out, meta)]
        pd.DataFrame(new_rows).to_parquet(out_dir / f"{split}.parquet")
        _write_json(out_dir / f"{split}.meta.json", meta)
        all_stats[split] = stats
    _write_json(out_dir / "stats.json", all_stats)
    return all_stats


def _row_to_record(row: dict[str, Any]) -> dict[str, Any]:
    info = row["extra_info"]
    return {"instruction": info["instruction"], "input": info["input"], "output": info["output"]}


def _record_to_row(row: dict[str, Any], rec: dict[str, Any]) -> dict[str, Any]:
    """Same row layout as upstream dataset/rlla_4k_raw/rlla.py."""
    new = copy.deepcopy(row)
    new["prompt"] = [
        {"role": "system", "content": rec["instruction"]},
        {"role": "user", "content": rec["input"]},
    ]
    new["reward_model"] = {"style": "rule", "ground_truth": rec["output"]}
    info = dict(new["extra_info"])
    info.update(instruction=rec["instruction"], input=rec["input"], output=rec["output"])
    new["extra_info"] = info
    return new


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="rlla JSON file, or a folder with train/test.parquet")
    ap.add_argument("--output", required=True, help="output JSON file, or output folder for parquet")
    ap.add_argument("--preset", default="train", choices=sorted(PRESETS))
    ap.add_argument("--p", type=float, default=None, help="override p_any (perturbation ratio)")
    ap.add_argument("--split", choices=["train", "heldout"], default=None, help="override vocab split")
    ap.add_argument("--style", choices=["native", "python"], default=None, help="override render style")
    ap.add_argument("--paraphrase-cache", default=None, help="JSON {description: [paraphrases]}")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--copies", type=int, default=1,
                    help="independently perturbed copies of the training data (fresh variants per epoch)")
    ap.add_argument("--perturb-test", action="store_true", help="parquet mode: also perturb test.parquet")
    args = ap.parse_args(argv)

    overrides: dict[str, Any] = {}
    if args.p is not None:
        overrides["p_any"] = args.p
    if args.split:
        overrides["split"] = args.split
    if args.style:
        overrides["render_style"] = args.style
    if args.paraphrase_cache:
        overrides["paraphrase_cache"] = args.paraphrase_cache
    cfg = PerturbConfig.preset(args.preset, **overrides)

    stats = run_parquet(args, cfg) if Path(args.input).is_dir() else run_json(args, cfg)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
