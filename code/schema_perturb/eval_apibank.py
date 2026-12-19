"""Evaluate one model on clean and perturbed API-Bank with vLLM (runs on Kaggle).

One model per process, because vLLM does not reliably free GPU memory between
models in the same process. The notebook calls this once per model:

    python -m schema_perturb.eval_apibank --model Qwen/Qwen2.5-1.5B-Instruct \\
        --data-dir data/apibank_p --out-dir results/apibank --tp 1

Results:
    <out-dir>/summary.json                    {model: {preset: {lv1_acc, ..., overall_acc}}}
    <out-dir>/preds/<model>/<preset>.jsonl    one line per item (output, calls, score)

Re-running skips (model, preset) pairs that are already in summary.json, so a
Kaggle session that hits the time limit can simply be restarted.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from .adapters.apibank import LEVELS, extract_tool_calls, level_file, score_record, summarize

DEFAULT_PRESETS = ["clean", "eval_seen", "eval_heldout", "only_tool_synonym", "only_tool_opaque",
                   "only_param_rename", "only_shuffle", "only_paraphrase", "only_distractors",
                   "only_python_style"]


def model_slug(model: str) -> str:
    return model.rstrip("/").replace("/", "__")


def load_summary(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def build_items(data_dir: Path, preset: str, limit: int | None) -> list[dict[str, Any]]:
    items = []
    for lv in LEVELS:
        recs = json.loads(level_file(data_dir / preset, lv).read_text(encoding="utf-8"))
        for i, r in enumerate(recs[:limit] if limit else recs):
            items.append({"key": f"Level{lv}_{i}", "level": lv, "record": r,
                          "messages": [{"role": "system", "content": r["system"]},
                                       {"role": "user", "content": r["user"]}]})
    return items


def run(args: argparse.Namespace) -> dict[str, Any]:
    from vllm import LLM, SamplingParams  # imported here so the module loads without vLLM

    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary = load_summary(summary_path)
    done = summary.get(args.model, {})
    todo = [p for p in args.presets if p not in done or args.force]
    if not todo:
        print(f"[skip] {args.model}: all presets done")
        return summary

    llm = LLM(model=args.model, tensor_parallel_size=args.tp, dtype=args.dtype,
              max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_mem,
              seed=args.seed, enforce_eager=args.eager)
    tok = llm.get_tokenizer()
    # ToolRL's generate.py samples at temperature 1e-4, which is effectively greedy
    sampling = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, seed=args.seed)
    prompt_budget = args.max_model_len - args.max_tokens

    for preset in todo:
        t0 = time.time()
        items = build_items(data_dir, preset, args.limit)
        ok_items, too_long = [], []
        for it in items:
            n_tok = len(tok.apply_chat_template(it["messages"], add_generation_prompt=True, tokenize=True))
            (ok_items if n_tok <= prompt_budget else too_long).append(it)
        outputs = llm.chat([it["messages"] for it in ok_items], sampling_params=sampling, use_tqdm=True)

        scores: dict[str, list[int]] = {lv: [] for lv in LEVELS}
        pred_dir = out_dir / "preds" / model_slug(args.model)
        pred_dir.mkdir(parents=True, exist_ok=True)
        with open(pred_dir / f"{preset}.jsonl", "w", encoding="utf-8") as f:
            for it, out in zip(ok_items, outputs):
                text = out.outputs[0].text.strip()
                calls = extract_tool_calls(text)
                s = score_record(calls, it["record"]["answer"])
                scores[it["level"]].append(s)
                f.write(json.dumps({"key": it["key"], "score": s, "output": text, "tool_calls": calls,
                                    "answer": it["record"]["answer"],
                                    "applied": it["record"].get("perturb", {}).get("applied", [])},
                                   ensure_ascii=False) + "\n")
            for it in too_long:  # counted as wrong, like a truncated generation
                scores[it["level"]].append(0)
                f.write(json.dumps({"key": it["key"], "score": 0, "output": None,
                                    "note": "prompt too long"}) + "\n")

        res = summarize(scores)
        res.update(too_long=len(too_long), seconds=round(time.time() - t0, 1))
        summary = load_summary(summary_path)  # re-read in case another process wrote
        summary.setdefault(args.model, {})[preset] = res
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[done] {args.model} | {preset}: {res}")
    return summary


def table(summary: dict[str, Any], metric: str = "overall_acc") -> str:
    """Markdown table: rows = models, cols = presets, plus the robustness gap."""
    presets = [p for p in DEFAULT_PRESETS if any(p in v for v in summary.values())]
    lines = ["| model | " + " | ".join(presets) + " | gap (clean - eval_heldout) |",
             "|---" * (len(presets) + 2) + "|"]
    for model, res in summary.items():
        cells = [f"{res[p][metric]:.1f}" if p in res else "-" for p in presets]
        gap = (f"{res['clean'][metric] - res['eval_heldout'][metric]:.1f}"
               if "clean" in res and "eval_heldout" in res else "-")
        lines.append(f"| {model} | " + " | ".join(cells) + f" | {gap} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF id or local path")
    ap.add_argument("--data-dir", default="data/apibank_p")
    ap.add_argument("--out-dir", default="results/apibank")
    ap.add_argument("--presets", nargs="+", default=DEFAULT_PRESETS)
    ap.add_argument("--tp", type=int, default=1, help="tensor parallel size (2 for 7B on 2x T4)")
    ap.add_argument("--dtype", default="half", help="T4 has no bfloat16")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--eager", action="store_true", help="disable CUDA graphs (saves memory)")
    ap.add_argument("--limit", type=int, default=None, help="items per level (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="redo presets already in summary.json")
    ap.add_argument("--table", action="store_true", help="only print the summary table")
    args = ap.parse_args(argv)
    if args.table:
        print(table(load_summary(Path(args.out_dir) / "summary.json")))
        return
    run(args)


if __name__ == "__main__":
    main()
