"""GRPO (ToolRL reward) or SFT training with LoRA, at Kaggle scale (one T4 per run).

The three conditions of the experiment, same base model, same step budget:

    # ToolRL baseline: GRPO on clean rlla_4k
    python -m schema_perturb.train_grpo --condition clean   --out /kaggle/working/ckpt/grpo_clean
    # ours: GRPO on schema-perturbed rlla_4k (fresh perturbations every epoch, reward on remapped gold)
    python -m schema_perturb.train_grpo --condition perturb --out /kaggle/working/ckpt/grpo_perturb
    # SFT baseline on ToolRL's SFT data
    python -m schema_perturb.train_grpo --algo sft --condition clean --out /kaggle/working/ckpt/sft

Faithful to ToolRL where the hardware allows it:
  - the reward is ToolRL's unmodified ``rlla.py`` (format {0,1} + correctness [-3,3]);
  - GRPO without KL (beta=0), 4 rollouts per prompt, prompts = [system: instruction, user: input];
  - the same 98/2 shuffled split idea (we hold out the last 2% for a quick reward check).
Scaled down: Qwen2.5-1.5B + LoRA instead of full fine-tuning, shorter completions, fewer epochs.

At the end, the LoRA adapter is merged and saved as a full fp16 model in <out>/merged, which
``schema_perturb.eval_apibank --model <out>/merged`` can evaluate directly with vLLM.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import os
import random
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RAW_RL = ROOT / "external/ToolRL/dataset/rlla_4k_raw/rlla_rl.json"
RAW_SFT = ROOT / "external/ToolRL/dataset/rlla_4k_raw/rlla_sft.json"
REWARD_FILE = ROOT / "external/ToolRL/verl/utils/reward_score/rlla.py"


# ---------------------------------------------------------------- reward (no torch needed)

class ToolRLReward:
    """ToolRL's own reward, loaded unmodified. ``compute_score`` expects a Qwen-formatted string."""

    def __init__(self, path: Path = REWARD_FILE):
        for var in ("REFINEDREWARD", "COARSEREWARD", "INTERMEDIATEREWARD", "CORRECTMAX1",
                    "WITHLENGTH", "SCHEDULEREWARD", "MAX1STEP30MAX3", "SCHEDULELENGTH"):
            os.environ[var] = "0"
        os.environ["EXPERIMENT_NAME"] = "qwen-schema-robust"  # rlla.py needs "qwen" in the name
        spec = importlib.util.spec_from_file_location("toolrl_rlla_reward", path)
        self.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)

    def score(self, completion: str, gold: str) -> tuple[float, float, float]:
        """-> (total, format, correctness). Silences rlla.py's verbose prints."""
        solution = f"<|im_start|>assistant\n{completion}<|im_end|>"
        with contextlib.redirect_stdout(io.StringIO()):
            total, fmt, corr, _ = self.mod.compute_score(solution, gold)
        return float(total), float(fmt), float(corr)


def _text(completion: Any) -> str:
    """TRL passes conversational completions as [{'role': 'assistant', 'content': ...}]."""
    if isinstance(completion, list):
        return "".join(m.get("content", "") for m in completion if isinstance(m, dict))
    return str(completion)


def make_reward_funcs(reward: ToolRLReward):
    """Two TRL reward functions whose sum is ToolRL's total reward, so both parts get logged."""
    cache: dict[tuple[str, str], tuple[float, float, float]] = {}

    def _get(c, g):
        key = (c, g)
        if key not in cache:
            if len(cache) > 50_000:
                cache.clear()
            cache[key] = reward.score(c, g)
        return cache[key]

    def toolrl_format(completions, ground_truth, **_):
        return [_get(_text(c), g)[1] for c, g in zip(completions, ground_truth)]

    def toolrl_correctness(completions, ground_truth, **_):
        return [_get(_text(c), g)[2] for c, g in zip(completions, ground_truth)]

    return [toolrl_format, toolrl_correctness]


# ---------------------------------------------------------------- data (no torch needed)

def split_records(records: list[dict], seed: int = 31415, test_frac: float = 0.02):
    recs = list(records)
    random.Random(seed).shuffle(recs)
    n_test = int(len(recs) * test_frac)
    return recs[:-n_test], recs[-n_test:]


MAX_PROMPT_CHARS = 6500  # ~1850 Qwen tokens; drops the longest ~1.5% of rlla_4k prompts


def build_rows(condition: str, epochs: int, seed: int, preset: str = "train", p: float | None = None,
               raw_path: Path = RAW_RL, max_chars: int = MAX_PROMPT_CHARS) -> tuple[list[dict], list[dict], dict]:
    """Rows for TRL: {prompt: [system, user], ground_truth: gold output}.

    ``epochs`` copies of the training split are concatenated, so one pass over the rows equals
    ``epochs`` epochs. For ``perturb``, every copy is perturbed independently (fresh schemas each
    epoch); clean copies are identical. Both conditions therefore see the same number of rows.
    """
    from .cli import perturb_records
    from .perturb import PRESETS
    from dataclasses import replace

    raw = json.loads(Path(raw_path).read_text(encoding="utf-8"))
    train, test = split_records(raw)
    # same items for both conditions: filter on the clean prompt, before perturbation
    n_before = len(train)
    train = [r for r in train if len(r["instruction"]) + len(r["input"]) <= max_chars]
    if condition == "clean":
        recs, stats = train * epochs, {"perturbed": 0}
        stats["dropped_long"] = n_before - len(train)
    elif condition == "perturb":
        cfg = PRESETS[preset]
        if p is not None:
            cfg = replace(cfg, p_any=p)
        recs, _, stats = perturb_records(train, cfg, seed, copies=epochs)
        stats["dropped_long"] = n_before - len(train)
    else:
        raise ValueError(condition)
    rng = random.Random(seed)
    order = list(range(len(recs)))
    # shuffle within each epoch block, so epoch boundaries are kept
    n = len(train)
    for e in range(epochs):
        block = order[e * n:(e + 1) * n]
        rng.shuffle(block)
        order[e * n:(e + 1) * n] = block

    def row(r):
        return {"prompt": [{"role": "system", "content": r["instruction"]},
                           {"role": "user", "content": r["input"]}],
                "ground_truth": r["output"]}

    return [row(recs[i]) for i in order], [row(r) for r in test], stats


def build_sft_rows(epochs: int, raw_path: Path = RAW_SFT) -> list[dict]:
    """Prompt/completion rows: TRL then computes the loss on the assistant output only
    (Qwen2.5's chat template has no generation tags, so assistant_only_loss would not work)."""
    raw = json.loads(Path(raw_path).read_text(encoding="utf-8"))
    rows = [{"prompt": [{"role": "system", "content": r["instruction"]},
                        {"role": "user", "content": r["input"]}],
             "completion": [{"role": "assistant", "content": r["output"]}]} for r in raw]
    return rows * epochs


# ---------------------------------------------------------------- training (torch / trl / peft)

def _time_limit_callback(hours: float):
    from transformers import TrainerCallback

    class TimeLimit(TrainerCallback):
        """Stop cleanly (and save) before Kaggle's 12 h limit."""

        def __init__(self):
            self.t0 = time.time()

        def on_step_end(self, args, state, control, **kw):
            if time.time() - self.t0 > hours * 3600:
                print(f"[time limit] {hours} h reached at step {state.global_step}; saving and stopping")
                control.should_save = True
                control.should_training_stop = True
            return control

    return TimeLimit()


def _lora(args):
    from peft import LoraConfig
    return LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])


def _disable_fp32_out_matmul() -> None:
    """TRL's chunked log-prob kernel calls torch.addmm(..., out_dtype=float32) on half inputs, which needs
    compute capability >= 8.0. Turning the flag off makes it upcast to fp32 first (same result, a bit slower)."""
    try:
        from trl.kernels import chunked_logprob
        chunked_logprob._MM_OUT_DTYPE = False
        print("[gpu] compute capability < 8.0: fp16 training, fp32-out matmul disabled")
    except ImportError:  # older TRL without this kernel
        pass


def _drop_long_prompts(rows: list[dict], model: str, max_tokens: int) -> tuple[list[dict], int]:
    """Safety net: vLLM fails on prompts longer than its context, and TRL no longer truncates."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    keep = [r for r in rows
            if len(tok.apply_chat_template(r["prompt"], add_generation_prompt=True, tokenize=True)) <= max_tokens]
    print(f"[data] {len(rows) - len(keep)} of {len(rows)} rows dropped (prompt > {max_tokens} tokens)")
    return keep, len(rows) - len(keep)


def _make_config(cls, **kwargs):
    """Build a TRL config from only the fields this TRL version has (its API changes often).

    Dropped settings are printed, so a silently ignored option is still visible in the log.
    """
    import dataclasses
    names = {f.name for f in dataclasses.fields(cls)}
    dropped = sorted(k for k in kwargs if k not in names)
    if dropped:
        print(f"[config] {cls.__name__} has no field(s) {dropped}; ignoring them")
    return cls(**{k: v for k, v in kwargs.items() if k in names})


def _last_checkpoint(out: Path) -> str | None:
    ckpts = sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    return str(ckpts[-1]) if ckpts else None


def train(args) -> Path:
    import torch
    from datasets import Dataset

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # torch.cuda.is_bf16_supported() is True on T4 (bf16 is emulated), but bf16 matmuls with fp32 output
    # fail there. Use the compute capability instead: bf16 only on Ampere (8.0) or newer.
    fp16 = torch.cuda.get_device_capability()[0] < 8
    if fp16:
        _disable_fp32_out_matmul()
    common = dict(output_dir=str(out), learning_rate=args.lr, per_device_train_batch_size=args.batch,
                  gradient_accumulation_steps=args.grad_accum, num_train_epochs=1, max_steps=args.max_steps,
                  logging_steps=1, save_steps=args.save_steps, save_total_limit=2, report_to="none",
                  gradient_checkpointing=True, fp16=fp16, bf16=not fp16, seed=args.seed,
                  lr_scheduler_type="constant_with_warmup", warmup_steps=5)

    if args.algo == "sft":
        from trl import SFTConfig, SFTTrainer
        ds = Dataset.from_list(build_sft_rows(args.epochs))
        cfg = _make_config(SFTConfig, **common, max_length=args.max_prompt + args.max_completion,
                           model_init_kwargs={"dtype": "float16" if fp16 else "bfloat16"},
                           completion_only_loss=True)
        trainer = SFTTrainer(model=args.model, args=cfg, train_dataset=ds, peft_config=_lora(args))
        stats = {}
    else:
        from trl import GRPOConfig, GRPOTrainer
        rows, test_rows, stats = build_rows(args.condition, args.epochs, args.seed, args.preset, args.p)
        rows, n_long = _drop_long_prompts(rows, args.model, args.max_prompt + 512)
        stats["dropped_too_many_tokens"] = n_long
        ds = Dataset.from_list(rows)
        # TRL >= 1.x has no max_prompt_length (prompts are not truncated); the vLLM context length
        # bounds prompt + completion instead. loss_type "dapo" (token-mean over the batch) matches
        # veRL's token-mean aggregation used by ToolRL; scale_rewards "group" is standard GRPO.
        cfg = _make_config(GRPOConfig, **common, beta=0.0, num_generations=args.num_generations,
                           model_init_kwargs={"dtype": "float16" if fp16 else "bfloat16"},
                           max_prompt_length=args.max_prompt, max_completion_length=args.max_completion,
                           temperature=1.0, loss_type="dapo", scale_rewards="group", log_completions=False,
                           use_vllm=args.use_vllm,
                           **({"vllm_mode": "colocate", "vllm_gpu_memory_utilization": args.vllm_mem,
                               "vllm_max_model_length": args.max_prompt + args.max_completion + 512}
                              if args.use_vllm else {}))
        trainer = GRPOTrainer(model=args.model, reward_funcs=make_reward_funcs(ToolRLReward()), args=cfg,
                              train_dataset=ds, peft_config=_lora(args))
        (out / "heldout_prompts.json").write_text(json.dumps(test_rows, ensure_ascii=False), encoding="utf-8")

    (out / "run_config.json").write_text(json.dumps({**vars(args), "data_stats": stats, "n_rows": len(ds)},
                                                    indent=2, default=str), encoding="utf-8")
    trainer.add_callback(_time_limit_callback(args.hours))
    trainer.train(resume_from_checkpoint=_last_checkpoint(out))
    trainer.save_model(str(out / "adapter"))
    return merge(args.model, out / "adapter", out / "merged")


def merge(base: str, adapter: Path, dest: Path) -> Path:
    """Merge LoRA into the base model and save fp16 weights + tokenizer for vLLM."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float16)
    model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    model.save_pretrained(str(dest), safe_serialization=True)
    AutoTokenizer.from_pretrained(base).save_pretrained(str(dest))
    print(f"[merged] {dest}")
    return dest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", choices=["grpo", "sft"], default="grpo")
    ap.add_argument("--condition", choices=["clean", "perturb"], default="clean")
    ap.add_argument("--preset", default="train", help="perturbation preset for --condition perturb")
    ap.add_argument("--p", type=float, default=None, help="override the preset's p_any (share perturbed)")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=2, help="passes over the 3920 training prompts")
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--hours", type=float, default=11.0, help="stop and save after this wall time")
    ap.add_argument("--lr", type=float, default=1e-5, help="ToolRL used 1e-6 for full fine-tuning; LoRA needs more")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--batch", type=int, default=2, help="completions per micro-step (T4: 2 fits in 15 GB)")
    ap.add_argument("--grad-accum", type=int, default=16, help="batch x grad-accum = 32 completions = 8 prompts x 4 rollouts per update")
    ap.add_argument("--num-generations", type=int, default=4, help="ToolRL: rollout.n=4")
    ap.add_argument("--max-prompt", type=int, default=2048)
    ap.add_argument("--max-completion", type=int, default=512)
    ap.add_argument("--use-vllm", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--vllm-mem", type=float, default=0.25, help="share of GPU memory for the colocated vLLM engine")
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--merge-only", action="store_true", help="only merge <out>/adapter into <out>/merged")
    args = ap.parse_args(argv)
    if args.merge_only:
        merge(args.model, Path(args.out) / "adapter", Path(args.out) / "merged")
        return
    train(args)


if __name__ == "__main__":
    main()
