"""The core guarantee: perturbation does not change what the reward measures.

For any prediction P on the original example, the mapped prediction
mapping(P) on the perturbed example gets exactly the same ToolRL reward,
computed with the unmodified upstream reward code.
"""
import json
import random

from schema_perturb import PerturbConfig, build_tool_pool, example_rng, perturb_example
from schema_perturb.schema import extract_gold_calls


def render_prediction(calls, think="ok"):
    body = "\n".join(json.dumps(c, ensure_ascii=False) for c in calls)
    return f"<think> {think} </think>\n<tool_call>\n{body}\n</tool_call>"


def corrupt(calls, rng):
    """A plausible wrong prediction: drop/alter params, swap names, drop calls."""
    calls = json.loads(json.dumps(calls))
    kind = rng.choice(["value", "drop_param", "extra_param", "drop_call", "wrong_name", "none"])
    if kind == "drop_call" and len(calls) > 1:
        calls.pop(rng.randrange(len(calls)))
    elif kind == "wrong_name":
        calls[0]["name"] = calls[0]["name"] + "_x"
    else:
        c = rng.choice(calls)
        params = c.setdefault("parameters", {})
        if kind == "value" and params:
            k = rng.choice(list(params))
            params[k] = "WRONG"
        elif kind == "drop_param" and params:
            params.pop(rng.choice(list(params)))
        elif kind == "extra_param":
            params["unexpected"] = 1
    return calls


def test_gold_gets_max_reward_after_perturbation(rl_data, reward):
    cfg = PerturbConfig.preset("eval_seen")
    pool = build_tool_pool(rl_data)
    checked = 0
    for i, ex in enumerate(rl_data[:400]):
        res = perturb_example(ex, cfg, example_rng(1, i), pool)
        gold = extract_gold_calls(res.example["output"])
        if res.skipped or gold is None:
            continue
        total, fmt, correct, _ = reward.score(render_prediction(gold), res.example["output"])
        assert correct == 3.0, (i, res.applied)
        checked += 1
    assert checked > 200


def test_reward_invariant_under_mapping(rl_data, reward):
    cfg = PerturbConfig.preset("eval_seen")
    pool = build_tool_pool(rl_data)
    rng = random.Random(0)
    checked = 0
    for i, ex in enumerate(rl_data[:400]):
        res = perturb_example(ex, cfg, example_rng(2, i), pool)
        gold_old = extract_gold_calls(ex["output"])
        if res.skipped or gold_old is None or not res.applied:
            continue
        for _ in range(3):
            pred_old = corrupt(gold_old, rng)
            pred_new = res.mapping.remap_calls(pred_old)
            r_old = reward.score(render_prediction(pred_old), ex["output"])
            r_new = reward.score(render_prediction(pred_new), res.example["output"])
            assert r_old == r_new, (i, res.applied, pred_old, pred_new)
            checked += 1
    assert checked > 300


def test_unmapped_prediction_is_penalised(rl_data, reward):
    """Sanity check: copying the *old* names onto a renamed example loses reward,
    i.e. memorised names really are wrong after perturbation."""
    cfg = PerturbConfig.preset("only_tool_synonym")
    worse = total = 0
    for i, ex in enumerate(rl_data[:300]):
        res = perturb_example(ex, cfg, example_rng(3, i))
        gold_old = extract_gold_calls(ex["output"])
        if res.skipped or gold_old is None or not res.mapping.tools:
            continue
        r_mem = reward.score(render_prediction(gold_old), res.example["output"])[2]
        total += 1
        worse += r_mem < 3.0
    assert total > 100 and worse == total
