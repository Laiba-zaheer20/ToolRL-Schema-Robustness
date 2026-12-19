"""Perturbed examples stay internally consistent and keep the reward meaningful."""
import json
import random
import re

import pytest

from schema_perturb import PerturbConfig, build_tool_pool, example_rng, perturb_example
from schema_perturb.perturb import Mapping, _props
from schema_perturb.schema import extract_gold_calls, parse_tool_prompt

TOY = {
    "instruction": (
        "You are helpful.\n\n**Available Tools**\nIn your response, you can use the following tools:\n"
        '1. Name: get_weather_info\nDescription: Retrieves weather details for the specified city.\n'
        'Parameters: {"city": {"description": "City name", "type": "string"}, '
        '"date": {"description": "Date, e.g., 2024-01-01", "type": "string", "default": ""}}\n'
        '2. Name: search_news\nDescription: Search news. Use after get_weather_info.\n'
        'Parameters: {"query": {"description": "Search query", "type": "string"}}'
        "\n\n**Steps for Each Turn**\n..."
    ),
    "input": (
        "**Dialogue Records History**\n<user> weather in Paris? </user>\n\n"
        "<think> I will call get_weather_info. </think>\n<tool_call>\n"
        '{"name": "get_weather_info", "parameters": {"city": "Paris"}}\n</tool_call>\n'
        '<obs> [{"name": "get_weather_info", "results": {"temp": 20}}] </obs>\n\n'
        "<user> and news about it? </user>"
    ),
    "output": (
        "<think> Use search_news. </think>\n<tool_call>\n"
        '{"name": "search_news", "parameters": {"query": "Paris weather"}}\n'
        '{"name": "get_weather_info", "parameters": {"city": "Paris", "date": "2024-01-01"}}\n</tool_call>'
    ),
}

ALL_ON = PerturbConfig.preset("eval_seen", p_distractors=0.0)


def check_consistent(orig, res):
    new = res.example
    tp = parse_tool_prompt(new["instruction"]) if "Name: " in new["instruction"] else None
    gold_new = extract_gold_calls(new["output"])
    gold_old = extract_gold_calls(orig["output"])
    if gold_old is None:
        assert gold_new is None
        return
    # gold == mapping(old gold): same calls, renamed
    assert gold_new == res.mapping.remap_calls(gold_old)
    if tp is not None:
        by_name = {t.name: t for t in tp.tools}
        for call in gold_new:
            assert call["name"] in by_name, f"gold calls unknown tool {call['name']}"
            schema_keys = set(_props(by_name[call["name"]].parameters))
            old_call = gold_old[gold_new.index(call)]
            old_tp = parse_tool_prompt(orig["instruction"])
            old_keys = set(_props({t.name: t for t in old_tp.tools}[old_call["name"]].parameters))
            # keys that were valid before must still be valid after
            valid_before = set(old_call["parameters"]) & old_keys
            renamed = {res.mapping.params.get(old_call["name"], {}).get(k, k) for k in valid_before}
            assert renamed <= schema_keys
    # every old name is gone from all tool_call blocks
    for old, new_name in res.mapping.tools.items():
        for text in (new["output"], new.get("input", "")):
            for block in text.split("<tool_call>")[1:]:
                body = block.split("</tool_call>")[0]
                assert f'"name": {json.dumps(old, ensure_ascii=False)}' not in body


def test_toy_all_perturbations():
    for seed in range(50):
        res = perturb_example(TOY, ALL_ON, random.Random(seed))
        assert res.skipped is None
        check_consistent(TOY, res)
        if "tool_rename" in res.applied and "get_weather_info" in res.mapping.tools:
            new_name = res.mapping.tools["get_weather_info"]
            # history call, obs result and free-text mention are all renamed
            old = re.compile(r"(?<![\w])get_weather_info(?![\w])")
            assert not old.search(res.example["input"])
            assert new_name in res.example["input"]
            assert not old.search(res.example["instruction"])


def test_identity_when_p_zero():
    cfg = PerturbConfig.preset("train", p_any=0.0)
    res = perturb_example(TOY, cfg, random.Random(0))
    assert res.example == TOY and res.applied == []


def test_heldout_python_style():
    res = perturb_example(TOY, PerturbConfig.preset("eval_heldout", p_distractors=0.0), random.Random(1))
    assert "def " in res.example["instruction"]
    assert "style_python" in res.applied


@pytest.mark.parametrize("preset", ["train", "eval_seen", "eval_heldout"])
def test_real_data_consistency(rl_data, preset):
    cfg = PerturbConfig.preset(preset, p_any=1.0)
    pool = build_tool_pool(rl_data)
    skipped = 0
    for i, ex in enumerate(rl_data[:800]):
        res = perturb_example(ex, cfg, example_rng(0, i), pool)
        if res.skipped:
            skipped += 1
            assert res.example == ex
            continue
        if cfg.render_style == "native":
            check_consistent(ex, res)
        else:
            gold_old = extract_gold_calls(ex["output"])
            if gold_old is not None:
                assert extract_gold_calls(res.example["output"]) == res.mapping.remap_calls(gold_old)
    assert skipped <= 0.02 * 800


def test_deterministic(rl_data):
    cfg = PerturbConfig.preset("train")
    pool = build_tool_pool(rl_data)
    a = [perturb_example(ex, cfg, example_rng(7, i), pool).example for i, ex in enumerate(rl_data[:100])]
    b = [perturb_example(ex, cfg, example_rng(7, i), pool).example for i, ex in enumerate(rl_data[:100])]
    assert a == b


def test_sft_data_perturbs(sft_data):
    cfg = PerturbConfig.preset("train", p_any=1.0)
    ok = sum(perturb_example(ex, cfg, example_rng(0, i)).skipped is None
             for i, ex in enumerate(sft_data[:300]))
    assert ok >= 0.95 * min(300, len(sft_data))
