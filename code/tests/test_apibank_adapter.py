import json
import random

import pytest

from conftest import UPSTREAM
from schema_perturb import PerturbConfig, parse_tool_prompt
from schema_perturb.adapters import apibank
from schema_perturb.perturb import Mapping

APIBANK = UPSTREAM / "benchmarks" / "API-Bank"


@pytest.fixture(scope="module")
def levels():
    if not apibank.level_file(APIBANK, "1").exists():
        pytest.skip("API-Bank data not found")
    return apibank.load_levels(APIBANK)


def test_all_prompts_roundtrip(levels):
    fails = 0
    for recs in levels.values():
        for r in recs:
            try:
                assert parse_tool_prompt(r["system"]).render() == r["system"]
            except Exception:
                fails += 1
    assert fails == 0


def test_clean_is_identical(levels):
    out, _ = apibank.perturb_levels(levels, None)
    for lv in levels:
        for a, b in zip(levels[lv], out[lv]):
            b = dict(b)
            b.pop("perturb")
            assert a == b


def test_gold_scores_one_and_answer_shape(levels):
    # Upstream data has a few items whose answer tool is not in the prompt's tool
    # list (6 in level 2). Those, and only those, are left unperturbed.
    invalid = {lv: sum(apibank._answers(r)[0]["name"] not in
                       {t.name for t in parse_tool_prompt(r["system"]).tools} for r in recs)
               for lv, recs in levels.items()}
    for preset in ("eval_seen", "eval_heldout", "only_tool_opaque", "only_distractors"):
        out, stats = apibank.perturb_levels(levels, PerturbConfig.preset(preset), seed=0)
        for lv in levels:
            assert sum(stats[f"level{lv}"]["skipped"].values()) == invalid[lv]
            for orig, new in zip(levels[lv], out[lv]):
                assert type(orig["answer"]) is type(new["answer"])
                assert apibank.score_record(apibank._answers(new), new["answer"]) == 1
                if new["perturb"]["skipped"]:
                    continue
                ans = apibank._answers(new)[0]
                if preset != "eval_heldout":  # python-style prompt is not re-parseable
                    names = {t.name for t in parse_tool_prompt(new["system"]).tools}
                    assert ans["name"] in names


def test_memorised_answer_fails_after_rename(levels):
    out, _ = apibank.perturb_levels(levels, PerturbConfig.preset("only_tool_synonym"), seed=0)
    n = 0
    for lv in levels:
        for orig, new in zip(levels[lv], out[lv]):
            if new["perturb"]["skipped"] or not new["perturb"]["mapping"].get("tools"):
                continue
            n += 1
            assert apibank.score_record(apibank._answers(orig), new["answer"]) == 0
    assert n > 400


def test_score_invariant_under_mapping(levels):
    out, _ = apibank.perturb_levels(levels, PerturbConfig.preset("eval_seen"), seed=1)
    rng = random.Random(0)
    for lv in levels:
        for orig, new in zip(levels[lv], out[lv]):
            m = new["perturb"]["mapping"]
            mapping = Mapping(tools=m.get("tools", {}), params=m.get("params", {}))
            gold = apibank._answers(orig)[0]
            for pred in (gold, {**gold, "parameters": {}},
                         {**gold, "parameters": {**gold["parameters"], "x": rng.random()}}):
                assert (apibank.score_record([mapping.remap_call(pred)], new["answer"])
                        == apibank.score_record([pred], orig["answer"]))


def test_scoring_mirrors_upstream():
    ans = [{"name": "A", "parameters": {"x": 1}}]
    out = '<think> t </think>\n<tool_call>\n{"name": "A", "parameters": {"x": 1}}\nnot json\n</tool_call>'
    calls = apibank.extract_tool_calls(out)
    assert calls == [{"name": "A", "parameters": {"x": 1}}]
    assert apibank.score_record(calls, ans) == 1
    assert apibank.score_record([{"name": "A", "parameters": {"x": 2}}], ans) == 0
    assert apibank.summarize({"1": [1, 0], "2": [1], "3": []})["overall_acc"] == 66.67
