"""Torch-free parts of the training script: data building and the reward wrapper."""
import re

import pytest

from schema_perturb import train_grpo as tg
from tests.conftest import RAW_RL, REWARD_FILE

pytestmark = pytest.mark.skipif(not (RAW_RL.exists() and REWARD_FILE.exists()),
                                reason="upstream ToolRL not cloned")


@pytest.fixture(scope="module")
def funcs():
    return tg.make_reward_funcs(tg.ToolRLReward())


def test_split_matches_size():
    train, test = tg.split_records(list(range(4000)))
    assert len(train) == 3920 and len(test) == 80
    assert not set(train) & set(test)


@pytest.mark.parametrize("condition", ["clean", "perturb"])
def test_rows_shape_and_epochs(condition):
    rows, test, stats = tg.build_rows(condition, epochs=2, seed=0)
    n_train = 3920 - stats["dropped_long"]
    assert 3800 < n_train < 3920 and len(rows) == 2 * n_train and len(test) == 80
    assert all(len(r["prompt"][0]["content"]) + len(r["prompt"][1]["content"]) < 9000 for r in rows)
    r = rows[0]
    assert [m["role"] for m in r["prompt"]] == ["system", "user"]
    assert isinstance(r["ground_truth"], str)
    if condition == "perturb":
        assert stats["applied"]["_perturbed_examples"] > 0.3 * len(rows)


def test_perturbed_copies_differ_between_epochs():
    rows, _, _ = tg.build_rows("perturb", epochs=2, seed=0)
    n = len(rows) // 2
    first = {r["ground_truth"] + r["prompt"][0]["content"] for r in rows[:n]}
    second = {r["ground_truth"] + r["prompt"][0]["content"] for r in rows[n:]}
    assert len(second - first) > 500  # fresh perturbations in epoch 2


def test_test_split_is_clean():
    _, test_c, _ = tg.build_rows("clean", 1, 0)
    _, test_p, _ = tg.build_rows("perturb", 1, 0)
    assert test_c == test_p


@pytest.mark.parametrize("condition", ["clean", "perturb"])
def test_gold_gets_max_reward(funcs, condition):
    """Reward consistency: the (remapped) gold output must score format 1 + correctness 3."""
    fmt, corr = funcs
    rows, _, _ = tg.build_rows(condition, 1, 0)
    sample = rows[:200]
    completions = [[{"role": "assistant", "content": r["ground_truth"]}] for r in sample]
    gts = [r["ground_truth"] for r in sample]
    f, c = fmt(completions, gts), corr(completions, gts)
    calls = [i for i, g in enumerate(gts) if "<tool_call>" in g]
    assert calls, "expected tool-call examples"
    assert all(f[i] == 1.0 for i in range(len(sample)))
    assert all(c[i] == 3.0 for i in calls)


def test_wrong_tool_name_is_penalised(funcs):
    _, corr = funcs
    rows, _, _ = tg.build_rows("clean", 1, 0)
    r = next(r for r in rows if '"name": "' in r["ground_truth"])
    bad = re.sub(r'"name": "[^"]+"', '"name": "totally_wrong_tool"', r["ground_truth"])
    assert corr([bad], [r["ground_truth"]])[0] < 3.0


def test_sft_rows():
    rows = tg.build_sft_rows(epochs=1)
    r = rows[0]
    assert len(rows) == 400 and [m["role"] for m in r["prompt"]] == ["system", "user"]
    assert r["completion"][0]["role"] == "assistant" and "<tool_call>" in "".join(x["completion"][0]["content"] for x in rows)


def test_make_config_drops_unknown_fields(capsys):
    import dataclasses

    @dataclasses.dataclass
    class Cfg:
        a: int = 0

    cfg = tg._make_config(Cfg, a=3, max_prompt_length=10)
    assert cfg.a == 3 and "max_prompt_length" in capsys.readouterr().out


def test_same_items_in_both_conditions():
    rc, _, sc = tg.build_rows("clean", 1, 0)
    rp, _, sp = tg.build_rows("perturb", 1, 0)
    assert len(rc) == len(rp) and sc["dropped_long"] == sp["dropped_long"]
