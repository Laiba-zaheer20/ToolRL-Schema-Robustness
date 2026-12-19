from pathlib import Path

import pytest

from schema_perturb import eval_apibank

DATA = Path(__file__).resolve().parents[1] / "data" / "apibank_p"


def test_build_items():
    if not (DATA / "clean").exists():
        pytest.skip("run python -m schema_perturb.adapters.apibank first")
    items = eval_apibank.build_items(DATA, "clean", limit=3)
    assert len(items) == 9
    assert items[0]["key"] == "Level1_0"
    assert items[0]["messages"][0]["role"] == "system"


def test_table():
    s = {"m": {"clean": {"overall_acc": 60.0}, "eval_heldout": {"overall_acc": 45.5}}}
    t = eval_apibank.table(s)
    assert "| m | 60.0 | 45.5 | 14.5 |" in t
