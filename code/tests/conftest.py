import contextlib
import importlib.util
import io
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

UPSTREAM = ROOT / "external" / "ToolRL"
RAW_RL = UPSTREAM / "dataset" / "rlla_4k_raw" / "rlla_rl.json"
RAW_SFT = UPSTREAM / "dataset" / "rlla_4k_raw" / "rlla_sft.json"
REWARD_FILE = UPSTREAM / "verl" / "utils" / "reward_score" / "rlla.py"


@pytest.fixture(scope="session")
def rl_data():
    if not RAW_RL.exists():
        pytest.skip("upstream ToolRL data not cloned into external/ToolRL")
    return json.loads(RAW_RL.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def sft_data():
    if not RAW_SFT.exists():
        pytest.skip("upstream ToolRL SFT data not found")
    return json.loads(RAW_SFT.read_text(encoding="utf-8"))


class UpstreamReward:
    """ToolRL's own reward (verl/utils/reward_score/rlla.py), loaded unmodified."""

    def __init__(self):
        spec = importlib.util.spec_from_file_location("toolrl_rlla_reward", REWARD_FILE)
        self.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)
        for var in ("REFINEDREWARD", "COARSEREWARD", "INTERMEDIATEREWARD", "CORRECTMAX1",
                    "WITHLENGTH", "SCHEDULEREWARD", "MAX1STEP30MAX3"):
            os.environ.pop(var, None)
        os.environ["EXPERIMENT_NAME"] = "qwen-test"

    def score(self, prediction: str, gold: str) -> tuple:
        """compute_score as veRL calls it, on a Qwen-formatted completion."""
        solution = f"<|im_start|>assistant\n{prediction}<|im_end|>"
        with contextlib.redirect_stdout(io.StringIO()):
            return self.mod.compute_score(solution, gold)


@pytest.fixture(scope="session")
def reward():
    if not REWARD_FILE.exists():
        pytest.skip("upstream reward file not found")
    return UpstreamReward()
