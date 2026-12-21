"""Unit tests for the public GSM8K benchmark TaskSpec example."""
from __future__ import annotations

import importlib.util
from pathlib import Path

from minfit_llm.config import ExperimentConfig
from minfit_llm.task import TaskSample

_TASK_FILE = Path(__file__).resolve().parents[1] / "examples" / "gsm8k_benchmark" / "gsm8k_task.py"
_SPEC = importlib.util.spec_from_file_location("gsm8k_task_test_mod", _TASK_FILE)
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)

GSM8KTask = _MOD.GSM8KTask
extract_gsm8k_answer = _MOD.extract_gsm8k_answer
normalize_number_token = _MOD.normalize_number_token


def test_gsm8k_number_normalization_and_extraction():
    assert normalize_number_token("$1,200.00") == "1200"
    assert normalize_number_token("42.0") == "42"
    assert normalize_number_token("-7.50") == "-7.5"
    assert normalize_number_token("no digits") is None
    assert extract_gsm8k_answer("Step 1: 3 * 6 = 18.\n#### 18") == "18"
    assert extract_gsm8k_answer("Total cost is $1,200.00.") == "1200"


def test_gsm8k_task_validate_deterministic():
    task = GSM8KTask(ExperimentConfig(name="gsm8k-test"))
    sample = TaskSample(prompt="What is 3 * 6?", answer="3 * 6 = 18\n#### 18", category="gsm8k")

    assert task.validate_deterministic("Let's multiply 3 by 6 to get 18.\n#### 18", sample).ok is True
    assert task.validate_deterministic("The total is 18.0.\n#### $18.00", sample).ok is True
    assert task.validate_deterministic("The answer is 18", sample).ok is True

    wrong = task.validate_deterministic("3 * 6 = 16\n#### 16", sample)
    assert wrong.ok is False
    assert "wrong_answer:got=16,expected=18" in wrong.errors

    missing = task.validate_deterministic("I am not sure how to solve this.", sample)
    assert missing.ok is False
    assert "missing_numeric_answer" in missing.errors

    neg_sample = TaskSample(prompt="5 - 12?", answer="5 - 12 = -7\n#### -7", category="gsm8k")
    assert task.validate_deterministic("Result:\n#### -7", neg_sample).ok is True
    assert task.validate_deterministic("Result:\n#### 7", neg_sample).ok is False
