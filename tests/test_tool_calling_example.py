"""Unit tests for the public Glaive v2 function-calling benchmark TaskSpec."""
from __future__ import annotations

import importlib.util
from pathlib import Path

from minfit_llm.config import ExperimentConfig
from minfit_llm.task import TaskSample

_TASK_FILE = Path(__file__).resolve().parents[1] / "examples" / "tool_calling_benchmark" / "tool_calling_task.py"
_SPEC = importlib.util.spec_from_file_location("tool_calling_task_test_mod", _TASK_FILE)
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)

ToolCallingTask = _MOD.ToolCallingTask
extract_first_single_turn_call = _MOD.extract_first_single_turn_call
parse_glaive_function_call = _MOD.parse_glaive_function_call
parse_glaive_tool_schemas = _MOD.parse_glaive_tool_schemas


def test_parse_glaive_schemas_and_single_turn_call():
    sys_txt = (
        "SYSTEM: You have access to:\n"
        '{"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}\n'
        '{"name": "get_stock", "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}}}}'
    )
    schemas = parse_glaive_tool_schemas(sys_txt)
    assert [s["name"] for s in schemas] == ["get_weather", "get_stock"]

    chat = (
        "USER: What's the weather in Seattle?\n"
        "ASSISTANT: <functioncall> {\"name\": \"get_weather\", \"arguments\": '{\"city\": \"Seattle\"}'} <|endoftext|>\n"
        'FUNCTION RESPONSE: {"temp": 55}'
    )
    ext = extract_first_single_turn_call(chat)
    assert ext is not None
    q, call = ext
    assert q == "What's the weather in Seattle?"
    assert call == {"name": "get_weather", "arguments": {"city": "Seattle"}}

    # Single-quoted python-dict style fallback
    parsed_sq = parse_glaive_function_call("{'name': 'get_stock', 'arguments': {'ticker': 'AAPL'}}")
    assert parsed_sq == {"name": "get_stock", "arguments": {"ticker": "AAPL"}}


def test_tool_calling_validate_deterministic():
    task = ToolCallingTask(ExperimentConfig(name="tc-test"))
    sample = TaskSample(
        prompt="Convert 100 USD to EUR",
        answer='{"name":"convert_currency","arguments":{"amount":100,"from":"USD","to":"EUR"}}',
        category="convert_currency",
    )

    assert task.validate_deterministic('{"name":"convert_currency","arguments":{"amount":100.0,"from":"usd","to":"EUR"}}', sample).ok is True
    wrong_tool = task.validate_deterministic('{"name":"get_rate","arguments":{"amount":100,"from":"USD","to":"EUR"}}', sample)
    assert wrong_tool.ok is False and any("wrong_tool" in e for e in wrong_tool.errors)

    missing_arg = task.validate_deterministic('{"name":"convert_currency","arguments":{"amount":100,"from":"USD"}}', sample)
    assert missing_arg.ok is False and "missing_args:to" in missing_arg.errors

    wrong_val = task.validate_deterministic('{"name":"convert_currency","arguments":{"amount":50,"from":"USD","to":"EUR"}}', sample)
    assert wrong_val.ok is False and "wrong_arg_value:amount" in wrong_val.errors

    bad_json = task.validate_deterministic("Sorry, I can't call tools.", sample)
    assert bad_json.ok is False and "invalid_tool_call_json" in bad_json.errors
