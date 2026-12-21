"""Public reference-grounded function-calling TaskSpec plugin (`glaive-function-calling-v2`).

Supports deterministic Gate-1 exact-match verification of tool name and argument dictionary
with whitespace/case normalization for strings, numeric float/int tolerance (1e-4), and bool normalization.
"""
from __future__ import annotations

import ast
import json
import re
from typing import Any

from minfit_llm.task import TaskSample, TaskSpec, ValidationResult, extract_json_payload

COMPACT_SYSTEM_PROMPT = (
    "Select the single best tool and arguments for the user request. "
    'Output ONLY one compact JSON object: {"name":"<function_name>","arguments":{...}}'
)

_FC_TAG_RE = re.compile(r"<functioncall>\s*(\{[\s\S]*\})")
_USER_RE = re.compile(r"USER:\s*([\s\S]*?)(?=\nASSISTANT:|\Z)")
_ASST_RE = re.compile(r"ASSISTANT:\s*([\s\S]*?)(?=\n(?:USER:|FUNCTION RESPONSE:)|\Z)")


def parse_glaive_tool_schemas(system_text: str) -> list[dict[str, Any]]:
    """Extract all JSON function schema objects embedded in a Glaive `system` prompt."""
    decoder = json.JSONDecoder()
    schemas: list[dict[str, Any]] = []
    pos = 0
    n = len(system_text or "")
    while pos < n:
        brace = system_text.find("{", pos)
        if brace < 0:
            break
        try:
            obj, end_idx = decoder.raw_decode(system_text, brace)
        except json.JSONDecodeError:
            pos = brace + 1
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str) and obj["name"].strip():
            schemas.append(obj)
        pos = max(end_idx, brace + 1)
    return schemas


def _coerce_arguments(raw_args: Any) -> dict[str, Any] | None:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        s = raw_args.strip()
        if not s:
            return {}
        for loader in (json.loads, ast.literal_eval):
            try:
                parsed = loader(s)
                if isinstance(parsed, dict):
                    return parsed
            except (ValueError, SyntaxError, json.JSONDecodeError):
                continue
    return None


def parse_glaive_function_call(raw: str) -> dict[str, Any] | None:
    """Parse a Glaive `<functioncall> {...}` payload handling single/double quotes and dict args."""
    if not raw:
        return None
    m = _FC_TAG_RE.search(raw)
    candidate = m.group(1).strip() if m else raw.strip()
    # Trim trailing Glaive EOS token if present
    candidate = candidate.replace("<|endoftext|>", "").strip()

    obj: Any = None
    parsed_json, err = extract_json_payload(candidate)
    if not err and isinstance(parsed_json, dict):
        obj = parsed_json
    else:
        brace = candidate.find("{")
        if brace >= 0:
            sub = candidate[brace:]
            end = sub.rfind("}")
            if end >= 0:
                try:
                    obj = ast.literal_eval(sub[: end + 1])
                except (ValueError, SyntaxError):
                    obj = None
    if not isinstance(obj, dict):
        return None
    name = obj.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    args = _coerce_arguments(obj.get("arguments", {}))
    if args is None:
        return None
    return {"name": name.strip(), "arguments": args}


def extract_first_single_turn_call(chat_text: str) -> tuple[str, dict[str, Any]] | None:
    """Return `(user_prompt, normalized_call_dict)` if the chat starts with a single tool call."""
    if not chat_text:
        return None
    m_user = _USER_RE.search(chat_text)
    m_asst = _ASST_RE.search(chat_text)
    if not m_user or not m_asst:
        return None
    asst_txt = m_asst.group(1)
    if "<functioncall>" not in asst_txt:
        return None
    call = parse_glaive_function_call(asst_txt)
    if call is None:
        return None
    return m_user.group(1).strip(), call


def _values_match(pred: Any, gold: Any) -> bool:
    if isinstance(gold, bool) or isinstance(pred, bool):
        return isinstance(gold, bool) and isinstance(pred, bool) and pred == gold
    if isinstance(gold, (int, float)) and isinstance(pred, (int, float)):
        return abs(float(pred) - float(gold)) <= 1e-4
    if isinstance(gold, (int, float)) and isinstance(pred, str):
        try:
            return abs(float(pred.strip().replace(",", "")) - float(gold)) <= 1e-4
        except ValueError:
            return False
    if isinstance(gold, str) and isinstance(pred, (int, float)):
        try:
            return abs(float(pred) - float(gold.strip().replace(",", ""))) <= 1e-4
        except ValueError:
            return False
    if isinstance(gold, str) and isinstance(pred, str):
        return pred.strip().lower() == gold.strip().lower()
    if isinstance(gold, list) and isinstance(pred, list):
        return len(pred) == len(gold) and all(_values_match(p, g) for p, g in zip(pred, gold, strict=True))
    if isinstance(gold, dict) and isinstance(pred, dict):
        return set(pred.keys()) == set(gold.keys()) and all(_values_match(pred[k], gold[k]) for k in gold)
    return pred == gold


class ToolCallingTask(TaskSpec):
    """Deterministic Gate-1 exact-match verifier for JSON tool calls."""

    def validate_deterministic(self, reply: str, sample: TaskSample) -> ValidationResult:
        base = super().validate_deterministic(reply, sample)
        errors = list(base.errors)
        pred = parse_glaive_function_call(reply)
        if pred is None:
            if "invalid_tool_call_json" not in errors:
                errors.append("invalid_tool_call_json")
            return ValidationResult(ok=False, errors=errors, parsed_json=base.parsed_json)

        if sample.answer:
            gold = parse_glaive_function_call(sample.answer)
            if gold is not None:
                if pred["name"] != gold["name"]:
                    errors.append(f"wrong_tool:got={pred['name']},expected={gold['name']}")
                else:
                    p_args = pred["arguments"]
                    g_args = gold["arguments"]
                    missing = sorted(set(g_args) - set(p_args))
                    extra = sorted(set(p_args) - set(g_args))
                    if missing:
                        errors.append(f"missing_args:{','.join(missing)}")
                    if extra:
                        errors.append(f"extra_args:{','.join(extra)}")
                    for k in sorted(set(g_args) & set(p_args)):
                        if not _values_match(p_args[k], g_args[k]):
                            errors.append(f"wrong_arg_value:{k}")
        return ValidationResult(ok=len(errors) == 0, errors=errors, parsed_json=pred)
