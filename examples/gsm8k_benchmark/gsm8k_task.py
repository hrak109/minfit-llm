"""Public GSM8K math-reasoning TaskSpec plugin for minfit-llm.

Provides deterministic exact numeric grading (`#### <number>` or final numeric expression
fallback) with normalization for commas, dollar signs, whitespace, and trailing `.0`.
"""
from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

from minfit_llm.task import TaskSample, TaskSpec, ValidationResult

SYSTEM_PROMPT = (
    "You are a concise math tutor. Solve the grade-school math problem step by step, "
    "then output the final numeric answer on the last line formatted exactly as: #### <number>"
)

_HASH_ANS_RE = re.compile(r"####\s*([^\n]+)")
_NUMBER_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?|-?\d+(?:\.\d+)?")


def normalize_number_token(raw: str | None) -> str | None:
    """Normalize a numeric string (e.g. '$1,200.00' -> '1200', '-7.50' -> '-7.5')."""
    if not raw:
        return None
    cleaned = raw.strip().replace("$", "").replace("€", "").replace("£", "").replace("%", "").strip()
    matches = _NUMBER_RE.findall(cleaned)
    if not matches:
        return None
    token = matches[-1].replace(",", "")
    try:
        dec = Decimal(token)
    except InvalidOperation:
        return None
    if dec == dec.to_integral_value():
        return str(int(dec))
    return format(dec.normalize(), "f")


def extract_gsm8k_answer(text: str | None) -> str | None:
    """Extract normalized final answer from `#### <num>`, falling back to the last number."""
    if not text:
        return None
    hash_matches = _HASH_ANS_RE.findall(text)
    if hash_matches:
        parsed = normalize_number_token(hash_matches[-1])
        if parsed is not None:
            return parsed
    return normalize_number_token(text)


class GSM8KTask(TaskSpec):
    """Deterministic Gate-1 exact-match numeric grader for GSM8K."""

    def validate_deterministic(self, reply: str, sample: TaskSample) -> ValidationResult:
        base = super().validate_deterministic(reply, sample)
        errors = list(base.errors)
        if sample.answer is not None:
            gold = extract_gsm8k_answer(sample.answer)
            pred = extract_gsm8k_answer(reply)
            if pred is None:
                errors.append("missing_numeric_answer")
            elif gold is not None and pred != gold:
                errors.append(f"wrong_answer:got={pred},expected={gold}")
        return ValidationResult(ok=len(errors) == 0, errors=errors, parsed_json=base.parsed_json)
