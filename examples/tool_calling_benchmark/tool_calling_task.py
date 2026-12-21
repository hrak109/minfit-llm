"""Public reference-grounded function-calling TaskSpec plugin (`glaive-function-calling-v2`).

Supports deterministic Gate-1 exact-match verification of tool name and argument dictionary
with whitespace/case normalization for strings, numeric float/int tolerance (1e-4), and bool normalization.
"""
from __future__ import annotations

import ast
import json
import math
import re
from collections import Counter
from typing import Any

from minfit_llm.task import TaskSample, TaskSpec, ValidationResult, extract_json_payload

COMPACT_SYSTEM_PROMPT = (
    "Select the single best tool and arguments for the user request. "
    'Output ONLY one compact JSON object: {"name":"<function_name>","arguments":{...}}'
)

_FC_TAG_RE = re.compile(r"<functioncall>\s*(\{[\s\S]*\})")
_USER_RE = re.compile(r"USER:\s*([\s\S]*?)(?=\nASSISTANT:|\Z)")
_ASST_RE = re.compile(r"ASSISTANT:\s*([\s\S]*?)(?=\n(?:USER:|FUNCTION RESPONSE:)|\Z)")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOP_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for", "from", "get",
    "help", "how", "i", "in", "is", "it", "me", "my", "of", "on", "or", "please", "show",
    "tell", "the", "this", "to", "want", "what", "when", "where", "which", "with", "would",
    "you", "your",
})


def _tokenize_identifier(text: str) -> list[str]:
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", (text or "").replace("_", " "))
    return [tok for tok in _TOKEN_RE.findall(spaced.lower()) if len(tok) > 1 and tok not in _STOP_WORDS]


def _schema_doc_tokens(schema: dict[str, Any]) -> tuple[set[str], set[str]]:
    name_toks = set(_tokenize_identifier(str(schema.get("name") or "")))
    desc_parts = [str(schema.get("description") or "")]
    props = (schema.get("parameters") or {}).get("properties") or {}
    if isinstance(props, dict):
        for pname, pinfo in props.items():
            desc_parts.append(str(pname))
            if isinstance(pinfo, dict):
                desc_parts.append(str(pinfo.get("description") or ""))
    body_toks = set(_tokenize_identifier(" ".join(desc_parts)))
    return name_toks, body_toks


def retrieve_top_k_tools(
    user_prompt: str,
    catalog: dict[str, dict[str, Any]],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """0 ms deterministic IDF-weighted lexical retriever selecting the top-k candidate tool schemas."""
    if not catalog or top_k <= 0:
        return []
    q_toks = set(_tokenize_identifier(user_prompt))
    docs: list[tuple[str, dict[str, Any], set[str], set[str]]] = []
    df: Counter[str] = Counter()
    for name in sorted(catalog):
        sc = catalog[name]
        nt, bt = _schema_doc_tokens(sc)
        docs.append((name, sc, nt, bt))
        for tok in nt | bt:
            df[tok] += 1
    n_docs = len(docs)
    scored: list[tuple[float, str, dict[str, Any]]] = []
    for name, sc, nt, bt in docs:
        score = 0.0
        for tok in q_toks:
            idf = math.log((n_docs + 1.0) / (df.get(tok, 0) + 1.0)) + 1.0
            if tok in nt:
                score += 2.5 * idf
            elif tok in bt:
                score += 1.0 * idf
            elif any(tok in dt or dt in tok for dt in nt if len(dt) >= 4 and len(tok) >= 4):
                score += 1.2 * idf
        scored.append((score, name, sc))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [sc for _, _, sc in scored[:top_k]]


def _format_compact_schema_line(schema: dict[str, Any]) -> str:
    name = str(schema.get("name") or "").strip()
    props = (schema.get("parameters") or {}).get("properties") or {}
    req = set((schema.get("parameters") or {}).get("required") or [])
    arg_parts: list[str] = []
    if isinstance(props, dict):
        for pname, pinfo in props.items():
            ptype = str(pinfo.get("type") or "any") if isinstance(pinfo, dict) else "any"
            star = "*" if pname in req else ""
            arg_parts.append(f"{pname}{star}:{ptype}")
    desc = " ".join(str(schema.get("description") or "").split())
    if len(desc) > 80:
        desc = desc[:77].rstrip() + "..."
    sig = f"{name}({', '.join(arg_parts)})"
    return f"- {sig} — {desc}" if desc else f"- {sig}"


def format_hybrid_tool_system_prompt(
    user_prompt: str,
    catalog: dict[str, dict[str, Any]],
    top_k: int = 3,
) -> str:
    """Append compact top-k retrieved tool signatures beneath COMPACT_SYSTEM_PROMPT."""
    selected = retrieve_top_k_tools(user_prompt, catalog, top_k=top_k)
    if not selected:
        return COMPACT_SYSTEM_PROMPT
    lines = [_format_compact_schema_line(sc) for sc in selected]
    return f"{COMPACT_SYSTEM_PROMPT}\nTools:\n" + "\n".join(lines)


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
    """Deterministic Gate-1 exact-match & catalog-schema verifier for JSON tool calls."""

    def __init__(self, config):
        super().__init__(config)
        self._catalog: dict[str, dict[str, Any]] | None = None

    def _get_catalog(self) -> dict[str, dict[str, Any]]:
        if self._catalog is not None:
            return self._catalog
        self._catalog = {}
        ref_path = self.config.data.reference_knowledge_path
        if ref_path:
            from pathlib import Path

            from minfit_llm.config import expand_path

            p = Path(expand_path(ref_path))
            if p.exists() and p.suffix.lower() == ".json":
                try:
                    obj = json.loads(p.read_text(encoding="utf-8"))
                    if isinstance(obj, dict) and all(isinstance(v, dict) for v in obj.values()):
                        self._catalog = obj
                except Exception:
                    self._catalog = {}
        return self._catalog

    def validate_deterministic(self, reply: str, sample: TaskSample) -> ValidationResult:
        base = super().validate_deterministic(reply, sample)
        errors = list(base.errors)
        pred = parse_glaive_function_call(reply)
        if pred is None:
            if "invalid_tool_call_json" not in errors:
                errors.append("invalid_tool_call_json")
            return ValidationResult(ok=False, errors=errors, parsed_json=base.parsed_json)

        # Enforce catalog membership & required schema params even when sample.answer is None
        # (prevents Inquisitor from synthesizing off-catalog hallucinated tool calls!)
        catalog = self._get_catalog()
        if catalog:
            schema = catalog.get(pred["name"])
            if schema is None:
                errors.append(f"unknown_tool_outside_catalog:{pred['name']}")
            else:
                req_args = (schema.get("parameters") or {}).get("required") or []
                for req_k in req_args:
                    if req_k not in pred["arguments"]:
                        errors.append(f"missing_required_schema_arg:{req_k}")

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
