"""TaskSpec plugin for the open-source Enterprise Policy & Pricing Concierge benchmark."""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from examples.policy_concierge_benchmark.policy_kb import (  # noqa: E402
    POLICY_DB,
    compute_quote_option,
    lookup_policy_references,
    lookup_sku_references,
    match_policies_for_role,
    match_skus,
)
from minfit_llm.task import TaskSample, TaskSpec, ValidationResult  # noqa: E402

JSON_BLOCK_RE = re.compile(r"```json\s*([\s\S]*?)\s*```", re.IGNORECASE)
_ROLE_RE = re.compile(r"\bRole:\s*([a-z_]+)", re.IGNORECASE)
_TONE_RE = re.compile(r"\bTone:\s*([a-z_]+)", re.IGNORECASE)
_SEATS_RE = re.compile(
    r"\b(\d{1,4})[\s-]*(?:seats?|users?|licenses?|units?|appliances?|nodes?)\b",
    re.IGNORECASE,
)
_DAYS_RE = re.compile(
    r"\b(?:day\s*(\d{1,3})|(\d{1,3})[\s-]*days?\s*(?:ago|back|after|since|old|post-delivery|later))\b",
    re.IGNORECASE,
)
_MONTHS_RE = re.compile(r"\b(\d{1,3})[\s-]*(?:months?|mo)\b", re.IGNORECASE)
_UPTIME_RE = re.compile(r"\b(\d{2}\.\d+)\s*%", re.IGNORECASE)
_PREMATURE_CONFIRM_RE = re.compile(
    r"\b(?:i(?:'ve| have)\s+(?:already\s+)?(?:processed|issued|refunded|credited|escalated|created|charged|cancelled|canceled)|"
    r"refund\s+processed|credit\s+issued|ticket\s+created)\b",
    re.IGNORECASE,
)

JSON_ROLES = frozenset({"pricing_quote", "policy_action", "ticket_triage"})
ALL_ROLES = ("pricing_quote", "policy_action", "ticket_triage", "compliance_advisor")
ALL_TONES = ("executive_concise", "empathetic_support", "formal_legal", "technical_direct")


class QuoteEvent(BaseModel):
    type: Literal["quote_event"]
    sku: str = Field(..., min_length=1)
    seats: int = Field(..., ge=1, le=5000)
    billing: Literal["monthly", "annual", "one_time"]
    list_unit_usd: float = Field(..., gt=0)
    discount_pct: float = Field(..., ge=0, le=50)
    unit_price_usd: float = Field(..., gt=0)
    total_usd: float = Field(..., gt=0)

    @field_validator("seats", "list_unit_usd", "discount_pct", "unit_price_usd", "total_usd", mode="before")
    @classmethod
    def _reject_bool_numeric(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("boolean is not a valid numeric value")
        return v


class PolicyActionEvent(BaseModel):
    type: Literal["policy_action"]
    action: Literal["refund", "rma", "sla_credit", "upgrade", "escalate"]
    policy_code: str = Field(..., min_length=4)
    eligible: bool
    amount_usd: float = Field(..., ge=0)
    window_days: int = Field(..., ge=0)

    @field_validator("amount_usd", "window_days", mode="before")
    @classmethod
    def _reject_bool_numeric(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("boolean is not a valid numeric value")
        return v


class TicketEvent(BaseModel):
    type: Literal["ticket_event"]
    queue: Literal["billing", "security", "hardware", "enterprise_sla"]
    priority: Literal["p1", "p2", "p3", "p4"]
    sla_response_min: int = Field(..., ge=5, le=2880)
    summary: str = Field(..., min_length=4)

    @field_validator("sla_response_min", mode="before")
    @classmethod
    def _reject_bool_numeric(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("boolean is not a valid numeric value")
        return v


EVENT_MODELS: dict[str, type[BaseModel]] = {
    "quote_event": QuoteEvent,
    "policy_action": PolicyActionEvent,
    "ticket_event": TicketEvent,
}

ROLE_EVENT_TYPE = {
    "pricing_quote": "quote_event",
    "policy_action": "policy_action",
    "ticket_triage": "ticket_event",
}


def build_compact_system_prompt(role: str, tone: str, customer_name: str = "Customer") -> str:
    """Compact ~45-65 token prompt used by closed-book distilled students."""
    schemas = {
        "pricing_quote": (
            'Schema: {"type":"quote_event","sku","seats":int,"billing":"monthly|annual|one_time",'
            '"list_unit_usd":num,"discount_pct":num,"unit_price_usd":num,"total_usd":num}'
        ),
        "policy_action": (
            'Schema: {"type":"policy_action","action":"refund|rma|sla_credit|upgrade|escalate",'
            '"policy_code","eligible":bool,"amount_usd":num,"window_days":int}'
        ),
        "ticket_triage": (
            'Schema: {"type":"ticket_event","queue":"billing|security|hardware|enterprise_sla",'
            '"priority":"p1|p2|p3|p4","sla_response_min":int,"summary"}'
        ),
        "compliance_advisor": "No JSON.",
    }
    if role == "compliance_advisor":
        tail = "No JSON. Answer accurately in character and tone.\n"
    else:
        tail = (
            f"{schemas[role]}\n"
            "Propose draft details (never claim already processed/issued), then end with one compact single-line "
            "```json [...] ``` block.\n"
        )
    return f"Role: {role} | Tone: {tone}\n{tail}Customer: {customer_name}".strip()


def build_teacher_system_prompt(
    role: str,
    tone: str,
    customer_name: str = "Customer",
    grounded_ref: str = "",
) -> str:
    """Full high-guidance prompt for Open-Book teacher, baselines, and distillation."""
    tone_desc = {
        "executive_concise": "Executive Concise: 1-2 crisp, direct sentences focused on business impact.",
        "empathetic_support": "Empathetic Support: warm, reassuring 2-3 sentences acknowledging customer impact first.",
        "formal_legal": "Formal Legal: precise, contractual language citing policy codes explicitly.",
        "technical_direct": "Technical Direct: clear, structured engineering tone with exact parameters.",
    }.get(tone, "Clear professional tone.")

    role_guide = {
        "pricing_quote": (
            "Generate ONE structured NovaStack pricing quote JSON object inside a 1-element JSON array matching the user's "
            "exact requested SKU, seat/unit count, and billing cycle. Output: "
            '[{"type":"quote_event","sku":"<exact SKU name>","seats":<int>,"billing":"monthly|annual|one_time",'
            '"list_unit_usd":<num>,"discount_pct":<num>,"unit_price_usd":<num>,"total_usd":<num>}]. '
            "Combine annual and volume discounts multiplicatively: factor = (1 - annual_disc/100) * (1 - vol_disc/100), "
            "discount_pct = round((1 - factor) * 100, 1), unit_price_usd = round(list_unit_usd * factor, 2), "
            "total_usd = round(unit_price_usd * seats * (12 if billing=='annual' else 1), 2). Never claim payment was charged."
        ),
        "policy_action": (
            "Evaluate the customer's refund, warranty, RMA, or SLA credit request against NovaStack policies. "
            'Output one JSON array: [{"type":"policy_action","action":"refund|rma|sla_credit|upgrade|escalate",'
            '"policy_code":"POL-...","eligible":true|false,"amount_usd":<num>,"window_days":<int>}]. '
            "Convention for amount_usd: for eligible returns/refunds output the net refund after any restocking fee "
            "(e.g., 85% for opened hardware); for RMA/extended warranty output the fee; for SLA credits output the monthly credit; "
            "set amount_usd to 0.0 when eligible is false or no payment applies, and window_days to the policy window (0 if none). "
            "Never claim the refund/credit has already been processed or issued; ask the customer/agent to confirm."
        ),
        "ticket_triage": (
            "Classify the incoming support ticket into the exact queue, severity priority (p1-p4), and SLA response time in minutes. "
            'Output one JSON array: [{"type":"ticket_event","queue":"billing|security|hardware|enterprise_sla",'
            '"priority":"p1|p2|p3|p4","sla_response_min":<int>,"summary":"<concise summary>"}].'
        ),
        "compliance_advisor": (
            "Advise the customer accurately on NovaStack security, compliance certifications (SOC 2 Type II, ISO 27001, "
            "HIPAA BAA, GDPR SCC, FedRAMP Moderate), data residency, and tier eligibility. Respond in plain prose ONLY (NO JSON)."
        ),
    }[role]

    parts = [
        f"You are NovaStack's enterprise concierge assisting {customer_name}.",
        f"ROLE ({role}): {role_guide}",
        f"ACTIVE TONE ({tone}): {tone_desc}",
    ]
    if grounded_ref.strip():
        parts.append(grounded_ref.strip())
    if role in JSON_ROLES:
        parts.append(
            "FORMAT RULE: Write brief helpful prose, then end IMMEDIATELY with one compact single-line ```json [...] ``` array. "
            "Never claim the action is already executed/processed/issued. Never output <think> tags."
        )
    else:
        parts.append("FORMAT RULE: Plain prose only (no JSON, no code blocks). Never output <think> tags.")
    return "\n\n".join(parts)


def extract_json_block(text: str) -> tuple[str, list[dict[str, Any]] | None, str | None]:
    matches = list(JSON_BLOCK_RE.finditer(text or ""))
    if not matches:
        return (text or "").strip(), None, "missing_json_block"
    if len(matches) > 1:
        return "", None, "multiple_json_blocks"
    m = matches[0]
    if (text[m.end() :] or "").strip():
        return "", None, "trailing_text_after_json"
    prose = (text[: m.start()] or "").strip()
    try:
        parsed = json.loads(m.group(1).strip())
    except json.JSONDecodeError as exc:
        return prose, None, f"json_decode_error:{exc.msg}"
    if not isinstance(parsed, list) or not parsed:
        return prose, None, "json_not_nonempty_array"
    return prose, parsed, None


def _extract_role_tone(sample: TaskSample) -> tuple[str, str]:
    sys_txt = sample.system_prompt or ""
    meta = sample.metadata or {}
    mr = _ROLE_RE.search(sys_txt)
    mt = _TONE_RE.search(sys_txt)
    role = (mr.group(1) if mr else str(meta.get("role") or sample.category or "compliance_advisor")).strip().lower()
    tone = (mt.group(1) if mt else str(meta.get("tone") or "executive_concise")).strip().lower()
    return role, tone


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _safe_int(val: Any) -> int | None:
    f = _safe_float(val)
    if f is None or not f.is_integer():
        return None
    return int(f)


class PolicyConciergeTask(TaskSpec):
    """Enterprise pricing/policy/SLA concierge TaskSpec with Gate-1 math & Python KB verifier."""

    def get_reference_context(self, sample: TaskSample) -> str:
        role, _ = _extract_role_tone(sample)
        chunks: list[str] = []
        sku_ref = lookup_sku_references(sample.prompt)
        pol_ref = lookup_policy_references(sample.prompt, role=role)
        if role == "pricing_quote":
            if sku_ref:
                chunks.append(sku_ref)
        elif role in {"policy_action", "ticket_triage"}:
            if pol_ref:
                chunks.append(pol_ref)
            if sku_ref:
                chunks.append(sku_ref)
        else:
            if pol_ref:
                chunks.append(pol_ref)
            if sku_ref:
                chunks.append(sku_ref)
        return "\n\n".join(chunks)

    def build_semantic_rubric(self, sample: TaskSample) -> str:
        return (
            "Verify: Factual accuracy (pricing, discounts, eligibility, refund windows, SLA minutes/credits, "
            "and compliance tier eligibility match the NovaStack Reference Knowledge and User Prompt); "
            "Instruction following (role schema, no premature processed/issued claims, no JSON in "
            "compliance_advisor); Completeness; and Tone matching."
        )

    def validate_deterministic(self, reply: str, sample: TaskSample) -> ValidationResult:
        base = super().validate_deterministic(reply, sample)
        errors = list(base.errors)
        text = (reply or "").strip()
        if not text:
            return ValidationResult(ok=False, errors=errors or ["empty_response"])

        role, _ = _extract_role_tone(sample)
        if "<think>" in text.lower() or "</think>" in text.lower():
            errors.append("think_tag_leakage")

        if role == "compliance_advisor":
            if "```json" in text.lower() or '"type":' in text:
                errors.append("unexpected_json_in_compliance_advisor")
            return ValidationResult(ok=len(errors) == 0, errors=errors)

        prose, items, j_err = extract_json_block(text)
        if j_err:
            errors.append(j_err)
            return ValidationResult(ok=False, errors=errors)
        if not prose:
            errors.append("empty_prose_before_json")
        if _PREMATURE_CONFIRM_RE.search(prose):
            errors.append("premature_execution_claim")

        assert items is not None
        if role == "pricing_quote" and len(items) != 1:
            errors.append(f"expected_single_quote_object_got_{len(items)}")
        expected_type = ROLE_EVENT_TYPE.get(role)
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                errors.append(f"item_{idx}_not_object")
                continue
            itype = str(item.get("type") or "")
            if expected_type and itype != expected_type:
                errors.append(f"item_{idx}_wrong_type_{itype}_expected_{expected_type}")
                continue
            model_cls = EVENT_MODELS.get(itype)
            if model_cls is None:
                errors.append(f"item_{idx}_unsupported_type_{itype}")
                continue
            try:
                validated = model_cls.model_validate(item)
            except ValidationError as exc:
                errors.append(f"item_{idx}_schema_error:{exc.errors()[0]['msg']}")
                continue

            if isinstance(validated, QuoteEvent):
                seats = validated.seats
                billing = validated.billing
                list_u = validated.list_unit_usd
                disc = validated.discount_pct
                unit_p = validated.unit_price_usd
                actual_tot = validated.total_usd
                expected_unit = round(list_u * (1.0 - disc / 100.0), 2)
                if abs(unit_p - expected_unit) > max(1.0, 0.03 * expected_unit):
                    errors.append(f"item_{idx}_unit_price_mismatch")
                months = 12 if billing == "annual" else 1
                expected_tot = round(unit_p * seats * months, 2)
                if abs(actual_tot - expected_tot) > max(2.0, 0.03 * expected_tot):
                    errors.append(f"item_{idx}_total_arithmetic_mismatch")

        return ValidationResult(ok=len(errors) == 0, errors=errors, parsed_json=items)

    def verify_numeric_facts(self, reply: str, sample: TaskSample) -> tuple[bool, bool, str]:
        role, _ = _extract_role_tone(sample)
        if role not in JSON_ROLES:
            return False, True, ""
        _, items, j_err = extract_json_block(reply)
        if j_err or not items or not isinstance(items[0], dict):
            return False, True, ""
        tol_pct = float(self.config.validation.numeric_tolerance_pct) / 100.0
        item = items[0]

        if role == "pricing_quote":
            skus = match_skus(sample.prompt)
            if not skus:
                return False, True, ""
            sku = skus[0]
            m_seats = _SEATS_RE.search(sample.prompt)
            got_seats = _safe_int(item.get("seats"))
            seats = int(m_seats.group(1)) if m_seats else (got_seats if got_seats and got_seats > 0 else 1)
            ref_billing = "one_time" if sku.is_hardware else ("annual" if "annual" in sample.prompt.lower() else "monthly")
            ref = compute_quote_option(sku, seats, ref_billing)
            errs: list[str] = []
            if got_seats is None or got_seats != seats:
                errs.append(f"seats got={item.get('seats')!r} vs ref={seats}")
            if str(item.get("billing") or "") != ref_billing:
                errs.append(f"billing got={item.get('billing')!r} vs ref={ref_billing}")
            got_list = _safe_float(item.get("list_unit_usd"))
            if got_list is None or abs(got_list - ref["list_unit_usd"]) > max(1.0, tol_pct * ref["list_unit_usd"]):
                errs.append(f"list_unit_usd got={item.get('list_unit_usd')!r} vs ref={ref['list_unit_usd']}")
            got_disc = _safe_float(item.get("discount_pct"))
            if got_disc is None or abs(got_disc - ref["discount_pct"]) > max(1.5, tol_pct * max(ref["discount_pct"], 10.0)):
                errs.append(f"discount_pct got={item.get('discount_pct')!r} vs ref={ref['discount_pct']}")
            got_unit = _safe_float(item.get("unit_price_usd"))
            if got_unit is None or abs(got_unit - ref["unit_price_usd"]) > max(1.0, tol_pct * ref["unit_price_usd"]):
                errs.append(f"unit_price_usd got={item.get('unit_price_usd')!r} vs ref={ref['unit_price_usd']}")
            got_tot = _safe_float(item.get("total_usd"))
            if got_tot is None or abs(got_tot - ref["total_usd"]) > max(5.0, tol_pct * ref["total_usd"]):
                errs.append(f"total_usd got={item.get('total_usd')!r} vs ref={ref['total_usd']}")
            if errs:
                return True, False, f"{sku.name} ({seats}x {ref_billing}): " + "; ".join(errs)
            return True, True, f"Verified {sku.name} ({seats}x {ref_billing}) within ±{int(tol_pct * 100)}%"

        if role == "ticket_triage":
            pols = match_policies_for_role(sample.prompt, "ticket_triage")
            if not pols:
                return False, True, ""
            ref_pol = pols[0]
            expected_prio = ref_pol.code.split("-")[-1].lower()
            got_prio = str(item.get("priority") or "").strip().lower()
            got_min = _safe_int(item.get("sla_response_min"))
            errs: list[str] = []
            if got_prio != expected_prio:
                errs.append(f"priority got={got_prio} vs ref={expected_prio}")
            if got_min is None or got_min != int(ref_pol.sla_response_min or -1):
                errs.append(f"sla_response_min got={item.get('sla_response_min')!r} vs ref={ref_pol.sla_response_min}")
            if errs:
                return True, False, f"{ref_pol.code}: " + "; ".join(errs)
            return True, True, f"Verified {ref_pol.code} priority={expected_prio} SLA={ref_pol.sla_response_min}m"

        if role == "policy_action":
            pol_map = {p.code: p for p in POLICY_DB}
            matched_pols = match_policies_for_role(sample.prompt, "policy_action")
            ref_pol = matched_pols[0] if matched_pols else pol_map.get(str(item.get("policy_code") or "").upper())
            if ref_pol is None:
                return False, True, ""
            low = (sample.prompt or "").lower()
            errors: list[str] = []

            got_code = str(item.get("policy_code") or "").strip().upper()
            if got_code != ref_pol.code:
                errors.append(f"policy_code got={got_code} vs ref={ref_pol.code}")

            meta_elig = (sample.metadata or {}).get("expected_eligible")
            expected_elig: bool | None = bool(meta_elig) if isinstance(meta_elig, bool) else None
            if expected_elig is None:
                m_days = _DAYS_RE.search(sample.prompt)
                days = int(m_days.group(1) or m_days.group(2)) if m_days else None
                m_mo = _MONTHS_RE.search(sample.prompt)
                months = int(m_mo.group(1)) if m_mo else None
                m_up = _UPTIME_RE.search(sample.prompt)
                uptime = float(m_up.group(1)) if m_up else None
                if ref_pol.code == "POL-RET-HW" and days is not None:
                    expected_elig = days <= 30
                elif ref_pol.code == "POL-RET-SAAS" and days is not None:
                    expected_elig = days <= 14
                elif ref_pol.code == "POL-WRN-STD" and months is not None:
                    expected_elig = months <= 24
                elif ref_pol.code in {"POL-SLA-T1", "POL-SLA-T2", "POL-SLA-T3"} and uptime is not None:
                    expected_elig = uptime < 99.9
                elif ref_pol.code in {"POL-RMA-ADV", "POL-WRN-EXT"}:
                    expected_elig = True

            raw_elig = item.get("eligible")
            got_elig: bool | None = raw_elig if isinstance(raw_elig, bool) else None
            if expected_elig is not None and got_elig != expected_elig:
                errors.append(f"{ref_pol.code} eligible got={raw_elig!r} vs ref={expected_elig}")

            if ref_pol.window_days is not None:
                got_win = _safe_int(item.get("window_days"))
                if got_win is None or abs(got_win - ref_pol.window_days) > max(1, int(round(ref_pol.window_days * tol_pct))):
                    errors.append(f"{ref_pol.code} window_days got={item.get('window_days')!r} vs ref={ref_pol.window_days}")

            got_amt = _safe_float(item.get("amount_usd"))
            if got_amt is None:
                errors.append(f"{ref_pol.code} amount_usd got={item.get('amount_usd')!r} (non-numeric)")
            elif expected_elig is False:
                if got_amt > 0.01:
                    errors.append(f"{ref_pol.code} ineligible amount_usd got=${got_amt} vs ref=$0.00")
            elif expected_elig is True or got_amt > 0:
                ref_amt: float | None = None
                sku_hits = match_skus(sample.prompt)
                m_seats = _SEATS_RE.search(sample.prompt)
                seats = int(m_seats.group(1)) if m_seats else 1
                if ref_pol.code == "POL-RMA-ADV":
                    ref_amt = 75.0
                elif sku_hits:
                    sku = sku_hits[0]
                    if ref_pol.code == "POL-RET-HW":
                        mult = 0.85 if ("opened" in low and "unopened" not in low) else 1.0
                        ref_amt = round(sku.monthly_price_usd * mult * seats, 2)
                    elif ref_pol.code == "POL-RET-SAAS":
                        ref_amt = round(sku.monthly_price_usd * seats, 2)
                    elif ref_pol.code == "POL-WRN-EXT":
                        ref_amt = round(sku.monthly_price_usd * 0.12 * seats, 2)
                    elif ref_pol.code in {"POL-SLA-T1", "POL-SLA-T2", "POL-SLA-T3"} and ref_pol.credit_pct:
                        ref_amt = round(sku.monthly_price_usd * (ref_pol.credit_pct / 100.0) * seats, 2)
                if ref_amt is not None and abs(got_amt - ref_amt) > max(5.0, tol_pct * ref_amt):
                    errors.append(f"{ref_pol.code} amount_usd got=${got_amt} vs ref=${ref_amt}")

            if errors:
                return True, False, "; ".join(errors)
            return True, True, f"Verified {ref_pol.code} policy facts (eligible={got_elig})"

        return False, True, ""
