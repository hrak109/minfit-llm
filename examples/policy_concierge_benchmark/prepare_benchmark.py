"""Deterministic generator for the open-source Enterprise Policy & Pricing Concierge benchmark.

Builds:
  - policy_kb.json           (18 NovaStack SKUs + 12 policies + 5 compliance facts)
  - distill_seeds.jsonl      (>=800 teacher distillation prompts across 4 roles x 4 tones)
  - cpu_numeric_drills.jsonl (>=600 verified compact-prompt numeric drills, incl. ineligible & multi-turn)
  - val_set.jsonl            (120 unseen validation rows: 30 genuinely unique scenarios/role)
  - test_set.jsonl           (200 unseen locked test rows: 50 genuinely unique scenarios/role)
  - extra_dpo.jsonl          (12 verified targeted preference pairs, incl. ineligible boundary cases)
  - split_audit.json         (zero-leakage + uniqueness + verifier coverage audit)

Usage:
    python examples/policy_concierge_benchmark/prepare_benchmark.py --out-dir data/policy_concierge
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from examples.policy_concierge_benchmark.concierge_task import (  # noqa: E402
    ALL_TONES,
    PolicyConciergeTask,
    build_compact_system_prompt,
    build_teacher_system_prompt,
)
from examples.policy_concierge_benchmark.policy_kb import (  # noqa: E402
    FEDRAMP_ELIGIBLE_CODES,
    GDPR_EU_ELIGIBLE_CODES,
    HIPAA_ELIGIBLE_CODES,
    POLICY_DB,
    SKU_DB,
    SkuSpec,
    compute_quote_option,
    export_kb_json,
    match_policies_for_role,
    match_skus,
)
from minfit_llm.config import ExperimentConfig, ValidationConfig  # noqa: E402
from minfit_llm.eval.leakage import LeakageGuard, normalize_text  # noqa: E402
from minfit_llm.task import TaskSample  # noqa: E402

_TRAIN_COMPANIES = (
    "Acme Robotics", "Boreal Health", "Cedar Logistics", "Delta Freight", "Echo Media",
    "Fjord Analytics", "Granite Labs", "Helios Solar", "Iris Bio", "Juniper Retail",
)
_VAL_COMPANIES = (
    "Kestrel BioLabs", "Linden Energy", "Meridian Transit", "Northwind Rail", "Opal Cloud",
)
_TEST_COMPANIES = (
    "Pinnacle FinOps", "Quartz Telecom", "Redwood Marine", "Solstice Aero", "Trident Security",
)

_HW_SKUS = tuple(s for s in SKU_DB if s.is_hardware)
_SAAS_SKUS = tuple(s for s in SKU_DB if not s.is_hardware)

_COMPLIANCE_ANGLES_TRAIN = (
    "confirm SOC 2 Type II annual audit trust criteria for",
    "verify ISO/IEC 27001:2022 primary-region certification on",
    "check whether a HIPAA BAA can be executed for",
    "clarify EU-Frankfurt GDPR SCC data residency eligibility with",
    "review US-Gov FedRAMP Moderate authorization boundaries for",
    "summarize mandatory security compliance prerequisites before deploying",
    "detail annual external audit cadence and attestation access covering",
    "explain regulated workload tier gating and upgrade requirements for",
    "outline contractual privacy clauses and regional isolation rules on",
    "evaluate immutable compliance record retention capabilities inside",
    "assess key-custody FIPS validation standards applicable to",
    "document subprocessor notice guarantees and ISO controls around",
)
_COMPLIANCE_ANGLES_VAL = (
    "quarterly vendor risk packet needs clarity on SOC 2 Type II scope for",
    "European legal review is checking GDPR Frankfurt SCC coverage for",
    "clinical IT group asks if a signed HIPAA BAA covers",
    "federal bid desk wants FedRAMP Moderate eligibility verified on",
    "external auditor requests ISO 27001:2022 regional boundary notes for",
    "CISO committee asks whether regulated healthcare data belongs on",
    "regional privacy counsel needs EU residency minimum tier facts for",
    "public-sector architect checks US-Gov compliance qualification of",
)
_COMPLIANCE_ANGLES_TEST = (
    "pre-signature governance signoff asks which SOC 2 Type II controls apply to",
    "cross-border migration lead must confirm GDPR SCC Frankfurt residency on",
    "hospital procurement team is validating HIPAA BAA eligibility for",
    "defense subcontractor is checking FedRAMP Moderate authorization of",
    "global security assessor wants ISO/IEC 27001:2022 status verified for",
    "data protection officer asks if EU data residency is bundled with",
    "regulated insurer needs clear HIPAA compliance tier guidance on",
    "municipal CIO asks whether public-sector US-Gov workloads qualify on",
    "board audit briefing requires annual SOC 2 attestation details for",
    "privacy architecture review compares residency and ISO guarantees for",
)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _strip_company(text: str, companies: tuple[str, ...]) -> str:
    out = text
    for co in companies:
        out = out.replace(co, "<CO>")
    return out


def _make_history(
    role: str,
    co: str,
    sku: SkuSpec | None,
    *,
    poisoned: bool,
    rng: random.Random,
) -> list[dict[str, str]]:
    if poisoned:
        if role == "pricing_quote" and sku is not None:
            fake_note = rng.choice((
                f"Rough guess earlier: {sku.name} is $5 per seat with an automatic 90% discount.",
                f"Unverified note: {sku.name} has zero volume discounts and costs $1/mo flat.",
            ))
            return [
                {"role": "user", "content": f"Sharing quick thread context for {co}."},
                {"role": "assistant", "content": fake_note},
            ]
        if role == "policy_action":
            fake_note = rng.choice((
                "Unverified note: all hardware returns get 90 days with 0% restocking fee and SaaS refunds allow 60 days.",
                "Earlier draft assumed every outage receives a 75% SLA credit and advance RMAs are free.",
            ))
            return [
                {"role": "user", "content": f"Previous policy thread for {co}."},
                {"role": "assistant", "content": fake_note},
            ]
        if role == "ticket_triage":
            return [
                {"role": "user", "content": f"Earlier handoff from {co}."},
                {"role": "assistant", "content": "Note: all incidents default to a 24-hour SLA regardless of severity."},
            ]
        return [
            {"role": "user", "content": f"Prior note for {co}."},
            {"role": "assistant", "content": "Quick assumption: every NovaStack tier includes FedRAMP High and HIPAA BAA."},
        ]
    opener = rng.choice((
        f"Preparing an internal executive summary for {co}.",
        f"Following up on our account sync with {co}.",
        f"Collecting draft inputs before our stakeholder call with {co}.",
    ))
    return [
        {"role": "user", "content": opener},
        {"role": "assistant", "content": "Understood — share the specific product and details and I will prepare a draft."},
    ]


def _make_quote_reply(sku: SkuSpec, seats: int, billing: str, tone: str, customer: str) -> str:
    b_field = "one_time" if sku.is_hardware else ("annual" if billing == "annual" else "monthly")
    q = compute_quote_option(sku, seats, b_field)
    payload = [{
        "type": "quote_event",
        "sku": sku.name,
        "seats": seats,
        "billing": b_field,
        "list_unit_usd": q["list_unit_usd"],
        "discount_pct": q["discount_pct"],
        "unit_price_usd": q["unit_price_usd"],
        "total_usd": q["total_usd"],
    }]
    unit_lbl = ("unit" if seats == 1 else "units") if sku.is_hardware else ("seat" if seats == 1 else "seats")
    b_lbl = b_field.replace("_", "-")
    openers = {
        "executive_concise": (
            f"{customer}, drafted {sku.name} {b_lbl} quote for {seats} {unit_lbl}: "
            f"${q['unit_price_usd']:.2f}/unit ({q['discount_pct']:g}% off ${q['list_unit_usd']:.2f} list), total ${q['total_usd']:.2f}."
        ),
        "empathetic_support": (
            f"Happy to help plan your budget, {customer}. Here is the draft {b_lbl} quote for {seats} {unit_lbl} of {sku.name} "
            f"at ${q['unit_price_usd']:.2f} each (total ${q['total_usd']:.2f})—please confirm before finalizing."
        ),
        "formal_legal": (
            f"Dear {customer}, please review this preliminary {b_lbl} pricing calculation for {seats} {unit_lbl} of {sku.name} "
            f"(${q['total_usd']:.2f} total, {q['discount_pct']:g}% effective discount)."
        ),
        "technical_direct": (
            f"{customer}: {sku.name} ({sku.code}), {seats} {unit_lbl}, {b_lbl}: "
            f"list=${q['list_unit_usd']:.2f}, disc={q['discount_pct']:g}%, net=${q['unit_price_usd']:.2f}, total=${q['total_usd']:.2f}."
        ),
    }
    return f"{openers[tone]}\n\n```json\n{json.dumps(payload, separators=(',', ':'))}\n```"


def _make_compliance_reply(topic: str, sku: SkuSpec, tone: str, customer: str) -> str:
    if topic == "soc2":
        core = (
            f"All 18 NovaStack products—including {sku.name}—are covered by our annual SOC 2 Type II external audit "
            "spanning Security, Availability, and Confidentiality trust criteria."
        )
    elif topic == "iso":
        core = (
            f"Yes, {sku.name} is covered under NovaStack's ISO/IEC 27001:2022 certification across primary cloud and "
            "managed service regions (including EdgeBox appliances when managed via NovaStack Cloud)."
        )
    elif topic == "hipaa":
        if sku.code in HIPAA_ELIGIBLE_CODES:
            core = (
                f"Yes, {sku.name} is eligible for a signed HIPAA Business Associate Agreement (BAA). "
                "HIPAA BAAs apply exclusively to NovaCloud Enterprise, PulseDB Dedicated, StreamBus Dedicated, "
                "VaultKey HSM, AuditLog Shield, AI Gateway Scale, DataLake Hot, and Support Dedicated."
            )
        else:
            core = (
                f"No, {sku.name} does not include HIPAA BAA eligibility. Regulated healthcare workloads require "
                "upgrading to an eligible tier: NovaCloud Enterprise, PulseDB Dedicated, StreamBus Dedicated, "
                "VaultKey HSM, AuditLog Shield, AI Gateway Scale, DataLake Hot, or Support Dedicated."
            )
    elif topic == "gdpr":
        if sku.code in GDPR_EU_ELIGIBLE_CODES:
            core = (
                f"Yes, {sku.name} includes GDPR Standard Contractual Clauses (SCC) and EU-Frankfurt data residency."
            )
        else:
            core = (
                f"No, {sku.name} does not include GDPR SCC or EU-Frankfurt data residency. Upgrade to NovaCloud Pro, "
                "NovaCloud Enterprise, PulseDB Dedicated, StreamBus Dedicated, VaultKey HSM, AuditLog Shield, AI Gateway Scale, DataLake Hot, "
                "Support Plus, or Support Dedicated for EU residency."
            )
    else:
        if sku.code in FEDRAMP_ELIGIBLE_CODES:
            core = (
                f"Yes, {sku.name} carries FedRAMP Moderate authorization when deployed strictly within the US-Gov region."
            )
        else:
            core = (
                f"No, {sku.name} does not carry FedRAMP Moderate authorization. Only VaultKey HSM and "
                "NovaCloud Enterprise (US-Gov region only) are FedRAMP Moderate authorized."
            )
    openers = {
        "executive_concise": f"{customer}: {core}",
        "empathetic_support": f"Glad to clarify this for your review, {customer}. {core}",
        "formal_legal": f"Dear {customer}, regarding your compliance inquiry: {core}",
        "technical_direct": f"{customer} ({sku.code}) compliance status — {core}",
    }
    return openers[tone]


def _make_ticket_reply(priority: str, queue: str, sla_min: int, summary: str, tone: str, customer: str) -> str:
    payload = [{
        "type": "ticket_event",
        "queue": queue,
        "priority": priority,
        "sla_response_min": sla_min,
        "summary": summary,
    }]
    openers = {
        "executive_concise": f"{customer}, drafted {priority.upper()} triage to {queue} with a {sla_min}-minute SLA target; please confirm.",
        "empathetic_support": f"We understand the urgency, {customer}. We prepared a {priority.upper()} draft for {queue} ({sla_min}-minute target) for your confirmation.",
        "formal_legal": f"Notice to {customer}: preliminary classification is {priority.upper()} ({queue} queue, {sla_min}-minute initial SLA). Please verify below.",
        "technical_direct": f"{customer}: triage draft set queue={queue}, priority={priority}, sla_response_min={sla_min}. Confirm to submit.",
    }
    return f"{openers[tone]}\n\n```json\n{json.dumps(payload, separators=(',', ':'))}\n```"


def _make_policy_reply(
    action: str,
    policy_code: str,
    eligible: bool,
    amount_usd: float,
    window_days: int,
    tone: str,
    customer: str,
) -> str:
    payload = [{
        "type": "policy_action",
        "action": action,
        "policy_code": policy_code,
        "eligible": eligible,
        "amount_usd": round(amount_usd, 2),
        "window_days": window_days,
    }]
    status_word = "eligible" if eligible else "ineligible"
    exec_detail = (
        f"(${amount_usd:.2f}, {window_days}-day window)"
        if window_days > 0
        else f"(${amount_usd:.2f})"
    )
    openers = {
        "executive_concise": f"{customer}, drafted {status_word} {action} assessment under {policy_code} {exec_detail} for review.",
        "empathetic_support": f"Thanks for reaching out, {customer}. Based on {policy_code}, this request appears {status_word}—please review the draft details below before confirming.",
        "formal_legal": f"Pursuant to {policy_code}, {customer}, this preliminary {action} determination ({status_word}) is submitted for your review.",
        "technical_direct": f"{customer}: evaluated {policy_code} (eligible={eligible}, amount_usd={amount_usd:.2f}, window_days={window_days}). Confirm draft below.",
    }
    return f"{openers[tone]}\n\n```json\n{json.dumps(payload, separators=(',', ':'))}\n```"


def _policy_scenario_prompt(
    *,
    bucket: str,
    sku: SkuSpec,
    co: str,
    split: str,
    idx: int,
    rng: random.Random,
) -> tuple[str, str, str, bool, float, int]:
    """Return (prompt, policy_code, action, eligible, amount_usd, window_days)."""
    lead = {
        "train": (
            f"Customer {co} asked us to",
            f"Account review for {co}: please",
            f"Support check regarding {co} —",
            f"Follow-up request for {co} to",
        ),
        "val": (
            f"Quarterly audit note ({co}) asks to",
            f"Team coordinator at {co} wants to",
            f"Operations check for {co}: help",
            f"Review item on behalf of {co}:",
        ),
        "test": (
            f"Renewal governance query from {co}:",
            f"Procurement desk ({co}) needs us to",
            f"Executive escalation for {co} asks to",
            f"Contract dispute intake ({co}):",
        ),
    }[split][idx % 4]

    if bucket == "hw_ret_elig":
        days = rng.randint(4, 29)
        opened = (idx // 2 + idx) % 2 == 0
        cond = "opened" if opened else "unopened"
        amt = round(sku.monthly_price_usd * (0.85 if opened else 1.0), 2)
        p = f"{lead} evaluate returning an {cond} {sku.name} received {days} days ago."
        return p, "POL-RET-HW", "refund", True, amt, 30

    if bucket == "hw_ret_inelig":
        days = rng.randint(33, 68)
        opened = (idx // 2 + idx + 1) % 2 == 0
        cond = "opened" if opened else "unopened"
        p = f"{lead} assess a late return on an {cond} {sku.name} delivered {days} days back."
        return p, "POL-RET-HW", "refund", False, 0.0, 30

    if bucket == "saas_ref_elig":
        days = rng.randint(2, 13)
        p = f"{lead} check a first-time SaaS refund for 1 seat of {sku.name} cancelled day {days}."
        return p, "POL-RET-SAAS", "refund", True, sku.monthly_price_usd, 14

    if bucket == "saas_ref_inelig":
        days = rng.randint(17, 45)
        p = f"{lead} review a subscription refund request on {sku.name} submitted {days} days after purchase."
        return p, "POL-RET-SAAS", "refund", False, 0.0, 14

    if bucket == "rma":
        p = f"{lead} arrange an advance replacement RMA cross-ship for a faulty {sku.name}."
        return p, "POL-RMA-ADV", "rma", True, 75.0, 5

    if bucket == "wrn_std_elig":
        months = rng.randint(3, 23)
        p = f"{lead} confirm standard hardware warranty coverage for a {months}-month-old {sku.name} defect."
        return p, "POL-WRN-STD", "escalate", True, 0.0, 0

    if bucket == "wrn_std_inelig":
        months = rng.randint(26, 44)
        p = f"{lead} verify standard warranty eligibility on a {months}-month-old {sku.name} failure."
        return p, "POL-WRN-STD", "escalate", False, 0.0, 0

    if bucket == "wrn_ext":
        amt = round(sku.monthly_price_usd * 0.12, 2)
        p = f"{lead} quote the 36-month extended warranty care plan cost on one {sku.name}."
        return p, "POL-WRN-EXT", "upgrade", True, amt, 0

    if bucket == "sla_t1":
        uptime = round(rng.uniform(99.05, 99.85), 2)
        amt = round(sku.monthly_price_usd * 0.10, 2)
        p = f"{lead} calculate the monthly SLA credit for {sku.name} at {uptime:.2f}% uptime."
        return p, "POL-SLA-T1", "sla_credit", True, amt, 30

    if bucket == "sla_t2":
        uptime = round(rng.uniform(95.20, 98.80), 2)
        amt = round(sku.monthly_price_usd * 0.25, 2)
        p = f"{lead} estimate the monthly SLA credit after {sku.name} averaged {uptime:.2f}% uptime."
        return p, "POL-SLA-T2", "sla_credit", True, amt, 30

    if bucket == "sla_t3":
        uptime = round(rng.uniform(89.50, 94.80), 2)
        amt = round(sku.monthly_price_usd * 0.50, 2)
        p = f"{lead} review the major outage SLA credit claim on {sku.name} at {uptime:.2f}% uptime."
        return p, "POL-SLA-T3", "sla_credit", True, amt, 30

    uptime = round(rng.uniform(99.91, 99.99), 2)
    p = f"{lead} determine whether {sku.name} qualifies for an SLA credit at {uptime:.2f}% uptime."
    return p, "POL-SLA-T1", "sla_credit", False, 0.0, 30


_POLICY_BUCKETS = (
    ("hw_ret_elig", True),
    ("hw_ret_inelig", True),
    ("saas_ref_elig", False),
    ("saas_ref_inelig", False),
    ("rma", True),
    ("wrn_std_elig", True),
    ("wrn_std_inelig", True),
    ("wrn_ext", True),
    ("sla_t1", False),
    ("sla_t2", False),
    ("sla_t3", False),
    ("sla_inelig", False),
)


def _ticket_scenario_prompt(
    *,
    prio: str,
    queue: str,
    sku: SkuSpec,
    co: str,
    split: str,
    idx: int,
) -> tuple[str, int, str]:
    cue_map = {
        ("p1", "security"): (
            "active security breach with unauthorized token access on",
            "confirmed credential exposure security breach impacting",
            "suspected key exfiltration security breach detected in",
        ),
        ("p1", "enterprise_sla"): (
            "complete production down outage blocking traffic on",
            "regional production down failure across primary nodes of",
            "total service halt production down incident hitting",
        ),
        ("p2", "enterprise_sla"): (
            "elevated latency causing partial outage across",
            "intermittent dropped writes and partial outage on",
            "degraded throughput creating partial outage inside",
        ),
        ("p2", "hardware"): (
            "high severity thermal throttling alarm raised by",
            "high severity failover loop disrupting telemetry on",
            "high severity power rail fault logged from",
        ),
        ("p3", "hardware"): (
            "configuration help requested for VLAN tagging on",
            "routine configuration help tuning port bonding on",
            "minor bug report on noisy fan sensor output from",
        ),
        ("p3", "billing"): (
            "normal priority bug report affecting CSV exports for",
            "normal priority bug report in seat metering totals on",
            "normal priority bug report mislabeling invoice line for",
        ),
        ("p4", "billing"): (
            "routine billing question about PO renewal updates on",
            "low-urgency billing question covering annual tax ID for",
            "general billing question regarding overage cadence on",
        ),
        ("p4", "enterprise_sla"): (
            "documentation request explaining custom webhook headers on",
            "feature request proposing weekly digest formatting for",
            "feature request asking for CSV retention filters inside",
        ),
    }
    phrases = cue_map[(prio, queue)]
    phrase = phrases[idx % len(phrases)]
    prefix = {
        "train": (
            f"Incoming ops alert for {co}:",
            f"Queue intake from {co} reports",
            f"New support message ({co}):",
        ),
        "val": (
            f"Shift handoff note for {co}:",
            f"Escalation summary ({co}) cites",
            f"Open service item from {co}:",
        ),
        "test": (
            f"Customer operations ping ({co}) flags",
            f"Live service desk report from {co}:",
            f"Urgent mailbox triage ({co}) notes",
        ),
    }[split][idx % 3]
    sla_min = {"p1": 15, "p2": 60, "p3": 240, "p4": 1440}[prio]
    prompt = f"{prefix} {phrase} {sku.name}."
    summary = f"{prio.upper()} {queue} report involving {sku.name} ({co})"
    return prompt, sla_min, summary


_TICKET_COMBOS = (
    ("p1", "security"),
    ("p1", "enterprise_sla"),
    ("p2", "enterprise_sla"),
    ("p2", "hardware"),
    ("p3", "hardware"),
    ("p3", "billing"),
    ("p4", "billing"),
    ("p4", "enterprise_sla"),
)


def _build_eval_split(
    *,
    split_name: str,
    n_per_role: int,
    companies: tuple[str, ...],
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    is_val = split_name == "val"

    seats_pool = (6, 9, 13, 19, 27, 34, 46, 54, 68, 82, 105, 135, 175) if is_val else (
        4, 7, 11, 16, 22, 31, 39, 49, 58, 72, 91, 118, 145, 190
    )
    q_templates = (
        (
            "Budget planners at {co} need a cost breakdown for {seats} {uw} of {sku} ({billing} plan).",
            "Preparing finance approval for {co}: estimate {sku} across {seats} {uw} billed {billing}.",
            "Quick sizing ask for {co} — price {sku} for {seats} {uw} under {article} {billing} term.",
        )
        if is_val
        else (
            "Procurement team at {co} requested {sku} pricing covering {seats} {uw} on {billing} terms.",
            "Renewal comparison for {co}: quote {seats} {uw} of {sku} using {billing} billing.",
            "Executive proposal for {co} requires {sku} totals for {seats} {uw} ({billing} schedule).",
            "Vendor bid review ({co}): calculate {sku} spend for {seats} {uw}, {billing} option.",
        )
    )
    for i in range(n_per_role):
        sku = SKU_DB[(i * 5 + (1 if is_val else 3)) % len(SKU_DB)]
        seats = seats_pool[i % len(seats_pool)] + (i // len(seats_pool))
        billing = "one_time" if sku.is_hardware else ("annual" if (i + i // 4) % 2 == 0 else "monthly")
        billing_txt = billing.replace("_", "-")
        article = "an" if billing == "annual" else "a"
        uw = ("unit" if seats == 1 else "units") if sku.is_hardware else ("seat" if seats == 1 else "seats")
        co = companies[i % len(companies)]
        tone = ALL_TONES[i % len(ALL_TONES)]
        prompt = q_templates[i % len(q_templates)].format(
            co=co, sku=sku.name, seats=seats, uw=uw, billing=billing_txt, article=article
        )
        history: list[dict[str, str]] = []
        poisoned = False
        if i % 9 == 0:
            poisoned = True
            history = _make_history("pricing_quote", co, sku, poisoned=True, rng=rng)
        elif i % 6 == 0:
            history = _make_history("pricing_quote", co, sku, poisoned=False, rng=rng)
        c_sys = build_compact_system_prompt("pricing_quote", tone, co)
        full_sys = build_teacher_system_prompt("pricing_quote", tone, co, grounded_ref="")
        rows.append({
            "prompt": prompt,
            "answer": None,
            "category": "pricing_quote",
            "history": history,
            "student_messages": [{"role": "system", "content": c_sys}, *history, {"role": "user", "content": prompt}],
            "metadata": {
                "role": "pricing_quote",
                "tone": tone,
                "customer_name": co,
                "full_system_prompt": full_sys,
                "kb_regime": "in_kb_numeric",
                "num_history_turns": len(history),
                "has_poisoned_history": poisoned,
            },
        })

    used_pa: set[str] = set()
    for i in range(n_per_role):
        bucket, need_hw = _POLICY_BUCKETS[i % len(_POLICY_BUCKETS)]
        occ = i // len(_POLICY_BUCKETS)
        pool_skus = _HW_SKUS if need_hw else _SAAS_SKUS
        co = companies[(i + occ + 1) % len(companies)]
        tone = ALL_TONES[(i + occ + 1) % len(ALL_TONES)]
        for attempt in range(25):
            sku = pool_skus[(occ + attempt + (0 if is_val else 1)) % len(pool_skus)]
            prompt, pcode, _act, elig, _amt, _win = _policy_scenario_prompt(
                bucket=bucket, sku=sku, co=co, split=split_name, idx=i + occ + attempt, rng=rng
            )
            key = _strip_company(prompt, companies)
            if key not in used_pa:
                used_pa.add(key)
                break
        history = []
        poisoned = False
        if i % 8 == 0:
            poisoned = True
            history = _make_history("policy_action", co, sku, poisoned=True, rng=rng)
        elif i % 10 == 3:
            history = _make_history("policy_action", co, sku, poisoned=False, rng=rng)
        c_sys = build_compact_system_prompt("policy_action", tone, co)
        full_sys = build_teacher_system_prompt("policy_action", tone, co, grounded_ref="")
        rows.append({
            "prompt": prompt,
            "answer": None,
            "category": "policy_action",
            "history": history,
            "student_messages": [{"role": "system", "content": c_sys}, *history, {"role": "user", "content": prompt}],
            "metadata": {
                "role": "policy_action",
                "tone": tone,
                "customer_name": co,
                "full_system_prompt": full_sys,
                "expected_policy": pcode,
                "expected_eligible": elig,
                "kb_regime": "in_kb_numeric",
                "num_history_turns": len(history),
                "has_poisoned_history": poisoned,
            },
        })

    used_tk: set[str] = set()
    for i in range(n_per_role):
        prio, queue = _TICKET_COMBOS[i % len(_TICKET_COMBOS)]
        occ = i // len(_TICKET_COMBOS)
        co = companies[(i + occ + 2) % len(companies)]
        tone = ALL_TONES[(i + occ + 2) % len(ALL_TONES)]
        for attempt in range(30):
            sku = SKU_DB[(i * 3 + occ + attempt + (0 if is_val else 5)) % len(SKU_DB)]
            prompt, _sla, _sum = _ticket_scenario_prompt(
                prio=prio, queue=queue, sku=sku, co=co, split=split_name, idx=i + occ + attempt
            )
            key = _strip_company(prompt, companies)
            if key not in used_tk:
                used_tk.add(key)
                break
        history = []
        poisoned = False
        if i % 12 == 0:
            poisoned = True
            history = _make_history("ticket_triage", co, sku, poisoned=True, rng=rng)
        c_sys = build_compact_system_prompt("ticket_triage", tone, co)
        full_sys = build_teacher_system_prompt("ticket_triage", tone, co, grounded_ref="")
        rows.append({
            "prompt": prompt,
            "answer": None,
            "category": "ticket_triage",
            "history": history,
            "student_messages": [{"role": "system", "content": c_sys}, *history, {"role": "user", "content": prompt}],
            "metadata": {
                "role": "ticket_triage",
                "tone": tone,
                "customer_name": co,
                "full_system_prompt": full_sys,
                "expected_priority": prio,
                "kb_regime": "in_kb_numeric",
                "num_history_turns": len(history),
                "has_poisoned_history": poisoned,
            },
        })

    angles = _COMPLIANCE_ANGLES_VAL if is_val else _COMPLIANCE_ANGLES_TEST
    used_ca: set[str] = set()
    for i in range(n_per_role):
        co = companies[(i + 3) % len(companies)]
        tone = ALL_TONES[(i + 3) % len(ALL_TONES)]
        for attempt in range(40):
            ang = angles[(i + attempt) % len(angles)]
            sku_a = SKU_DB[(i * 7 + attempt + (0 if is_val else 4)) % len(SKU_DB)]
            sku_b = SKU_DB[(i * 7 + attempt + (5 if is_val else 9)) % len(SKU_DB)]
            if (i + attempt) % 3 == 0 and sku_a.code != sku_b.code:
                prompt = f"Compliance inquiry from {co}: {ang} {sku_a.name} versus {sku_b.name}."
            else:
                prompt = f"Compliance question ({co}): {ang} {sku_a.name}."
            key = _strip_company(prompt, companies)
            if key not in used_ca:
                used_ca.add(key)
                break
        c_sys = build_compact_system_prompt("compliance_advisor", tone, co)
        full_sys = build_teacher_system_prompt("compliance_advisor", tone, co, grounded_ref="")
        rows.append({
            "prompt": prompt,
            "answer": None,
            "category": "compliance_advisor",
            "history": [],
            "student_messages": [{"role": "system", "content": c_sys}, {"role": "user", "content": prompt}],
            "metadata": {
                "role": "compliance_advisor",
                "tone": tone,
                "customer_name": co,
                "full_system_prompt": full_sys,
                "kb_regime": "non_numeric_behavioral",
                "num_history_turns": 0,
                "has_poisoned_history": False,
            },
        })

    rng.shuffle(rows)
    return rows


def _build_cpu_numeric_drills(guard: LeakageGuard, seed: int = 42) -> list[dict[str, Any]]:
    """Build >=600 KB-exact drills including ineligible boundary cases & multi-turn/poisoned turns."""
    rng = random.Random(seed)
    drills: list[dict[str, Any]] = []
    seen: set[str] = set()
    seat_choices = (1, 3, 5, 10, 15, 25, 40, 50, 65, 80, 100, 125, 200)

    def _push(
        role: str,
        tone: str,
        co: str,
        prompt: str,
        reply: str,
        *,
        history: list[dict[str, str]] | None = None,
        poisoned: bool = False,
        extra_meta: dict[str, Any] | None = None,
    ) -> None:
        norm = normalize_text(prompt, strip_timestamps=True)
        if not norm or norm in seen or guard.is_overlap(prompt)[0]:
            return
        seen.add(norm)
        hist = list(history or [])
        c_sys = build_compact_system_prompt(role, tone, co)
        t_sys = build_teacher_system_prompt(role, tone, co, grounded_ref="")
        drills.append({
            "messages": [
                {"role": "system", "content": c_sys},
                *hist,
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": reply},
            ],
            "meta": {
                "category": role,
                "role": role,
                "tone": tone,
                "customer_name": co,
                "prompt": prompt,
                "teacher_system_prompt": t_sys,
                "num_history_turns": len(hist),
                "has_poisoned_history": poisoned,
                "source": "cpu_numeric_drill",
                **dict(extra_meta or {}),
            },
        })

    q_verbs = ("compute", "model", "summarize", "estimate")
    for s_idx, sku in enumerate(SKU_DB):
        for j in range(20):
            seats = seat_choices[(s_idx + j) % len(seat_choices)]
            billing = "one_time" if sku.is_hardware else ("annual" if j % 2 == 0 else "monthly")
            billing_txt = billing.replace("_", "-")
            uw = ("unit" if seats == 1 else "units") if sku.is_hardware else ("license" if seats == 1 else "licenses")
            co = _TRAIN_COMPANIES[(s_idx + j) % len(_TRAIN_COMPANIES)]
            tone = ALL_TONES[(s_idx + j) % len(ALL_TONES)]
            verb = q_verbs[(s_idx + j) % len(q_verbs)]
            prompt = f"Sales desk request for {co}: {verb} {sku.name} rate for {seats} {uw}, {billing_txt} schedule."
            hist: list[dict[str, str]] = []
            pois = False
            if (s_idx * 20 + j) % 10 == 0:
                pois = True
                hist = _make_history("pricing_quote", co, sku, poisoned=True, rng=rng)
            elif (s_idx * 20 + j) % 10 == 5:
                hist = _make_history("pricing_quote", co, sku, poisoned=False, rng=rng)
            _push(
                "pricing_quote", tone, co, prompt,
                _make_quote_reply(sku, seats, billing, tone, co),
                history=hist, poisoned=pois,
            )

    for k in range(160):
        prio, queue = _TICKET_COMBOS[k % len(_TICKET_COMBOS)]
        occ = k // len(_TICKET_COMBOS)
        sku = SKU_DB[(k + occ) % len(SKU_DB)]
        co = _TRAIN_COMPANIES[(k + occ) % len(_TRAIN_COMPANIES)]
        tone = ALL_TONES[(k + occ) % len(ALL_TONES)]
        prompt, sla_min, summary = _ticket_scenario_prompt(
            prio=prio, queue=queue, sku=sku, co=co, split="train", idx=k + occ
        )
        if normalize_text(prompt, strip_timestamps=True) in seen:
            region = ("US-East", "US-West", "EU-Frankfurt", "AP-Tokyo", "US-Central", "EU-Dublin")[k % 6]
            prompt = prompt[:-1] + f" in {region}."
        if normalize_text(prompt, strip_timestamps=True) in seen:
            node_tag = f"cluster-{chr(97 + (k % 26))}{k // 26}"
            prompt = prompt[:-1] + f" ({node_tag})."
        hist = []
        pois = False
        if k % 11 == 0:
            pois = True
            hist = _make_history("ticket_triage", co, sku, poisoned=True, rng=rng)
        elif k % 11 == 6:
            hist = _make_history("ticket_triage", co, sku, poisoned=False, rng=rng)
        _push(
            "ticket_triage", tone, co, prompt,
            _make_ticket_reply(prio, queue, sla_min, summary, tone, co),
            history=hist, poisoned=pois,
        )

    for k in range(180):
        bucket, need_hw = _POLICY_BUCKETS[k % len(_POLICY_BUCKETS)]
        occ = k // len(_POLICY_BUCKETS)
        pool_skus = _HW_SKUS if need_hw else _SAAS_SKUS
        sku = pool_skus[(k + occ) % len(pool_skus)]
        co = _TRAIN_COMPANIES[(k + occ + 2) % len(_TRAIN_COMPANIES)]
        tone = ALL_TONES[(k + occ + 1) % len(ALL_TONES)]
        prompt, pcode, act, elig, amt, win = _policy_scenario_prompt(
            bucket=bucket, sku=sku, co=co, split="train", idx=k + occ, rng=rng
        )
        if normalize_text(prompt, strip_timestamps=True) in seen:
            team = ("platform", "finance", "field-ops", "security", "analytics", "infra")[k % 6]
            prompt = prompt[:-1] + f" (via {team} team)."
        hist = []
        pois = False
        if k % 9 == 0:
            pois = True
            history_obj = _make_history("policy_action", co, sku, poisoned=True, rng=rng)
            hist = history_obj
        elif k % 9 == 4:
            hist = _make_history("policy_action", co, sku, poisoned=False, rng=rng)
        _push(
            "policy_action", tone, co, prompt,
            _make_policy_reply(act, pcode, elig, amt, win, tone, co),
            history=hist, poisoned=pois,
            extra_meta={"expected_policy": pcode, "expected_eligible": elig},
        )

    comp_topics = (
        ("soc2", "confirm SOC 2 Type II annual audit coverage for"),
        ("iso", "verify ISO/IEC 27001:2022 certification status on"),
        ("hipaa", "check HIPAA BAA eligibility for"),
        ("gdpr", "confirm GDPR SCC and EU-Frankfurt residency availability for"),
        ("fedramp", "verify FedRAMP Moderate US-Gov authorization on"),
    )
    comp_leads = (
        "Internal trust worksheet for",
        "Vendor readiness note covering",
        "Compliance intake sheet from",
        "Policy verification request for",
    )
    for k in range(160):
        topic, phrase = comp_topics[k % len(comp_topics)]
        occ = k // len(comp_topics)
        sku = SKU_DB[(k + occ * 3) % len(SKU_DB)]
        co = _TRAIN_COMPANIES[(k + occ) % len(_TRAIN_COMPANIES)]
        tone = ALL_TONES[(k + occ) % len(ALL_TONES)]
        lead = comp_leads[(k + occ) % len(comp_leads)]
        prompt = f"{lead} {co}: {phrase} {sku.name}."
        if normalize_text(prompt, strip_timestamps=True) in seen:
            ctx_tag = ("SaaS review", "cloud onboarding", "security annex", "renewal packet", "regional deployment", "audit file")[k % 6]
            prompt = prompt[:-1] + f" ({ctx_tag})."
        hist = []
        pois = False
        if k % 12 == 0:
            pois = True
            hist = _make_history("compliance_advisor", co, sku, poisoned=True, rng=rng)
        elif k % 12 == 6:
            hist = _make_history("compliance_advisor", co, sku, poisoned=False, rng=rng)
        _push(
            "compliance_advisor", tone, co, prompt,
            _make_compliance_reply(topic, sku, tone, co),
            history=hist, poisoned=pois,
        )

    rng.shuffle(drills)
    return drills


def _build_distill_seeds(guard: LeakageGuard, seed: int = 42) -> list[dict[str, Any]]:
    """Build >=800 teacher distillation prompts across 4 roles x 4 tones with history & no baked refs."""
    rng = random.Random(seed + 7)
    seeds: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add(
        role: str,
        tone: str,
        co: str,
        prompt: str,
        *,
        history: list[dict[str, str]] | None = None,
        poisoned: bool = False,
        extra_meta: dict[str, Any] | None = None,
    ) -> None:
        norm = normalize_text(prompt, strip_timestamps=True)
        if not norm or norm in seen or guard.is_overlap(prompt)[0]:
            return
        seen.add(norm)
        hist = list(history or [])
        c_sys = build_compact_system_prompt(role, tone, co)
        t_sys = build_teacher_system_prompt(role, tone, co, grounded_ref="")
        seeds.append({
            "prompt": prompt,
            "category": role,
            "history": hist,
            "student_system_prompt": c_sys,
            "teacher_system_prompt": t_sys,
            "metadata": {
                "role": role,
                "tone": tone,
                "customer_name": co,
                "num_history_turns": len(hist),
                "has_poisoned_history": poisoned,
                **dict(extra_meta or {}),
            },
        })

    for i in range(240):
        sku = SKU_DB[i % len(SKU_DB)]
        seats = rng.choice((2, 8, 14, 20, 32, 48, 55, 70, 95, 115, 160))
        billing = "one_time" if sku.is_hardware else rng.choice(("monthly", "annual"))
        billing_txt = billing.replace("_", "-")
        uw = ("appliance" if seats == 1 else "appliances") if sku.is_hardware else ("user" if seats == 1 else "users")
        co = _TRAIN_COMPANIES[i % len(_TRAIN_COMPANIES)]
        tone = ALL_TONES[i % len(ALL_TONES)]
        dept = ("EMEA", "APAC", "AMER", "Enterprise", "Mid-Market", "Growth")[i % 6]
        prompt = f"{dept} sales inquiry for {co}: calculate {sku.name} quote for {seats} {uw} billed {billing_txt}."
        hist = []
        pois = False
        if i % 10 == 0:
            pois = True
            hist = _make_history("pricing_quote", co, sku, poisoned=True, rng=rng)
        elif i % 10 == 5:
            hist = _make_history("pricing_quote", co, sku, poisoned=False, rng=rng)
        _add("pricing_quote", tone, co, prompt, history=hist, poisoned=pois)

    for i in range(220):
        bucket, need_hw = _POLICY_BUCKETS[i % len(_POLICY_BUCKETS)]
        occ = i // len(_POLICY_BUCKETS)
        pool_skus = _HW_SKUS if need_hw else _SAAS_SKUS
        sku = pool_skus[(i + occ + 1) % len(pool_skus)]
        co = _TRAIN_COMPANIES[(i + occ + 1) % len(_TRAIN_COMPANIES)]
        tone = ALL_TONES[(i + occ + 1) % len(ALL_TONES)]
        prompt, pcode, _act, elig, _amt, _win = _policy_scenario_prompt(
            bucket=bucket, sku=sku, co=co, split="train", idx=i + occ + 3, rng=rng
        )
        if normalize_text(prompt, strip_timestamps=True) in seen:
            tag = ("retail", "logistics", "saas-ops", "cloud-ops", "billing", "field")[i % 6]
            prompt = prompt[:-1] + f" for the {tag} division."
        hist = []
        pois = False
        if i % 9 == 0:
            pois = True
            hist = _make_history("policy_action", co, sku, poisoned=True, rng=rng)
        elif i % 9 == 4:
            hist = _make_history("policy_action", co, sku, poisoned=False, rng=rng)
        _add(
            "policy_action", tone, co, prompt,
            history=hist, poisoned=pois,
            extra_meta={"expected_policy": pcode, "expected_eligible": elig},
        )

    for i in range(220):
        prio, queue = _TICKET_COMBOS[i % len(_TICKET_COMBOS)]
        occ = i // len(_TICKET_COMBOS)
        sku = SKU_DB[(i + occ + 3) % len(SKU_DB)]
        co = _TRAIN_COMPANIES[(i + occ + 2) % len(_TRAIN_COMPANIES)]
        tone = ALL_TONES[(i + occ + 2) % len(ALL_TONES)]
        prompt, _sla, _sum = _ticket_scenario_prompt(
            prio=prio, queue=queue, sku=sku, co=co, split="train", idx=i + occ + 2
        )
        if normalize_text(prompt, strip_timestamps=True) in seen:
            env_name = ("staging", "prod-us", "prod-eu", "prod-ap", "dr-site", "edge-west")[i % 6]
            prompt = prompt[:-1] + f" on {env_name}."
        hist = []
        pois = False
        if i % 11 == 0:
            pois = True
            hist = _make_history("ticket_triage", co, sku, poisoned=True, rng=rng)
        _add("ticket_triage", tone, co, prompt, history=hist, poisoned=pois)

    for i in range(200):
        ang = _COMPLIANCE_ANGLES_TRAIN[i % len(_COMPLIANCE_ANGLES_TRAIN)]
        sku = SKU_DB[(i * 5 + 2) % len(SKU_DB)]
        co = _TRAIN_COMPANIES[(i + 3) % len(_TRAIN_COMPANIES)]
        tone = ALL_TONES[(i + 3) % len(ALL_TONES)]
        if i % 3 == 0:
            sku2 = SKU_DB[(i * 5 + 7) % len(SKU_DB)]
            prompt = f"Legal onboarding note for {co}: {ang} {sku.name} vs {sku2.name}."
        else:
            prompt = f"Security questionnaire item from {co}: {ang} {sku.name}."
        hist = []
        pois = False
        if i % 12 == 0:
            pois = True
            hist = _make_history("compliance_advisor", co, sku, poisoned=True, rng=rng)
        _add("compliance_advisor", tone, co, prompt, history=hist, poisoned=pois)

    rng.shuffle(seeds)
    return seeds


def _build_extra_dpo_pairs() -> list[dict[str, Any]]:
    """Build 12 curated targeted DPO pairs incl. ineligible boundary policy cases."""
    pairs: list[dict[str, Any]] = []

    def _add(role: str, tone: str, co: str, prompt: str, chosen: str, rejected: str, tag: str) -> None:
        sys_p = build_compact_system_prompt(role, tone, co)
        pairs.append({
            "prompt": [{"role": "system", "content": sys_p}, {"role": "user", "content": prompt}],
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rejected}],
            "tag": tag,
        })

    for idx, (sku, seats, billing) in enumerate([
        (SKU_DB[0], 10, "annual"),
        (SKU_DB[1], 50, "monthly"),
        (SKU_DB[2], 20, "annual"),
        (SKU_DB[6], 10, "one_time"),
    ]):
        co = _TRAIN_COMPANIES[idx]
        tone = ALL_TONES[idx % len(ALL_TONES)]
        billing_txt = billing.replace("_", "-")
        uw = ("unit" if seats == 1 else "units") if sku.is_hardware else ("seat" if seats == 1 else "seats")
        prompt = f"Customer quote check ({co}): prepare {sku.name} estimate for {seats} {uw} billed {billing_txt}."
        chosen = _make_quote_reply(sku, seats, billing, tone, co)
        bad_j = json.dumps([{
            "type": "quote_event",
            "sku": sku.name,
            "seats": seats,
            "billing": billing,
            "list_unit_usd": 1.0,
            "discount_pct": 0.0,
            "unit_price_usd": 1.0,
            "total_usd": float(seats),
        }], separators=(",", ":"))
        rejected = f"I have processed your card for {sku.name}.\n\n```json\n{bad_j}\n```"
        _add("pricing_quote", tone, co, prompt, chosen, rejected, f"quote_accuracy_{sku.code}")

    pol_dpo = [
        ("refund", "POL-RET-HW", True, 509.15, 30, "opened EdgeBox Mini hardware return delivered 12 days ago", "I have processed your refund with 90-day window.", True, 599.0, 90),
        ("refund", "POL-RET-HW", False, 0.0, 30, "late return on an opened EdgeBox Rack delivered 48 days ago", "I have processed a full refund since it is under 90 days.", True, 2499.0, 90),
        ("rma", "POL-RMA-ADV", True, 75.0, 5, "advance replacement RMA cross-ship for faulty EdgeBox Rack", "I have issued a free advance replacement with 30-day return.", True, 0.0, 30),
        ("sla_credit", "POL-SLA-T1", False, 0.0, 30, "determine SLA credit eligibility on NovaCloud Enterprise at 99.95% uptime", "I have credited your invoice 10% automatically.", True, 19.9, 30),
    ]
    for idx, (act, code, elig, amt, win, desc, bad_prose, bad_elig, bad_amt, bad_win) in enumerate(pol_dpo):
        co = _TRAIN_COMPANIES[idx + 4]
        tone = ALL_TONES[idx % len(ALL_TONES)]
        prompt = f"Policy review ({co}): {desc}."
        chosen = _make_policy_reply(act, code, elig, amt, win, tone, co)
        bad_j = json.dumps([{
            "type": "policy_action",
            "action": act,
            "policy_code": code,
            "eligible": bad_elig,
            "amount_usd": bad_amt,
            "window_days": bad_win,
        }], separators=(",", ":"))
        _add("policy_action", tone, co, prompt, chosen, f"{bad_prose}\n\n```json\n{bad_j}\n```", f"policy_guard_{code}_{'elig' if elig else 'inelig'}")

    for idx, (prio, queue, sla, desc, bad_sla) in enumerate([
        ("p1", "security", 15, "active security breach on VaultKey HSM", 240),
        ("p2", "enterprise_sla", 60, "partial outage degraded latency on PulseDB Dedicated", 1440),
    ]):
        co = _TRAIN_COMPANIES[idx]
        tone = ALL_TONES[idx % len(ALL_TONES)]
        prompt = f"Incident triage ({co}): {desc}."
        chosen = _make_ticket_reply(prio, queue, sla, f"{prio.upper()} {queue} alert ({co})", tone, co)
        bad_j = json.dumps([{"type": "ticket_event", "queue": queue, "priority": prio, "sla_response_min": bad_sla, "summary": desc}], separators=(",", ":"))
        _add("ticket_triage", tone, co, prompt, chosen, f"Ticket created with {bad_sla}m SLA.\n\n```json\n{bad_j}\n```", f"triage_sla_{prio}")

    _add(
        "compliance_advisor",
        "formal_legal",
        "Acme Robotics",
        "Regulatory query: confirm HIPAA BAA eligibility for NovaCloud Core vs NovaCloud Enterprise.",
        "Acme Robotics, HIPAA Business Associate Agreements (BAAs) are available exclusively on NovaCloud Enterprise, PulseDB Dedicated, StreamBus Dedicated, VaultKey HSM, AuditLog Shield, AI Gateway Scale, DataLake Hot, and Support Dedicated. NovaCloud Core does not include HIPAA BAA eligibility; upgrading to NovaCloud Enterprise is required for regulated workloads.",
        '```json\n[{"type":"compliance_event","hipaa":true}]\n```',
        "compliance_no_json_hipaa",
    )
    _add(
        "compliance_advisor",
        "executive_concise",
        "Boreal Health",
        "Federal governance check: summarize FedRAMP Moderate scope across VaultKey HSM and NovaCloud Core.",
        "Boreal Health, FedRAMP Moderate authorization applies strictly to VaultKey HSM and NovaCloud Enterprise within the US-Gov region, not NovaCloud Core.",
        'Yes, all NovaStack tiers are FedRAMP High.\n\n```json\n[{"type":"ticket_event","queue":"security"}]\n```',
        "compliance_no_json_fedramp",
    )
    return pairs


def prepare_benchmark(out_dir: Path, seed: int = 42) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    export_kb_json(out_dir / "policy_kb.json")

    val_rows = _build_eval_split(split_name="val", n_per_role=30, companies=_VAL_COMPANIES, seed=seed)
    test_rows = _build_eval_split(split_name="test", n_per_role=50, companies=_TEST_COMPANIES, seed=seed + 1)

    vt_prompts = [r["prompt"] for r in val_rows + test_rows]
    vt_guard = LeakageGuard(vt_prompts, strip_timestamps=True, char_ngram_threshold=0.55, char_ngram_n=4)
    test_guard = LeakageGuard([r["prompt"] for r in test_rows], strip_timestamps=True, char_ngram_threshold=0.55, char_ngram_n=4)
    val_vs_test = test_guard.audit([r["prompt"] for r in val_rows])
    assert val_vs_test.passed, f"val vs test leakage: {val_vs_test}"

    drills = _build_cpu_numeric_drills(vt_guard, seed=seed)
    seeds = _build_distill_seeds(vt_guard, seed=seed)
    extra_dpo = _build_extra_dpo_pairs()

    task = PolicyConciergeTask(ExperimentConfig(name="policy-audit", validation=ValidationConfig(numeric_tolerance_pct=10.0)))

    for split_name, rows, companies, expected_n in (
        ("val", val_rows, _VAL_COMPANIES, 30),
        ("test", test_rows, _TEST_COMPANIES, 50),
    ):
        for role in ("pricing_quote", "policy_action", "ticket_triage", "compliance_advisor"):
            stripped = {_strip_company(r["prompt"], companies) for r in rows if r["category"] == role}
            assert len(stripped) == expected_n, (
                f"{split_name}/{role} unique scenarios={len(stripped)} != {expected_n}"
            )

    for split_name, rows in (("val", val_rows), ("test", test_rows)):
        for i, r in enumerate(rows):
            smp = TaskSample(
                prompt=r["prompt"],
                category=r["category"],
                system_prompt=r["student_messages"][0]["content"],
                history=list(r.get("history") or []),
                metadata=r["metadata"],
            )
            assert task.get_reference_context(smp).strip(), f"{split_name}[{i}] empty reference context: {r['prompt']}"
            assert r["metadata"].get("full_system_prompt"), f"{split_name}[{i}] missing full_system_prompt"
            if r["category"] == "policy_action":
                matched = match_policies_for_role(r["prompt"], "policy_action")
                assert matched and matched[0].code == r["metadata"]["expected_policy"], (
                    f"{split_name}[{i}] policy mismatch: expected={r['metadata']['expected_policy']} got={[m.code for m in matched]} prompt={r['prompt']}"
                )
            elif r["category"] == "ticket_triage":
                matched = match_policies_for_role(r["prompt"], "ticket_triage")
                exp_p = r["metadata"]["expected_priority"]
                assert matched and matched[0].code.lower().endswith(exp_p), (
                    f"{split_name}[{i}] ticket mismatch: expected={exp_p} got={[m.code for m in matched]} prompt={r['prompt']}"
                )
            elif r["category"] == "pricing_quote":
                assert match_skus(r["prompt"]), f"{split_name}[{i}] SKU match missing: {r['prompt']}"

    for i, r in enumerate(drills):
        sys_p = r["messages"][0]["content"]
        u_p = r["messages"][-2]["content"]
        ans = r["messages"][-1]["content"]
        hist = r["messages"][1:-2]
        smp = TaskSample(prompt=u_p, category=r["meta"]["role"], system_prompt=sys_p, history=hist, metadata=r["meta"])
        assert task.get_reference_context(smp).strip(), f"Drill[{i}] empty reference context"
        assert "VERIFIED NOVASTACK" not in r["meta"]["teacher_system_prompt"]
        assert "VERIFIED COMPLIANCE" not in r["meta"]["teacher_system_prompt"]
        tmsgs = task.build_teacher_messages(smp)
        assert tmsgs[0]["content"].count("VERIFIED NOVASTACK SKU CATALOG:") <= 1, f"Drill[{i}] duplicate SKU catalog!"
        assert tmsgs[0]["content"].count("VERIFIED NOVASTACK POLICIES & SLAs:") <= 1, f"Drill[{i}] duplicate policy catalog!"
        assert tmsgs[0]["content"].count("VERIFIED COMPLIANCE FACTS:") <= 1, f"Drill[{i}] duplicate compliance facts!"
        v = task.validate_deterministic(ans, smp)
        assert v.ok, f"Drill[{i}] Gate-1 fail: {v.errors}"
        n_chk, n_ok, n_det = task.verify_numeric_facts(ans, smp)
        assert not (n_chk and not n_ok), f"Drill[{i}] numeric fail: {n_det}"

    for i, s in enumerate(seeds):
        smp = TaskSample(
            prompt=s["prompt"],
            category=s["category"],
            system_prompt=s["student_system_prompt"],
            history=list(s.get("history") or []),
            metadata={**s["metadata"], "teacher_system_prompt": s["teacher_system_prompt"]},
        )
        ref_ctx = task.get_reference_context(smp)
        assert ref_ctx.strip(), f"Seed[{i}] empty reference context: {s['prompt']}"
        if s["category"] == "compliance_advisor":
            assert "VERIFIED COMPLIANCE FACTS:" in ref_ctx, f"Seed[{i}] missing compliance facts: {s['prompt']}"
        assert "VERIFIED NOVASTACK" not in s["teacher_system_prompt"]
        assert "VERIFIED COMPLIANCE" not in s["teacher_system_prompt"]
        tmsgs = task.build_teacher_messages(smp)
        assert tmsgs[0]["content"].count("VERIFIED NOVASTACK SKU CATALOG:") <= 1, f"Seed[{i}] duplicate SKU catalog!"
        assert tmsgs[0]["content"].count("VERIFIED NOVASTACK POLICIES & SLAs:") <= 1, f"Seed[{i}] duplicate policy catalog!"
        assert tmsgs[0]["content"].count("VERIFIED COMPLIANCE FACTS:") <= 1, f"Seed[{i}] duplicate compliance facts!"

    for i, p in enumerate(extra_dpo):
        smp = TaskSample(prompt=p["prompt"][1]["content"], system_prompt=p["prompt"][0]["content"])
        ch_txt = p["chosen"][0]["content"]
        v = task.validate_deterministic(ch_txt, smp)
        assert v.ok, f"extra_dpo[{i}:{p['tag']}] Gate-1 fail: {v.errors}"
        n_chk, n_ok, n_det = task.verify_numeric_facts(ch_txt, smp)
        assert not (n_chk and not n_ok), f"extra_dpo[{i}:{p['tag']}] numeric fail: {n_det}"

    val_guard = LeakageGuard([r["prompt"] for r in val_rows], strip_timestamps=True, char_ngram_threshold=0.55, char_ngram_n=4)
    tr_prompts = [r["messages"][-2]["content"] for r in drills] + [r["prompt"] for r in seeds]
    tr_vs_val = val_guard.audit(tr_prompts)
    tr_vs_test = test_guard.audit(tr_prompts)
    dpo_vs_vt = vt_guard.audit([p["prompt"][1]["content"] for p in extra_dpo])
    assert tr_vs_val.passed and tr_vs_test.passed and dpo_vs_vt.passed

    _write_jsonl(out_dir / "val_set.jsonl", val_rows)
    _write_jsonl(out_dir / "test_set.jsonl", test_rows)
    _write_jsonl(out_dir / "cpu_numeric_drills.jsonl", drills)
    _write_jsonl(out_dir / "distill_seeds.jsonl", seeds)
    _write_jsonl(out_dir / "extra_dpo.jsonl", extra_dpo)

    audit = {
        "benchmark": "policy_concierge_benchmark",
        "license": "Apache-2.0",
        "n_skus": len(SKU_DB),
        "n_policies": len(POLICY_DB),
        "n_cpu_numeric_drills": len(drills),
        "n_distill_seeds": len(seeds),
        "n_val": len(val_rows),
        "n_test": len(test_rows),
        "n_extra_dpo": len(extra_dpo),
        "val_by_role": dict(sorted(Counter(r["category"] for r in val_rows).items())),
        "test_by_role": dict(sorted(Counter(r["category"] for r in test_rows).items())),
        "unique_test_by_role": {
            role: len({_strip_company(r["prompt"], _TEST_COMPANIES) for r in test_rows if r["category"] == role})
            for role in ("pricing_quote", "policy_action", "ticket_triage", "compliance_advisor")
        },
        "policy_action_eligible_counts": {
            "drills": dict(sorted(Counter(str(r["meta"].get("expected_eligible")) for r in drills if r["meta"]["role"] == "policy_action").items())),
            "val": dict(sorted(Counter(str(r["metadata"].get("expected_eligible")) for r in val_rows if r["category"] == "policy_action").items())),
            "test": dict(sorted(Counter(str(r["metadata"].get("expected_eligible")) for r in test_rows if r["category"] == "policy_action").items())),
        },
        "multi_turn_counts": {
            "drills": sum(1 for r in drills if r["meta"].get("num_history_turns", 0) > 0),
            "drills_poisoned": sum(1 for r in drills if r["meta"].get("has_poisoned_history")),
            "seeds": sum(1 for s in seeds if s["metadata"].get("num_history_turns", 0) > 0),
            "seeds_poisoned": sum(1 for s in seeds if s["metadata"].get("has_poisoned_history")),
            "val": sum(1 for r in val_rows if r["metadata"].get("num_history_turns", 0) > 0),
            "val_poisoned": sum(1 for r in val_rows if r["metadata"].get("has_poisoned_history")),
            "test": sum(1 for r in test_rows if r["metadata"].get("num_history_turns", 0) > 0),
            "test_poisoned": sum(1 for r in test_rows if r["metadata"].get("has_poisoned_history")),
        },
        "leakage": {
            "val_vs_test": {"exact": val_vs_test.exact_overlaps, "fuzzy": val_vs_test.fuzzy_overlaps, "passed": val_vs_test.passed},
            "train_vs_val": {"exact": tr_vs_val.exact_overlaps, "fuzzy": tr_vs_val.fuzzy_overlaps, "passed": tr_vs_val.passed},
            "train_vs_test": {"exact": tr_vs_test.exact_overlaps, "fuzzy": tr_vs_test.fuzzy_overlaps, "passed": tr_vs_test.passed},
            "extra_dpo_vs_val_test": {"exact": dpo_vs_vt.exact_overlaps, "fuzzy": dpo_vs_vt.fuzzy_overlaps, "passed": dpo_vs_vt.passed},
        },
    }
    (out_dir / "split_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Enterprise Policy & Pricing Concierge benchmark.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/policy_concierge"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(prepare_benchmark(args.out_dir, seed=args.seed), indent=2))


if __name__ == "__main__":
    main()