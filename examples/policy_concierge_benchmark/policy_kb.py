"""Enterprise SKU & SLA/Policy reference knowledge database (Apache-2.0).

Fictional vendor `NovaStack` providing 18 cloud/SaaS/hardware SKUs and 12 enterprise
support, return, RMA, SLA-credit, and compliance policies for reproducible closed-book
knowledge distillation benchmarks.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SkuSpec:
    code: str
    name: str
    category: str
    aliases: tuple[str, ...]
    monthly_price_usd: float
    annual_discount_pct: float
    vol_10_pct: float
    vol_50_pct: float
    vol_100_pct: float
    quota: str
    overage: str
    is_hardware: bool = False


@dataclass(frozen=True)
class PolicySpec:
    code: str
    title: str
    category: str
    aliases: tuple[str, ...]
    window_days: int | None = None
    fee_pct: float | None = None
    fee_usd: float | None = None
    warranty_months: int | None = None
    credit_pct: float | None = None
    sla_response_min: int | None = None
    uptime_pct: float | None = None
    summary: str = ""


SKU_DB: tuple[SkuSpec, ...] = (
    SkuSpec("NS-CC-01", "NovaCloud Core", "cloud", ("novacloud core", "cloud core"), 29.0, 15.0, 5.0, 10.0, 15.0, "100 GB storage, 1M API calls/mo", "$0.10/GB, $0.50/100k calls"),
    SkuSpec("NS-CP-02", "NovaCloud Pro", "cloud", ("novacloud pro", "cloud pro"), 79.0, 18.0, 8.0, 12.0, 18.0, "1 TB storage, 10M API calls/mo", "$0.08/GB, $0.40/100k calls"),
    SkuSpec("NS-CE-03", "NovaCloud Enterprise", "cloud", ("novacloud enterprise", "cloud enterprise"), 199.0, 20.0, 10.0, 15.0, 22.0, "10 TB storage, 100M API calls/mo", "$0.05/GB, $0.25/100k calls"),
    SkuSpec("NS-DB-01", "PulseDB Serverless", "database", ("pulsedb serverless", "pulsedb lite"), 49.0, 15.0, 5.0, 10.0, 15.0, "50 GB, 5M queries/mo", "$0.25/GB, $0.30/100k queries"),
    SkuSpec("NS-DB-02", "PulseDB Dedicated", "database", ("pulsedb dedicated", "dedicated db"), 349.0, 20.0, 8.0, 14.0, 20.0, "500 GB NVMe, HA replica", "$0.20/GB extra storage"),
    SkuSpec("NS-VK-01", "VaultKey HSM", "security", ("vaultkey hsm", "vaultkey"), 450.0, 20.0, 5.0, 10.0, 15.0, "FIPS 140-3 Level 3, 10k keys", "$0.02/extra key/mo"),
    SkuSpec("NS-EB-01", "EdgeBox Mini", "hardware", ("edgebox mini",), 599.0, 0.0, 6.0, 12.0, 18.0, "1-unit edge appliance, 16 GB", "N/A (hardware purchase)", is_hardware=True),
    SkuSpec("NS-EB-02", "EdgeBox Rack", "hardware", ("edgebox rack",), 2499.0, 0.0, 8.0, 14.0, 20.0, "1U rackmount appliance, 128 GB", "N/A (hardware purchase)", is_hardware=True),
    SkuSpec("NS-SB-01", "StreamBus Standard", "messaging", ("streambus standard", "streambus std"), 89.0, 15.0, 5.0, 10.0, 15.0, "500 GB ingress/mo, 7d retention", "$0.12/GB extra ingress"),
    SkuSpec("NS-SB-02", "StreamBus Dedicated", "messaging", ("streambus dedicated",), 429.0, 20.0, 10.0, 15.0, 20.0, "5 TB ingress/mo, 30d retention", "$0.08/GB extra ingress"),
    SkuSpec("NS-AL-01", "AuditLog Shield", "security", ("auditlog shield", "auditlog"), 129.0, 18.0, 6.0, 12.0, 18.0, "1-year immutable log archive", "$0.06/GB extra archive"),
    SkuSpec("NS-AG-01", "AI Gateway Starter", "ai", ("ai gateway starter", "gateway starter"), 99.0, 15.0, 5.0, 10.0, 15.0, "20M routed tokens/mo", "$0.40/1M extra tokens"),
    SkuSpec("NS-AG-02", "AI Gateway Scale", "ai", ("ai gateway scale", "gateway scale"), 399.0, 20.0, 10.0, 15.0, 22.0, "200M routed tokens/mo, failover", "$0.25/1M extra tokens"),
    SkuSpec("NS-NM-01", "NetMesh VPN", "networking", ("netmesh vpn", "netmesh"), 18.0, 15.0, 5.0, 12.0, 18.0, "5 active tunnels/seat", "$2.00/extra tunnel/mo"),
    SkuSpec("NS-DL-01", "DataLake Cold", "storage", ("datalake cold", "cold lake"), 39.0, 12.0, 5.0, 10.0, 14.0, "5 TB archive storage", "$0.01/GB retrieval"),
    SkuSpec("NS-DL-02", "DataLake Hot", "storage", ("datalake hot", "hot lake"), 159.0, 18.0, 8.0, 12.0, 18.0, "5 TB low-latency lake", "$0.04/GB extra storage"),
    SkuSpec("NS-SP-01", "Support Plus", "support", ("support plus",), 149.0, 15.0, 0.0, 5.0, 10.0, "24x7 P1/P2 coverage", "N/A (per org plan)"),
    SkuSpec("NS-SP-02", "Support Dedicated", "support", ("support dedicated", "tam support"), 799.0, 20.0, 0.0, 5.0, 10.0, "Named TAM, 15-min P1 SLA", "N/A (per org plan)"),
)

POLICY_DB: tuple[PolicySpec, ...] = (
    PolicySpec("POL-RET-HW", "Hardware Return Window", "return", ("hardware return", "edgebox return", "return edgebox", "unopened hardware"), window_days=30, fee_pct=15.0, summary="Hardware returns allowed within 30 days of delivery; 15% restocking fee if opened."),
    PolicySpec("POL-RET-SAAS", "SaaS Refund Window", "return", ("saas refund", "subscription refund", "cancel annual", "software refund"), window_days=14, fee_pct=0.0, summary="First-time SaaS subscriptions refundable in full within 14 days; zero restocking fee."),
    PolicySpec("POL-WRN-STD", "Standard Hardware Warranty", "warranty", ("standard warranty", "hardware warranty", "warranty period", "warranty months"), warranty_months=24, fee_usd=0.0, summary="24-month manufacturer defect warranty on EdgeBox Mini and EdgeBox Rack."),
    PolicySpec("POL-WRN-EXT", "Extended Hardware Warranty", "warranty", ("extended warranty", "36-month warranty", "care plan"), warranty_months=36, fee_pct=12.0, summary="36-month extended warranty priced at 12% of hardware unit price."),
    PolicySpec("POL-RMA-ADV", "Advance Replacement RMA", "rma", ("advance rma", "advance replacement", "rma fee", "cross-ship"), window_days=5, fee_usd=75.0, summary="Next-business-day advance replacement costs $75 flat fee; defective unit due back within 5 business days."),
    PolicySpec("POL-SLA-T1", "SLA Credit Tier 1 (99.0-99.89%)", "sla_credit", ("99.5%", "99.8%", "99.0%", "tier 1 outage", "sla tier 1"), uptime_pct=99.9, credit_pct=10.0, summary="Monthly uptime between 99.0% and 99.89% qualifies for a 10% monthly invoice credit."),
    PolicySpec("POL-SLA-T2", "SLA Credit Tier 2 (95.0-98.99%)", "sla_credit", ("98.0%", "97.5%", "96.0%", "tier 2 outage", "sla tier 2"), uptime_pct=99.0, credit_pct=25.0, summary="Monthly uptime between 95.0% and 98.99% qualifies for a 25% monthly invoice credit."),
    PolicySpec("POL-SLA-T3", "SLA Credit Tier 3 (<95.0%)", "sla_credit", ("94.0%", "92.0%", "90.0%", "tier 3 outage", "major outage", "sla tier 3"), uptime_pct=95.0, credit_pct=50.0, summary="Monthly uptime below 95.0% qualifies for a 50% monthly invoice credit (capped at 50%)."),
    PolicySpec("POL-RSP-P1", "P1 Critical Response SLA", "response_sla", ("p1", "sev1", "production down", "critical outage", "security breach"), sla_response_min=15, summary="P1 critical incidents receive 15-minute initial engineering response (24x7)."),
    PolicySpec("POL-RSP-P2", "P2 High Response SLA", "response_sla", ("p2", "sev2", "degraded", "high severity", "partial outage"), sla_response_min=60, summary="P2 high-severity incidents receive 60-minute initial response."),
    PolicySpec("POL-RSP-P3", "P3 Normal Response SLA", "response_sla", ("p3", "sev3", "configuration help", "normal priority", "bug report"), sla_response_min=240, summary="P3 standard tickets receive 240-minute (4-hour) business-hours response."),
    PolicySpec("POL-RSP-P4", "P4 Low Response SLA", "response_sla", ("p4", "sev4", "feature request", "billing question", "documentation"), sla_response_min=1440, summary="P4 low-priority requests receive 1440-minute (24-hour) response."),
)

HIPAA_ELIGIBLE_CODES: frozenset[str] = frozenset({
    "NS-CE-03", "NS-DB-02", "NS-SB-02", "NS-VK-01", "NS-AL-01", "NS-AG-02", "NS-DL-02", "NS-SP-02",
})
GDPR_EU_ELIGIBLE_CODES: frozenset[str] = frozenset({
    "NS-CP-02", "NS-CE-03", "NS-DB-02", "NS-SB-02", "NS-VK-01", "NS-AL-01", "NS-AG-02", "NS-DL-02", "NS-SP-01", "NS-SP-02",
})
FEDRAMP_ELIGIBLE_CODES: frozenset[str] = frozenset({"NS-VK-01", "NS-CE-03"})

COMPLIANCE_FACTS: tuple[str, ...] = (
    "SOC 2 Type II certified (annual external audit covering Security, Availability, and Confidentiality across all 18 NovaStack products).",
    "ISO/IEC 27001:2022 certified across all primary cloud and managed service regions (applies to all 18 NovaStack products, including EdgeBox appliances when managed via NovaStack Cloud).",
    "HIPAA BAA available exclusively on NovaCloud Enterprise, PulseDB Dedicated, StreamBus Dedicated, VaultKey HSM, AuditLog Shield, AI Gateway Scale, DataLake Hot, and Support Dedicated (NOT available on Core, Pro, Serverless, Standard, Starter, Cold, NetMesh VPN, Support Plus, or EdgeBox hardware).",
    "GDPR Standard Contractual Clauses (SCC) and EU-Frankfurt data residency included on NovaCloud Pro, NovaCloud Enterprise, PulseDB Dedicated, StreamBus Dedicated, VaultKey HSM, AuditLog Shield, AI Gateway Scale, DataLake Hot, Support Plus, and Support Dedicated (NOT included on NovaCloud Core, PulseDB Serverless, StreamBus Standard, AI Gateway Starter, NetMesh VPN, DataLake Cold, or EdgeBox hardware).",
    "FedRAMP Moderate authorization applies strictly to VaultKey HSM and NovaCloud Enterprise in the US-Gov region (no other NovaStack SKU carries FedRAMP authorization).",
)


def _alias_in_text(alias: str, text_low: str) -> bool:
    return re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", text_low) is not None


def volume_discount_pct(sku: SkuSpec, seats: int) -> float:
    if seats >= 100:
        return sku.vol_100_pct
    if seats >= 50:
        return sku.vol_50_pct
    if seats >= 10:
        return sku.vol_10_pct
    return 0.0


def compute_quote_option(sku: SkuSpec, seats: int, billing: str) -> dict[str, Any]:
    """Compute exact unit price, total USD, and effective discount % for a SKU/seat/billing combo."""
    vol_disc = volume_discount_pct(sku, seats)
    bill_lower = billing.strip().lower()
    if sku.is_hardware:
        unit = round(sku.monthly_price_usd * (1.0 - vol_disc / 100.0), 2)
        total = round(unit * seats, 2)
        eff_disc = round(vol_disc, 1)
        u_lbl = "unit" if seats == 1 else "units"
        label = f"One-time ({seats} {u_lbl})"
    else:
        ann_disc = sku.annual_discount_pct if bill_lower == "annual" else 0.0
        eff_factor = (1.0 - ann_disc / 100.0) * (1.0 - vol_disc / 100.0)
        eff_disc = round((1.0 - eff_factor) * 100.0, 1)
        unit = round(sku.monthly_price_usd * eff_factor, 2)
        months = 12 if bill_lower == "annual" else 1
        total = round(unit * seats * months, 2)
        s_lbl = "seat" if seats == 1 else "seats"
        label = f"{'Annual' if bill_lower == 'annual' else 'Monthly'} ({seats} {s_lbl})"
    return {
        "label": label,
        "list_unit_usd": round(sku.monthly_price_usd, 2),
        "unit_price_usd": unit,
        "total_usd": total,
        "discount_pct": eff_disc,
    }


def match_skus(text: str) -> list[SkuSpec]:
    low = (text or "").lower()
    scored: list[tuple[int, SkuSpec]] = []
    for sku in SKU_DB:
        best = max((len(a) for a in sku.aliases if _alias_in_text(a, low)), default=0)
        if best > 0 or sku.code.lower() in low:
            scored.append((max(best, len(sku.code) if sku.code.lower() in low else 0), sku))
    scored.sort(key=lambda t: t[0], reverse=True)
    out: list[SkuSpec] = []
    seen: set[str] = set()
    for _, sku in scored:
        if sku.code not in seen:
            seen.add(sku.code)
            out.append(sku)
    return out


_UPTIME_PCT_RE = re.compile(r"\b(\d{2}\.\d+)\s*%")


def match_policies(text: str) -> list[PolicySpec]:
    low = (text or "").lower()
    pol_map = {p.code: p for p in POLICY_DB}
    out: list[PolicySpec] = []
    seen: set[str] = set()

    def _add(pol: PolicySpec | None) -> None:
        if pol is not None and pol.code not in seen:
            seen.add(pol.code)
            out.append(pol)

    for pol in POLICY_DB:
        if pol.code.lower() in low or any(_alias_in_text(a, low) for a in pol.aliases):
            _add(pol)

    sku_hits = match_skus(text)
    has_hw_sku = any(s.is_hardware for s in sku_hits) or any(k in low for k in ("hardware", "edgebox", "appliance"))
    has_saas_sku = any(not s.is_hardware for s in sku_hits) or any(
        k in low for k in ("saas", "subscription", "software")
    )

    is_hw_return = any(k in low for k in ("return", "refund", "restocking", "send back")) and has_hw_sku
    if is_hw_return:
        _add(pol_map["POL-RET-HW"])
    elif any(k in low for k in ("refund", "cancel", "money back")) and has_saas_sku:
        _add(pol_map["POL-RET-SAAS"])

    has_warranty = "warranty" in low or "care plan" in low
    if has_warranty and any(k in low for k in ("extended", "36-month", "36 month", "care plan")):
        _add(pol_map["POL-WRN-EXT"])
    elif "warranty" in low or ("defect" in low and has_hw_sku):
        _add(pol_map["POL-WRN-STD"])

    if any(k in low for k in ("rma", "advance replacement", "cross-ship", "cross ship")):
        _add(pol_map["POL-RMA-ADV"])

    m_up = _UPTIME_PCT_RE.search(low)
    if m_up and any(k in low for k in ("uptime", "sla", "credit", "outage", "downtime", "availability")):
        u_val = float(m_up.group(1))
        if u_val < 95.0:
            _add(pol_map["POL-SLA-T3"])
        elif u_val < 99.0:
            _add(pol_map["POL-SLA-T2"])
        else:
            _add(pol_map["POL-SLA-T1"])
    elif "sla credit" in low or ("uptime" in low and "credit" in low):
        _add(pol_map["POL-SLA-T1"])

    return out


def match_policies_for_role(text: str, role: str) -> list[PolicySpec]:
    """Role-aware policy matcher preventing response SLA cues from shadowing policy_action rules."""
    hits = match_policies(text)
    r_low = (role or "").strip().lower()
    if r_low == "policy_action":
        non_rsp = [p for p in hits if p.category != "response_sla"]
        return non_rsp if non_rsp else hits
    if r_low == "ticket_triage":
        return [p for p in hits if p.category == "response_sla"]
    return hits


def lookup_sku_references(prompt: str) -> str:
    hits = match_skus(prompt)
    if not hits:
        return ""
    lines = ["VERIFIED NOVASTACK SKU CATALOG:"]
    for s in hits[:4]:
        kind = "one-time hardware" if s.is_hardware else f"$/mo (annual -{s.annual_discount_pct:g}%)"
        lines.append(
            f"- {s.name} [{s.code}]: ${s.monthly_price_usd:g} {kind} | "
            f"vol discounts: 10+={s.vol_10_pct:g}%, 50+={s.vol_50_pct:g}%, 100+={s.vol_100_pct:g}% | "
            f"quota: {s.quota} | overage: {s.overage}"
        )
    return "\n".join(lines)


def lookup_policy_references(prompt: str, role: str | None = None) -> str:
    hits = match_policies_for_role(prompt, role) if role else match_policies(prompt)
    lines: list[str] = []
    if hits:
        lines.append("VERIFIED NOVASTACK POLICIES & SLAs:")
        for p in hits[:5]:
            lines.append(f"- [{p.code}] {p.title}: {p.summary}")
    low = (prompt or "").lower()
    if (role or "").strip().lower() == "compliance_advisor" or any(
        kw in low for kw in ("soc", "iso", "hipaa", "gdpr", "fedramp", "compliance", "audit", "baa", "residency")
    ):
        lines.append("VERIFIED COMPLIANCE FACTS:")
        lines.extend(f"- {fact}" for fact in COMPLIANCE_FACTS)
    return "\n".join(lines)


def export_kb_json(out_path: Path) -> Path:
    """Serialize the complete SKU + policy + compliance knowledge base as JSON."""
    payload = {
        "vendor": "NovaStack",
        "license": "Apache-2.0",
        "skus": [asdict(s) for s in SKU_DB],
        "policies": [asdict(p) for p in POLICY_DB],
        "compliance": list(COMPLIANCE_FACTS),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_path
