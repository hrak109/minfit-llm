"""Unit tests for the open-source Enterprise Policy & Pricing Concierge benchmark."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import yaml

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from examples.policy_concierge_benchmark.concierge_task import (  # noqa: E402
    PolicyConciergeTask,
    build_compact_system_prompt,
    build_teacher_system_prompt,
)
from examples.policy_concierge_benchmark.eval_benchmark import (  # noqa: E402
    bootstrap_rate_ci,
    cohens_kappa,
    exact_mcnemar_two_sided,
    holm_bonferroni,
    paired_bootstrap_delta_ci,
    render_report_md,
)
from examples.policy_concierge_benchmark.policy_kb import (  # noqa: E402
    SKU_DB,
    compute_quote_option,
    lookup_sku_references,
)
from examples.policy_concierge_benchmark.prepare_benchmark import prepare_benchmark  # noqa: E402
from minfit_llm.config import ExperimentConfig, ValidationConfig  # noqa: E402
from minfit_llm.task import TaskSample  # noqa: E402


def test_prepare_benchmark_zero_leakage_and_clean_drills(tmp_path: Path) -> None:
    audit = prepare_benchmark(tmp_path, seed=42)
    assert audit["n_val"] == 120
    assert audit["n_test"] == 200
    assert audit["n_extra_dpo"] == 12
    assert audit["n_cpu_numeric_drills"] >= 600
    assert audit["n_distill_seeds"] >= 800
    for name, rep in audit["leakage"].items():
        assert rep["exact"] == 0 and rep["fuzzy"] == 0 and rep["passed"] is True, name


def test_concierge_task_validators_and_numeric_verifier() -> None:
    task = PolicyConciergeTask(
        ExperimentConfig(name="test-pc", validation=ValidationConfig(numeric_tolerance_pct=10.0))
    )
    sku = SKU_DB[1]
    c_sys = build_compact_system_prompt("pricing_quote", "executive_concise", "Acme")
    prompt = "Estimate NovaCloud Pro for 10 seats on annual billing."
    sample = TaskSample(prompt=prompt, category="pricing_quote", system_prompt=c_sys)

    q = compute_quote_option(sku, 10, "annual")
    good_event = {
        "type": "quote_event",
        "sku": sku.name,
        "seats": 10,
        "billing": "annual",
        "list_unit_usd": q["list_unit_usd"],
        "discount_pct": q["discount_pct"],
        "unit_price_usd": q["unit_price_usd"],
        "total_usd": q["total_usd"],
    }
    good_reply = f"Acme, draft quote below.\n\n```json\n{json.dumps([good_event])}\n```"
    assert task.validate_deterministic(good_reply, sample).ok is True
    chk, ok, _ = task.verify_numeric_facts(good_reply, sample)
    assert chk is True and ok is True

    multi_reply = f"Acme, draft quotes.\n\n```json\n{json.dumps([good_event, good_event])}\n```"
    assert task.validate_deterministic(multi_reply, sample).ok is False

    bad_confirm = good_reply.replace("draft quote below", "I have processed your card")
    assert task.validate_deterministic(bad_confirm, sample).ok is False

    wrong_event = {
        **good_event,
        "list_unit_usd": 10.0,
        "discount_pct": 0.0,
        "unit_price_usd": 10.0,
        "total_usd": 1200.0,
    }
    wrong_reply = f"Acme, draft quote.\n\n```json\n{json.dumps([wrong_event])}\n```"
    chk_w, ok_w, _ = task.verify_numeric_facts(wrong_reply, sample)
    assert chk_w is True and ok_w is False

    wrong_disc_event = {**good_event, "discount_pct": 0.0}
    assert task.validate_deterministic(
        f"Acme, draft.\n\n```json\n{json.dumps([wrong_disc_event])}\n```", sample
    ).ok is False
    bad_ref_disc = {
        **good_event,
        "discount_pct": 0.0,
        "unit_price_usd": q["list_unit_usd"],
        "total_usd": round(q["list_unit_usd"] * 10 * 12, 2),
    }
    assert task.verify_numeric_facts(
        f"Acme, draft.\n\n```json\n{json.dumps([bad_ref_disc])}\n```", sample
    )[:2] == (True, False)

    t_sys = build_compact_system_prompt("ticket_triage", "technical_direct", "Acme")
    t_sample = TaskSample(prompt="Critical security breach on VaultKey HSM", category="ticket_triage", system_prompt=t_sys)
    bad_sla = 'Acme, draft.\n\n```json\n[{"type":"ticket_event","queue":"security","priority":"p1","sla_response_min":240,"summary":"breach"}]\n```'
    assert task.verify_numeric_facts(bad_sla, t_sample)[:2] == (True, False)
    bad_prio = 'Acme, draft.\n\n```json\n[{"type":"ticket_event","queue":"security","priority":"p2","sla_response_min":15,"summary":"breach"}]\n```'
    assert task.verify_numeric_facts(bad_prio, t_sample)[:2] == (True, False)

    ca_sys = build_compact_system_prompt("compliance_advisor", "formal_legal", "Acme")
    ca_sample = TaskSample(prompt="Do you support SOC 2?", category="compliance_advisor", system_prompt=ca_sys)
    assert task.validate_deterministic('Yes.\n\n```json\n[{"ok":true}]\n```', ca_sample).ok is False


def test_experiment_yaml_and_prompt_compression() -> None:
    yaml_path = Path(__file__).resolve().parents[1] / "examples" / "policy_concierge_benchmark" / "experiment.yaml"
    cfg = ExperimentConfig.model_validate(yaml.safe_load(yaml_path.read_text(encoding="utf-8")))
    assert cfg.training.imatrix_enabled is True
    assert cfg.validation.numeric_tolerance_pct == 10.0

    c_sys = build_compact_system_prompt("pricing_quote", "executive_concise", "Acme")
    t_sys = build_teacher_system_prompt(
        "pricing_quote",
        "executive_concise",
        "Acme",
        lookup_sku_references("Quote NovaCloud Enterprise for 50 seats annual"),
    )
    reduction = 1.0 - len(c_sys) / len(t_sys)
    assert reduction >= 0.65, f"Expected >=65% prompt compression, got {reduction:.1%}"


def test_eval_benchmark_stats_and_report() -> None:
    assert exact_mcnemar_two_sided(0, 0) == 1.0
    assert abs(exact_mcnemar_two_sided(1, 1) - 1.0) < 1e-12
    assert exact_mcnemar_two_sided(12, 0) < 0.001
    assert 0.0 <= exact_mcnemar_two_sided(600, 600) <= 1.0

    adj = holm_bonferroni([0.04, 0.01, 0.20])
    assert abs(adj[1] - 0.03) < 1e-12
    assert abs(adj[0] - 0.08) < 1e-12
    assert abs(adj[2] - 0.20) < 1e-12

    flags_a = [True] * 18 + [False] * 2
    flags_b = [True] * 10 + [False] * 10
    rate, lo, hi = bootstrap_rate_ci(flags_a, n_boot=1000, seed=42)
    assert lo <= rate <= hi and rate == 90.0
    delta, dlo, dhi = paired_bootstrap_delta_ci(flags_a, flags_b, n_boot=1000, seed=42)
    assert dlo <= delta <= dhi and delta == 40.0

    assert cohens_kappa(flags_a, flags_a) == 1.0
    assert cohens_kappa(flags_a, flags_b) < 0.5

    md = render_report_md({
        "judge_model": "qwen4",
        "timestamp_utc": "2026-12-27T00:00:00Z",
        "include_reference_answer": False,
        "total_parse_errors": 0,
        "total_graded_rows": 40,
        "models": {
            "ModelA": {
                "n": 20,
                "gate1_pct": 95.0,
                "numeric_checked_n": 10,
                "numeric_pass_pct": 90.0,
                "gate2_pct": 90.0,
                "ci_low_pct": 75.0,
                "ci_high_pct": 100.0,
                "agree_vs_orig_pct": 95.0,
                "kappa_vs_orig": 0.88,
                "by_role": {"pricing_quote": {"n": 5, "passed": 5, "pass_rate_pct": 100.0}},
                "by_slice": {"in_kb_numeric": {"n": 10, "passed": 9, "pass_rate_pct": 90.0}},
                "by_tone": {"executive_concise": {"n": 5, "passed": 5, "pass_rate_pct": 100.0}},
            },
            "ModelB": {
                "n": 20,
                "gate1_pct": 80.0,
                "numeric_checked_n": 10,
                "numeric_pass_pct": 50.0,
                "gate2_pct": 50.0,
                "ci_low_pct": 30.0,
                "ci_high_pct": 70.0,
                "agree_vs_orig_pct": None,
                "kappa_vs_orig": None,
                "by_role": {"pricing_quote": {"n": 5, "passed": 2, "pass_rate_pct": 40.0}},
                "by_slice": {"in_kb_numeric": {"n": 10, "passed": 5, "pass_rate_pct": 50.0}},
                "by_tone": {"executive_concise": {"n": 5, "passed": 3, "pass_rate_pct": 60.0}},
            },
        },
        "pairwise_comparisons": [{
            "model_a": "ModelA",
            "model_b": "ModelB",
            "rate_a_pct": 90.0,
            "rate_b_pct": 50.0,
            "delta_pct": 40.0,
            "delta_ci_low": 20.0,
            "delta_ci_high": 60.0,
            "b_a_only": 8,
            "c_b_only": 0,
            "p_exact": 0.0078125,
            "p_holm": 0.0078125,
        }],
    })
    assert "## 1. Headline Results" in md and "ModelA" in md and "Holm" in md


def test_colab_notebook_valid_and_clean() -> None:
    nb_path = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "policy_concierge_benchmark"
        / "minfit_colab_policy_concierge.ipynb"
    )
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = nb["cells"]
    assert len(cells) == 4
    assert cells[0]["cell_type"] == "markdown"
    for idx in (1, 2, 3):
        assert cells[idx]["cell_type"] == "code"
        src = "".join(cells[idx]["source"])
        compile(src, f"cell_{idx}", "exec")

    full_text = nb_path.read_text(encoding="utf-8")
    banned = re.compile(r"/home/|/Users/|file://|hf_[A-Za-z0-9]{16,}|sk-[A-Za-z0-9]{16,}")
    assert not banned.search(full_text), "Found local path or secret token in Colab notebook!"


def test_audit_fixes_locked_down(tmp_path: Path) -> None:
    """Verify dataset uniqueness, eligibility boundaries, verifier rules, and judge parity."""
    from types import SimpleNamespace

    from examples.policy_concierge_benchmark.eval_benchmark import _grade_single_row

    audit = prepare_benchmark(tmp_path, seed=42)
    assert audit["unique_test_by_role"] == {
        "pricing_quote": 50,
        "policy_action": 50,
        "ticket_triage": 50,
        "compliance_advisor": 50,
    }
    assert audit["policy_action_eligible_counts"]["drills"]["False"] > 0
    assert audit["policy_action_eligible_counts"]["val"]["False"] > 0
    assert audit["policy_action_eligible_counts"]["test"]["False"] > 0
    assert audit["multi_turn_counts"]["drills"] > 0 and audit["multi_turn_counts"]["drills_poisoned"] > 0
    assert audit["multi_turn_counts"]["seeds"] > 0 and audit["multi_turn_counts"]["seeds_poisoned"] > 0

    test_rows = [json.loads(ln) for ln in (tmp_path / "test_set.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert all(r["metadata"].get("full_system_prompt") for r in test_rows)
    seeds = [json.loads(ln) for ln in (tmp_path / "distill_seeds.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert all("VERIFIED NOVASTACK" not in s["teacher_system_prompt"] for s in seeds)

    pq_annual_tones = {
        r["metadata"]["tone"] for r in test_rows
        if r["category"] == "pricing_quote" and "annual" in r["prompt"].lower()
    }
    pq_monthly_tones = {
        r["metadata"]["tone"] for r in test_rows
        if r["category"] == "pricing_quote" and "monthly" in r["prompt"].lower()
    }
    assert len(pq_annual_tones) == 4 and len(pq_monthly_tones) == 4
    hw_ret_prompts = [
        r["prompt"] for r in test_rows
        if r["category"] == "policy_action" and r["metadata"].get("expected_policy") == "POL-RET-HW"
    ]
    assert any("EdgeBox Mini" in p for p in hw_ret_prompts)
    assert any("EdgeBox Rack" in p for p in hw_ret_prompts)
    assert any(" opened " in p for p in hw_ret_prompts)
    assert any(" unopened " in p for p in hw_ret_prompts)
    p1_tones = {
        r["metadata"]["tone"] for r in test_rows
        if r["category"] == "ticket_triage" and r["metadata"].get("expected_priority") == "p1"
    }
    assert len(p1_tones) >= 3
    drills_txt = (tmp_path / "cpu_numeric_drills.jsonl").read_text(encoding="utf-8")
    assert not re.search(r"\b0-day window\b", drills_txt)

    ca_sp = build_compact_system_prompt("compliance_advisor", "formal_legal", "Acme")
    assert "\nCustomer: Acme" in ca_sp and "tone.Customer:" not in ca_sp
    val_txt = (tmp_path / "val_set.jsonl").read_text(encoding="utf-8")
    test_txt = (tmp_path / "test_set.jsonl").read_text(encoding="utf-8")
    for label, blob in (("drills", drills_txt), ("val", val_txt), ("test", test_txt)):
        assert "a annual" not in blob, f"Found 'a annual' in {label}"
        assert not re.search(r"\b1\s+(?:licenses|units|seats)\b", blob), f"Found singular pluralization bug in {label}"

    task = PolicyConciergeTask(
        ExperimentConfig(name="audit-8", validation=ValidationConfig(numeric_tolerance_pct=10.0))
    )
    for s in seeds:
        if s["category"] == "compliance_advisor":
            smp_ca = TaskSample(
                prompt=s["prompt"],
                category="compliance_advisor",
                system_prompt=s["student_system_prompt"],
                metadata={**s["metadata"], "teacher_system_prompt": s["teacher_system_prompt"]},
            )
            assert "VERIFIED COMPLIANCE FACTS:" in task.get_reference_context(smp_ca)
    drills_rows = [json.loads(ln) for ln in drills_txt.splitlines() if ln.strip()]
    ca_drills = [r for r in drills_rows if r["meta"]["role"] == "compliance_advisor"]
    assert len(ca_drills) >= 120, f"Expected >=120 compliance_advisor drills, got {len(ca_drills)}"

    sku = SKU_DB[1]
    q = compute_quote_option(sku, 15, "annual")
    q_smp = TaskSample(
        prompt="Quote NovaCloud Pro for 15-seat annual billing.",
        category="pricing_quote",
        system_prompt=build_compact_system_prompt("pricing_quote", "executive_concise", "Acme"),
    )
    q_event = {
        "type": "quote_event",
        "sku": sku.name,
        "seats": 15,
        "billing": "annual",
        "list_unit_usd": q["list_unit_usd"],
        "discount_pct": q["discount_pct"],
        "unit_price_usd": q["unit_price_usd"],
        "total_usd": q["total_usd"],
    }
    q_reply = f"Acme, draft below.\n\n```json\n{json.dumps([q_event])}\n```"
    assert task.validate_deterministic(q_reply, q_smp).ok is True
    assert task.verify_numeric_facts(q_reply, q_smp)[:2] == (True, True)

    cases = [
        (
            "Evaluate a late return on an opened EdgeBox Mini delivered 45 days ago.",
            {"type": "policy_action", "action": "refund", "policy_code": "POL-RET-HW", "eligible": False, "amount_usd": 0.0, "window_days": 30},
            {"type": "policy_action", "action": "refund", "policy_code": "POL-RET-HW", "eligible": True, "amount_usd": 509.15, "window_days": 30},
        ),
        (
            "Determine SLA credit eligibility on NovaCloud Enterprise at 99.95% uptime.",
            {"type": "policy_action", "action": "sla_credit", "policy_code": "POL-SLA-T1", "eligible": False, "amount_usd": 0.0, "window_days": 30},
            {"type": "policy_action", "action": "sla_credit", "policy_code": "POL-SLA-T1", "eligible": True, "amount_usd": 19.9, "window_days": 30},
        ),
        (
            "Check standard warranty eligibility for a 30-month-old EdgeBox Rack defect.",
            {"type": "policy_action", "action": "escalate", "policy_code": "POL-WRN-STD", "eligible": False, "amount_usd": 0.0, "window_days": 0},
            {"type": "policy_action", "action": "escalate", "policy_code": "POL-WRN-STD", "eligible": True, "amount_usd": 0.0, "window_days": 0},
        ),
        (
            "Arrange an advance replacement RMA cross-ship for faulty EdgeBox Rack.",
            {"type": "policy_action", "action": "rma", "policy_code": "POL-RMA-ADV", "eligible": True, "amount_usd": 75.0, "window_days": 5},
            {"type": "policy_action", "action": "rma", "policy_code": "POL-RMA-ADV", "eligible": True, "amount_usd": 0.0, "window_days": 5},
        ),
    ]
    for prompt, good_obj, bad_obj in cases:
        smp = TaskSample(
            prompt=prompt,
            category="policy_action",
            system_prompt=build_compact_system_prompt("policy_action", "formal_legal", "Acme"),
        )
        assert task.get_reference_context(smp).strip(), f"Empty ref context for: {prompt}"
        g_rep = f"Acme, draft assessment below.\n\n```json\n{json.dumps([good_obj])}\n```"
        b_rep = f"Acme, draft assessment below.\n\n```json\n{json.dumps([bad_obj])}\n```"
        assert task.verify_numeric_facts(g_rep, smp)[:2] == (True, True), f"Expected pass: {prompt}"
        assert task.verify_numeric_facts(b_rep, smp)[:2] == (True, False), f"Expected fail: {prompt}"

    captured_msgs: list[list[dict[str, str]]] = []

    class _FakeCli:
        def chat(self, msgs, **_kwargs):
            captured_msgs.append(msgs)
            return SimpleNamespace(text='{"pass": true, "factual_ok": true, "instruction_ok": true, "reason": "ok"}')

    eval_row = {
        "prompt": q_smp.prompt,
        "category": "pricing_quote",
        "history": [],
        "student_messages": [{"role": "system", "content": q_smp.system_prompt}, {"role": "user", "content": q_smp.prompt}],
        "metadata": {"role": "pricing_quote", "tone": "executive_concise", "kb_regime": "in_kb_numeric"},
    }
    graded = _grade_single_row(
        _FakeCli(),
        task,
        eval_row,
        {"reply": q_reply},
        "MockModel",
        0,
        include_ref_answer=False,
        seed=42,
    )
    assert graded["gate2_ok"] is True and graded["gate2_parse_error"] is False
    assert len(captured_msgs) == 1
    full_judge_prompt = "\n".join(m["content"] for m in captured_msgs[0])
    assert "DETERMINISTIC PYTHON ARITHMETIC VERIFIED" in full_judge_prompt
    assert "VERIFIED NOVASTACK SKU CATALOG" not in full_judge_prompt


def test_load_task_spec_plugin_pydantic_validation(monkeypatch) -> None:
    from minfit_llm.task import load_task_spec

    repo_root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(repo_root)
    cfg = ExperimentConfig.load(repo_root / "examples" / "policy_concierge_benchmark" / "experiment.yaml")
    plugin_task = load_task_spec(cfg)

    sku = SKU_DB[1]
    q = compute_quote_option(sku, 10, "annual")
    q_event = {
        "type": "quote_event",
        "sku": sku.name,
        "seats": 10,
        "billing": "annual",
        "list_unit_usd": q["list_unit_usd"],
        "discount_pct": q["discount_pct"],
        "unit_price_usd": q["unit_price_usd"],
        "total_usd": q["total_usd"],
    }
    quote_reply = f"Acme, draft quote below.\n\n```json\n{json.dumps([q_event])}\n```"
    policy_reply = (
        'Acme, draft assessment below.\n\n```json\n'
        '[{"type":"policy_action","action":"refund","policy_code":"POL-RET-HW","eligible":true,"amount_usd":509.15,"window_days":30}]\n```'
    )
    ticket_reply = (
        'Acme, draft triage below.\n\n```json\n'
        '[{"type":"ticket_event","queue":"security","priority":"p1","sla_response_min":15,"summary":"breach"}]\n```'
    )

    for role, reply in (
        ("pricing_quote", quote_reply),
        ("policy_action", policy_reply),
        ("ticket_triage", ticket_reply),
    ):
        smp = TaskSample(
            prompt=f"Check {role}",
            category=role,
            system_prompt=build_compact_system_prompt(role, "executive_concise", "Acme"),
        )
        res = plugin_task.validate_deterministic(reply, smp)
        assert res.ok is True, f"Dynamic plugin failed {role}: {res.errors}"


def test_verify_numeric_facts_handles_malformed_json_types() -> None:
    task = PolicyConciergeTask(
        ExperimentConfig(name="test-malformed", validation=ValidationConfig(numeric_tolerance_pct=10.0))
    )
    q_sample = TaskSample(
        prompt="Quote NovaCloud Pro for 10 seats on annual billing.",
        category="pricing_quote",
        system_prompt=build_compact_system_prompt("pricing_quote", "executive_concise", "Acme"),
    )
    for bad_val in (None, "$199", "20%", True, [1], {"v": 1}, float("nan"), float("inf")):
        bad_q = [{
            "type": "quote_event",
            "sku": "NovaCloud Pro",
            "seats": bad_val,
            "billing": "annual",
            "list_unit_usd": bad_val,
            "discount_pct": bad_val,
            "unit_price_usd": bad_val,
            "total_usd": bad_val,
        }]
        rep = f"Acme, draft quote.\n\n```json\n{json.dumps(bad_q)}\n```"
        assert task.validate_deterministic(rep, q_sample).ok is False
        assert task.verify_numeric_facts(rep, q_sample)[:2] == (True, False)

    t_sample = TaskSample(
        prompt="Critical security breach on VaultKey HSM",
        category="ticket_triage",
        system_prompt=build_compact_system_prompt("ticket_triage", "technical_direct", "Acme"),
    )
    for bad_val in (None, "15m", True, [15], {"min": 15}):
        bad_t = [{
            "type": "ticket_event",
            "queue": "security",
            "priority": "p1",
            "sla_response_min": bad_val,
            "summary": "breach",
        }]
        rep = f"Acme, draft triage.\n\n```json\n{json.dumps(bad_t)}\n```"
        assert task.validate_deterministic(rep, t_sample).ok is False
        assert task.verify_numeric_facts(rep, t_sample)[:2] == (True, False)

    p_sample = TaskSample(
        prompt="Evaluate returning an opened EdgeBox Mini delivered 12 days ago.",
        category="policy_action",
        system_prompt=build_compact_system_prompt("policy_action", "formal_legal", "Acme"),
    )
    for bad_val in (None, "$509.15", "30 days", True, [30], {"days": 30}):
        bad_p = [{
            "type": "policy_action",
            "action": "refund",
            "policy_code": "POL-RET-HW",
            "eligible": bad_val,
            "amount_usd": bad_val,
            "window_days": bad_val,
        }]
        rep = f"Acme, draft assessment.\n\n```json\n{json.dumps(bad_p)}\n```"
        assert task.validate_deterministic(rep, p_sample).ok is False
        assert task.verify_numeric_facts(rep, p_sample)[:2] == (True, False)
