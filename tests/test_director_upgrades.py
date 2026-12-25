"""Unit tests for paired bootstrap delta CI, adaptive DPO schedule, and zero-shot base evaluation."""
from __future__ import annotations

import json
from pathlib import Path

from minfit_llm.config import (
    DataConfig,
    EndpointConfig,
    ExperimentConfig,
    SizingTargets,
    TrainingConfig,
    ValidationConfig,
)
from minfit_llm.engine.orchestrator import AdaptiveSizingEngine, LocalQLoRABackend, ModelBackend
from minfit_llm.models.registry import MODEL_REGISTRY, ModelSpec
from minfit_llm.reporting.report import render_leaderboard_md
from minfit_llm.reporting.stats import paired_bootstrap_delta_ci
from minfit_llm.train.qlora import apply_rpo_regularization, compute_effective_dpo_schedule


def test_paired_bootstrap_delta_ci():
    same = paired_bootstrap_delta_ci([True, False, True, True], [True, False, True, True])
    assert same == (0.0, 0.0, 0.0)

    delta, lo, hi = paired_bootstrap_delta_ci([True] * 20, [False] * 20)
    assert delta == 100.0 and lo == 100.0 and hi == 100.0

    d_ab, lo_ab, hi_ab = paired_bootstrap_delta_ci([True, True, False, True] * 10, [False, True, False, False] * 10)
    d_ba, lo_ba, hi_ba = paired_bootstrap_delta_ci([False, True, False, False] * 10, [True, True, False, True] * 10)
    assert d_ab == -d_ba
    assert abs(lo_ab + hi_ba) < 1e-6


def test_compute_effective_dpo_schedule():
    cfg = TrainingConfig(dpo_epochs=2, dpo_batch_size=2, dpo_grad_accum=4, dpo_min_steps=16)
    # 51 pairs at eff_bs=8 would be only ~13 steps -> scheduler lowers grad_accum to hit >=16 steps
    ep_small, ga_small = compute_effective_dpo_schedule(51, cfg)
    eff_bs_small = cfg.dpo_batch_size * ga_small
    steps_small = (51 * ep_small + eff_bs_small - 1) // eff_bs_small
    assert steps_small >= 16
    assert eff_bs_small >= 2

    # 500 pairs already exceeds min_steps -> defaults preserved
    ep_big, ga_big = compute_effective_dpo_schedule(500, cfg)
    assert (ep_big, ga_big) == (2, 4)


class _ZeroShotFakeBackend(ModelBackend):
    def __init__(self, base_reply: str, sft_reply: str):
        self.base_reply = base_reply
        self.sft_reply = sft_reply
        self.train_sft_calls = 0

    def preflight_check(self, spec: ModelSpec, eval_rows: list[dict]) -> tuple[bool, float, str]:
        return True, 100.0, "ok"

    def ensure_base_model(self, spec: ModelSpec) -> bool:
        return True

    def train_sft(self, spec: ModelSpec, train_jsonl: Path, out_dir: Path) -> Path:
        self.train_sft_calls += 1
        final = out_dir / "final"
        final.mkdir(parents=True, exist_ok=True)
        (final / "adapter_config.json").write_text("{}", encoding="utf-8")
        return final

    def train_dpo(self, spec: ModelSpec, dpo_jsonl: Path, base_adapter: Path, out_dir: Path) -> Path:
        final = out_dir / "final"
        final.mkdir(parents=True, exist_ok=True)
        (final / "adapter_config.json").write_text("{}", encoding="utf-8")
        return final

    def export_student(self, spec: ModelSpec, adapter_dir: Path, out_dir: Path, tag: str) -> tuple[str, float]:
        out_dir.mkdir(parents=True, exist_ok=True)
        return tag, 1.0

    def generate_reply(self, served_tag: str, messages: list[dict[str, str]]) -> tuple[str, float]:
        if ":" in served_tag and not served_tag.endswith(("-l0", "-l1")):
            return self.base_reply, 120.0
        return self.sft_reply, 100.0


def _write_tiny_dataset(tmp_path: Path) -> tuple[Path, Path]:
    tr = tmp_path / "train.jsonl"
    ev = tmp_path / "eval.jsonl"
    rows = [{"prompt": f"p{i}", "answer": "OK", "category": "cat"} for i in range(4)]
    tr.write_text("\n".join(json.dumps(r) for r in rows[:2]) + "\n", encoding="utf-8")
    ev.write_text("\n".join(json.dumps(r) for r in rows[2:]) + "\n", encoding="utf-8")
    return tr, ev


def test_eval_zero_shot_base_early_exit(tmp_path: Path):
    tr, ev = _write_tiny_dataset(tmp_path)
    cfg = ExperimentConfig(
        name="zs-pass",
        output_dir=str(tmp_path / "run_pass"),
        students=["llama3.2-1b"],
        data=DataConfig(mode="prompt_answer_pairs", train_path=str(tr), eval_path=str(ev)),
        validation=ValidationConfig(required_patterns=["^OK$"], semantic_judge=False),
        targets=SizingTargets(
            min_accuracy_pct=90.0,
            max_p95_latency_ms=5000.0,
            eval_zero_shot_base=True,
            max_loops_per_model=2,
        ),
    )
    backend = _ZeroShotFakeBackend(base_reply="OK", sft_reply="OK")
    engine = AdaptiveSizingEngine(cfg, backend=backend, teacher_fn=lambda _: "OK", progress_cb=lambda _: None)
    summary = engine.run()
    assert backend.train_sft_calls == 0
    assert summary["winner_model"] == "llama3.2-1b"
    assert summary["winner_loop"] == -1
    assert summary["history"][0]["decision"] == "SLA_MET_ZERO_SHOT"
    md = render_leaderboard_md(summary)
    assert "Base (0-shot)" in md


def test_eval_zero_shot_base_then_sft_lift(tmp_path: Path):
    tr, ev = _write_tiny_dataset(tmp_path)
    cfg = ExperimentConfig(
        name="zs-lift",
        output_dir=str(tmp_path / "run_lift"),
        students=["llama3.2-1b"],
        data=DataConfig(mode="prompt_answer_pairs", train_path=str(tr), eval_path=str(ev)),
        validation=ValidationConfig(required_patterns=["^OK$"], semantic_judge=False),
        targets=SizingTargets(
            min_accuracy_pct=90.0,
            max_p95_latency_ms=5000.0,
            eval_zero_shot_base=True,
            max_loops_per_model=2,
        ),
    )
    backend = _ZeroShotFakeBackend(base_reply="WRONG", sft_reply="OK")
    engine = AdaptiveSizingEngine(cfg, backend=backend, teacher_fn=lambda _: "OK", progress_cb=lambda _: None)
    summary = engine.run()
    assert backend.train_sft_calls == 1
    assert len(summary["history"]) == 2
    assert summary["history"][0]["loop"] == -1
    assert summary["history"][0]["pass_rate_pct"] == 0.0
    assert summary["history"][1]["loop"] == 0
    assert summary["history"][1]["delta_pct"] == 100.0
    assert summary["history"][1]["mcnemar"] is not None
    assert summary["winner_loop"] == 0


def test_apply_rpo_regularization_legacy_and_modern_trl():
    class _LegacyDPOConfig:
        def __init__(self, rpo_alpha: float = 0.0, learning_rate: float = 1e-5):
            pass

    class _ModernDPOConfig:
        def __init__(
            self,
            loss_type: str | list[str] = "sigmoid",
            loss_weights: list[float] | None = None,
            learning_rate: float = 1e-5,
        ):
            pass

    base = {"learning_rate": 1.5e-5}
    legacy = apply_rpo_regularization(base, _LegacyDPOConfig, 0.2)
    assert legacy == {"learning_rate": 1.5e-5, "rpo_alpha": 0.2}

    modern = apply_rpo_regularization(base, _ModernDPOConfig, 0.2)
    assert modern == {
        "learning_rate": 1.5e-5,
        "loss_type": ["sigmoid", "sft"],
        "loss_weights": [1.0, 0.2],
    }

    noop = apply_rpo_regularization(base, _ModernDPOConfig, 0.0)
    assert noop == base


def test_preflight_check_drops_single_cold_start_spike(monkeypatch):
    from types import SimpleNamespace

    cfg = ExperimentConfig(
        name="pf-test",
        students=["llama3.2-1b"],
        student_inference=EndpointConfig(provider="ollama", max_tokens=512),
        targets=SizingTargets(max_p95_latency_ms=5000.0, preflight_latency_check=True),
    )
    backend = LocalQLoRABackend(cfg)
    spec = MODEL_REGISTRY["llama3.2-1b"]
    eval_rows = [{"student_messages": [{"role": "user", "content": f"q{i}"}]} for i in range(5)]

    calls: list[dict] = []
    monkeypatch.setattr(backend, "warmup_model", lambda tag: None)

    def _cold_spike_chat(messages, model=None, temperature=0.0, max_tokens=None):
        calls.append({"max_tokens": max_tokens})
        lat = 6500.0 if len(calls) == 1 else 250.0
        return SimpleNamespace(text="ok", latency_ms=lat)

    monkeypatch.setattr(backend.client, "chat", _cold_spike_chat)
    ok, p95, reason = backend.preflight_check(spec, eval_rows)
    assert ok is True and reason == "ok" and p95 < 1000.0
    assert all(c["max_tokens"] == 64 for c in calls)

    # Steady-state slow model must still be pruned
    calls.clear()

    def _always_slow_chat(messages, model=None, temperature=0.0, max_tokens=None):
        calls.append({"max_tokens": max_tokens})
        return SimpleNamespace(text="ok", latency_ms=7000.0)

    monkeypatch.setattr(backend.client, "chat", _always_slow_chat)
    ok2, p95_2, reason2 = backend.preflight_check(spec, eval_rows)
    assert ok2 is False and p95_2 == 7000.0 and "exceeds_limit" in reason2

    # Throughput-based pruning catches slow tok/s even when short-probe latency looks fine
    cfg_tps = ExperimentConfig(
        name="pf-tps-test",
        students=["llama3.2-1b"],
        student_inference=EndpointConfig(provider="ollama", max_tokens=512),
        targets=SizingTargets(min_tokens_per_sec=100.0, max_p95_latency_ms=5000.0, preflight_latency_check=True),
    )
    backend_tps = LocalQLoRABackend(cfg_tps)
    monkeypatch.setattr(backend_tps, "warmup_model", lambda tag: None)
    monkeypatch.setattr(
        backend_tps.client,
        "chat",
        lambda messages, model=None, temperature=0.0, max_tokens=None: SimpleNamespace(
            text="ok", latency_ms=400.0, tokens_per_sec=40.0, ttft_ms=50.0
        ),
    )
    ok3, _p95_3, reason3 = backend_tps.preflight_check(spec, eval_rows)
    assert ok3 is False and "preflight_tps_" in reason3


def test_unified_gate2_messages_and_eval_temperature_default():
    from minfit_llm.eval.validators import build_gate2_messages
    from minfit_llm.task import TaskSample

    assert ValidationConfig().eval_temperature == 0.0

    sample = TaskSample(
        prompt="How many calories in oatmeal?",
        answer="190 kcal",
        category="nutrition",
        system_prompt="Role: cal_tracker | Tone: concise",
        history=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
    )
    msgs = build_gate2_messages(sample, "190 kcal", "Check facts.", reference_context="Oatmeal = 190 kcal")
    assert "Grounded Domain Reference:\nOatmeal = 190 kcal" in msgs[1]["content"]
    assert "Prior Conversation History" in msgs[1]["content"]
    assert "strict binary QA judge" in msgs[0]["content"]

    # Avoid duplicating reference_context if it is already embedded inline in system_prompt
    inline_sample = TaskSample(
        prompt="How many calories in oatmeal?",
        answer="190 kcal",
        category="nutrition",
        system_prompt="Role: cal_tracker\nRef:\nOatmeal = 190 kcal",
    )
    inline_msgs = build_gate2_messages(inline_sample, "190 kcal", "Check facts.", reference_context="Oatmeal = 190 kcal")
    assert "Grounded Domain Reference:" not in inline_msgs[1]["content"]

    # Zero-circularity mode omits Reference Answer while keeping Task Specification & Grounded Reference
    nocirc_msgs = build_gate2_messages(
        sample,
        "190 kcal",
        "Check facts.",
        reference_context="Oatmeal = 190 kcal",
        include_reference_answer=False,
    )
    assert "Reference Answer" not in nocirc_msgs[1]["content"]
    assert "Task Specification:" in nocirc_msgs[1]["content"]
    assert "Grounded Domain Reference:\nOatmeal = 190 kcal" in nocirc_msgs[1]["content"]
