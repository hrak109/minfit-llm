"""End-to-end tests for AdaptiveSizingEngine (ascending & binary search, pruning, stopping, stats, router calibration)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from minfit_llm.config import DataConfig, ExperimentConfig, SizingTargets, ValidationConfig
from minfit_llm.engine.orchestrator import AdaptiveSizingEngine
from minfit_llm.models.registry import ModelSpec
from minfit_llm.reporting.stats import bootstrap_ci, mcnemar_test
from minfit_llm.router.onnx_router import calibrate_temperature, sweep_routing_threshold


class _MockBackend:
    """Deterministic mock backend simulating per-(model, loop) accuracy and latency."""

    def __init__(self, acc_schedule: dict[tuple[str, int], float], latency_by_model: dict[str, float]):
        self.acc_schedule = acc_schedule
        self.latency_by_model = latency_by_model
        self.eval_call_counts: dict[str, int] = {}

    def preflight_check(self, spec: ModelSpec, eval_rows: list[dict]) -> tuple[bool, float, str]:
        lat = self.latency_by_model.get(spec.key, 500.0)
        if lat > 4000.0:
            return False, lat, "preflight_too_slow"
        return True, lat, "ok"

    def train_sft(self, spec: ModelSpec, train_jsonl: Path, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir

    def train_dpo(self, spec: ModelSpec, dpo_jsonl: Path, base_adapter: Path, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir

    def export_student(self, spec: ModelSpec, adapter_dir: Path, out_dir: Path, tag: str) -> tuple[str, float]:
        out_dir.mkdir(parents=True, exist_ok=True)
        return tag, spec.est_q4_size_gb

    def generate_reply(self, served_tag: str, messages: list[dict[str, str]]) -> tuple[str, float]:
        # Extract model key and loop from tag "<name>-<model_key>-l<loop>"
        base, loop_part = served_tag.rsplit("-l", 1)
        loop_idx = int(loop_part)
        model_key = next(k for k in self.latency_by_model if base.endswith(k))
        target_acc = self.acc_schedule.get((model_key, loop_idx), 0.5)

        idx = self.eval_call_counts.get(served_tag, 0)
        self.eval_call_counts[served_tag] = idx + 1
        # Deterministic pass/fail matching target_acc over 10 eval prompts
        passes = (idx % 10) < int(round(target_acc * 10))
        reply = '```json\n{"ok": true}\n```' if passes else "invalid non-json output"
        return reply, self.latency_by_model[model_key]


def _make_sample_dataset(tmp_path: Path, n: int = 20) -> Path:
    p = tmp_path / "pairs.jsonl"
    rows = [
        {"prompt": f"Process unique record #{i} for customer {i}", "answer": '```json\n{"ok": true}\n```', "category": "ops"}
        for i in range(n)
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return p


def test_ascending_sizing_early_escalates_and_finds_smallest_winner(tmp_path: Path):
    data_path = _make_sample_dataset(tmp_path, n=20)
    cfg = ExperimentConfig(
        name="asc-test",
        output_dir=str(tmp_path / "run_asc"),
        students=["qwen2.5-0.5b", "qwen2.5-1.5b", "llama3.2-3b", "qwen2.5-7b"],
        data=DataConfig(mode="prompt_answer_pairs", train_path=str(data_path), eval_split_ratio=0.5),
        validation=ValidationConfig(require_json=True, json_required_keys=["ok"]),
        targets=SizingTargets(
            min_accuracy_pct=90.0,
            max_p95_latency_ms=3000.0,
            max_params_b=8.0,
            search_strategy="ascending",
            max_loops_per_model=3,
            early_escalate_gap_pct=25.0,
        ),
        workers=1,
    )
    backend = _MockBackend(
        acc_schedule={
            ("qwen2.5-0.5b", 0): 0.4,  # 40% -> early_escalate_too_far!
            ("qwen2.5-1.5b", 0): 0.7,  # 70% -> continue
            ("qwen2.5-1.5b", 1): 0.7,  # +0% -> marginal_continue
            ("qwen2.5-1.5b", 2): 0.7,  # +0% -> marginal_stop!
            ("llama3.2-3b", 0): 0.8,   # 80% -> continue
            ("llama3.2-3b", 1): 1.0,   # 100% -> SLA_MET!
        },
        latency_by_model={"qwen2.5-0.5b": 200.0, "qwen2.5-1.5b": 400.0, "llama3.2-3b": 800.0, "qwen2.5-7b": 1500.0},
    )
    engine = AdaptiveSizingEngine(cfg, backend=backend, teacher_fn=lambda _: "", judge_fn=lambda _: "", progress_cb=lambda _: None)
    summary = engine.run()

    assert summary["winner_model"] == "llama3.2-3b"
    assert summary["winner_loop"] == 1
    assert any(h["model_key"] == "qwen2.5-0.5b" and h["decision"] == "early_escalate_too_far" for h in summary["history"])
    assert not any(h["model_key"] == "qwen2.5-7b" for h in summary["history"])  # Never wasted GPU on 7B!
    assert (tmp_path / "run_asc" / "REPORT.md").exists()
    assert (tmp_path / "run_asc" / "LEADERBOARD.md").exists()
    assert (tmp_path / "run_asc" / "eval_outputs.jsonl").exists()

    # Verify --resume skips completed models cleanly without re-evaluating
    prev_len = len(summary["history"])
    resumed = engine.run(resume=True)
    assert resumed["winner_model"] == "llama3.2-3b"
    assert len(resumed["history"]) == prev_len


def test_binary_search_finds_smallest_passing_student(tmp_path: Path):
    data_path = _make_sample_dataset(tmp_path, n=20)
    cfg = ExperimentConfig(
        name="bin-test",
        output_dir=str(tmp_path / "run_bin"),
        students=["qwen2.5-0.5b", "qwen2.5-1.5b", "llama3.2-3b", "qwen2.5-7b"],
        data=DataConfig(mode="prompt_answer_pairs", train_path=str(data_path), eval_split_ratio=0.5),
        validation=ValidationConfig(require_json=True, json_required_keys=["ok"]),
        targets=SizingTargets(
            min_accuracy_pct=90.0,
            max_p95_latency_ms=3000.0,
            max_params_b=8.0,
            search_strategy="binary",
            max_loops_per_model=2,
        ),
        workers=1,
    )
    backend = _MockBackend(
        acc_schedule={
            ("qwen2.5-0.5b", 0): 0.5,
            ("qwen2.5-1.5b", 0): 0.9,  # Smallest passing!
            ("llama3.2-3b", 0): 1.0,
            ("qwen2.5-7b", 0): 1.0,
        },
        latency_by_model={"qwen2.5-0.5b": 200.0, "qwen2.5-1.5b": 400.0, "llama3.2-3b": 800.0, "qwen2.5-7b": 1500.0},
    )
    engine = AdaptiveSizingEngine(cfg, backend=backend, teacher_fn=lambda _: "", judge_fn=lambda _: "", progress_cb=lambda _: None)
    summary = engine.run()
    assert summary["winner_model"] == "qwen2.5-1.5b"


def test_stats_and_router_calibration():
    mean_pct, lo, hi = bootstrap_ci([True] * 8 + [False] * 2)
    assert mean_pct == 80.0 and lo < 80.0 < hi

    mc = mcnemar_test([False] * 10 + [True] * 10, [True] * 20)
    assert mc["improved"] == 10 and mc["regressed"] == 0 and mc["significant_05"] == 1

    # Overconfident logits (high magnitude with ~25% label noise) calibrated by temperature scaling
    rng = np.random.default_rng(7)
    labels = rng.integers(0, 2, size=300).astype(np.float64)
    logits = (labels * 2.0 - 1.0) * 4.0 + rng.normal(0, 6.0, size=300)
    t, ece_before, ece_after, _ = calibrate_temperature(logits, labels)
    assert t > 1.0 and ece_after <= ece_before
    tau, offload, e2e = sweep_routing_threshold(1.0 / (1.0 + np.exp(-logits / t)), labels, target_e2e_quality_pct=95.0)
    assert 0.05 <= tau <= 0.99 and e2e >= 95.0 and offload >= 0.0


def test_cli_doctor_inspect_and_slurm_gen(tmp_path: Path):
    from typer.testing import CliRunner

    from minfit_llm.cli import app

    runner = CliRunner()
    data_path = _make_sample_dataset(tmp_path, n=6)
    cfg = ExperimentConfig(
        name="cli-test",
        output_dir=str(tmp_path / "run_cli"),
        data=DataConfig(mode="prompt_answer_pairs", train_path=str(data_path)),
    )
    cfg_path = cfg.save(tmp_path / "exp.json")

    res_doc = runner.invoke(app, ["doctor", str(cfg_path)])
    assert res_doc.exit_code == 0
    assert "Config schema" in res_doc.output

    sbatch_out = tmp_path / "cluster.sbatch"
    res_slurm = runner.invoke(app, ["slurm-gen", str(cfg_path), "--out", str(sbatch_out)])
    assert res_slurm.exit_code == 0
    assert sbatch_out.exists()
    assert "OLLAMA_PORT=" in sbatch_out.read_text(encoding="utf-8")

    eval_out = tmp_path / "run_cli" / "eval_outputs.jsonl"
    eval_out.parent.mkdir(parents=True, exist_ok=True)
    eval_out.write_text(
        json.dumps({"model_key": "qwen2.5-1.5b", "loop": 0, "category": "ops", "prompt": "p1", "reply": "ok", "passed": True, "latency_ms": 120.0})
        + "\n",
        encoding="utf-8",
    )
    res_insp = runner.invoke(app, ["inspect", str(tmp_path / "run_cli"), "--status", "pass"])
    assert res_insp.exit_code == 0
    assert "PASS" in res_insp.output


def test_final_turn_only_loss_masking_excludes_poisoned_prior_turns():
    from minfit_llm.train.qlora import mask_to_final_response_only

    # Simulate a 2-turn conversation with response header [99, 100]:
    # Turn 1 (poisoned assistant): [1, 2, 99, 100, 10, 11]
    # Turn 2 (clean final assistant): [3, 4, 99, 100, 20, 21]
    input_ids = [1, 2, 99, 100, 10, 11, 3, 4, 99, 100, 20, 21]
    labels = [-100, -100, -100, -100, 10, 11, -100, -100, -100, -100, 20, 21]
    masked = mask_to_final_response_only(input_ids, labels, response_token_ids=[99, 100])
    assert masked == [-100, -100, -100, -100, -100, -100, -100, -100, -100, -100, 20, 21]


def test_inquisitor_probe_generation_filters_leakage_and_invalid_outputs():
    from minfit_llm.engine.inquisitor import generate_inquisitor_probes
    from minfit_llm.task import TaskSpec

    cfg = ExperimentConfig(
        name="inq-unit",
        validation=ValidationConfig(require_json=True, json_required_keys=["ok"]),
    )
    task = TaskSpec(cfg)
    train_rows = [
        {
            "messages": [
                {"role": "system", "content": "Format JSON"},
                {"role": "user", "content": "Process unique record #10 for customer 10"},
                {"role": "assistant", "content": '```json\n{"ok": true}\n```'},
            ],
            "meta": {"prompt": "Process unique record #10 for customer 10", "category": "ops"},
        }
    ]
    eval_rows = [
        {
            "prompt": "Process unique record #0 for customer 0",
            "category": "ops",
            "student_messages": [
                {"role": "system", "content": "Format JSON"},
                {"role": "user", "content": "Process unique record #0 for customer 0"},
            ],
        }
    ]

    def fake_teacher(msgs: list[dict[str, str]]) -> str:
        user_txt = msgs[-1]["content"]
        if "Top observed failure modes" in user_txt:
            return json.dumps(
                [
                    {"prompt": "Process unique record #0 for customer 0", "category": "ops", "target_error": "leaked"},
                    {"prompt": "Handle billing edge case #99 with missing zip", "category": "ops", "target_error": "json"},
                    {"prompt": "Handle billing edge case #100 with bad token", "category": "ops", "target_error": "json"},
                ]
            )
        if "#100" in user_txt:
            return "not json at all"
        return '```json\n{"ok": true}\n```'

    probes = generate_inquisitor_probes(
        task=task,
        teacher_fn=fake_teacher,
        error_breakdown={"json_decode_error": 3},
        sample_failures=[{"category": "ops", "errors": ["json_decode_error"]}],
        train_rows=train_rows,
        eval_rows=eval_rows,
        num_probes=5,
        workers=1,
    )
    assert len(probes) == 1
    assert "#99" in probes[0].prompt
    assert all("record #0" not in p.prompt for p in probes)

    # Graceful empty return on unparseable teacher output
    assert (
        generate_inquisitor_probes(
            task=task,
            teacher_fn=lambda _: "unparseable garbage",
            error_breakdown={"json_decode_error": 1},
            sample_failures=[],
            train_rows=train_rows,
            eval_rows=eval_rows,
            num_probes=3,
            workers=1,
        )
        == []
    )


def test_orchestrator_inquisitor_loop_tracking_and_reports(tmp_path: Path):
    from minfit_llm.config import TrainingConfig
    from minfit_llm.reporting.report import render_leaderboard_md, render_research_report_md

    data_path = _make_sample_dataset(tmp_path, n=20)
    cfg = ExperimentConfig(
        name="inq-orch",
        output_dir=str(tmp_path / "run_inq"),
        students=["qwen2.5-0.5b", "qwen2.5-1.5b"],
        data=DataConfig(mode="prompt_answer_pairs", train_path=str(data_path), eval_split_ratio=0.5),
        validation=ValidationConfig(require_json=True, json_required_keys=["ok"]),
        training=TrainingConfig(
            inquisitor_enabled=True,
            inquisitor_probes_per_loop=2,
            dpo_mine_max_prompts=10,
            dpo_allow_synthetic_negatives=True,
        ),
        targets=SizingTargets(
            min_accuracy_pct=95.0,
            max_p95_latency_ms=3000.0,
            max_params_b=4.0,
            max_loops_per_model=2,
            early_escalate_gap_pct=25.0,
        ),
        workers=1,
    )
    backend = _MockBackend(
        acc_schedule={
            ("qwen2.5-0.5b", 0): 0.8,
            ("qwen2.5-0.5b", 1): 0.9,  # < 95.0 -> max_loops_reached (also exercises winner=None report)
            ("qwen2.5-1.5b", 0): 0.8,
            ("qwen2.5-1.5b", 1): 0.7,  # worse than Loop 0 -> must not overwrite best eval_outputs.jsonl
        },
        latency_by_model={"qwen2.5-0.5b": 200.0, "qwen2.5-1.5b": 400.0},
    )

    def fake_teacher(msgs: list[dict[str, str]]) -> str:
        user_txt = msgs[-1]["content"]
        if "Top observed failure modes" in user_txt:
            return json.dumps(
                [
                    {"prompt": "Synthetic stress case A #777", "category": "ops", "target_error": "json"},
                    {"prompt": "Synthetic stress case B #888", "category": "ops", "target_error": "json"},
                ]
            )
        return '```json\n{"ok": true}\n```'

    engine = AdaptiveSizingEngine(cfg, backend=backend, teacher_fn=fake_teacher, judge_fn=lambda _: "", progress_cb=lambda _: None)
    summary = engine.run()

    assert summary["winner_model"] is None
    lsum = summary["loop_summary"]
    assert lsum["sft_generator_loops"] == 2
    assert lsum["dpo_inquisitor_loops"] == 2
    assert lsum["total_inquisitor_probes"] == 4
    assert lsum["total_inquisitor_pairs"] > 0

    h_05_l0, h_05_l1 = summary["history"][0], summary["history"][1]
    assert h_05_l0["loop_type"] == "sft"
    assert h_05_l1["loop_type"] == "dpo+inquisitor"
    assert h_05_l1["inquisitor_probes"] == 2

    run_dir = tmp_path / "run_inq"
    assert (run_dir / "models" / "qwen2.5-0.5b" / "loop_0" / "eval_outputs.jsonl").exists()
    assert (run_dir / "models" / "qwen2.5-0.5b" / "loop_1" / "eval_outputs.jsonl").exists()
    assert (run_dir / "models" / "qwen2.5-1.5b" / "loop_1" / "eval_outputs.jsonl").exists()

    # Best checkpoint across models (qwen2.5-0.5b Loop 1 @ 90%) must remain in root eval_outputs.jsonl
    root_rows = [json.loads(ln) for ln in (run_dir / "eval_outputs.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert root_rows and all(r["model_key"] == "qwen2.5-0.5b" and r["loop"] == 1 for r in root_rows)

    lb = render_leaderboard_md(summary)
    rep = render_research_report_md(summary)
    assert "**2** SFT generator + **2** DPO/Inquisitor refinement loops" in lb
    assert "DPO+Inq:" in lb
    assert "| **Generator / Inquisitor Loops** |" in rep
    assert "| Model | Params | Quant | Loop (Type) |" in rep


def test_final_candidate_runs_dpo_instead_of_early_escalate(tmp_path: Path):
    """Earlier candidates early-escalate when too far below target, but the final candidate still runs DPO."""
    from minfit_llm.config import TrainingConfig

    data_path = _make_sample_dataset(tmp_path, n=20)
    cfg = ExperimentConfig(
        name="final-dpo-test",
        output_dir=str(tmp_path / "run_final_dpo"),
        students=["qwen2.5-0.5b", "qwen2.5-1.5b"],
        data=DataConfig(mode="prompt_answer_pairs", train_path=str(data_path), eval_split_ratio=0.5),
        validation=ValidationConfig(require_json=True, json_required_keys=["ok"]),
        training=TrainingConfig(inquisitor_enabled=False),
        targets=SizingTargets(
            min_accuracy_pct=90.0,
            max_p95_latency_ms=1000.0,
            max_params_b=4.0,
            max_loops_per_model=2,
            early_escalate_gap_pct=25.0,
            preflight_latency_check=False,
        ),
        workers=1,
    )
    backend = _MockBackend(
        acc_schedule={
            ("qwen2.5-0.5b", 0): 0.4,  # 40% (< 65%) -> HAS larger model -> early_escalate_too_far
            ("qwen2.5-1.5b", 0): 0.4,  # 40% (< 65%) -> FINAL model -> must NOT early escalate, runs DPO Loop 1!
            ("qwen2.5-1.5b", 1): 0.9,  # 90% -> SLA_MET via DPO!
        },
        latency_by_model={"qwen2.5-0.5b": 200.0, "qwen2.5-1.5b": 300.0},
    )
    engine = AdaptiveSizingEngine(cfg, backend=backend, teacher_fn=lambda _: "", judge_fn=lambda _: "", progress_cb=lambda _: None)
    summary = engine.run()

    assert summary["winner_model"] == "qwen2.5-1.5b"
    assert summary["history"][0]["model_key"] == "qwen2.5-0.5b"
    assert summary["history"][0]["decision"] == "early_escalate_too_far"
    assert any(h["model_key"] == "qwen2.5-1.5b" and h["loop"] == 1 and h["decision"] == "SLA_MET" for h in summary["history"])


def test_inquisitor_truncation_recovery_and_teacher_system_prompt_preservation():
    from minfit_llm.engine.inquisitor import _parse_probe_specs, generate_inquisitor_probes
    from minfit_llm.task import TaskSpec

    # 1. Truncated JSON array still recovers all completed probe objects before cutoff
    truncated = (
        '[{"prompt": "Edge case #1", "category": "cal", "target_error": "json"}, '
        '{"prompt": "Edge case #2", "category": "cal", "target_error": "tone"}, '
        '{"prompt": "Cut off in the mid'
    )
    recovered = _parse_probe_specs(truncated)
    assert len(recovered) == 2
    assert recovered[1]["prompt"] == "Edge case #2"

    # 2. Inquisitor uses teacher_system_prompt from train meta for teacher_fn while keeping compact prompt for student
    cfg = ExperimentConfig(name="inq-ctx-distill")
    task = TaskSpec(cfg)
    train_rows = [
        {
            "messages": [
                {"role": "system", "content": "COMPACT_STUDENT_PROMPT"},
                {"role": "user", "content": "Train prompt 1"},
                {"role": "assistant", "content": "Train reply 1"},
            ],
            "meta": {"category": "ops", "prompt": "Train prompt 1", "teacher_system_prompt": "FULL_RICH_TEACHER_PROMPT"},
        }
    ]
    eval_rows = [
        {
            "prompt": "Eval prompt 1",
            "category": "ops",
            "student_messages": [{"role": "system", "content": "COMPACT_STUDENT_PROMPT"}, {"role": "user", "content": "Eval prompt 1"}],
        }
    ]
    seen_solve_sys: list[str] = []

    def fake_teacher(msgs: list[dict[str, str]]) -> str:
        if "adversarial QA red-teamer" in msgs[0]["content"]:
            return json.dumps([{"prompt": "Fresh stress probe #1", "category": "ops", "target_error": "err"}])
        seen_solve_sys.append(msgs[0]["content"])
        return "Ideal rich teacher answer"

    probes = generate_inquisitor_probes(
        task=task,
        teacher_fn=fake_teacher,
        error_breakdown={"err": 3},
        sample_failures=[],
        train_rows=train_rows,
        eval_rows=eval_rows,
        num_probes=20,
        workers=1,
    )
    assert probes
    assert any("FULL_RICH_TEACHER_PROMPT" in s for s in seen_solve_sys)
    assert probes[0].messages[0]["content"] == "COMPACT_STUDENT_PROMPT"


def test_warmup_exact_tps_expected_output_and_superseded_tag_pruning(tmp_path: Path):
    from unittest.mock import MagicMock

    from minfit_llm.config import EndpointConfig, TrainingConfig
    from minfit_llm.llm.client import LLMClient

    # 1. Exact Ollama eval_count / eval_duration telemetry in LLMClient.chat
    client = LLMClient(EndpointConfig(provider="ollama", model="gemma4:e2b"))
    mock_post_resp = MagicMock(status_code=200)
    mock_post_resp.json.return_value = {
        "message": {"content": "hello world"},
        "prompt_eval_count": 10,
        "eval_count": 50,
        "eval_duration": 500_000_000,  # 0.5s -> 100.0 tok/s
    }
    mock_post_resp.raise_for_status = MagicMock()
    client._client.post = MagicMock(return_value=mock_post_resp)
    res = client.chat([{"role": "user", "content": "hi"}])
    assert res.tokens_per_sec == 100.0
    client.close()

    # 2. Warmup called before eval, exact tok/s & expected saved, and losing/superseded tags pruned
    class _DetailedMockBackend(_MockBackend):
        def __init__(self, acc_schedule, latency_by_model):
            super().__init__(acc_schedule, latency_by_model)
            self.warmups: list[str] = []
            self.cleaned_tags: list[str] = []

        def warmup_model(self, tag: str) -> None:
            self.warmups.append(tag)

        def generate_reply_detailed(self, served_tag: str, messages: list[dict[str, str]]) -> tuple[str, float, float | None]:
            txt, lat = self.generate_reply(served_tag, messages)
            return txt, lat, 88.5

        def cleanup_tag(self, tag: str) -> None:
            self.cleaned_tags.append(tag)

    data_path = _make_sample_dataset(tmp_path, n=20)
    cfg = ExperimentConfig(
        name="prune-test",
        output_dir=str(tmp_path / "run_prune"),
        students=["qwen2.5-0.5b", "qwen2.5-1.5b"],
        data=DataConfig(mode="prompt_answer_pairs", train_path=str(data_path), eval_split_ratio=0.5),
        validation=ValidationConfig(require_json=True, json_required_keys=["ok"]),
        training=TrainingConfig(inquisitor_enabled=False),
        targets=SizingTargets(
            min_accuracy_pct=90.0,
            max_p95_latency_ms=2000.0,
            max_params_b=4.0,
            max_loops_per_model=2,
            early_escalate_gap_pct=50.0,
            preflight_latency_check=False,
        ),
        workers=1,
    )
    backend = _DetailedMockBackend(
        acc_schedule={
            ("qwen2.5-0.5b", 0): 0.7,
            ("qwen2.5-0.5b", 1): 0.8,  # beats l0 -> prunes l0, loses to 1.5b -> pruned later
            ("qwen2.5-1.5b", 0): 1.0,  # winner!
        },
        latency_by_model={"qwen2.5-0.5b": 200.0, "qwen2.5-1.5b": 300.0},
    )
    summary = AdaptiveSizingEngine(cfg, backend=backend, teacher_fn=lambda _: "", judge_fn=lambda _: "", progress_cb=lambda _: None).run()
    assert summary["winner_model"] == "qwen2.5-1.5b"
    assert summary["history"][0]["avg_tokens_per_sec"] == 88.5
    assert "prune-test-qwen2.5-0.5b-l0" in backend.warmups
    assert "prune-test-qwen2.5-0.5b-l0" in backend.cleaned_tags
    assert "prune-test-qwen2.5-0.5b-l1" in backend.cleaned_tags
    assert "prune-test-qwen2.5-1.5b-l0" not in backend.cleaned_tags
    first_eval = json.loads((tmp_path / "run_prune" / "eval_outputs.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert "expected" in first_eval and "ok" in first_eval["expected"]


def test_gate2_gt_alignment_prompt_and_stale_resume_sha256_invalidation(tmp_path: Path):
    from minfit_llm.eval.validators import build_gate2_messages
    from minfit_llm.task import TaskSample

    msgs = build_gate2_messages(
        TaskSample(prompt="Log my lunch", answer="Sure! Please verify the details below:\n[]"),
        "Please verify the details below:\n[]",
        "Check schema and tone.",
    )
    assert "DO NOT penalize benign conversational transitions" in msgs[0]["content"]

    data_path = _make_sample_dataset(tmp_path, n=20)
    run_dir = tmp_path / "run_sha"
    run_dir.mkdir(parents=True, exist_ok=True)
    # Seed a stale run_summary.json claiming qwen2.5-0.5b already completed under an OLD dataset_sha256
    (run_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "dataset_sha256": "0000000000000000",
                "history": [
                    {
                        "model_key": "qwen2.5-0.5b",
                        "params_b": 0.5,
                        "quant": "q4_k_m",
                        "loop": 0,
                        "pass_rate_pct": 100.0,
                        "ci_low_pct": 90.0,
                        "ci_high_pct": 100.0,
                        "gate1_pct": 100.0,
                        "gate2_pct": 100.0,
                        "p95_latency_ms": 100.0,
                        "avg_latency_ms": 80.0,
                        "weights_gb": 0.4,
                        "decision": "SLA_MET",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    cfg = ExperimentConfig(
        name="sha-guard",
        output_dir=str(run_dir),
        students=["qwen2.5-0.5b"],
        data=DataConfig(mode="prompt_answer_pairs", train_path=str(data_path), eval_split_ratio=0.5),
        validation=ValidationConfig(require_json=True, json_required_keys=["ok"]),
        targets=SizingTargets(
            min_accuracy_pct=90.0,
            max_p95_latency_ms=2000.0,
            max_params_b=2.0,
            max_loops_per_model=1,
            preflight_latency_check=False,
        ),
        workers=1,
    )
    backend = _MockBackend(acc_schedule={("qwen2.5-0.5b", 0): 1.0}, latency_by_model={"qwen2.5-0.5b": 150.0})
    logs: list[str] = []
    summary = AdaptiveSizingEngine(cfg, backend=backend, teacher_fn=lambda _: "", judge_fn=lambda _: "", progress_cb=logs.append).run(resume=True)

    assert any("ignoring stale prior checkpoints" in ln for ln in logs)
    assert backend.eval_call_counts.get("sha-guard-qwen2.5-0.5b-l0", 0) > 0
    assert summary["winner_model"] == "qwen2.5-0.5b"


def test_train_and_export_router_passes_dynamo_false_when_supported(tmp_path: Path, monkeypatch):
    import sys
    import types

    from minfit_llm.router.onnx_router import train_and_export_router

    labels_path = tmp_path / "router_labels.jsonl"
    labels_path.write_text(
        "\n".join(json.dumps({"category": "general", "prompt": f"prompt {i}", "label": i % 2}) for i in range(10)) + "\n",
        encoding="utf-8",
    )

    class _FakeTensor:
        def __init__(self, arr):
            self.arr = np.asarray(arr, dtype=np.float32)

        def to(self, _dev):
            return self

        def reshape(self, *shape):
            return _FakeTensor(self.arr.reshape(*shape))

        def cpu(self):
            return self

        def numpy(self):
            return self.arr

    class _FakeModel:
        def to(self, _dev):
            return self

        def eval(self):
            return self

        def train(self):
            return self

        def parameters(self):
            return []

        def state_dict(self):
            return {}

        def load_state_dict(self, _state):
            return None

        def __call__(self, **enc):
            n = len(enc["input_ids"].arr)
            # Deliberately return flat logits in FP32 so the test proves INT8 ONNX logits drive calibration
            return types.SimpleNamespace(logits=_FakeTensor(np.zeros(n, dtype=np.float32)))

    class _FakeTokenizer:
        def save_pretrained(self, out_dir: str):
            (Path(out_dir) / "tokenizer.json").write_text("{}", encoding="utf-8")

        def __call__(self, texts, return_tensors="pt", **_kwargs):
            # Mark odd/even prompts in first token so fake INT8 ORT can separate them cleanly
            arr = np.ones((len(texts), 4), dtype=np.int64)
            for idx, txt in enumerate(texts):
                if any(ch in txt for ch in ("1", "3", "5", "7", "9")):
                    arr[idx, 0] = 2
            if return_tensors == "np":
                return {"input_ids": arr, "attention_mask": np.ones((len(texts), 4), dtype=np.int64)}
            return {"input_ids": _FakeTensor(arr), "attention_mask": _FakeTensor(arr)}

    export_calls: list[dict] = []

    def _fake_export(model, args, f, dynamo=True, **kwargs):
        export_calls.append({"dynamo": dynamo, **kwargs})
        Path(f).write_bytes(b"fp32")

    class _NoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "float32"
    fake_torch.manual_seed = lambda *_a, **_kw: None
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    fake_torch.tensor = lambda x, dtype=None: _FakeTensor(x)
    fake_torch.no_grad = _NoGrad
    fake_torch.optim = types.SimpleNamespace(
        AdamW=lambda *_a, **_kw: types.SimpleNamespace(zero_grad=lambda: None, step=lambda: None)
    )
    fake_torch.nn = types.SimpleNamespace(
        BCEWithLogitsLoss=lambda: (lambda _logits, _y: types.SimpleNamespace(backward=lambda: None))
    )
    fake_torch.onnx = types.SimpleNamespace(export=_fake_export)

    class _FakeDataset:
        pass

    class _FakeLoader:
        def __init__(self, ds, batch_size=32, shuffle=False, collate_fn=None):
            items = [ds[i] for i in range(len(ds))]
            self._batch = collate_fn(items) if collate_fn else items

        def __iter__(self):
            yield self._batch

    fake_torch_utils = types.ModuleType("torch.utils")
    fake_torch_data = types.ModuleType("torch.utils.data")
    fake_torch_data.Dataset = _FakeDataset
    fake_torch_data.DataLoader = _FakeLoader

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *_a, **_kw: _FakeTokenizer())
    fake_transformers.AutoModelForSequenceClassification = types.SimpleNamespace(
        from_pretrained=lambda *_a, **_kw: _FakeModel()
    )

    def _fake_ort_run(_output_names, feed):
        ids = feed["input_ids"]
        # Return strongly separated INT8 logits: token 2 -> +3.0 (pass), token 1 -> -3.0 (fail)
        out = np.where(ids[:, 0] == 2, 3.0, -3.0).astype(np.float32).reshape(-1, 1)
        return [out]

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.InferenceSession = lambda *_a, **_kw: types.SimpleNamespace(run=_fake_ort_run)
    fake_ort_quant = types.ModuleType("onnxruntime.quantization")
    fake_ort_quant.QuantType = types.SimpleNamespace(QInt8="QInt8")
    fake_ort_quant.quantize_dynamic = lambda _src, dst, weight_type=None: Path(dst).write_bytes(b"int8")

    for mod_name, mod_obj in [
        ("torch", fake_torch),
        ("torch.utils", fake_torch_utils),
        ("torch.utils.data", fake_torch_data),
        ("transformers", fake_transformers),
        ("onnxruntime", fake_ort),
        ("onnxruntime.quantization", fake_ort_quant),
    ]:
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    out_dir = tmp_path / "router_onnx"
    metrics = train_and_export_router(labels_jsonl=labels_path, out_dir=out_dir, epochs=2)
    assert len(export_calls) == 1
    assert export_calls[0]["dynamo"] is False
    assert (out_dir / "router_int8.onnx").exists()
    assert not (out_dir / "router_fp32.onnx").exists()
    assert (out_dir / "calibration.json").exists()
    assert metrics.onnx_path.endswith("router_int8.onnx")
    # Separated INT8 logits (vs flat FP32) should allow >=50% offload while hitting 100% E2E on val
    assert metrics.estimated_local_offload_pct >= 50.0
    assert metrics.estimated_e2e_quality_pct == 100.0


def test_dpo_regression_rolls_back_to_best_adapter(tmp_path: Path):
    """If Loop 1 DPO regresses below Loop 0 SFT, Loop 2 DPO trains from Loop 0's best_adapter."""
    from minfit_llm.config import TrainingConfig

    class _TrackingBackend(_MockBackend):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.dpo_base_adapters: list[Path] = []

        def train_dpo(self, spec: ModelSpec, dpo_jsonl: Path, base_adapter: Path, out_dir: Path) -> Path:
            self.dpo_base_adapters.append(base_adapter)
            return super().train_dpo(spec, dpo_jsonl, base_adapter, out_dir)

    data_path = _make_sample_dataset(tmp_path, n=20)
    cfg = ExperimentConfig(
        name="dpo-rollback",
        output_dir=str(tmp_path / "run_rollback"),
        students=["qwen2.5-1.5b"],
        data=DataConfig(mode="prompt_answer_pairs", train_path=str(data_path), eval_split_ratio=0.5),
        validation=ValidationConfig(require_json=True, json_required_keys=["ok"]),
        training=TrainingConfig(inquisitor_enabled=False),
        targets=SizingTargets(
            min_accuracy_pct=90.0,
            max_p95_latency_ms=1000.0,
            max_params_b=4.0,
            max_loops_per_model=3,
            min_marginal_gain_pct=1.0,
            patience=3,
            preflight_latency_check=False,
        ),
        workers=1,
    )
    backend = _TrackingBackend(
        acc_schedule={
            ("qwen2.5-1.5b", 0): 0.8,  # Loop 0 = 80% (best)
            ("qwen2.5-1.5b", 1): 0.7,  # Loop 1 = 70% (regression!)
            ("qwen2.5-1.5b", 2): 0.9,  # Loop 2 = 90% -> SLA_MET
        },
        latency_by_model={"qwen2.5-1.5b": 250.0},
    )
    engine = AdaptiveSizingEngine(cfg, backend=backend, teacher_fn=lambda _: "", judge_fn=lambda _: "", progress_cb=lambda _: None)
    summary = engine.run()

    assert summary["winner_model"] == "qwen2.5-1.5b"
    assert len(backend.dpo_base_adapters) == 2
    # Both Loop 1 and Loop 2 must branch off Loop 0's SFT adapter (not Loop 1's regressed DPO adapter)
    assert "loop_0/sft" in str(backend.dpo_base_adapters[0])
    assert "loop_0/sft" in str(backend.dpo_base_adapters[1])


def test_strip_thoughts_rotating_dpo_window_and_max_loops_label(tmp_path: Path):
    from minfit_llm.config import TrainingConfig
    from minfit_llm.llm.client import strip_thoughts

    assert strip_thoughts("<|channel>thought\nhidden reasoning\n<channel|>Visible answer") == "Visible answer"

    class _RecordingBackend(_MockBackend):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.mined_prompts_by_call: list[list[str]] = []
            self.recording_tag: str | None = None

        def generate_reply(self, served_tag: str, messages: list[dict[str, str]]) -> tuple[str, float]:
            if served_tag == "capture":
                self.mined_prompts_by_call[-1].append(messages[-1]["content"])
            return super().generate_reply(served_tag, messages)

    # Check rotating window directly on _mine_dpo_pairs
    data_path = _make_sample_dataset(tmp_path, n=20)
    cfg = ExperimentConfig(
        name="rotate-win",
        output_dir=str(tmp_path / "run_rot"),
        students=["qwen2.5-1.5b"],
        data=DataConfig(mode="prompt_answer_pairs", train_path=str(data_path), eval_split_ratio=0.5),
        validation=ValidationConfig(require_json=True, json_required_keys=["ok"]),
        training=TrainingConfig(inquisitor_enabled=False, dpo_mine_max_prompts=4, dpo_allow_synthetic_negatives=True),
        targets=SizingTargets(
            min_accuracy_pct=95.0,
            max_p95_latency_ms=1000.0,
            max_params_b=4.0,
            max_loops_per_model=2,
            min_marginal_gain_pct=5.0,
            patience=3,  # Patience > remaining loops so final non-improving loop becomes max_loops_reached
            preflight_latency_check=False,
        ),
        workers=1,
    )
    backend = _RecordingBackend(
        acc_schedule={("qwen2.5-1.5b", 0): 0.7, ("qwen2.5-1.5b", 1): 0.7},
        latency_by_model={"qwen2.5-1.5b": 200.0},
    )
    engine = AdaptiveSizingEngine(cfg, backend=backend, teacher_fn=lambda _: "", judge_fn=lambda _: "", progress_cb=lambda _: None)
    summary = engine.run()

    # Final loop ended with flat delta and patience=3 -> decision must be max_loops_reached, not marginal_continue
    assert summary["history"][-1]["loop"] == 1
    assert summary["history"][-1]["decision"] == "max_loops_reached"

    fake_rows = [{"messages": [{"role": "user", "content": f"row_{i}"}, {"role": "assistant", "content": '```json\n{"ok":true}\n```'}]} for i in range(6)]
    p1 = tmp_path / "d1.jsonl"
    p2 = tmp_path / "d2.jsonl"
    engine._mine_dpo_pairs("rotate-win-qwen2.5-1.5b-l0", fake_rows, p1, max_prompts=3, loop_idx=1)
    engine._mine_dpo_pairs("rotate-win-qwen2.5-1.5b-l0", fake_rows, p2, max_prompts=3, loop_idx=2)
    prompts_1 = {json.loads(ln)["prompt"][0]["content"] for ln in p1.read_text(encoding="utf-8").splitlines() if ln.strip()}
    prompts_2 = {json.loads(ln)["prompt"][0]["content"] for ln in p2.read_text(encoding="utf-8").splitlines() if ln.strip()}
    assert prompts_1 == {"row_0", "row_1", "row_2"}
    assert prompts_2 == {"row_3", "row_4", "row_5"}


def test_inquisitor_preserves_language_and_role_header():
    from minfit_llm.engine.inquisitor import generate_inquisitor_probes
    from minfit_llm.task import TaskSpec

    cfg = ExperimentConfig(
        name="inq-lang-role",
        validation=ValidationConfig(require_json=False, auto_json=False),
        data=DataConfig(has_per_sample_system=True),
    )
    task = TaskSpec(cfg)

    sys_ko_cal = "Role: cal_tracker | Tone: casual | Lang: Korean\nReturn JSON."
    sys_en_cal = "Role: cal_tracker | Tone: casual | Lang: English\nReturn JSON."
    sys_ko_work = "Role: workout | Tone: roast | Lang: Korean\nReturn JSON."
    sys_en_work = "Role: workout | Tone: roast | Lang: English\nReturn JSON."

    train_rows = [
        {"messages": [{"role": "system", "content": sys_ko_cal}, {"role": "user", "content": "사과 먹었어"}, {"role": "assistant", "content": "ok"}], "meta": {"category": "general"}},
        {"messages": [{"role": "system", "content": sys_en_cal}, {"role": "user", "content": "ate an apple"}, {"role": "assistant", "content": "ok"}], "meta": {"category": "general"}},
        {"messages": [{"role": "system", "content": sys_ko_work}, {"role": "user", "content": "스쿼트 30분"}, {"role": "assistant", "content": "ok"}], "meta": {"category": "general"}},
        {"messages": [{"role": "system", "content": sys_en_work}, {"role": "user", "content": "ran 5k"}, {"role": "assistant", "content": "ok"}], "meta": {"category": "general"}},
    ]

    def fake_teacher(msgs):
        if "adversarial QA red-teamer" in msgs[0]["content"]:
            return json.dumps(
                [
                    {"prompt": "오늘 점심 치킨 먹었어 칼로리 알려줘", "category": "nutrition_analysis", "target_error": "macro calorie mismatch"},
                    {"prompt": "Calculate calories and macros for grilled chicken", "category": "nutrition_analysis", "target_error": "macro calorie mismatch"},
                    {"prompt": "어제 헬스장에서 벤치프레스 40분 했어", "category": "fitness", "target_error": "workout duration split"},
                    {"prompt": "Did 40 mins bench press at the gym", "category": "fitness", "target_error": "workout duration split"},
                ]
            )
        return "verified teacher answer"

    probes = generate_inquisitor_probes(
        task=task,
        teacher_fn=fake_teacher,
        error_breakdown={"macro_calorie_mismatch": 2},
        sample_failures=[],
        train_rows=train_rows,
        eval_rows=[],
        num_probes=4,
        workers=1,
        seed=7,
    )
    assert len(probes) == 4
    by_prompt = {p.prompt: p.system_prompt for p in probes}
    assert by_prompt["오늘 점심 치킨 먹었어 칼로리 알려줘"] == sys_ko_cal
    assert by_prompt["Calculate calories and macros for grilled chicken"] == sys_en_cal
    assert by_prompt["어제 헬스장에서 벤치프레스 40분 했어"] == sys_ko_work
    assert by_prompt["Did 40 mins bench press at the gym"] == sys_en_work


def test_format_router_input_includes_metadata_and_stays_backwards_compatible():
    from minfit_llm.router.onnx_router import format_router_input

    # Backwards-compatible default
    assert format_router_input("general", "  hello world  ") == "[cat:general] hello world"

    # Metadata-conditioned format uses first header line & history turn count
    enriched = format_router_input(
        "general",
        "log lunch",
        system_prompt="Role: cal_tracker | Tone: roast | Lang: English\nExtra long schema details",
        num_history_turns=3,
    )
    assert enriched == "[cat:general] [sys:Role: cal_tracker | Tone: roast | Lang: English] [turns:3] log lunch"



