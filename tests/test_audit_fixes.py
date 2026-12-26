"""Regression tests covering every forensic audit fix in minfit-llm."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

from minfit_llm.config import (
    DataConfig,
    ExperimentConfig,
    RouterConfig,
    SizingTargets,
    TrainingConfig,
    ValidationConfig,
)
from minfit_llm.data.dataset_builder import build_or_load_dataset
from minfit_llm.engine.inquisitor import _sys_prompt_lang
from minfit_llm.engine.orchestrator import (
    AdaptiveSizingEngine,
    LoopRecord,
    ModelBackend,
    _select_stratified_mining_subset,
)
from minfit_llm.eval.leakage import LeakageGuard, normalize_text, strip_volatile_prefixes
from minfit_llm.eval.validators import evaluate_two_gate
from minfit_llm.models.registry import MODEL_REGISTRY, ModelSpec
from minfit_llm.reporting.report import render_leaderboard_md, render_research_report_md
from minfit_llm.reporting.stats import (
    cluster_bootstrap_ci,
    format_p_value,
    holm_bonferroni,
    mcnemar_test,
)
from minfit_llm.router.onnx_router import grouped_router_split, sweep_routing_threshold
from minfit_llm.task import TaskSample, TaskSpec
from minfit_llm.train.qlora import (
    apply_rpo_regularization,
    build_sft_config_kwargs,
    make_text_only_dpo_trainer_cls,
)


def test_strip_volatile_prefixes_and_timestamp_hardened_leakage_guard():
    assert strip_volatile_prefixes("[2026-05-01 10:00:00] Ate ramen") == "Ate ramen"
    assert strip_volatile_prefixes("2025-11-12 req#42: Ate ramen") == "Ate ramen"
    assert normalize_text("[2026-05-01 10:00:00] Ate ramen!") == "ate ramen"

    guard = LeakageGuard(["[2025-11-12 22:00:00] Ate spicy ramen and cheese at midnight"])
    hit, kind = guard.is_overlap("[2026-05-01 10:00:00] Ate spicy ramen and cheese at midnight")
    assert hit is True and kind == "exact"

    rep = guard.audit(["[2026-05-01 10:00:00] Ate spicy ramen and cheese at midnight"])
    assert rep.passed is False and rep.exact_overlaps == 1 and rep.unique_eval_count == 1


def test_grouped_split_keeps_multi_tone_variants_strictly_isolated(tmp_path: Path):
    rows = []
    for i in range(10):
        for t_idx, tone in enumerate(("concise", "casual", "formal")):
            rows.append({
                "messages": [
                    {"role": "system", "content": f"Tone: {tone}"},
                    {"role": "user", "content": f"[2026-01-{i+1:02d} 0{t_idx}:00:00] Unique scenario number {i} details here"},
                    {"role": "assistant", "content": "OK"},
                ],
                "meta": {"category": f"cat_{i % 2}"},
            })
    src = tmp_path / "grouped.jsonl"
    src.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    cfg = ExperimentConfig(
        name="grouped-3way",
        output_dir=str(tmp_path / "run"),
        data=DataConfig(
            mode="direct_dataset",
            train_path=str(src),
            eval_split_ratio=0.2,
            val_split_ratio=0.2,
            group_split_by_prompt=True,
            seed=42,
        ),
    )
    bundle = build_or_load_dataset(cfg, TaskSpec(cfg), work_dir=tmp_path / "run")
    assert bundle.has_locked_test is True
    assert bundle.val_count > 0 and bundle.eval_count > 0 and bundle.train_count > 0

    def _norms(p: Path, is_sft: bool = False) -> set[str]:
        out = set()
        for ln in p.read_text(encoding="utf-8").splitlines():
            obj = json.loads(ln)
            txt = obj["meta"]["prompt"] if is_sft else obj["prompt"]
            out.add(normalize_text(txt))
        return out

    tr_n = _norms(bundle.train_path, is_sft=True)
    va_n = _norms(bundle.val_path)  # type: ignore[arg-type]
    te_n = _norms(bundle.eval_path)
    assert tr_n.isdisjoint(va_n)
    assert tr_n.isdisjoint(te_n)
    assert va_n.isdisjoint(te_n)
    assert bundle.leakage.passed is True


def test_build_sft_config_kwargs_disables_packing(tmp_path: Path):
    kwargs = build_sft_config_kwargs(TrainingConfig(), tmp_path, use_bf16=True)
    assert kwargs["packing"] is False


def test_evaluate_two_gate_auto_hides_reference_answer_when_ref_context_present():
    class _RefTask(TaskSpec):
        def get_reference_context(self, sample: TaskSample) -> str:
            return "Oatmeal = 190 kcal" if sample.category == "food" else ""

    cfg = ExperimentConfig(name="zc-test", validation=ValidationConfig(semantic_judge=True))
    task = _RefTask(cfg)
    seen_prompts: list[str] = []

    def _judge(msgs):
        seen_prompts.append(msgs[1]["content"])
        return '{"pass": true, "factual_ok": true, "instruction_ok": true, "reason": "ok"}'

    # Reference context present -> Reference Answer hidden automatically
    s_ref = TaskSample(prompt="oatmeal", answer="190 kcal teacher phrasing", category="food")
    evaluate_two_gate(task, s_ref, "190 kcal", judge_fn=_judge, use_semantic_judge=True)
    assert "Grounded Domain Reference:\nOatmeal = 190 kcal" in seen_prompts[-1]
    assert "Reference Answer" not in seen_prompts[-1]

    # No reference context -> Reference Answer included
    s_noref = TaskSample(prompt="hello", answer="Hi there!", category="chat")
    evaluate_two_gate(task, s_noref, "Hello!", judge_fn=_judge, use_semantic_judge=True)
    assert "Reference Answer" in seen_prompts[-1]


def test_stats_precision_cluster_bootstrap_and_holm():
    assert format_p_value(0.0) == "<1e-6"
    assert format_p_value(3.2e-8) == "<1e-6"
    assert format_p_value(0.0386) == "0.0386"

    mc = mcnemar_test([False] * 40, [True] * 40)
    assert mc["p_value"] > 0.0 and mc["p_value"] < 1e-6

    mean_c, lo_c, hi_c = cluster_bootstrap_ci(
        [True, True, False, False, True, True],
        ["p1", "p1", "p2", "p2", "p3", "p3"],
    )
    assert lo_c <= mean_c <= hi_c

    adj = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.20})
    assert abs(adj["a"] - 0.03) < 1e-9
    assert abs(adj["b"] - 0.08) < 1e-9
    assert abs(adj["c"] - 0.20) < 1e-9


def test_router_grouped_split_cloud_quality_and_default_max_length():
    assert RouterConfig().max_length == 128
    prompts = [f"[2026-01-01 0{j}:00:00] Repeat prompt {i}" for i in range(10) for j in range(3)]
    ys = np.array([1 if i % 2 == 0 else 0 for i in range(10) for _ in range(3)], dtype=np.int64)
    tr_idx, va_idx = grouped_router_split(prompts, ys, seed=42)
    tr_n = {normalize_text(prompts[i]) for i in tr_idx}
    va_n = {normalize_text(prompts[i]) for i in va_idx}
    assert tr_n.isdisjoint(va_n)

    # Non-oracle cloud caps E2E quality realistically
    probs = np.array([0.2, 0.4, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    tau, offload, e2e = sweep_routing_threshold(probs, labels, target_e2e_quality_pct=90.0, cloud_quality_pct=85.0)
    assert offload == 50.0 and e2e == 92.5 and tau <= 0.8


def test_registry_reports_effective_and_total_params_for_gemma4():
    assert MODEL_REGISTRY["gemma4-e2b"].params_b == 2.3
    assert MODEL_REGISTRY["gemma4-e2b"].total_params_b == 5.15
    assert MODEL_REGISTRY["gemma4-e4b"].params_b == 4.5
    assert MODEL_REGISTRY["gemma4-e4b"].total_params_b == 8.0


def test_build_loop_summary_excludes_base_zero_shot_from_dpo_loops():
    hist = [
        LoopRecord(
            model_key="llama3.2-1b", params_b=1.2, quant="q4_k_m", loop=-1,
            pass_rate_pct=11.6, ci_low_pct=8.8, ci_high_pct=14.4,
            gate1_pct=11.6, gate2_pct=11.6, p95_latency_ms=100.0, avg_latency_ms=80.0,
            weights_gb=0.9, decision="base_baseline", loop_type="base_zero_shot",
        ),
        LoopRecord(
            model_key="llama3.2-1b", params_b=1.2, quant="q4_k_m", loop=0,
            pass_rate_pct=0.0, ci_low_pct=0.0, ci_high_pct=0.0,
            gate1_pct=0.0, gate2_pct=0.0, p95_latency_ms=6500.0, avg_latency_ms=6500.0,
            weights_gb=0.9, decision="pruned:preflight_p95", loop_type="pruned",
        ),
    ]
    lsum = AdaptiveSizingEngine._build_loop_summary(hist)
    assert lsum["per_model"][0]["dpo_loops"] == 0
    assert lsum["per_model"][0]["sft_loops"] == 0


class _ThreeWayFakeBackend(ModelBackend):
    def __init__(self, scores: dict[str, tuple[str, float]] | None = None, slow_keys: set[str] | None = None):
        self.scores = scores or {}
        self.slow_keys = slow_keys or set()
        self.eval_prompts_by_tag: dict[str, list[str]] = {}

    def preflight_check(self, spec: ModelSpec, eval_rows: list[dict]) -> tuple[bool, float, str]:
        if spec.key in self.slow_keys:
            return False, 9999.0, "preflight_p95_9999ms_exceeds_limit"
        return True, 100.0, "ok"

    def train_sft(self, spec: ModelSpec, train_jsonl: Path, out_dir: Path) -> Path:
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
        self.eval_prompts_by_tag.setdefault(served_tag, []).append(messages[-1]["content"])
        for k, (reply, lat) in self.scores.items():
            if k in served_tag:
                return reply, lat
        return "OK", 100.0


def test_three_way_locked_test_and_extra_dpo_leakage_audit(tmp_path: Path):
    tr_p = tmp_path / "train.jsonl"
    va_p = tmp_path / "val.jsonl"
    te_p = tmp_path / "test.jsonl"
    extra_dpo_p = tmp_path / "extra_dpo.jsonl"

    def _row(prompt: str, ans: str = "OK") -> str:
        return json.dumps({
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": ans},
            ],
            "meta": {"category": "general"},
        })

    tr_p.write_text(_row("train item alpha") + "\n" + _row("train item beta") + "\n", encoding="utf-8")
    va_p.write_text(_row("validation item gamma") + "\n", encoding="utf-8")
    te_p.write_text(_row("locked test item omega") + "\n", encoding="utf-8")
    extra_dpo_p.write_text(
        "\n".join([
            json.dumps({
                "prompt": [{"role": "user", "content": "[2026-01-01 00:00:00] locked test item omega"}],
                "chosen": [{"role": "assistant", "content": "OK"}],
                "rejected": [{"role": "assistant", "content": "BAD"}],
            }),
            json.dumps({
                "prompt": [{"role": "user", "content": "brand new clean dpo pair"}],
                "chosen": [{"role": "assistant", "content": "OK"}],
                "rejected": [{"role": "assistant", "content": "BAD"}],
            }),
        ]) + "\n",
        encoding="utf-8",
    )

    cfg = ExperimentConfig(
        name="locked-3way",
        output_dir=str(tmp_path / "run"),
        students=["llama3.2-1b"],
        data=DataConfig(
            mode="direct_dataset",
            train_path=str(tr_p),
            val_path=str(va_p),
            eval_path=str(te_p),
        ),
        validation=ValidationConfig(required_patterns=["^OK$"], semantic_judge=False),
        training=TrainingConfig(extra_dpo_path=str(extra_dpo_p), extra_dpo_repeat=1, inquisitor_enabled=False),
        targets=SizingTargets(min_accuracy_pct=90.0, max_p95_latency_ms=5000.0, max_loops_per_model=2),
    )
    backend = _ThreeWayFakeBackend()
    engine = AdaptiveSizingEngine(cfg, backend=backend, teacher_fn=lambda _: "OK", progress_cb=lambda _: None)
    summary = engine.run()

    assert summary["has_locked_test"] is True
    assert summary["val_count"] == 1 and summary["eval_count"] == 1
    assert summary["locked_test_record"]["loop_type"] == "locked_test"
    assert (tmp_path / "run" / "locked_test_eval_outputs.jsonl").exists()
    assert "3-Way Locked Test" in render_research_report_md(summary)
    assert "Final Locked Test Evaluation" in render_research_report_md(summary)

    # Verify extra_dpo filtering removes timestamped locked-test overlap
    stats = engine._mine_dpo_pairs(
        "fake-tag",
        [json.loads(ln) for ln in (tmp_path / "run" / "data" / "sft_train.jsonl").read_text().splitlines()],
        tmp_path / "dpo_out.jsonl",
        leakage_guard_rows=[{"prompt": "locked test item omega"}],
    )
    assert stats.extra_pairs == 1


def test_binary_search_moves_smaller_when_hardware_infeasible(tmp_path: Path):
    tr_p = tmp_path / "train.jsonl"
    ev_p = tmp_path / "eval.jsonl"
    tr_p.write_text(json.dumps({"prompt": "train prompt one", "answer": "OK"}) + "\n", encoding="utf-8")
    ev_p.write_text(json.dumps({"prompt": "eval prompt two", "answer": "OK"}) + "\n", encoding="utf-8")

    cfg = ExperimentConfig(
        name="bin-hw",
        output_dir=str(tmp_path / "run"),
        students=["qwen2.5-0.5b", "llama3.2-1b", "qwen2.5-1.5b"],
        data=DataConfig(mode="prompt_answer_pairs", train_path=str(tr_p), eval_path=str(ev_p)),
        validation=ValidationConfig(required_patterns=["^OK$"], semantic_judge=False),
        targets=SizingTargets(
            min_accuracy_pct=90.0,
            max_p95_latency_ms=5000.0,
            search_strategy="binary",
            max_loops_per_model=1,
        ),
    )
    # Middle model (llama3.2-1b) fails latency preflight -> must step SMALLER to qwen2.5-0.5b, NOT qwen2.5-1.5b
    backend = _ThreeWayFakeBackend(slow_keys={"llama3.2-1b"})
    engine = AdaptiveSizingEngine(cfg, backend=backend, teacher_fn=lambda _: "OK", progress_cb=lambda _: None)
    summary = engine.run()
    assert summary["winner_model"] == "qwen2.5-0.5b"
    assert all(h["model_key"] != "qwen2.5-1.5b" for h in summary["history"])


def test_resume_dpo_recovers_inquisitor_pair_count(tmp_path: Path):
    tr_p = tmp_path / "train.jsonl"
    ev_p = tmp_path / "eval.jsonl"
    tr_p.write_text(json.dumps({"prompt": "train alpha", "answer": "OK"}) + "\n", encoding="utf-8")
    ev_p.write_text(json.dumps({"prompt": "eval beta", "answer": "OK"}) + "\n", encoding="utf-8")

    run_dir = tmp_path / "run"
    cfg = ExperimentConfig(
        name="resume-inq",
        output_dir=str(run_dir),
        students=["llama3.2-1b"],
        data=DataConfig(mode="prompt_answer_pairs", train_path=str(tr_p), eval_path=str(ev_p)),
        validation=ValidationConfig(required_patterns=["^OK$"], semantic_judge=False),
        targets=SizingTargets(min_accuracy_pct=95.0, max_p95_latency_ms=5000.0, max_loops_per_model=2),
    )
    # Seed dataset + Loop 0 + pre-saved Loop 1 DPO adapter and dpo_pairs.jsonl
    bundle = build_or_load_dataset(cfg, TaskSpec(cfg), work_dir=run_dir)
    l0_sft = run_dir / "models" / "llama3.2-1b" / "loop_0" / "sft" / "final"
    l1_dpo = run_dir / "models" / "llama3.2-1b" / "loop_1" / "dpo" / "final"
    l0_sft.mkdir(parents=True, exist_ok=True)
    l1_dpo.mkdir(parents=True, exist_ok=True)
    (l0_sft / "adapter_config.json").write_text("{}", encoding="utf-8")
    (l1_dpo / "adapter_config.json").write_text("{}", encoding="utf-8")
    dpo_file = run_dir / "models" / "llama3.2-1b" / "loop_1" / "dpo_pairs.jsonl"
    dpo_file.write_text(
        "\n".join([
            json.dumps({"meta": {"source": "train_mine"}}),
            json.dumps({"meta": {"source": "inquisitor"}}),
            json.dumps({"meta": {"source": "inquisitor"}}),
        ]) + "\n",
        encoding="utf-8",
    )
    (run_dir / "models" / "llama3.2-1b" / "loop_1" / "inquisitor_probes.jsonl").write_text(
        '{"prompt":"p1"}\n{"prompt":"p2"}\n', encoding="utf-8"
    )
    (run_dir / "run_summary.json").write_text(
        json.dumps({
            "dataset_sha256": bundle.dataset_sha256,
            "history": [{
                "model_key": "llama3.2-1b", "params_b": 1.2, "quant": "q4_k_m", "loop": 0,
                "pass_rate_pct": 50.0, "ci_low_pct": 0.0, "ci_high_pct": 100.0,
                "gate1_pct": 50.0, "gate2_pct": 50.0, "p95_latency_ms": 100.0,
                "avg_latency_ms": 100.0, "weights_gb": 1.0, "decision": "continue", "loop_type": "sft",
            }],
        }),
        encoding="utf-8",
    )
    engine = AdaptiveSizingEngine(cfg, backend=_ThreeWayFakeBackend(), teacher_fn=lambda _: "OK", progress_cb=lambda _: None)
    summary = engine.run(resume=True)
    l1_rec = next(h for h in summary["history"] if h["loop"] == 1)
    assert l1_rec["inquisitor_pairs"] == 2
    assert l1_rec["inquisitor_probes"] == 2
    assert l1_rec["dpo_pairs"] == 3
    assert "3p/2inq" in render_leaderboard_md(summary)


def test_tool_calling_rejects_off_catalog_inquisitor_tools_and_dedups_punctuation(tmp_path: Path):
    tc_dir = Path(__file__).resolve().parents[1] / "examples" / "tool_calling_benchmark"
    t_spec = importlib.util.spec_from_file_location("tc_task_audit", tc_dir / "tool_calling_task.py")
    assert t_spec and t_spec.loader
    t_mod = importlib.util.module_from_spec(t_spec)
    t_spec.loader.exec_module(t_mod)

    cat_path = tmp_path / "catalog.json"
    cat_path.write_text(
        json.dumps({
            "get_weather": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            }
        }),
        encoding="utf-8",
    )
    cfg = ExperimentConfig(name="tc-audit", data=DataConfig(reference_knowledge_path=str(cat_path)))
    task = t_mod.ToolCallingTask(cfg)

    # sample.answer=None simulates Inquisitor target validation
    s_inq = TaskSample(prompt="Check weather", answer=None, category="get_weather")
    bad_tool = task.validate_deterministic('{"name":"invented_weather_api","arguments":{"city":"LA"}}', s_inq)
    assert bad_tool.ok is False and any("unknown_tool_outside_catalog" in e for e in bad_tool.errors)

    missing_req = task.validate_deterministic('{"name":"get_weather","arguments":{}}', s_inq)
    assert missing_req.ok is False and any("missing_required_schema_arg:city" in e for e in missing_req.errors)

    good = task.validate_deterministic('{"name":"get_weather","arguments":{"city":"LA"}}', s_inq)
    assert good.ok is True

    # Punctuation-only duplicates must collapse during prepare_tool_calling dedup
    import sys

    if str(tc_dir) not in sys.path:
        sys.path.insert(0, str(tc_dir))
    p_spec = importlib.util.spec_from_file_location("tc_prep_audit", tc_dir / "prepare_tool_calling.py")
    assert p_spec and p_spec.loader
    p_mod = importlib.util.module_from_spec(p_spec)
    p_spec.loader.exec_module(p_mod)
    schema = {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}
    kept, _ = p_mod.select_canonical_candidates([
        {"user_q": "What is the weather in LA?", "call": {"name": "get_weather", "arguments": {}}, "schema": schema},
        {"user_q": "What is the weather in LA", "call": {"name": "get_weather", "arguments": {}}, "schema": schema},
    ], top_k=5)
    assert len(kept) == 1


def test_sys_prompt_lang_supports_userlang_header():
    assert _sys_prompt_lang("Role: multilingual | UserLang: Korean | TargetLang: English") == "korean"
    assert _sys_prompt_lang("Role: casual | Tone: hype | Lang: English") == "english"
    assert _sys_prompt_lang("Role: notes | Language: Japanese") == "japanese"


def test_select_stratified_mining_subset_covers_rare_tail_categories():
    rows = [{"meta": {"category": "major", "idx": i}} for i in range(995)] + [
        {"meta": {"category": "rare", "idx": 995 + j}} for j in range(5)
    ]
    sub_l1 = _select_stratified_mining_subset(rows, limit=60, loop_idx=1)
    sub_l2 = _select_stratified_mining_subset(rows, limit=60, loop_idx=2)
    assert len(sub_l1) == 60
    assert len(sub_l2) == 60
    rare_l1 = [r for r in sub_l1 if r["meta"]["category"] == "rare"]
    rare_l2 = [r for r in sub_l2 if r["meta"]["category"] == "rare"]
    assert len(rare_l1) == 5
    assert len(rare_l2) == 5


def test_dataset_sha256_changes_when_val_or_eval_changes(tmp_path: Path):
    tr_p = tmp_path / "train.jsonl"
    va_p = tmp_path / "val.jsonl"
    ev_p = tmp_path / "eval.jsonl"
    def row_fn(txt: str) -> str:
        return json.dumps({"prompt": txt, "answer": "OK"}) + "\n"
    tr_p.write_text(row_fn("train stable prompt"), encoding="utf-8")
    va_p.write_text(row_fn("val prompt one"), encoding="utf-8")
    ev_p.write_text(row_fn("eval prompt one"), encoding="utf-8")

    def _build(run_name: str) -> str:
        run_dir = tmp_path / run_name
        cfg = ExperimentConfig(
            name=run_name,
            output_dir=str(run_dir),
            data=DataConfig(
                mode="prompt_answer_pairs",
                train_path=str(tr_p),
                val_path=str(va_p),
                eval_path=str(ev_p),
            ),
        )
        return build_or_load_dataset(cfg, TaskSpec(cfg), work_dir=run_dir).dataset_sha256

    sha_base = _build("run1")
    va_p.write_text(row_fn("val prompt changed"), encoding="utf-8")
    sha_val_changed = _build("run2")
    assert sha_val_changed != sha_base

    va_p.write_text(row_fn("val prompt one"), encoding="utf-8")
    ev_p.write_text(row_fn("eval prompt changed"), encoding="utf-8")
    sha_eval_changed = _build("run3")
    assert sha_eval_changed != sha_base
    assert sha_eval_changed != sha_val_changed


def test_locked_test_posthoc_loop0_eval_and_delta(tmp_path: Path):
    tr_p = tmp_path / "train.jsonl"
    va_p = tmp_path / "val.jsonl"
    te_p = tmp_path / "test.jsonl"

    def _row(prompt: str) -> str:
        return json.dumps({
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": "OK"},
            ],
            "meta": {"category": "general"},
        })

    tr_p.write_text(_row("train item alpha") + "\n" + _row("train item beta") + "\n", encoding="utf-8")
    va_p.write_text(_row("validation item gamma") + "\n", encoding="utf-8")
    te_p.write_text(_row("locked test item omega") + "\n" + _row("locked test item sigma") + "\n", encoding="utf-8")

    # Loop 0 returns BAD (0%), Loop 1 returns OK (100%)
    backend = _ThreeWayFakeBackend(scores={"-l0": ("BAD", 100.0), "-l1": ("OK", 100.0)})
    cfg = ExperimentConfig(
        name="locked-posthoc",
        output_dir=str(tmp_path / "run"),
        students=["llama3.2-1b"],
        data=DataConfig(
            mode="direct_dataset",
            train_path=str(tr_p),
            val_path=str(va_p),
            eval_path=str(te_p),
        ),
        validation=ValidationConfig(required_patterns=["^OK$"], semantic_judge=False),
        training=TrainingConfig(inquisitor_enabled=False),
        targets=SizingTargets(min_accuracy_pct=90.0, max_p95_latency_ms=5000.0, max_loops_per_model=2),
    )
    engine = AdaptiveSizingEngine(cfg, backend=backend, teacher_fn=lambda _: "OK", progress_cb=lambda _: None)
    summary = engine.run()

    assert summary["locked_test_record"]["loop"] == 1
    assert summary["locked_test_record"]["pass_rate_pct"] == 100.0
    assert summary["locked_test_loop0_record"]["loop"] == 0
    assert summary["locked_test_loop0_record"]["loop_type"] == "locked_test_loop0"
    assert summary["locked_test_loop0_record"]["pass_rate_pct"] == 0.0
    assert (tmp_path / "run" / "locked_test_loop0_eval_outputs.jsonl").exists()
    cmp = summary["locked_test_l0_vs_best"]
    assert cmp["loop0_pass_rate_pct"] == 0.0
    assert cmp["best_pass_rate_pct"] == 100.0
    assert cmp["delta_pct"] == 100.0
    assert cmp["mcnemar"]["improved"] == 2 and cmp["mcnemar"]["regressed"] == 0


def test_dataset_builder_cache_hit_preserves_val_path(tmp_path: Path):
    tr_p = tmp_path / "train.jsonl"
    va_p = tmp_path / "val.jsonl"
    ev_p = tmp_path / "eval.jsonl"
    def row_fn(txt: str) -> str:
        return json.dumps({"prompt": txt, "answer": "OK"}) + "\n"
    tr_p.write_text(row_fn("train alpha") + row_fn("train beta"), encoding="utf-8")
    va_p.write_text(row_fn("val gamma"), encoding="utf-8")
    ev_p.write_text(row_fn("test omega"), encoding="utf-8")

    run_dir = tmp_path / "run_cache"
    cfg = ExperimentConfig(
        name="cache-val-test",
        output_dir=str(run_dir),
        data=DataConfig(
            mode="prompt_answer_pairs",
            train_path=str(tr_p),
            val_path=str(va_p),
            eval_path=str(ev_p),
        ),
    )
    b1 = build_or_load_dataset(cfg, TaskSpec(cfg), work_dir=run_dir)
    assert b1.has_locked_test is True and b1.val_path is not None and b1.val_path.exists()

    # Second call simulates --resume cache hit
    b2 = build_or_load_dataset(cfg, TaskSpec(cfg), work_dir=run_dir)
    assert b2.has_locked_test is True
    assert b2.val_path == b1.val_path and b2.val_path is not None and b2.val_path.exists()
    assert b2.val_count == b1.val_count > 0
    assert b2.dataset_sha256 == b1.dataset_sha256


def test_resume_completed_model_calls_ensure_tag_before_locked_test(tmp_path: Path):
    tr_p = tmp_path / "train.jsonl"
    va_p = tmp_path / "val.jsonl"
    te_p = tmp_path / "test.jsonl"

    def row_fn(txt: str) -> str:
        return json.dumps({"prompt": txt, "answer": "OK"}) + "\n"

    tr_p.write_text(row_fn("train alpha"), encoding="utf-8")
    va_p.write_text(row_fn("val beta"), encoding="utf-8")
    te_p.write_text(row_fn("test gamma"), encoding="utf-8")

    run_dir = tmp_path / "run_restart"
    cfg = ExperimentConfig(
        name="restart-resume",
        output_dir=str(run_dir),
        students=["llama3.2-1b"],
        data=DataConfig(
            mode="prompt_answer_pairs",
            train_path=str(tr_p),
            val_path=str(va_p),
            eval_path=str(te_p),
        ),
        validation=ValidationConfig(required_patterns=["^OK$"], semantic_judge=False),
        targets=SizingTargets(min_accuracy_pct=95.0, max_p95_latency_ms=5000.0, max_loops_per_model=2),
    )
    bundle = build_or_load_dataset(cfg, TaskSpec(cfg), work_dir=run_dir)
    (run_dir / "run_summary.json").write_text(
        json.dumps({
            "dataset_sha256": bundle.dataset_sha256,
            "history": [
                {
                    "model_key": "llama3.2-1b", "params_b": 1.2, "quant": "q4_k_m", "loop": 0,
                    "pass_rate_pct": 80.0, "ci_low_pct": 80.0, "ci_high_pct": 80.0,
                    "gate1_pct": 80.0, "gate2_pct": 80.0, "p95_latency_ms": 100.0,
                    "avg_latency_ms": 100.0, "weights_gb": 1.0, "decision": "continue", "loop_type": "sft",
                },
                {
                    "model_key": "llama3.2-1b", "params_b": 1.2, "quant": "q4_k_m", "loop": 1,
                    "pass_rate_pct": 75.0, "ci_low_pct": 75.0, "ci_high_pct": 75.0,
                    "gate1_pct": 75.0, "gate2_pct": 75.0, "p95_latency_ms": 100.0,
                    "avg_latency_ms": 100.0, "weights_gb": 1.0, "decision": "marginal_stop", "loop_type": "dpo",
                },
            ],
        }),
        encoding="utf-8",
    )

    class _RestartBackend(_ThreeWayFakeBackend):
        def __init__(self):
            super().__init__()
            self.ensured_tags: list[str] = []
            self.gen_calls = 0

        def ensure_tag(self, tag: str, gguf_dir: Path) -> None:
            self.ensured_tags.append(tag)

        def generate_reply(self, served_tag: str, messages: list[dict[str, str]]) -> tuple[str, float]:
            if served_tag not in self.ensured_tags:
                raise RuntimeError(f"404 Not Found: {served_tag}")
            self.gen_calls += 1
            return "OK", 100.0

    backend = _RestartBackend()
    engine = AdaptiveSizingEngine(cfg, backend=backend, teacher_fn=lambda _: "OK", progress_cb=lambda _: None)
    s1 = engine.run(resume=True)
    assert "restart-resume-llama3.2-1b-l0" in backend.ensured_tags
    assert s1["locked_test_record"]["pass_rate_pct"] == 100.0
    first_gen_calls = backend.gen_calls
    assert first_gen_calls == 1

    # Second resume reuses completed locked-test output without re-running eval
    s2 = engine.run(resume=True)
    assert s2["locked_test_record"]["pass_rate_pct"] == 100.0
    assert backend.gen_calls == first_gen_calls


def test_text_only_dpo_trainer_disables_vision_mode_without_images():
    class _FakeDataset:
        def __init__(self, cols: list[str]):
            self.column_names = cols

    class _FakeDPO:
        def __init__(self, train_dataset):
            self.is_vision_model = True
            self.prepared = self._prepare_dataset(train_dataset, object(), None, "train")

        def _prepare_dataset(self, dataset, processing_class, args, dataset_name):
            if self.is_vision_model:
                raise AttributeError("GemmaTokenizer has no attribute tokenizer")
            return "text_ok"

    wrapped_cls = make_text_only_dpo_trainer_cls(_FakeDPO)
    t_text = wrapped_cls(_FakeDataset(["prompt", "chosen", "rejected"]))
    assert t_text.is_vision_model is False
    assert t_text.prepared == "text_ok"

    try:
        wrapped_cls(_FakeDataset(["prompt", "chosen", "rejected", "images"]))
        raise AssertionError("Expected vision path when 'images' column is present")
    except AttributeError as exc:
        assert "tokenizer" in str(exc)


def test_apply_rpo_regularization_prefers_trl5_loss_type_and_weights():
    class _TRL5Config:
        def __init__(self, rpo_alpha=None, loss_type="sigmoid", loss_weights=None):
            self.rpo_alpha = rpo_alpha
            self.loss_type = loss_type
            self.loss_weights = loss_weights

    class _LegacyTRLConfig:
        def __init__(self, rpo_alpha=None):
            self.rpo_alpha = rpo_alpha

    out5 = apply_rpo_regularization({"beta": 0.25, "rpo_alpha": 0.2}, _TRL5Config, 0.5)
    assert out5["loss_type"] == ["sigmoid", "sft"]
    assert out5["loss_weights"] == [1.0, 0.5]
    assert "rpo_alpha" not in out5

    out_legacy = apply_rpo_regularization({"beta": 0.25}, _LegacyTRLConfig, 0.5)
    assert out_legacy["rpo_alpha"] == 0.5
    assert "loss_type" not in out_legacy


def test_evaluate_two_gate_verify_numeric_facts_hook():
    class _NumericTask(TaskSpec):
        def verify_numeric_facts(self, reply: str, sample: TaskSample) -> tuple[bool, bool, str]:
            if "BAD_MATH" in reply:
                return True, False, "out_of_tolerance:600_vs_300"
            if "GOOD_MATH" in reply:
                return True, True, "Verified within +-20%"
            return False, True, ""

    cfg = ExperimentConfig(name="num-hook", validation=ValidationConfig(semantic_judge=True))
    task = _NumericTask(cfg)
    calls: list[str] = []

    def _judge(msgs):
        calls.append(msgs[0]["content"])
        return '{"pass": true, "factual_ok": true, "instruction_ok": true, "reason": "ok"}'

    s = TaskSample(prompt="check", answer=None, category="math")
    v_bad = evaluate_two_gate(task, s, "BAD_MATH", judge_fn=_judge, use_semantic_judge=True)
    assert v_bad.passed is False and v_bad.gate1_ok is True and v_bad.gate2_ok is False
    assert "deterministic_numeric_fail" in v_bad.gate2_reason
    assert len(calls) == 0

    v_good = evaluate_two_gate(task, s, "GOOD_MATH", judge_fn=_judge, use_semantic_judge=True)
    assert v_good.passed is True
    assert len(calls) == 1
    assert "DETERMINISTIC PYTHON ARITHMETIC VERIFIED" in calls[0]


def test_effective_judge_workers_fallback_and_override():
    cfg_default = ExperimentConfig(name="jw-default", workers=2)
    assert cfg_default.effective_judge_workers() == 2

    cfg_override = ExperimentConfig(name="jw-override", workers=1, judge_workers=4)
    assert cfg_override.effective_judge_workers() == 4

    cfg_floor = ExperimentConfig(name="jw-floor", workers=1, judge_workers=0)
    assert cfg_floor.effective_judge_workers() == 1


def test_validation_config_numeric_tolerance_pct():
    cfg_default = ValidationConfig()
    assert cfg_default.numeric_tolerance_pct == 20.0

    cfg_custom = ValidationConfig(numeric_tolerance_pct=10.0)
    assert cfg_custom.numeric_tolerance_pct == 10.0


def test_strict_tie_break_keeps_loop0_when_dpo_ties(tmp_path: Path):
    tr_p = tmp_path / "train.jsonl"
    ev_p = tmp_path / "eval.jsonl"
    tr_p.write_text(json.dumps({"prompt": "alpha train item", "answer": "OK"}) + "\n", encoding="utf-8")
    ev_p.write_text(
        "\n".join(json.dumps({"prompt": f"eval item {i}", "answer": "OK"}) for i in range(2)) + "\n",
        encoding="utf-8",
    )

    class _FlatBackend(_ThreeWayFakeBackend):
        def generate_reply(self, served_tag: str, messages: list[dict[str, str]]) -> tuple[str, float]:
            # Both Loop 0 and Loop 1 score identically (50% = 1/2), so Loop 1 must NOT overwrite Loop 0
            last_u = messages[-1]["content"]
            return ("OK" if "item 0" in last_u else "NO"), 50.0

    cfg = ExperimentConfig(
        name="tie-break-l0",
        output_dir=str(tmp_path / "run"),
        students=["llama3.2-1b"],
        data=DataConfig(mode="prompt_answer_pairs", train_path=str(tr_p), eval_path=str(ev_p)),
        validation=ValidationConfig(required_patterns=["^OK$"], semantic_judge=False),
        targets=SizingTargets(
            min_accuracy_pct=90.0,
            max_p95_latency_ms=5000.0,
            max_loops_per_model=3,
            min_marginal_gain_pct=1.0,
            patience=1,
        ),
    )
    engine = AdaptiveSizingEngine(cfg, backend=_FlatBackend(), teacher_fn=lambda _: "OK", progress_cb=lambda _: None)
    summary = engine.run()
    assert summary["history"][-1]["decision"] == "marginal_stop"
    assert summary["best_record"]["loop"] == 0


def test_imatrix_calibration_text_and_quantization(tmp_path: Path, monkeypatch):
    from minfit_llm.train import qlora as qlora_mod

    # Defaults on TrainingConfig
    tcfg = TrainingConfig()
    assert tcfg.imatrix_enabled is False
    assert tcfg.imatrix_chunks == 48
    assert tcfg.imatrix_ctx == 512

    # Build calibration text from JSONL and TXT
    jl = tmp_path / "train.jsonl"
    jl.write_text(
        "\n".join([
            json.dumps({"messages": [{"role": "user", "content": "Ate apple"}, {"role": "assistant", "content": "95 kcal"}]}),
            json.dumps({"prompt": "Ran 30m", "answer": "300 kcal"}),
        ]) + "\n",
        encoding="utf-8",
    )
    out_txt = tmp_path / "calib.txt"
    qlora_mod.build_imatrix_calibration_text(jl, out_txt, max_rows=10)
    txt = out_txt.read_text(encoding="utf-8")
    assert "Ate apple" in txt and "95 kcal" in txt and "Ran 30m" in txt

    # Missing binaries cleanly fall back with warning
    monkeypatch.setattr(qlora_mod, "find_llama_binary", lambda _name: None)
    exp_miss, warn_miss = qlora_mod.apply_imatrix_quantization(
        tmp_path / "model-f16.gguf", tmp_path / "out", ["q4_k_m"], out_txt
    )
    assert exp_miss == {} and "imatrix_binaries_not_found_fallback_standard" in warn_miss

    # Mocked llama-quantize / llama-imatrix invocations wire --imatrix cleanly
    f16 = tmp_path / "model-f16.gguf"
    f16.write_bytes(b"GGUF")
    calls: list[list[str]] = []

    def _fake_run(cmd, check=False):
        calls.append(list(cmd))
        # Create expected output file for each step
        if cmd[0] == "mock-q" and len(cmd) == 4:
            Path(cmd[2]).write_bytes(b"Q8")
        elif cmd[0] == "mock-i" and "-o" in cmd:
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"IMAT")
        elif cmd[0] == "mock-q" and "--imatrix" in cmd:
            Path(cmd[4]).write_bytes(b"Q4IMAT")

        class _Proc:
            returncode = 0

        return _Proc()

    monkeypatch.setattr(qlora_mod.subprocess, "run", _fake_run)
    exported, warns = qlora_mod.apply_imatrix_quantization(
        f16,
        tmp_path / "out_ok",
        ["q4_k_m", "q8_0"],
        out_txt,
        chunks=24,
        ctx=256,
        llama_quant_bin="mock-q",
        llama_imat_bin="mock-i",
    )
    assert warns == []
    assert "q4_k_m" in exported and "q8_0" in exported
    assert Path(exported["q4_k_m"]).exists() and "imatrix-q4_k_m" in exported["q4_k_m"]
    assert Path(exported["q8_0"]).exists()
    assert any("--imatrix" in c for c in calls)
    assert any(c[0] == "mock-i" and "--chunks" in c and "24" in c for c in calls)
    assert any(c[0] == "mock-i" and "--process-output" in c for c in calls)


def test_attach_frozen_sft_ref_adapter_and_dpo_max_epochs(tmp_path: Path):
    from minfit_llm.train.qlora import attach_frozen_sft_ref_adapter, compute_effective_dpo_schedule

    # 1. Frozen sft_ref adapter path
    class _CfgWithRefAdapter:
        def __init__(self, ref_adapter_name=None, model_adapter_name=None):
            pass

    class _FakeParam:
        def __init__(self):
            self.requires_grad = True

    class _FakePeft:
        def __init__(self):
            self.loaded = []
            self.active = None
            self._p = _FakeParam()

        def load_adapter(self, path, adapter_name=None, is_trainable=True):
            self.loaded.append((path, adapter_name, is_trainable))

        def named_parameters(self):
            yield ("layer.lora_A.ref.weight", self._p)

        def set_adapter(self, name):
            self.active = name

    m = _FakePeft()
    kw, mode = attach_frozen_sft_ref_adapter(m, tmp_path / "sft", {}, _CfgWithRefAdapter)
    assert mode == "frozen_sft_adapter"
    assert kw["ref_adapter_name"] == "ref" and kw["model_adapter_name"] == "default"
    assert m.active == "default" and m._p.requires_grad is False

    # 1b. TRL 1.20.0+ path (DPOTrainer.__init__ auto-clones active "default" adapter -> "ref")
    class _CfgTRL1:
        def __init__(self, beta=0.1):
            pass

    class _TrainerTRL1:
        def compute_ref_log_probs(self, model, inputs):
            return "ref" if "ref" in model.peft_config else None

    m_trl1 = _FakePeft()
    kw_trl1, mode_trl1 = attach_frozen_sft_ref_adapter(
        m_trl1, tmp_path / "sft", {}, _CfgTRL1, trainer_cls=_TrainerTRL1
    )
    assert mode_trl1 == "trl_native_ref_pending"
    assert m_trl1.loaded == []  # Must NOT pre-load "ref" and collide with DPOTrainer.__init__
    assert "ref_adapter_name" not in kw_trl1

    # 2. Config without ref_adapter_name honestly warns (precompute_ref_log_probs still uses disable_adapter() on PEFT)
    class _CfgPrecompute:
        def __init__(self, precompute_ref_log_probs=False):
            pass

    kw2, mode2 = attach_frozen_sft_ref_adapter(object(), tmp_path / "sft", {}, _CfgPrecompute)
    assert mode2 == "peft_base_fallback_warning" and "precompute_ref_log_probs" not in kw2

    # 3. Warning fallback when neither supported
    class _CfgBare:
        def __init__(self, beta=0.1):
            pass

    _kw3, mode3 = attach_frozen_sft_ref_adapter(object(), tmp_path / "sft", {}, _CfgBare)
    assert mode3 == "peft_base_fallback_warning"

    # 4. Epoch cap respected by compute_effective_dpo_schedule
    cfg = TrainingConfig(dpo_epochs=1, dpo_max_epochs=2, dpo_batch_size=2, dpo_grad_accum=4, dpo_min_steps=50)
    ep, ga = compute_effective_dpo_schedule(10, cfg)
    assert ep <= 2 and ga == 1


def test_inquisitor_rejects_numeric_and_judge_failed_teacher_labels():
    from minfit_llm.engine.inquisitor import generate_inquisitor_probes

    class _NumTask(TaskSpec):
        def verify_numeric_facts(self, reply: str, sample: TaskSample) -> tuple[bool, bool, str]:
            if "BAD_NUM" in reply:
                return True, False, "bad_num"
            return True, True, "ok"

    cfg = ExperimentConfig(name="inq-verify", validation=ValidationConfig(semantic_judge=True, auto_json=False))
    task = _NumTask(cfg)

    calls = {"spec": 0}

    def _teacher(msgs):
        if "red-teamer" in msgs[0]["content"]:
            calls["spec"] += 1
            if calls["spec"] == 1:
                return json.dumps([
                    {"prompt": "probe numeric fail", "category": "cal", "target_error": "math"},
                    {"prompt": "probe judge fail", "category": "cal", "target_error": "tone"},
                    {"prompt": "probe clean pass", "category": "cal", "target_error": "ok"},
                ])
            return "[]"
        u = msgs[-1]["content"]
        if "numeric fail" in u:
            return "BAD_NUM answer"
        if "judge fail" in u:
            return "BAD_JUDGE answer"
        return "GOOD answer"

    def _judge(msgs):
        txt = msgs[1]["content"]
        ok = "BAD_JUDGE" not in txt
        return json.dumps({"pass": ok, "factual_ok": ok, "instruction_ok": ok, "reason": "ok" if ok else "bad"})

    probes = generate_inquisitor_probes(
        task=task,
        teacher_fn=_teacher,
        error_breakdown={"math": 2},
        sample_failures=[],
        train_rows=[],
        eval_rows=[],
        num_probes=3,
        workers=1,
        judge_fn=_judge,
        verify_with_judge=True,
    )
    assert [p.prompt for p in probes] == ["probe clean pass"]


def test_mine_dpo_pairs_skips_synthetic_negatives_by_default(tmp_path: Path):
    cfg = ExperimentConfig(
        name="no-syn-neg",
        output_dir=str(tmp_path / "run"),
        validation=ValidationConfig(require_json=True, json_required_keys=["a", "b"], semantic_judge=False),
        training=TrainingConfig(dpo_allow_synthetic_negatives=False, inquisitor_enabled=False),
    )
    assert TrainingConfig().dpo_allow_synthetic_negatives is False

    class _PassBackend(_ThreeWayFakeBackend):
        def generate_reply(self, served_tag: str, messages: list[dict[str, str]]) -> tuple[str, float]:
            return '```json\n{"a": 1, "b": 2}\n```', 20.0

    eng = AdaptiveSizingEngine(cfg, backend=_PassBackend(), progress_cb=lambda _: None)
    tr_rows = [{
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "give json"},
            {"role": "assistant", "content": '```json\n{"a": 1, "b": 2}\n```'},
        ],
        "meta": {"prompt": "give json", "category": "json"},
    }]
    stats = eng._mine_dpo_pairs("tag", tr_rows, tmp_path / "dpo.jsonl")
    assert stats.total_pairs == 0 and stats.mined_pairs == 0


def test_evaluate_two_gate_retries_unparseable_judge_json():
    cfg = ExperimentConfig(name="retry-j", validation=ValidationConfig(semantic_judge=True, judge_parse_retries=2))
    task = TaskSpec(cfg)
    sample = TaskSample(prompt="say hi", answer="hi", category="chat")
    attempts = {"n": 0}

    def _flaky_judge(msgs):
        attempts["n"] += 1
        if attempts["n"] < 3:
            return "Sorry, I forgot to output JSON!"
        return '```json\n{"pass": true, "factual_ok": true, "instruction_ok": true, "reason": "ok_on_retry"}\n```'

    v = evaluate_two_gate(task, sample, "hi there", judge_fn=_flaky_judge, use_semantic_judge=True)
    assert attempts["n"] == 3
    assert v.passed is True and v.gate2_ok is True and v.gate2_reason == "ok_on_retry"


def test_llm_client_captures_ttft_and_memory_gb(monkeypatch):
    from minfit_llm.config import EndpointConfig
    from minfit_llm.llm.client import LLMClient

    cli = LLMClient(EndpointConfig(provider="ollama", base_url="http://127.0.0.1:11434/v1", model="m:q4"))

    class _Resp:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload)

        def json(self):
            return self._payload

        def raise_for_status(self):
            assert self.status_code < 400

    monkeypatch.setattr(
        cli._client,
        "post",
        lambda url, json=None: _Resp(200, {
            "message": {"content": "hello"},
            "prompt_eval_count": 100,
            "prompt_eval_duration": 45_000_000,
            "eval_count": 20,
            "eval_duration": 200_000_000,
        }),
    )
    res = cli.chat([{"role": "user", "content": "hi"}], model="m:q4")
    assert res.ttft_ms == 45.0 and res.tokens_per_sec == 100.0 and res.prompt_tokens == 100

    monkeypatch.setattr(
        cli._client,
        "get",
        lambda url, timeout=5.0: _Resp(200, {
            "models": [{"name": "m:q4", "size_vram": 4 * (1024**3), "size": 5 * (1024**3)}]
        }),
    )
    vram_gib, ram_gib = cli.get_loaded_model_memory_gb("m:q4")
    assert vram_gib == 4.0 and ram_gib == 5.0
    cli.close()


def test_leakage_guard_char_ngrams_and_embeddings():
    # Minor morphological / spacing paraphrase caught by char 3-gram Jaccard
    g = LeakageGuard(["아침에 오트밀이랑 딸기 먹었어 칼로리 알려줘"], char_ngram_threshold=0.75, char_ngram_n=3)
    hit, kind = g.is_overlap("아침에 오트밀이랑 딸기 먹었어요 칼로리 알려줘")
    assert hit is True and kind == "fuzzy"

    # Semantic embedding cosine check catches zero-lexical-overlap paraphrase
    vecs = {
        "best restaurant nearby": [1.0, 0.0],
        "good place to eat close by": [0.96, 0.28],  # cos = 0.96 >= 0.88
        "quarterly tax filing deadline": [0.0, 1.0],
    }
    g_emb = LeakageGuard(
        ["best restaurant nearby"],
        embed_fn=lambda texts: [vecs[t] for t in texts],
        embedding_threshold=0.88,
    )
    hit_s, kind_s = g_emb.is_overlap("good place to eat close by")
    assert hit_s is True and kind_s == "semantic"
    hit_n, _ = g_emb.is_overlap("quarterly tax filing deadline")
    assert hit_n is False


def test_promotion_gate_rejects_subthreshold_dpo_gain(tmp_path: Path):
    tr_p = tmp_path / "train.jsonl"
    ev_p = tmp_path / "eval.jsonl"
    tr_p.write_text(
        "\n".join(json.dumps({"prompt": f"train item {i}", "answer": "OK"}) for i in range(4)) + "\n",
        encoding="utf-8",
    )
    ev_p.write_text(
        "\n".join(json.dumps({"prompt": f"eval query {i}", "answer": "OK"}) for i in range(20)) + "\n",
        encoding="utf-8",
    )

    class _SmallGainBackend(_ThreeWayFakeBackend):
        def generate_reply(self, served_tag: str, messages: list[dict[str, str]]) -> tuple[str, float]:
            q = messages[-1]["content"]
            idx = int(q.split()[-1]) if q.startswith("eval query ") else -1
            if served_tag.endswith("-l0"):
                return ("OK" if idx < 10 else "NO"), 50.0  # 50% (10/20)
            return ("OK" if idx < 11 else "NO"), 50.0      # 55% (11/20, +5% but p=1.0 -> not sig!)

    cfg = ExperimentConfig(
        name="sig-gate",
        output_dir=str(tmp_path / "run"),
        students=["llama3.2-1b"],
        data=DataConfig(mode="prompt_answer_pairs", train_path=str(tr_p), eval_path=str(ev_p)),
        validation=ValidationConfig(required_patterns=["^OK$"], semantic_judge=False),
        training=TrainingConfig(dpo_allow_synthetic_negatives=True, inquisitor_enabled=False),
        targets=SizingTargets(
            min_accuracy_pct=90.0,
            max_p95_latency_ms=5000.0,
            max_loops_per_model=2,
            min_marginal_gain_pct=1.0,
            require_significant_promotion=True,
            patience=2,
        ),
    )
    eng = AdaptiveSizingEngine(cfg, backend=_SmallGainBackend(), teacher_fn=lambda _: "OK", progress_cb=lambda _: None)
    summary = eng.run()
    # +5% (11/20 vs 10/20, McNemar p=1.0) is NOT significant, so Loop 0 must remain best_record!
    assert summary["best_record"]["loop"] == 0
    assert summary["best_record"]["pass_rate_pct"] == 50.0


def test_imatrix_stratification_process_output_retry_and_subprocess_timeout(tmp_path: Path, monkeypatch):
    import pytest

    from minfit_llm.train import qlora as qlora_mod

    # 1. Stratified calibration text picks across ALL categories even when cat_a dominates file head
    jl = tmp_path / "im.jsonl"
    rows = (
        [{"prompt": f"a_{i}", "answer": "ans", "category": "cat_a"} for i in range(20)]
        + [{"prompt": f"b_{i}", "answer": "ans", "category": "cat_b"} for i in range(3)]
    )
    jl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out_txt = tmp_path / "cal_strat.txt"
    qlora_mod.build_imatrix_calibration_text(jl, out_txt, max_rows=4, seed=42)
    txt = out_txt.read_text(encoding="utf-8")
    assert "a_" in txt and "b_" in txt

    # 2. --process-output unsupported -> auto-retries once without --process-output
    f16 = tmp_path / "m-f16.gguf"
    f16.write_bytes(b"GGUF")
    calls: list[list[str]] = []

    def _retry_run(cmd, check=False):
        calls.append(list(cmd))

        class _Proc:
            returncode = 0

        if cmd[0] == "mq" and len(cmd) == 4:
            Path(cmd[2]).write_bytes(b"Q8")
        elif cmd[0] == "mi":
            if "--process-output" in cmd:
                _Proc.returncode = 1
            else:
                Path(cmd[cmd.index("-o") + 1]).write_bytes(b"IM")
        elif cmd[0] == "mq" and "--imatrix" in cmd:
            Path(cmd[4]).write_bytes(b"Q4")
        return _Proc()

    monkeypatch.setattr(qlora_mod.subprocess, "run", _retry_run)
    exp, warns = qlora_mod.apply_imatrix_quantization(
        f16, tmp_path / "im_out", ["q4_k_m"], out_txt, process_output=True, llama_quant_bin="mq", llama_imat_bin="mi"
    )
    assert "q4_k_m" in exp and "imatrix_process_output_unsupported_retried" in warns
    assert sum(1 for c in calls if c[0] == "mi") == 2

    # 3. run_in_subprocess enforces timeout and kills child process group
    class _SlowProc:
        pid = 99999

        def wait(self, timeout=None):
            import subprocess as _sp

            raise _sp.TimeoutExpired(cmd="mock", timeout=timeout or 1)

        def poll(self):
            return 0

    killed: list[bool] = []
    monkeypatch.setattr(qlora_mod.subprocess, "Popen", lambda *a, **kw: _SlowProc())
    monkeypatch.setattr(qlora_mod, "_terminate_process_group", lambda p: killed.append(True))
    with pytest.raises(TimeoutError):
        qlora_mod.run_in_subprocess("sft", {"train_cfg": {"subprocess_timeout_sec": 60}}, timeout_sec=1)
    assert killed == [True]


def test_dynamic_active_adapter_resume_promotion_and_report_telemetry(tmp_path: Path):
    from dataclasses import asdict

    from minfit_llm.engine.orchestrator import LoopRecord, _select_best_prior_train
    from minfit_llm.reporting.report import render_leaderboard_md
    from minfit_llm.train.qlora import attach_frozen_sft_ref_adapter

    # 1. Dynamic active_adapter preserved when loading frozen sft_ref
    class _Cfg:
        def __init__(self, ref_adapter_name=None, model_adapter_name=None):
            pass

    class _Peft:
        active_adapter = ["custom_sft"]

        def __init__(self):
            self.selected = None

        def load_adapter(self, path, adapter_name=None, is_trainable=True):
            pass

        def set_adapter(self, name):
            self.selected = name

    m = _Peft()
    kw, mode = attach_frozen_sft_ref_adapter(m, tmp_path / "sft", {}, _Cfg)
    assert mode == "frozen_sft_adapter"
    assert kw["model_adapter_name"] == "custom_sft" and m.selected == "custom_sft"

    # 2. _select_best_prior_train keeps Loop 0 on sub-threshold Loop 1 gain
    def _rec(loop: int, pct: float, sig: int = 0) -> LoopRecord:
        return LoopRecord(
            model_key="m", params_b=1.0, quant="q4_k_m", loop=loop,
            pass_rate_pct=pct, ci_low_pct=pct - 2, ci_high_pct=pct + 2,
            gate1_pct=100.0, gate2_pct=pct, p95_latency_ms=100.0,
            avg_latency_ms=80.0, weights_gb=1.2, decision="continue",
            avg_ttft_ms=22.0, p95_ttft_ms=35.0, peak_vram_gb=4.5,
            mcnemar={"improved": 1, "regressed": 0, "p_value": 1.0, "significant_05": sig} if loop > 0 else None,
        )

    r0 = _rec(0, 80.0)
    r1 = _rec(1, 80.5, sig=0)
    best = _select_best_prior_train([r0, r1], SizingTargets(min_marginal_gain_pct=1.0))
    assert best.loop == 0
    best_sig = _select_best_prior_train([r0, _rec(1, 85.0, sig=0)], SizingTargets(min_marginal_gain_pct=1.0, require_significant_promotion=True))
    assert best_sig.loop == 0

    # 3. Leaderboard surfaces P95 TTFT, Peak VRAM, and GiB when populated
    md = render_leaderboard_md({
        "name": "tel-test",
        "teacher": "t",
        "search_strategy": "ascending",
        "targets": SizingTargets(max_p95_ttft_ms=100.0, max_vram_gb=6.0).model_dump(mode="json"),
        "history": [asdict(r0)],
        "winner_model": None,
    })
    assert "P95 TTFT" in md and "Peak VRAM" in md and "4.5 GiB" in md and "35.0 ms" in md and "1.2 GiB" in md


def test_rejected_dpo_loop_does_not_overwrite_eval_outputs(tmp_path: Path):
    tr_p = tmp_path / "train.jsonl"
    ev_p = tmp_path / "eval.jsonl"
    tr_p.write_text(
        "\n".join(json.dumps({"prompt": f"tr item {i}", "answer": "OK"}) for i in range(4)) + "\n",
        encoding="utf-8",
    )
    ev_p.write_text(
        "\n".join(json.dumps({"prompt": f"ev item {i}", "answer": "OK"}) for i in range(20)) + "\n",
        encoding="utf-8",
    )

    class _NoisyDpoBackend(_ThreeWayFakeBackend):
        def generate_reply(self, served_tag: str, messages: list[dict[str, str]]) -> tuple[str, float]:
            q = messages[-1]["content"]
            idx = int(q.split()[-1]) if q.startswith("ev item ") else -1
            if served_tag.endswith("-l0"):
                return ("OK" if idx < 10 else "NO"), 50.0  # 50% (10/20)
            return ("OK" if idx < 11 else "NO"), 50.0      # 55% (not significant!)

    cfg = ExperimentConfig(
        name="no-overwrite",
        output_dir=str(tmp_path / "run"),
        students=["llama3.2-1b"],
        data=DataConfig(mode="prompt_answer_pairs", train_path=str(tr_p), eval_path=str(ev_p)),
        validation=ValidationConfig(required_patterns=["^OK$"], semantic_judge=False),
        training=TrainingConfig(dpo_allow_synthetic_negatives=True, inquisitor_enabled=False),
        targets=SizingTargets(
            min_accuracy_pct=90.0,
            max_p95_latency_ms=5000.0,
            max_loops_per_model=2,
            min_marginal_gain_pct=1.0,
            require_significant_promotion=True,
            patience=2,
        ),
    )
    eng = AdaptiveSizingEngine(cfg, backend=_NoisyDpoBackend(), teacher_fn=lambda _: "OK", progress_cb=lambda _: None)
    eng.run()
    rows = [json.loads(ln) for ln in (tmp_path / "run" / "eval_outputs.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert all(r["loop"] == 0 for r in rows)


def test_resume_reloads_best_outcomes_for_mcnemar_and_promotion(tmp_path: Path):
    run_dir = tmp_path / "run_res"
    tr_p = tmp_path / "train.jsonl"
    ev_p = tmp_path / "eval.jsonl"
    tr_p.write_text(
        "\n".join(json.dumps({"prompt": f"tr prompt {i}", "answer": "OK"}) for i in range(4)) + "\n",
        encoding="utf-8",
    )
    ev_p.write_text(
        "\n".join(json.dumps({"prompt": f"ev prompt {i}", "answer": "OK"}) for i in range(20)) + "\n",
        encoding="utf-8",
    )

    class _ResumeBackend(_ThreeWayFakeBackend):
        def generate_reply(self, served_tag: str, messages: list[dict[str, str]]) -> tuple[str, float]:
            q = messages[-1]["content"]
            if q.startswith("tr prompt "):
                return "NO", 50.0  # Real on-policy failure so Loop 1 mines DPO pairs cleanly
            idx = int(q.split()[-1]) if q.startswith("ev prompt ") else -1
            if served_tag.endswith("-l0"):
                return ("OK" if idx < 10 else "NO"), 50.0
            return ("OK" if idx < 11 else "NO"), 50.0  # +5%, McNemar p=1.0 (not sig!)

    # Run Loop 0 only first
    cfg0 = ExperimentConfig(
        name="res-mc",
        output_dir=str(run_dir),
        students=["llama3.2-1b"],
        data=DataConfig(mode="prompt_answer_pairs", train_path=str(tr_p), eval_path=str(ev_p)),
        validation=ValidationConfig(required_patterns=["^OK$"], semantic_judge=False),
        training=TrainingConfig(dpo_allow_synthetic_negatives=True, inquisitor_enabled=False),
        targets=SizingTargets(
            min_accuracy_pct=90.0,
            max_p95_latency_ms=5000.0,
            max_loops_per_model=1,
            min_marginal_gain_pct=1.0,
            require_significant_promotion=True,
            patience=2,
        ),
    )
    AdaptiveSizingEngine(cfg0, backend=_ResumeBackend(), teacher_fn=lambda _: "OK", progress_cb=lambda _: None).run()

    # Simulate resume with max_loops_per_model=2 and clear terminal status on loop 0
    s_path = run_dir / "run_summary.json"
    saved = json.loads(s_path.read_text(encoding="utf-8"))
    saved["history"][0]["decision"] = "continue"
    s_path.write_text(json.dumps(saved), encoding="utf-8")

    # Create dummy adapter marker so resume treats loop 0 adapter as present
    l0_final = run_dir / "models" / "llama3.2-1b" / "loop_0" / "sft" / "final"
    l0_final.mkdir(parents=True, exist_ok=True)
    (l0_final / "adapter_config.json").write_text("{}", encoding="utf-8")

    cfg1 = cfg0.model_copy(deep=True)
    cfg1.targets.max_loops_per_model = 2
    s1 = AdaptiveSizingEngine(cfg1, backend=_ResumeBackend(), teacher_fn=lambda _: "OK", progress_cb=lambda _: None).run(resume=True)
    assert len(s1["history"]) == 2
    assert s1["history"][1]["mcnemar"] is not None
    assert s1["history"][1]["mcnemar"]["improved"] == 1
    # Because require_significant_promotion=True and p=1.0, resumed Loop 1 must NOT replace Loop 0!
    assert s1["best_record"]["loop"] == 0


def test_strip_f16_suffix_and_imatrix_dot_f16_filename(tmp_path: Path, monkeypatch):
    from minfit_llm.train import qlora

    assert qlora._strip_f16_suffix("gemma-4-E2B-it.F16") == "gemma-4-E2B-it"
    assert qlora._strip_f16_suffix("gemma-4-E2B-it-f16") == "gemma-4-E2B-it"
    assert qlora._strip_f16_suffix("gemma-4-E2B-it_BF16") == "gemma-4-E2B-it"
    assert qlora._F16_GGUF_RE.search("gemma-4-E2B-it.F16.gguf")
    assert not qlora._F16_GGUF_RE.search("gemma-4-E2B-it-imatrix-q4_k_m.gguf")
    assert not qlora._F16_GGUF_RE.search("gemma-4-E2B-it.F16-imatrix-q4_k_m.gguf")

    f16_gguf = tmp_path / "gemma-4-E2B-it.F16.gguf"
    f16_gguf.write_bytes(b"gguf")
    calib_txt = tmp_path / "calib.txt"
    calib_txt.write_text("hello\n", encoding="utf-8")

    def _fake_run(cmd, check=False):
        if cmd[0] == "fake-q" and "--imatrix" not in cmd:
            Path(cmd[2]).write_bytes(b"q8")
        elif cmd[0] == "fake-i":
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"imat")
        elif cmd[0] == "fake-q" and "--imatrix" in cmd:
            Path(cmd[4]).write_bytes(b"q4")
        return type("_R", (), {"returncode": 0})()

    monkeypatch.setattr(qlora.subprocess, "run", _fake_run)
    exported, warns = qlora.apply_imatrix_quantization(
        f16_gguf,
        tmp_path,
        ["q4_k_m"],
        calib_txt,
        llama_quant_bin="fake-q",
        llama_imat_bin="fake-i",
    )
    assert warns == []
    out_p = Path(exported["q4_k_m"])
    assert out_p.name == "gemma-4-E2B-it-imatrix-q4_k_m.gguf"
    assert out_p.exists()


def test_run_in_subprocess_includes_worker_traceback_on_failure():
    from dataclasses import asdict

    import pytest

    from minfit_llm.train.qlora import run_in_subprocess

    with pytest.raises(RuntimeError) as exc_info:
        run_in_subprocess(
            "invalid_action",
            {
                "model_spec": asdict(MODEL_REGISTRY["llama3.2-1b"]),
                "train_cfg": TrainingConfig().model_dump(mode="json"),
            },
            timeout_sec=30,
        )
    msg = str(exc_info.value)
    assert "exited with code" in msg
    assert "Unknown worker action: invalid_action" in msg


def test_inquisitor_runs_all_teacher_calls_before_any_judge_call():
    from minfit_llm.engine.inquisitor import generate_inquisitor_probes

    cfg = ExperimentConfig(name="inq-two-stage", validation=ValidationConfig(semantic_judge=True, auto_json=False))
    task = TaskSpec(cfg)
    events: list[str] = []

    def _teacher(msgs):
        if "red-teamer" in msgs[0]["content"]:
            return json.dumps([
                {"prompt": "first fresh scenario alpha", "category": "general", "target_error": "e1"},
                {"prompt": "second fresh scenario beta", "category": "general", "target_error": "e2"},
                {"prompt": "third fresh scenario gamma", "category": "general", "target_error": "e3"},
            ])
        events.append("teacher_solve")
        return "VALID teacher reply"

    def _judge(msgs):
        events.append("judge_verify")
        return json.dumps({"pass": True, "factual_ok": True, "instruction_ok": True, "reason": "ok"})

    probes = generate_inquisitor_probes(
        task=task,
        teacher_fn=_teacher,
        error_breakdown={"e1": 2},
        sample_failures=[],
        train_rows=[],
        eval_rows=[],
        num_probes=3,
        workers=2,
        seed=42,
        judge_fn=_judge,
        verify_with_judge=True,
    )
    assert len(probes) == 3
    assert events == ["teacher_solve", "teacher_solve", "teacher_solve", "judge_verify", "judge_verify", "judge_verify"]


def test_export_to_gguf_keeps_f16_and_imatrix_scratch_in_tmpdir(tmp_path: Path, monkeypatch):
    from minfit_llm.train import qlora

    out_dir = tmp_path / "drive_out"
    scratch_dir = tmp_path / "local_nvme_scratch"
    calib_jsonl = tmp_path / "train.jsonl"
    calib_jsonl.write_text(
        json.dumps({"prompt": "sample food", "answer": "200 kcal", "category": "cal_tracker"}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("MINFIT_GGUF_TMPDIR", str(scratch_dir))

    seen_imat_out_dirs: list[Path] = []

    class _FakeModel:
        def save_pretrained_gguf(self, name, tok, quantization_method=None):
            Path(f"{name}_gguf").mkdir(exist_ok=True)
            (Path(f"{name}_gguf") / "gemma-4-E2B-it.F16.gguf").write_bytes(b"f16data")
            (Path(f"{name}_gguf") / "Modelfile").write_text("FROM ./gemma-4-E2B-it.F16.gguf\n", encoding="utf-8")

    monkeypatch.setattr(qlora, "load_trainable_model", lambda *_a, **_kw: (_FakeModel(), object(), None))
    monkeypatch.setattr(qlora, "find_llama_binary", lambda n: f"/fake/{n}")

    def _fake_imatrix(f16_gguf, stage_dir, quants, calib_txt, **_kw):
        seen_imat_out_dirs.append(Path(stage_dir))
        dest = Path(stage_dir) / "gemma-4-E2B-it-imatrix-q4_k_m.gguf"
        dest.write_bytes(b"q4imat")
        return {"q4_k_m": str(dest)}, []

    monkeypatch.setattr(qlora, "apply_imatrix_quantization", _fake_imatrix)

    res = qlora.export_to_gguf(
        MODEL_REGISTRY["gemma4-e2b"],
        TrainingConfig(quants=["q4_k_m"], imatrix_enabled=True),
        tmp_path / "adapter",
        out_dir,
        quants=["q4_k_m"],
        calib_path=calib_jsonl,
    )
    assert res["imatrix_used"] is True
    assert seen_imat_out_dirs and str(seen_imat_out_dirs[0]).startswith(str(scratch_dir.resolve()))
    assert sorted(p.name for p in out_dir.iterdir()) == [
        "Modelfile",
        "Modelfile.q4_k_m",
        "gemma-4-E2B-it-imatrix-q4_k_m.gguf",
    ]
    assert list(scratch_dir.iterdir()) == []
    assert "FROM ./gemma-4-E2B-it-imatrix-q4_k_m.gguf" in (out_dir / "Modelfile").read_text(encoding="utf-8")


def test_v26_qwen_think_off_fallback(monkeypatch):
    from minfit_llm.config import EndpointConfig
    from minfit_llm.llm.client import LLMClient

    seen_thinks: list[object] = []

    class _Resp:
        def __init__(self, code: int, body: dict, text: str = ""):
            self.status_code = code
            self._body = body
            self.text = text

        def json(self):
            return self._body

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    def _fake_post(_url, json=None, **_kw):
        seen_thinks.append(json.get("think") if json else None)
        if json and json.get("think") is False:
            return _Resp(400, {}, "think must be one of xhigh/high/low/off")
        return _Resp(200, {"message": {"content": '{"pass": true}'}, "eval_count": 5, "eval_duration": 1_000_000})

    cli = LLMClient(EndpointConfig(provider="ollama", base_url="http://127.0.0.1:11434/v1", model="qwen4"))
    monkeypatch.setattr(cli._client, "post", _fake_post)
    res = cli.chat([{"role": "user", "content": "hi"}], disable_thinking=True)
    assert res.text == '{"pass": true}'
    assert seen_thinks == [False, "off"]


def test_v26_evaluate_two_gate_omits_ref_context_when_numeric_verified():
    from minfit_llm.config import ExperimentConfig
    from minfit_llm.eval.validators import evaluate_two_gate
    from minfit_llm.task import TaskSample, TaskSpec

    class _NumTask(TaskSpec):
        def get_reference_context(self, sample):
            return "RAW_NUMERIC_TABLE: 100kcal"

        def verify_numeric_facts(self, reply, sample):
            return True, True, "Verified within ±20%"

    captured: list[list[dict[str, str]]] = []

    def _judge(msgs):
        captured.append(msgs)
        return '{"pass": true, "factual_ok": true, "instruction_ok": true, "reason": "ok"}'

    task = _NumTask(ExperimentConfig())
    v = evaluate_two_gate(task, TaskSample(prompt="ran 20m", answer=None), "ok", judge_fn=_judge, use_semantic_judge=True)
    assert v.passed is True
    assert captured and "RAW_NUMERIC_TABLE" not in captured[0][1]["content"]
    assert "DETERMINISTIC PYTHON ARITHMETIC VERIFIED" in captured[0][0]["content"]


def test_v26_imatrix_stratification_uses_meta_role_when_category_general(tmp_path: Path):
    from minfit_llm.train.qlora import build_imatrix_calibration_text

    src = tmp_path / "train.jsonl"
    rows = []
    for role in ("secrets", "travel", "assistant", "workout"):
        for i in range(10):
            rows.append(json.dumps({"messages": [{"role": "user", "content": f"{role}_prompt_{i}"}, {"role": "assistant", "content": f"{role}_ans_{i}"}], "meta": {"category": "general", "role": role}}))
    src.write_text("\n".join(rows) + "\n", encoding="utf-8")
    out_txt = tmp_path / "cal.txt"
    build_imatrix_calibration_text(src, out_txt, max_rows=8, seed=42)
    txt = out_txt.read_text(encoding="utf-8")
    for role in ("secrets", "travel", "assistant", "workout"):
        assert f"{role}_prompt_" in txt


def test_v26_inquisitor_target_lang_matching_and_failure_weighted_mining():
    import random

    from minfit_llm.engine.inquisitor import _pick_system_prompt, _resolve_meta_category

    assert _resolve_meta_category({"category": "general", "role": "secrets"}) == "secrets"
    pool = [
        "Role: multilingual | UserLang: Korean | TargetLang: French\nUser: 민수",
        "Role: multilingual | UserLang: Korean | TargetLang: Japanese\nUser: 민수",
        "Role: multilingual | UserLang: Korean | TargetLang: Spanish\nUser: 민수",
    ]
    picked = _pick_system_prompt("일본어로 길 묻는 표현 알려줘", "multilingual", "", {"multilingual": pool}, pool, "", random.Random(1))
    assert "TargetLang: Japanese" in (picked or "")

    rows = [{"meta": {"category": "general", "role": "easy", "i": i}} for i in range(100)] + [
        {"meta": {"category": "general", "role": "hard", "i": i}} for i in range(100)
    ]
    sub = _select_stratified_mining_subset(rows, limit=40, loop_idx=1, category_failure_weights={"easy": 0.1, "hard": 0.9})
    hard_n = sum(1 for r in sub if r["meta"]["role"] == "hard")
    easy_n = sum(1 for r in sub if r["meta"]["role"] == "easy")
    assert hard_n > easy_n * 2


def test_v26_inquisitor_syncs_probe_date_prefix_to_system_today():
    from minfit_llm.engine.inquisitor import _sync_probe_date_prefix

    sys_p = "Role: assistant | Tone: concise | Lang: English\nUser: Alex | Today: 2025-11-03 (Mon) | Tomorrow: 2025-11-04"
    synced = _sync_probe_date_prefix("[2027-08-14 09:30:00] Schedule dentist tomorrow at 3pm", sys_p)
    assert synced == "[2025-11-03 09:30:00] Schedule dentist tomorrow at 3pm"

    # Unchanged when prompt has no leading timestamp or system prompt has no Today:
    assert _sync_probe_date_prefix("Schedule dentist tomorrow at 3pm", sys_p) == "Schedule dentist tomorrow at 3pm"
    assert _sync_probe_date_prefix("[2027-08-14 09:30:00] Hello", "Role: casual | Lang: English") == "[2027-08-14 09:30:00] Hello"

