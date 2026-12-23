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
