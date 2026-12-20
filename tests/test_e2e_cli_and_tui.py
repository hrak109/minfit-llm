"""End-to-end local automated tests exercising all CLI commands and TUI menu flows (Steps 1-10) without GPU/ICE."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from rich.console import Console
from typer.testing import CliRunner

from rightsize_llm import cli, tui
from rightsize_llm.config import DataConfig, EndpointConfig, ExperimentConfig, SizingTargets, ValidationConfig
from rightsize_llm.engine.orchestrator import AdaptiveSizingEngine, ModelBackend
from rightsize_llm.models.registry import ModelSpec

runner = CliRunner()


class _FastMockBackend(ModelBackend):
    """Zero-GPU mock backend that simulates SFT -> DPO improvement and fast inference."""

    def __init__(self) -> None:
        self.sft_calls = 0
        self.dpo_calls = 0
        self._l0_calls = 0

    def preflight_check(self, spec: ModelSpec, eval_rows: list[dict]) -> tuple[bool, float, str]:
        return True, 120.0, "ok"

    def train_sft(self, spec: ModelSpec, train_jsonl: Path, out_dir: Path) -> Path:
        self.sft_calls += 1
        final = out_dir / "final"
        final.mkdir(parents=True, exist_ok=True)
        return final

    def train_dpo(self, spec: ModelSpec, dpo_jsonl: Path, base_adapter: Path, out_dir: Path) -> Path:
        self.dpo_calls += 1
        final = out_dir / "final"
        final.mkdir(parents=True, exist_ok=True)
        return final

    def export_student(self, spec: ModelSpec, adapter_dir: Path, out_dir: Path, tag: str) -> tuple[str, float]:
        out_dir.mkdir(parents=True, exist_ok=True)
        return tag, spec.est_q4_size_gb

    def generate_reply(self, served_tag: str, messages: list[dict[str, str]]) -> tuple[str, float]:
        # Loop 0 fails 1 of every 4 calls (75% -> above early_escalate, triggers DPO); Loop 1 passes 100%
        if served_tag.endswith("-l0"):
            self._l0_calls += 1
            return ('{"answer": "ok"}' if self._l0_calls % 4 != 1 else "not json"), 150.0
        return '{"answer": "ok"}', 140.0


def _make_tiny_chat_dataset(path: Path, n: int = 12) -> Path:
    rows = []
    for i in range(n):
        rows.append(
            {
                "messages": [
                    {"role": "system", "content": f"Role: assistant_{i % 3} | Format: JSON"},
                    {"role": "user", "content": f"Unique question number {i} about item_{i}"},
                    {"role": "assistant", "content": '{"answer": "ok"}'},
                ]
            }
        )
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_e2e_tui_step4_upload_confirm_and_step5_init(tmp_path: Path, monkeypatch):
    """Test TUI Step 4 (upload OpenAI chat + reference addon + confirm) -> Step 5 (init) -> Step 6 (doctor)."""
    monkeypatch.chdir(tmp_path)
    ds = _make_tiny_chat_dataset(tmp_path / "tiny_chat.jsonl", n=12)
    ref = tmp_path / "usda.csv"
    ref.write_text("food,kcal\nbanana,105\n", encoding="utf-8")

    state: dict[str, str] = {"teacher": "gemma4:31b", "students": "llama3.2-1b,gemma4-e2b", "max_params_b": "4.5"}
    console = Console(record=True, width=160)

    # Sequence of prompts for Step 4:
    # 1. Path to dataset file
    # 2. Optional short task description
    # 3. Path to reference knowledge file
    # 4. Reference usage note
    prompt_answers = iter(
        [
            str(ds),
            "Calorie and structured assistant",
            str(ref),
            "exact calorie table",
        ]
    )
    # Confirms for Step 4:
    # 1. Proceed with small dataset (<300 rows)? -> True
    # 2. Attach optional teacher-only Reference Knowledge Addon? -> True
    confirm_answers = iter([True, True])

    with (
        patch.object(tui.Prompt, "ask", side_effect=lambda *a, **kw: next(prompt_answers)),
        patch.object(tui.Confirm, "ask", side_effect=lambda *a, **kw: next(confirm_answers)),
    ):
        tui._configure_dataset_step(console, cli, state)

    assert state["dataset_confirmed"] == "yes"
    assert state["dataset_path"] == str(ds)
    spec = json.loads((tmp_path / "dataset_spec.json").read_text(encoding="utf-8"))
    assert spec["mode"] == "direct_dataset"
    assert spec["has_per_sample_system"] is True
    assert spec["goal_description"] == "Calorie and structured assistant"
    assert spec["reference_knowledge_path"] == str(ref)
    assert spec["reference_knowledge_note"] == "exact calorie table"

    # Now test Step 5 (cli.init) consuming dataset_spec.json (note: global system prompt auto-skipped!)
    init_prompts = iter(
        [
            "tiny-e2e",  # Experiment name
            "1-5, 7",  # Gate-1 multi-select (universal checks + strict JSON)
            "answer",  # Required JSON keys (since 7 selected)
            "1-4",  # Gate-2 multi-select criteria
            "llama3.3:70b",  # Dedicated Gate-2 judge model
            "90.0",  # Min accuracy
            "30",  # Min tokens/sec
            "5",  # Max loops per model
            "1.0",  # Min accuracy gain (%)
            "2",  # Patience
        ]
    )
    init_confirms = iter(
        [
            True,  # Enable semantic judge (Gate 2)
            False,  # Use same teacher as judge? -> No (pick separate judge)
            False,  # Configure advanced options? -> No
        ]
    )
    out_cfg = tmp_path / "experiment.json"
    with (
        patch("typer.prompt", side_effect=lambda *a, **kw: next(init_prompts)),
        patch("typer.confirm", side_effect=lambda *a, **kw: next(init_confirms)),
    ):
        cli.init(
            out=out_cfg,
            default_teacher=state["teacher"],
            default_students=state["students"],
            default_max_params=4.5,
            dataset_spec_path=tmp_path / "dataset_spec.json",
        )

    cfg = ExperimentConfig.load(out_cfg)
    assert cfg.name == "tiny-e2e"
    assert cfg.data.mode == "direct_dataset"
    assert cfg.data.has_per_sample_system is True
    assert cfg.data.reference_knowledge_path == str(ref)
    assert cfg.judge is not None and cfg.judge.model == "llama3.3:70b"
    assert cfg.targets.max_loops_per_model == 5
    assert cfg.targets.min_marginal_gain_pct == 1.0
    assert cfg.targets.patience == 2

    # Step 6: doctor CLI check
    doc_res = runner.invoke(cli.app, ["doctor", str(out_cfg)])
    assert doc_res.exit_code == 0
    assert "PASS" in doc_res.stdout
    assert "llama3.3:70b" in doc_res.stdout


def test_e2e_pipeline_run_resume_slurm_report_and_inspect(tmp_path: Path, monkeypatch):
    """Test Steps 7-10 end-to-end: run -> resume -> slurm-gen -> report -> inspect."""
    monkeypatch.chdir(tmp_path)
    ds = _make_tiny_chat_dataset(tmp_path / "tiny.jsonl", n=16)
    cfg = ExperimentConfig(
        name="local-smoke",
        output_dir=str(tmp_path / "runs" / "local-smoke"),
        teacher=EndpointConfig(provider="ollama", model="gemma4:31b"),
        judge=EndpointConfig(provider="ollama", model="llama3.3:70b"),
        students=["llama3.2-1b", "gemma4-e2b"],
        data=DataConfig(mode="direct_dataset", train_path=str(ds), eval_split_ratio=0.25),
        validation=ValidationConfig(require_json=True, json_required_keys=["answer"], semantic_judge=True),
        targets=SizingTargets(min_accuracy_pct=90.0, max_p95_latency_ms=5000.0, max_params_b=4.5),
    )
    cfg_path = cfg.save(tmp_path / "experiment.json")

    backend = _FastMockBackend()
    judge_calls = {"n": 0}

    def fake_judge(_msgs: list[dict[str, str]]) -> str:
        judge_calls["n"] += 1
        return '{"pass": true, "factual_ok": true, "instruction_ok": true, "reason": "ok"}'

    engine = AdaptiveSizingEngine(
        cfg,
        backend=backend,
        teacher_fn=lambda _: '{"answer": "ok"}',
        judge_fn=fake_judge,
        progress_cb=lambda _: None,
    )
    summary = engine.run(resume=False)
    assert summary["winner_model"] == "llama3.2-1b"
    assert summary["winner_loop"] == 1
    assert backend.sft_calls == 1
    assert backend.dpo_calls == 1
    assert judge_calls["n"] > 0

    run_dir = Path(cfg.output_dir)
    assert (run_dir / "run_summary.json").exists()
    assert (run_dir / "LEADERBOARD.md").exists()
    assert (run_dir / "REPORT.md").exists()
    assert (run_dir / "eval_outputs.jsonl").exists()

    # Verify resume skips already-completed SLA_MET model
    backend2 = _FastMockBackend()
    engine2 = AdaptiveSizingEngine(
        cfg,
        backend=backend2,
        teacher_fn=lambda _: '{"answer": "ok"}',
        judge_fn=fake_judge,
        progress_cb=lambda _: None,
    )
    summary2 = engine2.run(resume=True)
    assert summary2["winner_model"] == "llama3.2-1b"
    assert backend2.sft_calls == 0

    # Step 8: slurm-gen
    sb_out = tmp_path / "run_slurm.sbatch"
    r_sb = runner.invoke(cli.app, ["slurm-gen", str(cfg_path), "--out", str(sb_out)])
    assert r_sb.exit_code == 0
    sb_txt = sb_out.read_text(encoding="utf-8")
    assert "OLLAMA_CONTEXT_LENGTH=8192" in sb_txt
    assert "OLLAMA_KV_CACHE_TYPE=q8_0" in sb_txt
    assert "llama3.3:70b" in sb_txt

    # Step 9: report
    r_rep = runner.invoke(cli.app, ["report", str(run_dir / "run_summary.json")])
    assert r_rep.exit_code == 0
    assert "llama3.2-1b" in r_rep.stdout

    # Step 10: inspect
    r_ins = runner.invoke(cli.app, ["inspect", str(run_dir), "--status", "all", "--limit", "5"])
    assert r_ins.exit_code == 0


def test_e2e_tui_step4_autogen_manifest_folder(tmp_path: Path, monkeypatch):
    """Test Step 4 auto-resolving an autogen-datasets folder + dataset_manifest.json and keep/new flow."""
    monkeypatch.chdir(tmp_path)
    ag_dir = tmp_path / "ag_output"
    ag_dir.mkdir()
    _make_tiny_chat_dataset(ag_dir / "dataset.jsonl", n=10)
    (ag_dir / "dataset_manifest.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "name": "policy-ds",
                "dataset_file": "dataset.jsonl",
                "row_count": 10,
                "teacher_model": "gemma4:31b",
                "goal_description": "Policy QA",
                "categories": ["policy"],
                "has_per_sample_system": True,
            }
        ),
        encoding="utf-8",
    )

    state: dict[str, str] = {"teacher": "gemma4:31b"}
    console = Console(record=True, width=160)

    prompts_1 = iter([str(ag_dir), "Policy QA"])
    confirms_1 = iter([True, False])  # proceed (<300 rows), no reference addon
    with (
        patch.object(tui.Prompt, "ask", side_effect=lambda *a, **kw: next(prompts_1)),
        patch.object(tui.Confirm, "ask", side_effect=lambda *a, **kw: next(confirms_1)),
    ):
        tui._configure_dataset_step(console, cli, state)

    assert state.get("dataset_confirmed") == "yes"
    spec = json.loads((tmp_path / "dataset_spec.json").read_text(encoding="utf-8"))
    assert spec["mode"] == "direct_dataset"
    assert spec["goal_description"] == "Policy QA"
    assert "Manifest detected:" in console.export_text()

    # Second pass: re-enter Step 4 -> offers keep/new -> keep!
    with patch.object(tui.Prompt, "ask", return_value="keep"):
        tui._configure_dataset_step(console, cli, state)
    assert state.get("dataset_confirmed") == "yes"


def test_prompt_path_rejects_unset_env_var(tmp_path: Path, monkeypatch):
    """_prompt_path rejects unset $VAR tokens and accepts a valid path on retry."""
    monkeypatch.delenv("UNSET_SCRATCH_TEST_VAR", raising=False)
    console = Console(record=True, width=160)
    answers = iter(["$UNSET_SCRATCH_TEST_VAR/ollama", str(tmp_path / "ollama")])
    with patch.object(tui.Prompt, "ask", side_effect=lambda *a, **kw: next(answers)):
        raw, resolved = tui._prompt_path(console, "Install path")
    assert raw == str(tmp_path / "ollama")
    assert resolved == tmp_path / "ollama"
    assert "not set in your shell" in console.export_text()


def test_expand_path_and_mid_model_adapter_reuse(tmp_path: Path, monkeypatch):
    """Verify expand_path expands env vars/~ and --resume reuses saved SFT adapters without retraining."""
    from rightsize_llm.config import expand_path

    monkeypatch.setenv("CUSTOM_DATA_DIR", str(tmp_path))
    assert expand_path("$CUSTOM_DATA_DIR/tiny.jsonl") == tmp_path / "tiny.jsonl"

    _make_tiny_chat_dataset(tmp_path / "tiny.jsonl", n=16)
    cfg = ExperimentConfig(
        name="resume-sft-adapter",
        output_dir=str(tmp_path / "runs" / "resume-sft-adapter"),
        teacher=EndpointConfig(provider="ollama", model="gemma4:31b"),
        students=["llama3.2-1b"],
        data=DataConfig(mode="direct_dataset", train_path="$CUSTOM_DATA_DIR/tiny.jsonl", eval_split_ratio=0.25),
        validation=ValidationConfig(require_json=True, json_required_keys=["answer"]),
        targets=SizingTargets(min_accuracy_pct=90.0, min_tokens_per_sec=10.0, max_p95_latency_ms=None, max_params_b=4.5),
    )

    # Pre-populate a saved Loop-0 SFT adapter as if a previous run died after SFT but before GGUF export
    saved_sft = Path(cfg.output_dir) / "models" / "llama3.2-1b" / "loop_0" / "sft" / "final"
    saved_sft.mkdir(parents=True, exist_ok=True)
    (saved_sft / "adapter_config.json").write_text("{}", encoding="utf-8")

    # Simulate an empty history in run_summary.json so Loop 0 runs under --resume
    (Path(cfg.output_dir) / "run_summary.json").write_text(json.dumps({"history": []}), encoding="utf-8")

    backend = _FastMockBackend()
    engine = AdaptiveSizingEngine(
        cfg,
        backend=backend,
        teacher_fn=lambda _: '{"answer": "ok"}',
        progress_cb=lambda _: None,
    )
    summary = engine.run(resume=True)
    assert backend.sft_calls == 0  # Reused saved adapter without re-running Loop 0 SFT
    assert summary["winner_model"] == "llama3.2-1b"


def test_inspect_model_loop_filters_and_rich_bracket_escaping(tmp_path: Path):
    """Verify `rightsize inspect --model --loop` reads per-loop archives and preserves literal [brackets]."""
    run_dir = tmp_path / "runs" / "bracket-run"
    p_l0 = run_dir / "models" / "llama3.2-1b" / "loop_0" / "eval_outputs.jsonl"
    p_l2 = run_dir / "models" / "gemma4-e4b" / "loop_2" / "eval_outputs.jsonl"
    p_l0.parent.mkdir(parents=True, exist_ok=True)
    p_l2.parent.mkdir(parents=True, exist_ok=True)

    p_l0.write_text(
        json.dumps(
            {
                "model_key": "llama3.2-1b",
                "loop": 0,
                "loop_type": "sft",
                "category": "ops",
                "prompt": "[2026-01-01 09:00:00] first prompt",
                "reply": "first reply",
                "passed": False,
                "errors": ["err_l0"],
                "latency_ms": 50.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    p_l2.write_text(
        json.dumps(
            {
                "model_key": "gemma4-e4b",
                "loop": 2,
                "loop_type": "dpo+inquisitor",
                "category": "ops",
                "prompt": "[2026-12-26 20:00:00] check brackets",
                "reply": '```json\n[{"ok": true}]\n```',
                "passed": False,
                "errors": ["bad [tag] error"],
                "latency_ms": 110.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    res = runner.invoke(
        cli.app,
        ["inspect", str(run_dir), "--model", "gemma4-e4b", "--loop", "2", "--status", "fail"],
    )
    assert res.exit_code == 0
    assert "gemma4-e4b" in res.output
    assert "llama3.2-1b" not in res.output
    assert "[2026-12-26 20:00:00]" in res.output
    assert "[{\"ok\": true}]" in res.output
    assert "[tag]" in res.output

    res_missing = runner.invoke(cli.app, ["inspect", str(run_dir), "--model", "nonexistent"])
    assert res_missing.exit_code == 0
    assert "Available checkpoints" in res_missing.output
    assert "gemma4-e4b (loop 2)" in res_missing.output


def test_cli_init_remembers_previous_experiment_config(tmp_path: Path, monkeypatch):
    """Running `cli.init` on an existing config preselects all previous choices when accepting defaults."""
    monkeypatch.chdir(tmp_path)
    ds = _make_tiny_chat_dataset(tmp_path / "chat.jsonl", n=12)
    spec_p = tmp_path / "dataset_spec.json"
    spec_p.write_text(
        json.dumps({"mode": "direct_dataset", "train_path": str(ds), "has_per_sample_system": True}),
        encoding="utf-8",
    )
    out_cfg = tmp_path / "experiment.yaml"

    prompts_1 = iter(
        [
            "custom-exp",  # Experiment name
            "1-3,7",  # Gate-1 checks (partial universal + strict JSON)
            "k1,k2",  # Required JSON keys
            "1,2",  # Gate-2 criteria
            "llama3.3:70b",  # Separate Gate-2 judge
            "92.5",  # Min accuracy
            "45",  # Min tok/s
            "4",  # Max loops per model
            "0.5",  # Min accuracy gain (%)
            "3",  # Patience
            "ollama",  # Teacher provider
            "gemma4:31b",  # Teacher model
            "llama3.2-1b,gemma4-e2b,gemma4-e4b",  # Students
            "",  # Plugin
            "binary",  # Search strategy (>2 students)
            "q4_k_m,q8_0",  # Quants
        ]
    )
    confirms_1 = iter(
        [
            True,  # Enable semantic judge
            False,  # Use same teacher as judge -> No
            True,  # Configure advanced options -> Yes
            True,  # Use local Ollama
            False,  # 4-bit QLoRA -> No (16-bit LoRA)
            False,  # Inquisitor enabled -> No
            True,  # Train ONNX router -> Yes
        ]
    )
    with (
        patch("typer.prompt", side_effect=lambda *a, **kw: next(prompts_1)),
        patch("typer.confirm", side_effect=lambda *a, **kw: next(confirms_1)),
    ):
        cli.init(
            out=out_cfg,
            default_teacher="gemma4:31b",
            default_students="llama3.2-1b,gemma4-e2b,gemma4-e4b",
            default_max_params=8.0,
            dataset_spec_path=spec_p,
        )

    # Re-run cli.init simply accepting every default (including declining advanced re-entry)
    with (
        patch("typer.prompt", side_effect=lambda *a, **kw: kw["default"]),
        patch("typer.confirm", side_effect=lambda *a, **kw: kw.get("default", False)),
    ):
        cli.init(
            out=out_cfg,
            default_teacher="gemma4:31b",
            default_students="llama3.2-1b,gemma4-e2b,gemma4-e4b",
            default_max_params=8.0,
            dataset_spec_path=spec_p,
        )

    loaded = ExperimentConfig.load(out_cfg)
    assert loaded.name == "custom-exp"
    assert loaded.validation.check_repetition is True
    assert loaded.validation.check_prompt_echo is False
    assert loaded.validation.require_json is True
    assert loaded.validation.json_required_keys == ["k1", "k2"]
    assert loaded.validation.semantic_judge is True
    assert loaded.judge is not None and loaded.judge.model == "llama3.3:70b"
    assert loaded.targets.min_accuracy_pct == 92.5
    assert loaded.targets.min_tokens_per_sec == 45.0
    assert loaded.targets.search_strategy == "binary"
    assert loaded.targets.max_loops_per_model == 4
    assert loaded.targets.min_marginal_gain_pct == 0.5
    assert loaded.targets.patience == 3
    assert loaded.training.load_in_4bit is False
    assert loaded.training.quants == ["q4_k_m", "q8_0"]
    assert loaded.training.inquisitor_enabled is False
    assert loaded.router.enabled is True


def test_tui_step7_persists_slurm_choices_and_bumps_stale_ram(tmp_path: Path, monkeypatch):
    """TUI Step 7 remembers Slurm mode choices, passes CPU count, and bumps stale low RAM/time."""
    monkeypatch.chdir(tmp_path)
    ds = _make_tiny_chat_dataset(tmp_path / "train.jsonl", n=40)
    cfg = ExperimentConfig(
        name="slurm-persist",
        output_dir=str(tmp_path / "runs" / "slurm-persist"),
        teacher=EndpointConfig(provider="ollama", model="gemma4:31b"),
        students=["llama3.2-1b", "gemma4-e2b", "gemma4-e4b"],
        data=DataConfig(mode="direct_dataset", train_path=str(ds)),
        validation=ValidationConfig(semantic_judge=True),
        targets=SizingTargets(max_params_b=8.0, max_loops_per_model=3),
    )
    cfg_path = cfg.save(tmp_path / "experiment.yaml")

    # Seed stale under-sized RAM ("32G") and time ("00:30:00")
    state: dict[str, str] = {
        "config": str(cfg_path),
        "slurm_mem": "32G",
        "slurm_time": "00:30:00",
    }
    console = Console(record=True)

    captured_defaults: dict[str, str] = {}
    prompt_seq = iter(["2", "2", "2", "l40s|a100"])

    def fake_prompt(text: str, *args, **kwargs):
        if "Job time limit" in text:
            captured_defaults["time"] = str(kwargs["default"])
            return kwargs["default"]
        if "System RAM request" in text:
            captured_defaults["mem"] = str(kwargs["default"])
            return kwargs["default"]
        return next(prompt_seq)

    with (
        patch.object(tui, "_detect_local_gpu_vram", return_value=None),
        patch.object(tui.Prompt, "ask", side_effect=fake_prompt),
        patch.object(tui.IntPrompt, "ask", return_value=1),
    ):
        tui._dispatch_choice("7", console, cli, state)

    assert int(captured_defaults["mem"].rstrip("G")) >= 48
    assert captured_defaults["time"] != "00:30:00"
    assert state["run_mode"] == "2"
    assert state["slurm_setup_mode"] == "2"
    assert state["slurm_gpu_mode"] == "2"
    assert state["slurm_num_gpus"] == "1"
    assert state["slurm_constraint"] == "l40s|a100"
    assert state["slurm_mem"] == captured_defaults["mem"]
    assert state["slurm_time"] == captured_defaults["time"]

    sb_txt = (tmp_path / "run_slurm.sbatch").read_text(encoding="utf-8")
    assert f"#SBATCH --mem={captured_defaults['mem']}" in sb_txt
    assert f"#SBATCH --time={captured_defaults['time']}" in sb_txt
    assert "#SBATCH --cpus-per-task=8" in sb_txt


def test_inspect_displays_expected_on_failures(tmp_path: Path):
    run_dir = tmp_path / "runs" / "exp_inspect"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "eval_outputs.jsonl").write_text(
        json.dumps(
            {
                "model_key": "gemma4-e4b",
                "loop": 0,
                "loop_type": "sft",
                "category": "cal_tracker",
                "prompt": "Calories in 150g steak?",
                "reply": "999 kcal",
                "expected": "360 kcal grounded",
                "passed": False,
                "errors": ["calorie mismatch"],
                "latency_ms": 120.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    res = runner.invoke(cli.app, ["inspect", str(run_dir), "--status", "fail"])
    assert res.exit_code == 0
    assert "EXP: 360 kcal grounded" in res.output


def test_receipt_extractor_zero_gpu_demo(tmp_path: Path):
    import subprocess
    import sys

    demo_script = Path(__file__).resolve().parents[1] / "examples" / "receipt_extractor" / "run_demo.py"
    out_dir = tmp_path / "demo_run"
    proc = subprocess.run(
        [sys.executable, str(demo_script), "--out", str(out_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Winner: qwen2.5-1.5b" in proc.stdout
    assert (out_dir / "LEADERBOARD.md").exists()
    assert (out_dir / "REPORT.md").exists()
    summary = json.loads((out_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["winner_model"] == "qwen2.5-1.5b"
    assert summary["leakage"]["exact_overlaps"] == 0
    assert summary["leakage"]["passed"] is True
