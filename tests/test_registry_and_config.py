"""Tests for model registry, config loading/saving, and custom TaskSpec plugin loading."""
from __future__ import annotations

from pathlib import Path

from rightsize_llm.config import ExperimentConfig, ValidationConfig
from rightsize_llm.models.registry import list_models, order_students_by_size, recommend_teacher_for_vram, resolve_model, select_student_range
from rightsize_llm.task import TaskSample, load_task_spec


def test_registry_resolves_ollama_hf_and_custom_models():
    g4 = resolve_model("ollama/gemma4:e2b")
    assert g4.key == "gemma4-e2b"
    assert g4.hf_repo == "unsloth/gemma-4-E2B-it"
    assert g4.use_vision_model is True

    q7 = resolve_model("unsloth/Qwen2.5-7B-Instruct")
    assert q7.key == "qwen2.5-7b"
    assert q7.params_b == 7.6

    custom = resolve_model("hf/myorg/custom-llama3-6b")
    assert custom.params_b == 6.0
    assert custom.hf_repo == "myorg/custom-llama3-6b"


def test_order_students_by_size_and_max_params_filter():
    ordered = order_students_by_size(["qwen2.5-14b", "llama3.2-3b", "qwen2.5-0.5b", "gemma4-e2b"], max_params_b=8.0)
    assert [m.key for m in ordered] == ["qwen2.5-0.5b", "gemma4-e2b", "llama3.2-3b"]
    assert all(m.params_b <= 8.0 for m in ordered)
    assert len(list_models(role="teacher")) >= 3
    assert recommend_teacher_for_vram(48.0).key == "qwen2.5-32b"
    assert recommend_teacher_for_vram(80.0).key == "qwen2.5-72b"
    assert recommend_teacher_for_vram(6.0).key == "llama3.1-8b"
    assert recommend_teacher_for_vram(4.0).key == "gemma3-4b"
    ranged, max_b = select_student_range("gemma4-e2b", "gemma4-e4b")
    assert max_b == 4.5 and ranged[0].key == "gemma4-e2b" and ranged[-1].key == "gemma4-e4b"
    swapped, max_b2 = select_student_range("gemma4-e4b", "gemma4-e2b")
    assert max_b2 == 4.5 and [m.key for m in swapped] == [m.key for m in ranged]


def test_config_roundtrip_json_and_custom_task_plugin(tmp_path: Path):
    cfg = ExperimentConfig(
        name="receipt-test",
        output_dir=str(tmp_path / "run"),
        validation=ValidationConfig(require_json=True, json_required_keys=["merchant", "total", "currency", "date"]),
        task_plugin=str(
            Path(__file__).resolve().parents[1] / "examples/receipt_extractor/custom_validator.py:ReceiptTaskSpec"
        ),
    )
    cfg_path = cfg.save(tmp_path / "experiment.json")
    loaded = ExperimentConfig.load(cfg_path)
    assert loaded.name == "receipt-test"

    task = load_task_spec(loaded)
    sample = TaskSample(prompt="Coffee Shop $5.50 USD on 2026-03-14")
    good = '```json\n{"merchant": "Coffee Shop", "total": 5.5, "currency": "USD", "date": "2026-03-14"}\n```'
    bad_total = '```json\n{"merchant": "Coffee Shop", "total": -2, "currency": "USD", "date": "2026-03-14"}\n```'
    bad_date = '```json\n{"merchant": "Coffee Shop", "total": 5.5, "currency": "USD", "date": "03/14/2026"}\n```'

    assert task.validate_deterministic(good, sample).ok is True
    assert "total_must_be_positive" in task.validate_deterministic(bad_total, sample).errors
    assert "invalid_iso_date" in task.validate_deterministic(bad_date, sample).errors


def test_estimate_slurm_resources_adapts_to_workload(tmp_path: Path):
    from rightsize_llm.config import DataConfig, EndpointConfig, SizingTargets, TrainingConfig
    from rightsize_llm.models.resources import (
        estimate_slurm_resources,
        pick_safe_default_mem,
        pick_safe_default_time,
    )

    ds = tmp_path / "train.jsonl"
    ds.write_text('{"messages":[]}\n' * 1600, encoding="utf-8")

    # 1. Tiny workload (small teacher, 1B student, Gate-1 only)
    cfg_small = ExperimentConfig(
        teacher=EndpointConfig(provider="ollama", model="qwen2.5:7b"),
        students=["llama3.2-1b"],
        data=DataConfig(mode="direct_dataset", train_path=str(ds)),
        validation=ValidationConfig(semantic_judge=False),
        targets=SizingTargets(max_loops_per_model=2),
    )
    est_small = estimate_slurm_resources(cfg_small)
    assert est_small.min_ram_gb <= 32
    assert est_small.cpus_rec == 4
    assert est_small.est_minutes < 90
    assert est_small.rec_shards == 1

    # Small synthetic generation (< 20 min) recommends 1 shard; larger generation scales to 2 and 4
    cfg_syn_small = ExperimentConfig(
        teacher=EndpointConfig(provider="ollama", model="qwen2.5:7b"),
        students=["llama3.2-1b"],
        data=DataConfig(mode="goal_description", num_synthetic_train=300, num_synthetic_eval=50),
    )
    assert estimate_slurm_resources(cfg_syn_small).rec_shards == 1
    cfg_syn_med = ExperimentConfig(
        teacher=EndpointConfig(provider="ollama", model="llama3.3:70b"),
        students=["gemma4-e4b"],
        data=DataConfig(mode="goal_description", num_synthetic_train=800, num_synthetic_eval=200),
    )
    assert estimate_slurm_resources(cfg_syn_med).rec_shards == 2
    cfg_syn_large = ExperimentConfig(
        teacher=EndpointConfig(provider="ollama", model="gemma4:31b"),
        students=["gemma4-e4b"],
        data=DataConfig(mode="goal_description", num_synthetic_train=2500, num_synthetic_eval=500),
    )
    assert estimate_slurm_resources(cfg_syn_large).rec_shards == 4

    # 2. Medium workload (31B teacher + Gate-2 judge + 4.5B student, 1600 rows)
    cfg_med = ExperimentConfig(
        teacher=EndpointConfig(provider="ollama", model="gemma4:31b"),
        students=["llama3.2-1b", "gemma4-e2b", "gemma4-e4b"],
        data=DataConfig(mode="direct_dataset", train_path=str(ds)),
        validation=ValidationConfig(semantic_judge=True),
        training=TrainingConfig(inquisitor_enabled=True, inquisitor_probes_per_loop=30),
        targets=SizingTargets(max_params_b=8.0, max_loops_per_model=3),
    )
    est_med = estimate_slurm_resources(cfg_med)
    assert est_med.min_ram_gb == 48
    assert est_med.shard_ram_gb == 32
    assert est_med.min_vram_gb >= 24
    assert est_med.cpus_rec == 8
    assert est_med.est_minutes > est_small.est_minutes

    # Stale low RAM/time get bumped up; higher user RAM/time are preserved
    mem_bumped, mem_note = pick_safe_default_mem("32G", est_med)
    assert mem_note is not None and int(mem_bumped.rstrip("G")) >= est_med.min_ram_gb
    mem_kept, mem_kept_note = pick_safe_default_mem("128G", est_med)
    assert mem_kept == "128G" and mem_kept_note is None

    time_bumped, time_note = pick_safe_default_time("01:00:00", est_med)
    assert time_note is not None and time_bumped == est_med.rec_time_str

    # 3. 70B teacher + 16-bit LoRA + synthetic generation scales up; sharding cuts data gen time
    cfg_big = ExperimentConfig(
        teacher=EndpointConfig(provider="ollama", model="llama3.3:70b"),
        students=["gemma4-e4b"],
        data=DataConfig(mode="goal_description", num_synthetic_train=800, num_synthetic_eval=200),
        validation=ValidationConfig(semantic_judge=True),
        training=TrainingConfig(load_in_4bit=False, quants=["q4_k_m", "f16"]),
    )
    est_1sh = estimate_slurm_resources(cfg_big, shards=1)
    est_4sh = estimate_slurm_resources(cfg_big, shards=4)
    assert est_1sh.min_ram_gb >= 64
    assert est_1sh.min_ram_gb > est_med.min_ram_gb
    assert est_1sh.shard_ram_gb >= 56
    assert est_1sh.cpus_rec == 12
    assert est_4sh.data_gen_min < est_1sh.data_gen_min

    # 4. API teacher uses zero local Ollama mmap/VRAM
    cfg_api = ExperimentConfig(
        teacher=EndpointConfig(provider="openai_compat", model="gpt-4o"),
        students=["llama3.2-1b"],
        data=DataConfig(mode="direct_dataset", train_path=str(ds)),
        validation=ValidationConfig(semantic_judge=False),
    )
    est_api = estimate_slurm_resources(cfg_api)
    assert est_api.teacher_b == 0.0
    assert est_api.min_ram_gb < est_med.min_ram_gb


def test_ollama_unload_all_models_evicts_every_loaded_model():
    from unittest.mock import MagicMock
    from rightsize_llm.config import EndpointConfig
    from rightsize_llm.llm.client import LLMClient

    client = LLMClient(EndpointConfig(provider="ollama", model="gemma4:31b"))
    mock_get_resp = MagicMock(status_code=200)
    mock_get_resp.json.return_value = {"models": [{"name": "gemma4:31b"}, {"name": "exp-e2b-l0"}]}
    posted: list[dict] = []
    client._client.get = MagicMock(return_value=mock_get_resp)
    client._client.post = MagicMock(side_effect=lambda url, json=None, timeout=None: posted.append(json))

    evicted = client.unload_all_models()
    assert evicted == ["gemma4:31b", "exp-e2b-l0"]
    assert posted == [
        {"model": "gemma4:31b", "keep_alive": 0},
        {"model": "exp-e2b-l0", "keep_alive": 0},
    ]
    client.close()


def test_slurm_gen_uses_lighter_shard_mem_and_single_model_eviction(tmp_path: Path):
    from rightsize_llm import cli
    from rightsize_llm.config import DataConfig, EndpointConfig, ExperimentConfig

    cfg_p = tmp_path / "experiment.yaml"
    cfg = ExperimentConfig(
        teacher=EndpointConfig(provider="ollama", model="gemma4:31b"),
        students=["llama3.2-1b", "gemma4-e2b", "gemma4-e4b"],
        data=DataConfig(mode="system_prompts", train_path=str(tmp_path / "sp.jsonl")),
    )
    cfg.save(cfg_p)

    out_run = tmp_path / "run_slurm.sbatch"
    cli.slurm_gen(config_path=cfg_p, out=out_run, gpu="l40s:1", mem="48G", shards=2)

    shard_txt = (tmp_path / "run_slurm_shards.sbatch").read_text(encoding="utf-8")
    run_txt = out_run.read_text(encoding="utf-8")

    assert "#SBATCH --mem=32G" in shard_txt
    assert "OLLAMA_MAX_LOADED_MODELS=1" in shard_txt
    assert "OLLAMA_KEEP_ALIVE=2m" in shard_txt
    assert "OLLAMA_FLASH_ATTENTION=1" in shard_txt

    assert "#SBATCH --mem=48G" in run_txt
    assert "OLLAMA_MAX_LOADED_MODELS=1" in run_txt
    assert "OLLAMA_KEEP_ALIVE=2m" in run_txt
    assert "OLLAMA_FLASH_ATTENTION=1" in run_txt
