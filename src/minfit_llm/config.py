"""Experiment configuration schema (YAML / JSON)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


def expand_path(p: str | Path) -> Path:
    """Expand environment variables ($HOME, $SCRATCH) and leading ~ in any config path."""
    return Path(os.path.expandvars(str(p))).expanduser()


class EndpointConfig(BaseModel):
    """OpenAI-compatible or Ollama endpoint for teacher, judge, or student inference."""

    provider: Literal["ollama", "vllm", "openai_compat"] = "ollama"
    base_url: str = "http://127.0.0.1:11434/v1"
    api_key: str = "EMPTY"
    model: str = "gemma4:31b"
    timeout_sec: float = 300.0
    max_tokens: int = 1024
    num_ctx: int = 8192
    temperature: float = 0.7
    seed: int | None = None


class DataConfig(BaseModel):
    """Dataset source and split settings (expects a pre-existing or autogen-datasets dataset)."""

    mode: Literal["direct_dataset", "prompt_answer_pairs"] = "direct_dataset"
    train_path: str | None = None
    val_path: str | None = None
    eval_path: str | None = None
    reference_knowledge_path: str | None = None
    reference_knowledge_note: str = ""
    goal_description: str = ""
    has_per_sample_system: bool = False
    prompt_field: str = "prompt"
    answer_field: str = "answer"
    category_field: str = "category"
    eval_split_ratio: float = 0.15
    val_split_ratio: float = 0.0
    group_split_by_prompt: bool = True
    seed: int = 42
    balanced_quotas: bool = True
    idf_reference_retrieval: bool = True
    reference_categories: list[str] = Field(default_factory=list)
    minify_json_blocks: bool = False
    verify_eval_with_judge: bool = False


class ValidationConfig(BaseModel):
    """Gate-1 deterministic rules (all toggleable) + optional Gate-2 semantic LLM judge."""

    # Universal generic Gate-1 sanity checks (all on by default; disable individually if needed)
    check_repetition: bool = True
    check_special_tokens: bool = True
    check_garbled: bool = True
    check_prompt_echo: bool = True
    check_balanced_fences: bool = True
    auto_json: bool = True  # Enforce valid JSON only on rows whose expected answer contains JSON
    max_length_ratio: float | None = 6.0  # Guard against runaway rambling vs expected answer (None = disable)

    # Strict / custom YAML Gate-1 rules
    require_json: bool = False
    json_required_keys: list[str] = Field(default_factory=list)
    forbidden_patterns: list[str] = Field(default_factory=list)
    required_patterns: list[str] = Field(default_factory=list)
    max_response_chars: int | None = None
    min_response_chars: int = 1

    # Optional Gate-2 semantic LLM judge
    semantic_judge: bool = False
    semantic_rubric: str = (
        "Verify factual accuracy, instruction following, completeness, and natural tone."
    )
    # Evaluation decoding temperature (0.0 = greedy deterministic eval to avoid jitter across loops/quants)
    eval_temperature: float = 0.0
    # None = auto (False when reference_context is non-empty to prevent teacher-answer circularity)
    include_reference_answer_in_judge: bool | None = None
    # Optional tolerance (%) passed to TaskSpec.verify_numeric_facts() domain plugins
    numeric_tolerance_pct: float = Field(default=20.0, ge=0.0, le=100.0)
    # Retry malformed/non-JSON Gate-2 judge responses before failing the row
    judge_parse_retries: int = Field(default=2, ge=0, le=5)


class TrainingConfig(BaseModel):
    """QLoRA SFT & DPO hyperparameters."""

    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.0
    max_seq_length: int = 2048
    load_in_4bit: bool = True
    sft_epochs: int = 3
    sft_lr: float = 2.0e-4
    sft_batch_size: int = 4
    sft_grad_accum: int = 4
    dpo_epochs: int = 1
    dpo_max_epochs: int = Field(default=2, ge=1)
    dpo_lr: float = 5.0e-6
    dpo_beta: float = 0.1
    dpo_rpo_alpha: float = 0.5
    dpo_min_steps: int = 8
    dpo_batch_size: int = 2
    dpo_grad_accum: int = 4
    dpo_allow_synthetic_negatives: bool = False
    quants: list[str] = Field(default_factory=lambda: ["q4_k_m"])
    imatrix_enabled: bool = False
    imatrix_calibration_path: str | None = None
    imatrix_chunks: int = Field(default=48, ge=1)
    imatrix_ctx: int = Field(default=512, ge=128)
    imatrix_max_rows: int = Field(default=300, ge=1)
    imatrix_process_output: bool = True
    skip_merged_save: bool = True
    train_final_turn_only: bool = True
    inquisitor_enabled: bool = True
    inquisitor_probes_per_loop: int = 30
    inquisitor_verify_with_judge: bool = True
    dpo_mine_max_prompts: int = 400
    extra_dpo_path: str | None = None
    extra_dpo_repeat: int = 1
    subprocess_timeout_sec: int = Field(default=7200, ge=60)
    hf_token_env: str = "HF_TOKEN"
    seed: int = 42


class SizingTargets(BaseModel):
    """Constraints & stopping criteria for adaptive model sizing."""

    min_accuracy_pct: float = 90.0
    min_tokens_per_sec: float | None = None
    max_p95_latency_ms: float | None = 5000.0
    max_p95_ttft_ms: float | None = None
    max_params_b: float = 14.0
    max_weights_gb: float | None = None
    max_vram_gb: float | None = None
    search_strategy: Literal["ascending", "binary"] = "ascending"
    max_loops_per_model: int = 5
    min_marginal_gain_pct: float = 1.0
    patience: int = 2
    # Require statistically significant paired McNemar improvement (p<0.05) to replace best checkpoint
    require_significant_promotion: bool = False
    # Skip DPO refinement loops if Loop-0 SFT is below (min_accuracy_pct - early_escalate_gap_pct)
    early_escalate_gap_pct: float = 25.0
    preflight_latency_check: bool = True
    preflight_probe_max_tokens: int = Field(default=64, ge=16, le=512)
    eval_zero_shot_base: bool = False


class RouterConfig(BaseModel):
    """Optional ONNX INT8 complexity router trained alongside the winning student."""

    enabled: bool = False
    encoder: str = "distilbert-base-multilingual-cased"
    max_length: int = 128
    max_probes: int = 600
    epochs: int = 6
    target_e2e_quality_pct: float = 98.0
    max_router_p95_ms: float = 15.0


class ExperimentConfig(BaseModel):
    """Top-level experiment configuration."""

    name: str = "my-distillation-run"
    output_dir: str = "runs/my-distillation-run"
    system_prompt: str = "You are a helpful, concise assistant."
    student_system_prompt: str | None = None  # Optional compact prompt for context distillation
    teacher: EndpointConfig = Field(default_factory=EndpointConfig)
    judge: EndpointConfig | None = None  # Defaults to teacher if omitted
    student_inference: EndpointConfig = Field(
        default_factory=lambda: EndpointConfig(
            provider="ollama",
            base_url="http://127.0.0.1:11434/v1",
            api_key="EMPTY",
            model="auto",
        )
    )
    students: list[str] = Field(default_factory=lambda: ["qwen2.5-1.5b", "llama3.2-3b", "qwen2.5-7b"])
    data: DataConfig = Field(default_factory=DataConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    targets: SizingTargets = Field(default_factory=SizingTargets)
    router: RouterConfig = Field(default_factory=RouterConfig)
    task_plugin: str | None = None  # Optional path to custom Python TaskSpec file (e.g. "my_task.py:MyTask")
    workers: int = 4
    judge_workers: int | None = None

    def effective_judge_workers(self) -> int:
        return max(1, self.judge_workers if self.judge_workers is not None else self.workers)

    def effective_student_prompt(self) -> str:
        return self.student_system_prompt or self.system_prompt

    def effective_judge(self) -> EndpointConfig:
        return self.judge or self.teacher

    @classmethod
    def load(cls, path: str | Path) -> ExperimentConfig:
        p = Path(path)
        raw = p.read_text(encoding="utf-8")
        if p.suffix.lower() == ".json":
            data: dict[str, Any] = json.loads(raw)
        else:
            try:
                import yaml  # type: ignore

                data = yaml.safe_load(raw) or {}
            except ImportError as exc:
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError:
                    raise RuntimeError(
                        "PyYAML is required to load .yaml/.yml configs. Install it with `pip install pyyaml` "
                        "or use a .json config file."
                    ) from exc
        return cls.model_validate(data)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = self.model_dump(mode="json")
        if p.suffix.lower() == ".json":
            p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        else:
            try:
                import yaml  # type: ignore
            except ImportError:
                p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            else:
                p.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
        return p
