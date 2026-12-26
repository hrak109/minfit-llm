"""Unsloth / HuggingFace QLoRA SFT, DPO, and GGUF export primitives."""
from __future__ import annotations

import contextlib
import gc
import inspect
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from minfit_llm.config import TrainingConfig
from minfit_llm.models.registry import ModelSpec

REF_ADAPTER_NAME = "ref"
_F16_SUFFIX_RE = re.compile(r"(?:[._-]b?f16)+$", re.IGNORECASE)
_F16_GGUF_RE = re.compile(r"[._-]b?f16\.gguf$", re.IGNORECASE)


def _strip_f16_suffix(stem: str) -> str:
    """Strip trailing F16/BF16 precision suffixes across hyphen, underscore, or dot separators."""
    return _F16_SUFFIX_RE.sub("", stem)


def _release_torch_vram(*objs: Any) -> None:
    """Explicitly release PyTorch/Unsloth CUDA allocations so Ollama can reclaim VRAM."""
    del objs
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def _build_trl_config(cfg_cls: Any, kwargs: dict[str, Any]) -> Any:
    """Construct SFTConfig / DPOConfig safely across TRL & transformers versions."""
    params = inspect.signature(cfg_cls.__init__).parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    filtered = dict(kwargs)

    # transformers>=5 / trl>=0.15 removed warmup_ratio in favor of warmup_steps
    if "warmup_ratio" in filtered and "warmup_ratio" not in params and not accepts_var_kw:
        filtered.pop("warmup_ratio")
        if "warmup_steps" in params and "warmup_steps" not in filtered:
            filtered["warmup_steps"] = 10

    # Older TRL used max_seq_length instead of max_length
    if "max_length" in filtered and "max_length" not in params and "max_seq_length" in params:
        filtered["max_seq_length"] = filtered.pop("max_length")

    if not accepts_var_kw:
        filtered = {k: v for k, v in filtered.items() if k in params}
    return cfg_cls(**filtered)


def mask_to_final_response_only(
    input_ids: list[int],
    labels: list[int],
    response_token_ids: list[int],
) -> list[int]:
    """Mask all tokens before the last assistant response header to -100.

    Prevents multi-turn or poisoned prior assistant turns from contributing to SFT loss.
    """
    if not response_token_ids or len(input_ids) != len(labels):
        return list(labels)
    pat_len = len(response_token_ids)
    last_pos = -1
    for i in range(len(input_ids) - pat_len, -1, -1):
        if input_ids[i : i + pat_len] == response_token_ids:
            last_pos = i + pat_len
            break
    if last_pos < 0:
        return list(labels)
    out = list(labels)
    for i in range(last_pos):
        out[i] = -100
    return out


def load_trainable_model(model_spec: ModelSpec, train_cfg: TrainingConfig, adapter_dir: str | None = None):
    """Load a 4-bit QLoRA-ready model via Unsloth (handles both text-only and vision-capable models)."""
    if model_spec.family == "gemma4":
        os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")
        os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

    if model_spec.use_vision_model:
        from unsloth import FastVisionModel as LoaderCls
    else:
        from unsloth import FastLanguageModel as LoaderCls

    target = adapter_dir or model_spec.hf_repo
    hf_token = os.environ.get(train_cfg.hf_token_env) or os.environ.get("HF_TOKEN") or None
    load_kwargs: dict[str, Any] = {
        "model_name": target,
        "load_in_4bit": train_cfg.load_in_4bit,
    }
    sig = inspect.signature(LoaderCls.from_pretrained)
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if accepts_var_kw or "max_seq_length" in sig.parameters:
        load_kwargs["max_seq_length"] = train_cfg.max_seq_length
    if model_spec.use_vision_model and (accepts_var_kw or "use_gradient_checkpointing" in sig.parameters):
        load_kwargs["use_gradient_checkpointing"] = "unsloth"
    if hf_token:
        load_kwargs["token"] = hf_token
    hf_home = os.environ.get("HF_HOME", "").strip()
    hf_hub_cache = os.environ.get("HF_HUB_CACHE", "").strip()
    if hf_hub_cache or hf_home:
        cache_dir = Path(hf_hub_cache) if hf_hub_cache else (Path(hf_home) / "hub")
        cache_dir.mkdir(parents=True, exist_ok=True)
        load_kwargs["cache_dir"] = str(cache_dir)
    model, tokenizer = LoaderCls.from_pretrained(**load_kwargs)
    return model, tokenizer, LoaderCls


def build_sft_config_kwargs(
    train_cfg: TrainingConfig,
    output_dir: Path,
    use_bf16: bool,
) -> dict[str, Any]:
    """Build SFTConfig kwargs with packing=False so final-turn masking never drops packed conversations."""
    return {
        "output_dir": str(output_dir),
        "num_train_epochs": train_cfg.sft_epochs,
        "per_device_train_batch_size": train_cfg.sft_batch_size,
        "gradient_accumulation_steps": train_cfg.sft_grad_accum,
        "learning_rate": train_cfg.sft_lr,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.05,
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "optim": "adamw_8bit",
        "report_to": "none",
        "logging_steps": 10,
        "save_strategy": "epoch",
        "seed": train_cfg.seed,
        "dataset_text_field": "text",
        "max_length": train_cfg.max_seq_length,
        "packing": False,
        "dataloader_num_workers": 0,
        "dataloader_pin_memory": False,
    }


def run_sft_training(
    model_spec: ModelSpec,
    train_cfg: TrainingConfig,
    sft_jsonl: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Run response-only QLoRA SFT using Unsloth + TRL."""
    import unsloth  # noqa: F401  # Must be imported before trl/transformers for Unsloth patches
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth.chat_templates import train_on_responses_only

    t0 = time.perf_counter()
    model = tokenizer = trainer = None
    try:
        model, tokenizer, loader_cls = load_trainable_model(model_spec, train_cfg)
        txt_tok = getattr(tokenizer, "tokenizer", tokenizer)

        if model_spec.use_vision_model:
            peft_kwargs: dict[str, Any] = {
                "finetune_vision_layers": False,
                "finetune_language_layers": True,
                "finetune_attention_modules": True,
                "finetune_mlp_modules": True,
                "r": train_cfg.lora_r,
                "lora_alpha": train_cfg.lora_alpha,
                "lora_dropout": train_cfg.lora_dropout,
                "bias": "none",
                "use_gradient_checkpointing": "unsloth",
                "random_state": train_cfg.seed,
            }
        else:
            peft_kwargs = {
                "r": train_cfg.lora_r,
                "lora_alpha": train_cfg.lora_alpha,
                "lora_dropout": train_cfg.lora_dropout,
                "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                "bias": "none",
                "use_gradient_checkpointing": "unsloth",
                "random_state": train_cfg.seed,
            }
        model = loader_cls.get_peft_model(model, **peft_kwargs)

        ds = load_dataset("json", data_files=str(sft_jsonl), split="train")

        def _format_row(example: dict) -> dict:
            try:
                text = txt_tok.apply_chat_template(
                    example["messages"], tokenize=False, add_generation_prompt=False, enable_thinking=False
                )
            except TypeError:
                text = txt_tok.apply_chat_template(
                    example["messages"], tokenize=False, add_generation_prompt=False
                )
            return {"text": text}

        ds = ds.map(_format_row, remove_columns=ds.column_names)

        import torch

        use_bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        output_dir.mkdir(parents=True, exist_ok=True)
        tok_kw = "processing_class" if "processing_class" in inspect.signature(SFTTrainer.__init__).parameters else "tokenizer"
        trainer = SFTTrainer(
            model=model,
            train_dataset=ds,
            args=_build_trl_config(SFTConfig, build_sft_config_kwargs(train_cfg, output_dir, use_bf16)),
            **{tok_kw: txt_tok},
        )
        trainer = train_on_responses_only(
            trainer,
            instruction_part=model_spec.instruction_part,
            response_part=model_spec.response_part,
        )
        if (
            train_cfg.train_final_turn_only
            and trainer.train_dataset is not None
            and "input_ids" in trainer.train_dataset.column_names
            and "labels" in trainer.train_dataset.column_names
        ):
            resp_ids = txt_tok.encode(model_spec.response_part, add_special_tokens=False)
            if resp_ids:
                trainer.train_dataset = trainer.train_dataset.map(
                    lambda ex: {
                        "labels": mask_to_final_response_only(ex["input_ids"], ex["labels"], resp_ids)
                    }
                )
        trainer.train()

        final_dir = output_dir / "final"
        model.save_pretrained(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))
        return {
            "adapter_dir": str(final_dir),
            "wall_sec": round(time.perf_counter() - t0, 2),
            "train_rows": len(ds),
        }
    finally:
        _release_torch_vram(trainer, model, tokenizer)


def make_text_only_dpo_trainer_cls(base_cls: type) -> type:
    """Wrap DPOTrainer so vision-capable models (e.g., Gemma-4) use text-only tokenization when no images are present."""

    class _TextOnlyDPOTrainer(base_cls):  # type: ignore[valid-type, misc]
        def _prepare_dataset(self, dataset, processing_class, args, dataset_name):
            cols = getattr(dataset, "column_names", ()) or ()
            if "images" not in cols and "image" not in cols:
                self.is_vision_model = False
            return super()._prepare_dataset(dataset, processing_class, args, dataset_name)

    return _TextOnlyDPOTrainer


def apply_rpo_regularization(
    dpo_cfg_kwargs: dict[str, Any],
    cfg_cls: Any,
    rpo_alpha: float,
) -> dict[str, Any]:
    """Enable NLL/RPO regularization cleanly across both legacy and newer TRL DPOConfig APIs.

    TRL 5.x (especially under Unsloth patches) may still accept `rpo_alpha` in `DPOConfig.__init__`
    while silently ignoring it at runtime unless `'sft'` is added to `loss_type` with `loss_weights`.
    Prefer `loss_type=["sigmoid", "sft"]` + `loss_weights` whenever both parameters exist.
    """
    out = dict(dpo_cfg_kwargs)
    if float(rpo_alpha) <= 0.0:
        return out
    params = inspect.signature(cfg_cls.__init__).parameters
    if "loss_type" in params and "loss_weights" in params:
        out.pop("rpo_alpha", None)
        out["loss_type"] = ["sigmoid", "sft"]
        out["loss_weights"] = [1.0, float(rpo_alpha)]
    elif "rpo_alpha" in params:
        out["rpo_alpha"] = float(rpo_alpha)
    return out


def _trainer_supports_named_ref_adapter(trainer_cls: Any | None) -> bool:
    """Detect TRL 1.20.0+ native `adapter_name='ref'` support inside `compute_ref_log_probs`."""
    if trainer_cls is None or not hasattr(trainer_cls, "compute_ref_log_probs"):
        return False
    try:
        src = inspect.getsource(trainer_cls.compute_ref_log_probs)
    except (OSError, TypeError):
        return True
    return '"ref"' in src or "'ref'" in src or "peft_config" in src


def attach_frozen_sft_ref_adapter(
    model: Any,
    sft_adapter_dir: Path,
    dpo_cfg_kwargs: dict[str, Any],
    cfg_cls: Any,
    *,
    trainer_cls: Any = None,
) -> tuple[dict[str, Any], str]:
    """Ensure DPO computes reference log-probs from the frozen SFT adapter, not the untuned base model.

    With PEFT models and `ref_model=None`, TRL falls back to `disable_adapter()` which points the
    reference policy at the untuned base weights rather than the Loop-0 SFT checkpoint (even when
    `precompute_ref_log_probs=True`). Supports both legacy TRL (`ref_adapter_name` on `DPOConfig`)
    and TRL 1.20.0+ (which hardcodes `adapter_name="ref"` when `"ref"` is present in `peft_config`).
    Loads a frozen copy of `sft_adapter_dir` as `adapter_name="ref"` when supported; otherwise returns
    `"peft_base_fallback_warning"` explicitly so callers never silently assume SFT anchoring occurred.
    """
    out = dict(dpo_cfg_kwargs)
    params = inspect.signature(cfg_cls.__init__).parameters
    has_cfg_ref_param = "ref_adapter_name" in params
    has_trl_native_ref = _trainer_supports_named_ref_adapter(trainer_cls)
    # TRL 1.20.0+ / Unsloth automatically clones the active "default" adapter into "ref" inside
    # DPOTrainer.__init__ and runs `_unsloth_complete_reference_adapter(model)`. Pre-loading "ref"
    # raises ValueError("Adapter with name 'ref' already exists."), so defer creation to DPOTrainer.
    if not has_cfg_ref_param and has_trl_native_ref and hasattr(model, "load_adapter"):
        return out, "trl_native_ref_pending"
    if hasattr(model, "load_adapter") and has_cfg_ref_param:
        raw_active = getattr(model, "active_adapter", "default")
        if isinstance(raw_active, (list, tuple)):
            active = str(raw_active[0]) if raw_active else "default"
        else:
            active = str(raw_active or "default")
        if active == REF_ADAPTER_NAME:
            return out, "peft_base_fallback_warning"
        loaded = False
        try:
            model.load_adapter(str(sft_adapter_dir), adapter_name=REF_ADAPTER_NAME, is_trainable=False)
            loaded = True
        except TypeError:
            try:
                model.load_adapter(str(sft_adapter_dir), REF_ADAPTER_NAME)
                loaded = True
            except Exception:
                loaded = False
        except Exception:
            loaded = False
        if loaded:
            if hasattr(model, "named_parameters"):
                ref_mid = f".{REF_ADAPTER_NAME}."
                ref_end = f".{REF_ADAPTER_NAME}"
                with contextlib.suppress(Exception):
                    for pname, param in model.named_parameters():
                        if ref_mid in pname or pname.endswith(ref_end):
                            param.requires_grad = False
            if hasattr(model, "set_adapter"):
                with contextlib.suppress(Exception):
                    model.set_adapter(active)
            if has_cfg_ref_param:
                out["ref_adapter_name"] = REF_ADAPTER_NAME
                if "model_adapter_name" in params:
                    out["model_adapter_name"] = active
            return out, "frozen_sft_adapter"

    return out, "peft_base_fallback_warning"


def compute_effective_dpo_schedule(n_pairs: int, train_cfg: TrainingConfig) -> tuple[int, int]:
    """Compute (effective_epochs, effective_grad_accum) bounded by `dpo_max_epochs`."""
    epochs = max(1, int(train_cfg.dpo_epochs))
    max_epochs = max(epochs, int(getattr(train_cfg, "dpo_max_epochs", 2)))
    grad_accum = max(1, int(train_cfg.dpo_grad_accum))
    batch_size = max(1, int(train_cfg.dpo_batch_size))
    min_steps = max(0, int(getattr(train_cfg, "dpo_min_steps", 0)))
    if n_pairs <= 0 or min_steps == 0:
        return epochs, grad_accum

    def _est_steps(ep: int, ga: int) -> int:
        eff_bs = max(1, batch_size * ga)
        return max(1, (n_pairs * ep + eff_bs - 1) // eff_bs)

    while _est_steps(epochs, grad_accum) < min_steps and (batch_size * grad_accum) > 2 and grad_accum > 1:
        grad_accum -= 1
    while _est_steps(epochs, grad_accum) < min_steps and epochs < max_epochs:
        epochs += 1
    return epochs, grad_accum


def run_dpo_training(
    model_spec: ModelSpec,
    train_cfg: TrainingConfig,
    dpo_jsonl: Path,
    sft_adapter_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Run DPO preference alignment anchored to the SFT LoRA adapter."""
    import unsloth  # noqa: F401  # Must be imported before trl/transformers for Unsloth patches
    from datasets import load_dataset
    from trl import DPOConfig, DPOTrainer
    from unsloth import PatchDPOTrainer

    PatchDPOTrainer()

    t0 = time.perf_counter()
    model = tokenizer = trainer = None
    try:
        model, tokenizer, _ = load_trainable_model(model_spec, train_cfg, adapter_dir=str(sft_adapter_dir))
        txt_tok = getattr(tokenizer, "tokenizer", tokenizer)
        ds = load_dataset("json", data_files=str(dpo_jsonl), split="train")
        eos = txt_tok.eos_token or ""

        def _format_dpo(example: dict) -> dict:
            p_raw = example["prompt"]
            if isinstance(p_raw, list):
                try:
                    p_str = txt_tok.apply_chat_template(
                        p_raw, tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                except TypeError:
                    p_str = txt_tok.apply_chat_template(p_raw, tokenize=False, add_generation_prompt=True)
            else:
                p_str = str(p_raw)
            c_raw = example["chosen"]
            r_raw = example["rejected"]
            c_str = c_raw[0]["content"] if isinstance(c_raw, list) and c_raw else str(c_raw)
            r_str = r_raw[0]["content"] if isinstance(r_raw, list) and r_raw else str(r_raw)
            return {"prompt": p_str, "chosen": c_str + eos, "rejected": r_str + eos}

        ds = ds.map(_format_dpo, remove_columns=ds.column_names)

        import torch

        use_bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        output_dir.mkdir(parents=True, exist_ok=True)
        tok_kw = "processing_class" if "processing_class" in inspect.signature(DPOTrainer.__init__).parameters else "tokenizer"
        eff_epochs, eff_grad_accum = compute_effective_dpo_schedule(len(ds), train_cfg)
        dpo_cfg_kwargs: dict[str, Any] = {
            "output_dir": str(output_dir),
            "beta": train_cfg.dpo_beta,
            "num_train_epochs": eff_epochs,
            "per_device_train_batch_size": train_cfg.dpo_batch_size,
            "gradient_accumulation_steps": eff_grad_accum,
            "learning_rate": train_cfg.dpo_lr,
            "lr_scheduler_type": "cosine",
            "warmup_ratio": 0.1,
            "bf16": use_bf16,
            "fp16": not use_bf16,
            "optim": "adamw_8bit",
            "report_to": "none",
            "logging_steps": 5,
            "save_strategy": "no",
            "seed": train_cfg.seed,
            "max_length": train_cfg.max_seq_length,
            "dataloader_num_workers": 0,
            "dataloader_pin_memory": False,
        }
        if "loss_weights" not in inspect.signature(DPOConfig.__init__).parameters:
            dpo_cfg_kwargs["max_prompt_length"] = train_cfg.max_seq_length // 2
        dpo_cfg_kwargs = apply_rpo_regularization(
            dpo_cfg_kwargs,
            DPOConfig,
            float(getattr(train_cfg, "dpo_rpo_alpha", 0.0)),
        )
        dpo_cfg_kwargs, ref_mode = attach_frozen_sft_ref_adapter(
            model, sft_adapter_dir, dpo_cfg_kwargs, DPOConfig, trainer_cls=DPOTrainer
        )
        print(
            f"[DPO] pre_init_ref_mode={ref_mode} | "
            f"epochs={eff_epochs} | grad_accum={eff_grad_accum} | pairs={len(ds)}",
            flush=True,
        )

        trainer_cls = make_text_only_dpo_trainer_cls(DPOTrainer)
        trainer = trainer_cls(
            model=model,
            ref_model=None,
            train_dataset=ds,
            args=_build_trl_config(DPOConfig, dpo_cfg_kwargs),
            **{tok_kw: txt_tok},
        )
        trainer.is_vision_model = False
        t_model = getattr(trainer, "model", None)
        m_keys = sorted((getattr(model, "peft_config", None) or {}).keys())
        tm_keys = sorted((getattr(t_model, "peft_config", None) or {}).keys()) if t_model is not None else []
        peft_ref_loaded = (REF_ADAPTER_NAME in m_keys) or (REF_ADAPTER_NAME in tm_keys)
        if ref_mode == "trl_native_ref_pending":
            ref_mode = "frozen_sft_adapter" if peft_ref_loaded else "peft_base_fallback_warning"
        trainer_ref_name = getattr(trainer, "ref_adapter_name", None) or (
            REF_ADAPTER_NAME if (ref_mode == "frozen_sft_adapter" and peft_ref_loaded) else None
        )
        print(
            f"[DPO] ref_mode={ref_mode} | peft_ref_loaded={peft_ref_loaded} | "
            f"peft_keys={m_keys} | trainer_peft_keys={tm_keys} | "
            f"trainer.ref_adapter_name={trainer_ref_name} | "
            f"trainer.model_adapter_name={getattr(trainer, 'model_adapter_name', None)} | "
            f"trainer.ref_model_is_none={getattr(trainer, 'ref_model', None) is None}",
            flush=True,
        )
        raw_act = getattr(model, "active_adapter", "default")
        if isinstance(raw_act, (list, tuple)):
            active_adapter = str(raw_act[0]) if raw_act else "default"
        else:
            active_adapter = str(raw_act or "default")
        trainer.train()

        # Remove frozen reference adapter before saving so final_dir holds only the trained adapter
        if (peft_ref_loaded or ref_mode == "frozen_sft_adapter") and hasattr(model, "delete_adapter"):
            with contextlib.suppress(Exception):
                model.delete_adapter(REF_ADAPTER_NAME)
        if hasattr(model, "set_adapter"):
            with contextlib.suppress(Exception):
                model.set_adapter(active_adapter)

        final_dir = output_dir / "final"
        model.save_pretrained(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))
        return {
            "adapter_dir": str(final_dir),
            "wall_sec": round(time.perf_counter() - t0, 2),
            "dpo_pairs": len(ds),
            "ref_mode": ref_mode,
            "peft_ref_loaded": peft_ref_loaded,
            "trainer_ref_adapter_name": trainer_ref_name,
            "effective_epochs": eff_epochs,
            "effective_grad_accum": eff_grad_accum,
        }
    finally:
        _release_torch_vram(trainer, model, tokenizer)


def find_llama_binary(name: str) -> str | None:
    """Locate llama.cpp binaries (e.g., llama-quantize, llama-imatrix) on PATH or common install dirs."""
    hit = shutil.which(name)
    if hit:
        return hit
    search_roots = (
        Path.home() / ".unsloth" / "llama.cpp",
        Path("/content/llama.cpp"),
        Path("/usr/local/bin"),
    )
    for root in search_roots:
        if not root.exists():
            continue
        direct = root / name
        if direct.is_file() and os.access(direct, os.X_OK):
            return str(direct)
        for cand in root.rglob(name):
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
    return None


def build_imatrix_calibration_text(
    source_path: Path,
    out_txt: Path,
    max_rows: int = 300,
    seed: int = 42,
) -> Path:
    """Create a category-stratified plain-text calibration corpus for llama-imatrix."""
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    limit = max(1, int(max_rows))
    if source_path.suffix.lower() == ".txt":
        chunks = [p.strip() for p in source_path.read_text(encoding="utf-8", errors="replace").split("\n\n") if p.strip()]
        out_txt.write_text("\n\n".join(chunks[:limit]), encoding="utf-8")
        return out_txt

    buckets: dict[str, list[str]] = defaultdict(list)
    for line in source_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        obj = json.loads(s)
        if not isinstance(obj, dict):
            continue
        msgs = obj.get("messages")
        if isinstance(msgs, list) and msgs:
            text = "\n".join(str(m.get("content") or "").strip() for m in msgs if isinstance(m, dict) and str(m.get("content") or "").strip())
        else:
            p = str(obj.get("prompt") or "").strip()
            a = str(obj.get("answer") or "").strip()
            text = "\n".join(part for part in (p, a) if part)
        if text:
            meta = obj.get("meta") or obj.get("metadata") or {}
            raw_cat = (meta.get("category") if isinstance(meta, dict) else None) or obj.get("category")
            raw_role = meta.get("role") if isinstance(meta, dict) else None
            cat = (
                str(
                    raw_role
                    if (not raw_cat or str(raw_cat).strip().lower() == "general") and raw_role
                    else (raw_cat or "general")
                ).strip()
                or "general"
            )
            buckets[cat].append(text)

    rng = random.Random(seed)
    cat_keys = sorted(buckets.keys())
    for k in cat_keys:
        rng.shuffle(buckets[k])

    snippets: list[str] = []
    idx = 0
    while len(snippets) < limit:
        added = False
        for k in cat_keys:
            items = buckets[k]
            if idx < len(items):
                snippets.append(items[idx])
                added = True
                if len(snippets) >= limit:
                    break
        if not added:
            break
        idx += 1
    out_txt.write_text("\n\n".join(snippets), encoding="utf-8")
    return out_txt


def apply_imatrix_quantization(
    f16_gguf: Path,
    out_dir: Path,
    quants: list[str],
    calib_txt: Path,
    *,
    chunks: int = 48,
    ctx: int = 512,
    process_output: bool = True,
    llama_quant_bin: str | None = None,
    llama_imat_bin: str | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Quantize an F16 GGUF using Q8_0-calibrated llama-imatrix importance weights.

    Calibrating on Q8_0 avoids F16 activation/weight OOM on 24 GB GPUs while producing
    importance matrices used to protect high-activation weights during 4-bit rounding.
    """
    q_bin = llama_quant_bin or find_llama_binary("llama-quantize")
    i_bin = llama_imat_bin or find_llama_binary("llama-imatrix")
    if not q_bin or not i_bin:
        return {}, ["imatrix_binaries_not_found_fallback_standard"]

    out_dir.mkdir(parents=True, exist_ok=True)
    q8_calib = out_dir / "_imatrix_calib_q8_0.gguf"
    imat_dat = out_dir / "_imatrix_calib.dat"
    exported: dict[str, str] = {}
    warnings: list[str] = []
    try:
        rc_q8 = subprocess.run([q_bin, str(f16_gguf), str(q8_calib), "Q8_0"], check=False).returncode
        if rc_q8 != 0 or not q8_calib.exists():
            return {}, ["imatrix_q8_prep_failed_fallback_standard"]

        base_imat_cmd = [
            i_bin,
            "-m",
            str(q8_calib),
            "-f",
            str(calib_txt),
            "-o",
            str(imat_dat),
            "-ngl",
            "99",
            "-c",
            str(int(ctx)),
            "--chunks",
            str(int(chunks)),
        ]
        if process_output:
            rc_im = subprocess.run([*base_imat_cmd, "--process-output"], check=False).returncode
            if rc_im != 0 or not imat_dat.exists():
                warnings.append("imatrix_process_output_unsupported_retried")
                rc_im = subprocess.run(base_imat_cmd, check=False).returncode
        else:
            rc_im = subprocess.run(base_imat_cmd, check=False).returncode
        if rc_im != 0 or not imat_dat.exists():
            return {}, [*warnings, "imatrix_calibration_failed_fallback_standard"]

        stem = _strip_f16_suffix(f16_gguf.stem)
        for raw_q in quants:
            q = raw_q.strip().lower()
            if not q:
                continue
            if q in {"f16", "bf16"}:
                exported[q] = str(f16_gguf)
            elif q == "q8_0":
                dest_q8 = out_dir / f"{stem}-q8_0.gguf"
                if q8_calib.exists():
                    shutil.copy2(q8_calib, dest_q8)
                exported[q] = str(dest_q8)
            else:
                dest = out_dir / f"{stem}-imatrix-{q}.gguf"
                rc = subprocess.run(
                    [q_bin, "--imatrix", str(imat_dat), str(f16_gguf), str(dest), q.upper()],
                    check=False,
                ).returncode
                if rc == 0 and dest.exists():
                    exported[q] = str(dest)
                else:
                    warnings.append(f"imatrix_quant_failed:{q}")
        return exported, warnings
    finally:
        for tmp_p in (q8_calib, imat_dat):
            with contextlib.suppress(OSError):
                if tmp_p.exists():
                    tmp_p.unlink()


def export_to_gguf(
    model_spec: ModelSpec,
    train_cfg: TrainingConfig,
    adapter_dir: Path,
    out_dir: Path,
    quants: list[str] | None = None,
    calib_path: Path | None = None,
) -> dict[str, Any]:
    """Merge LoRA adapter and export quantized GGUF + Ollama Modelfile(s)."""
    t0 = time.perf_counter()
    quant_list = [q.strip().lower() for q in (quants or train_cfg.quants) if q.strip()]
    primary_quant = quant_list[0] if quant_list else "q4_k_m"
    out_dir.mkdir(parents=True, exist_ok=True)

    needs_imatrix = bool(train_cfg.imatrix_enabled) and any(q not in {"f16", "bf16", "q8_0"} for q in quant_list)
    calib_src: Path | None = None
    export_warnings: list[str] = []
    if needs_imatrix:
        raw_cal = train_cfg.imatrix_calibration_path
        cand = Path(raw_cal).expanduser() if raw_cal else calib_path
        if cand is not None and cand.exists():
            if find_llama_binary("llama-quantize") and find_llama_binary("llama-imatrix"):
                calib_src = cand
            else:
                export_warnings.append("imatrix_binaries_not_found_fallback_standard")
        else:
            export_warnings.append("imatrix_calibration_source_missing_fallback_standard")

    export_quant_arg: list[str] | str = "f16" if calib_src is not None else (quant_list if len(quant_list) > 1 else primary_quant)

    model = tokenizer = None
    exported: dict[str, str] = {}
    unsloth_modelfile_text: str | None = None
    tmp_parent = os.environ.get("MINFIT_GGUF_TMPDIR", "").strip()
    if tmp_parent:
        Path(tmp_parent).mkdir(parents=True, exist_ok=True)
        gguf_tmp_dir = str(Path(tmp_parent).resolve())
    else:
        gguf_tmp_dir = str(out_dir.resolve())

    imatrix_used = False
    keep_f16 = ("f16" in quant_list) or ("bf16" in quant_list)
    mmproj_files: list[Path] = []
    # Keep ALL merge / F16 / Q8 / imatrix scratch inside gguf_tmp_dir (local NVMe when MINFIT_GGUF_TMPDIR is set)
    # so large intermediate GGUFs never thrash or exhaust remote filesystems (e.g., Google Drive FUSE).
    with tempfile.TemporaryDirectory(prefix="minfit_gguf_", dir=gguf_tmp_dir) as tmp_s:
        tmp_root = Path(tmp_s)
        stage_dir = tmp_root / "_stage"
        stage_dir.mkdir(parents=True, exist_ok=True)
        try:
            model, tokenizer, _ = load_trainable_model(model_spec, train_cfg, adapter_dir=str(adapter_dir))
            txt_tok = getattr(tokenizer, "tokenizer", tokenizer)
            orig_cwd = os.getcwd()
            try:
                os.chdir(tmp_s)
                model.save_pretrained_gguf(
                    "export",
                    txt_tok,
                    quantization_method=export_quant_arg,
                )
            finally:
                os.chdir(orig_cwd)
        finally:
            _release_torch_vram(model, tokenizer)

        # Collect any .gguf files & Unsloth's Modelfile into local stage_dir (never onto out_dir yet)
        for candidate_dir in (tmp_root, out_dir.parent / f"{out_dir.name}_gguf"):
            if candidate_dir.exists() and candidate_dir.is_dir():
                for gf in candidate_dir.rglob("*.gguf"):
                    if gf.parent.resolve() == stage_dir.resolve():
                        continue
                    dest = stage_dir / gf.name
                    if not dest.exists():
                        shutil.move(str(gf), str(dest))
                if unsloth_modelfile_text is None:
                    for mf_src in candidate_dir.rglob("Modelfile"):
                        if mf_src.is_file():
                            unsloth_modelfile_text = mf_src.read_text(encoding="utf-8", errors="replace")
                            break

        gguf_files = sorted(stage_dir.glob("*.gguf"))
        if not gguf_files:
            raise RuntimeError(f"GGUF export produced no .gguf files in {stage_dir}")
        mmproj_files = [f for f in gguf_files if "mmproj" in f.name.lower()]
        text_gguf_files = [f for f in gguf_files if "mmproj" not in f.name.lower()] or gguf_files
        if model_spec.use_vision_model and not mmproj_files:
            export_warnings.append("vision_projector_dropped_text_only_gguf")

        if calib_src is not None:
            f16_match = [f for f in text_gguf_files if "f16" in f.name.lower() or "bf16" in f.name.lower()]
            f16_src = f16_match[0] if f16_match else text_gguf_files[0]
            cal_txt = stage_dir / "_imatrix_calib.txt"
            try:
                build_imatrix_calibration_text(
                    calib_src,
                    cal_txt,
                    max_rows=train_cfg.imatrix_max_rows,
                    seed=train_cfg.seed,
                )
                im_exported, im_warns = apply_imatrix_quantization(
                    f16_src,
                    stage_dir,
                    quant_list,
                    cal_txt,
                    chunks=train_cfg.imatrix_chunks,
                    ctx=train_cfg.imatrix_ctx,
                    process_output=bool(getattr(train_cfg, "imatrix_process_output", True)),
                )
                export_warnings.extend(im_warns)
                if im_exported:
                    exported.update(im_exported)
                    imatrix_used = True
            finally:
                with contextlib.suppress(OSError):
                    if cal_txt.exists():
                        cal_txt.unlink()
            if not imatrix_used:
                # Fallback: quantize directly from F16 without imatrix
                q_bin = find_llama_binary("llama-quantize")
                if q_bin:
                    stem = _strip_f16_suffix(f16_src.stem)
                    for q in quant_list:
                        if q in {"f16", "bf16"}:
                            exported[q] = str(f16_src)
                        else:
                            dest = stage_dir / f"{stem}-{q}.gguf"
                            rc = subprocess.run([q_bin, str(f16_src), str(dest), q.upper()], check=False).returncode
                            if rc == 0 and dest.exists():
                                exported[q] = str(dest)

        # Move ONLY final selected GGUF(s) + mmproj from local stage_dir into out_dir
        for mp in mmproj_files:
            mp_dest = out_dir / mp.name
            if mp_dest.exists():
                mp_dest.unlink()
            shutil.move(str(mp), str(mp_dest))

        moved_map: dict[Path, Path] = {}
        for q in quant_list:
            chosen: Path | None = Path(exported[q]) if q in exported else None
            if chosen is None:
                match = [f for f in text_gguf_files if q in f.name.lower()]
                chosen = match[0] if match else (text_gguf_files[0] if text_gguf_files else None)
            if chosen:
                chosen_res = chosen.resolve()
                if chosen_res in moved_map:
                    final_dest = moved_map[chosen_res]
                else:
                    final_dest = out_dir / chosen.name
                    if chosen_res != final_dest.resolve():
                        if final_dest.exists():
                            final_dest.unlink()
                        shutil.move(str(chosen), str(final_dest))
                    moved_map[chosen_res] = final_dest
                exported[q] = str(final_dest)
                if unsloth_modelfile_text:
                    # Preserve Unsloth's model-specific TEMPLATE & stop tokens, pointing FROM at the rescued GGUF
                    mf_lines = []
                    replaced_from = False
                    for line in unsloth_modelfile_text.splitlines():
                        if line.strip().upper().startswith("FROM "):
                            mf_lines.append(f"FROM ./{final_dest.name}")
                            replaced_from = True
                        else:
                            mf_lines.append(line)
                    if not replaced_from:
                        mf_lines.insert(0, f"FROM ./{final_dest.name}")
                    if not any("num_ctx" in ln.lower() for ln in mf_lines):
                        mf_lines.append("PARAMETER num_ctx 8192")
                    mf = "\n".join(mf_lines) + "\n"
                else:
                    mf = f"FROM ./{final_dest.name}\nPARAMETER temperature 0.7\nPARAMETER num_ctx 8192\n"
                (out_dir / f"Modelfile.{q}").write_text(mf, encoding="utf-8")
                if q == primary_quant:
                    (out_dir / "Modelfile").write_text(mf, encoding="utf-8")

    if exported and not keep_f16:
        exported_resolved = {Path(p).resolve() for p in exported.values()}
        for f in list(out_dir.glob("*.gguf")):
            if (
                f.resolve() not in exported_resolved
                and "mmproj" not in f.name.lower()
                and _F16_GGUF_RE.search(f.name)
            ):
                with contextlib.suppress(OSError):
                    f.unlink()

    weights_gb = 0.0
    if primary_quant in exported:
        weights_gb = round(Path(exported[primary_quant]).stat().st_size / (1024**3), 3)

    return {
        "gguf_dir": str(out_dir),
        "exported": exported,
        "primary_quant": primary_quant,
        "weights_gb": weights_gb,
        "imatrix_used": imatrix_used,
        "multimodal_projector_exported": bool(mmproj_files),
        "export_warnings": export_warnings,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }


def _terminate_process_group(proc: subprocess.Popen[Any]) -> None:
    """Terminate a child process and its entire POSIX process group gracefully, then SIGKILL if needed."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
    except OSError:
        return
    try:
        proc.wait(timeout=5.0)
        return
    except subprocess.TimeoutExpired:
        pass
    with contextlib.suppress(OSError):
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    with contextlib.suppress(Exception):
        proc.wait(timeout=5.0)


def run_in_subprocess(
    action: str,
    payload: dict[str, Any],
    timeout_sec: int | None = None,
) -> dict[str, Any]:
    """Execute SFT, DPO, or GGUF export in an isolated process group with timeout & clean teardown."""
    eff_timeout: int | None = timeout_sec
    if eff_timeout is None:
        raw_t = (payload.get("train_cfg") or {}).get("subprocess_timeout_sec")
        eff_timeout = int(raw_t) if raw_t else None

    with tempfile.TemporaryDirectory(prefix=f"minfit_{action}_") as tmp_dir:
        req_path = Path(tmp_dir) / "request.json"
        res_path = Path(tmp_dir) / "result.json"
        req_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        worker_env = os.environ.copy()
        worker_env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        worker_env.setdefault("MALLOC_TRIM_THRESHOLD_", "131072")
        worker_env.setdefault("TOKENIZERS_PARALLELISM", "false")
        popen_kwargs: dict[str, Any] = {
            "env": worker_env,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "bufsize": 1,
        }
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True
        proc = subprocess.Popen(
            [sys.executable, "-m", "minfit_llm.train.qlora", action, str(req_path), str(res_path)],
            **popen_kwargs,
        )
        tail_lines: deque[str] = deque(maxlen=40)

        proc_stdout = getattr(proc, "stdout", None)

        def _drain_output() -> None:
            if proc_stdout is None:
                return
            for line in proc_stdout:
                tail_lines.append(line.rstrip("\n"))
                sys.stdout.write(line)
                sys.stdout.flush()

        reader = threading.Thread(target=_drain_output, daemon=True) if proc_stdout is not None else None
        if reader is not None:
            reader.start()
        try:
            rc = proc.wait(timeout=eff_timeout)
        except subprocess.TimeoutExpired as exc:
            _terminate_process_group(proc)
            raise TimeoutError(
                f"Training worker '{action}' timed out after {eff_timeout}s and was terminated cleanly."
            ) from exc
        except BaseException:
            _terminate_process_group(proc)
            raise
        finally:
            if reader is not None:
                reader.join(timeout=2.0)
            if proc_stdout is not None:
                with contextlib.suppress(OSError):
                    proc_stdout.close()
        if rc != 0:
            tail = "\n".join(list(tail_lines)[-25:])
            detail = f"\n--- Worker output (last 25 lines) ---\n{tail}" if tail else ""
            raise RuntimeError(f"Training worker '{action}' exited with code {rc}{detail}")
        if not res_path.exists():
            raise RuntimeError(f"Training worker '{action}' finished without writing result JSON")
        return json.loads(res_path.read_text(encoding="utf-8"))


def _cli_worker_main() -> None:
    action, req_file, res_file = sys.argv[1], sys.argv[2], sys.argv[3]
    payload = json.loads(Path(req_file).read_text(encoding="utf-8"))
    spec = ModelSpec(**payload["model_spec"])
    train_cfg = TrainingConfig(**payload["train_cfg"])
    if action == "sft":
        res = run_sft_training(spec, train_cfg, Path(payload["train_jsonl"]), Path(payload["out_dir"]))
    elif action == "dpo":
        res = run_dpo_training(
            spec, train_cfg, Path(payload["dpo_jsonl"]), Path(payload["base_adapter"]), Path(payload["out_dir"])
        )
    elif action == "export":
        res = export_to_gguf(
            spec,
            train_cfg,
            Path(payload["adapter_dir"]),
            Path(payload["out_dir"]),
            quants=payload.get("quants"),
            calib_path=Path(payload["calib_path"]) if payload.get("calib_path") else None,
        )
    else:
        raise ValueError(f"Unknown worker action: {action}")
    Path(res_file).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    _cli_worker_main()
