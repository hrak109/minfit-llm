"""Workload-aware Slurm GPU, RAM, CPU, and walltime estimator."""
from __future__ import annotations

from dataclasses import dataclass
import math
import re

from rightsize_llm.config import ExperimentConfig, expand_path
from rightsize_llm.models.registry import MODEL_REGISTRY, order_students_by_size

_PARAMS_B_RE = re.compile(r"(?:^|[:\-_/.])e?(\d+(?:\.\d+)?)b(?:\b|[:\-_])", re.IGNORECASE)
_MEM_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*([KMGTP])?B?$", re.IGNORECASE)

GEN_MODES = {
    "goal_description",
    "system_prompts",
    "prompts_only",
    "domain_knowledge",
    "few_shot_examples",
    "teacher_parsed_file",
}


@dataclass
class ResourceEstimate:
    """Estimated Slurm compute requirements for an experiment configuration."""

    min_ram_gb: int
    rec_ram_gb: int
    min_vram_gb: int
    gpu_hint: str
    cpus_rec: int
    est_minutes: int
    min_time_min: int
    rec_time_str: str
    data_gen_min: int
    train_eval_min: int
    total_rows: int
    gen_rows: int
    n_students: int
    max_student_b: float
    teacher_b: float
    judge_b: float
    summary_lines: list[str]
    rec_shards: int = 1
    shard_ram_gb: int = 24


def recommend_shards(data_gen_min_single: int, gen_rows: int) -> int:
    """Recommend Slurm array shard count balancing speedup vs queue/cold-start overhead."""
    if gen_rows <= 0 or data_gen_min_single < 20:
        return 1
    if data_gen_min_single < 60:
        return 2
    if data_gen_min_single < 150:
        return 4
    return min(8, max(4, math.ceil(data_gen_min_single / 45)))


def parse_params_b(model_name: str) -> float:
    """Extract model parameter count (in billions) from registry or tag/repo string."""
    clean = (model_name or "").strip()
    for prefix in ("ollama/", "hf/", "huggingface/"):
        if clean.lower().startswith(prefix):
            clean = clean[len(prefix) :]
            break

    norm = clean.lower().replace("_", "-")
    if norm in MODEL_REGISTRY:
        return MODEL_REGISTRY[norm].params_b
    for spec in MODEL_REGISTRY.values():
        if clean.lower() in {spec.ollama_tag.lower(), spec.hf_repo.lower()}:
            return spec.params_b

    m = _PARAMS_B_RE.search(clean)
    if m:
        return float(m.group(1))
    return 14.0


def parse_mem_gb(raw: str | None) -> int | None:
    """Parse Slurm memory strings ('48G', '48GB', '48', '65536M', '1T') into integer GB."""
    txt = (raw or "").strip()
    if not txt:
        return None
    m = _MEM_RE.match(txt)
    if not m:
        return None
    val = float(m.group(1))
    unit = (m.group(2) or "G").upper()
    if unit == "K":
        return max(1, int(round(val / (1024 * 1024))))
    if unit == "M":
        return max(1, int(round(val / 1024)))
    if unit == "T":
        return int(round(val * 1024))
    if unit == "P":
        return int(round(val * 1024 * 1024))
    return int(round(val))


def parse_time_minutes(raw: str | None) -> int | None:
    """Parse Slurm time strings ('HH:MM:SS', 'D-HH:MM:SS', 'MM:SS') into total minutes."""
    txt = (raw or "").strip()
    if not txt:
        return None
    days = 0
    if "-" in txt:
        d_part, txt = txt.split("-", 1)
        if not d_part.isdigit():
            return None
        days = int(d_part)
    parts = txt.split(":")
    if not all(p.isdigit() for p in parts):
        return None
    if len(parts) == 3:
        hh, mm, ss = int(parts[0]), int(parts[1]), int(parts[2])
        return days * 1440 + hh * 60 + mm + (1 if ss >= 30 else 0)
    if len(parts) == 2:
        mm, ss = int(parts[0]), int(parts[1])
        return days * 1440 + mm + (1 if ss >= 30 else 0)
    if len(parts) == 1:
        return days * 1440 + int(parts[0])
    return None


def format_slurm_time(minutes: int) -> str:
    """Round up to 30-min increments and clamp between 01:00:00 and 24:00:00."""
    clamped = max(60, min(1440, int(minutes)))
    rounded = min(1440, int(math.ceil(clamped / 30.0) * 30))
    hh, mm = divmod(rounded, 60)
    return f"{hh:02d}:{mm:02d}:00"


def _count_nonempty_lines(path_str: str | None) -> int | None:
    if not path_str:
        return None
    try:
        p = expand_path(path_str)
        if p.exists() and p.is_file():
            return sum(1 for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip())
    except Exception:
        pass
    return None


def _gpu_vram_hint(min_vram_gb: int) -> str:
    if min_vram_gb <= 16:
        return "16 GB+ (T4 / RTX 4080)"
    if min_vram_gb <= 24:
        return "24 GB+ (RTX 3090 / 4090 / L4; 48 GB faster)"
    if min_vram_gb <= 48:
        return "48 GB+ (L40S / A40 / A100)"
    return "80 GB+ (A100 80G / H100)"


def estimate_slurm_resources(
    cfg: ExperimentConfig,
    shards: int = 1,
    num_gpus: int = 1,
) -> ResourceEstimate:
    """Estimate RAM, GPU VRAM, CPUs, and walltime from experiment workload & cluster settings."""
    shards = max(1, int(shards))
    num_gpus = max(1, int(num_gpus))

    teacher_b = parse_params_b(cfg.teacher.model) if cfg.teacher.provider == "ollama" else 0.0
    eff_judge = cfg.effective_judge()
    judge_b = parse_params_b(eff_judge.model) if (cfg.validation.semantic_judge and eff_judge.provider == "ollama") else 0.0
    max_local_llm_b = max(teacher_b, judge_b)

    ordered = order_students_by_size(cfg.students, max_params_b=cfg.targets.max_params_b)
    if not ordered:
        ordered = order_students_by_size(cfg.students)
    n_students = max(1, len(ordered))
    max_student_b = max((m.params_b for m in ordered), default=4.5)

    synth_total = cfg.data.num_synthetic_train + cfg.data.num_synthetic_eval
    mode = cfg.data.mode
    if mode in {"direct_dataset", "prompt_answer_pairs"}:
        existing = _count_nonempty_lines(cfg.data.train_path)
        existing_n = existing if existing is not None else 500
        if cfg.data.augment_with_teacher:
            gen_rows = max(0, synth_total - existing_n)
            total_rows = max(existing_n, synth_total)
        else:
            gen_rows = 0
            total_rows = existing_n
        eval_rows_est = max(20, int(total_rows * cfg.data.eval_split_ratio))
    elif mode == "prompts_only":
        existing = _count_nonempty_lines(cfg.data.train_path)
        total_rows = existing if existing is not None else synth_total
        gen_rows = total_rows
        eval_rows_est = max(20, int(total_rows * cfg.data.eval_split_ratio))
    else:
        total_rows = synth_total
        gen_rows = synth_total
        eval_rows_est = max(20, cfg.data.num_synthetic_eval)

    # Host system RAM — Ollama models are evicted (keep_alive=0, OLLAMA_MAX_LOADED_MODELS=1) before
    # isolated SFT/DPO/GGUF subprocesses, so Ollama and GGUF merge peaks do NOT stack simultaneously.
    ollama_peak_gb = 0 if max_local_llm_b == 0 else math.ceil(max_local_llm_b * 0.72 + 4)
    merge_gguf_gb = max(12, math.ceil(max_student_b * 5.0 + 10))
    if not cfg.training.load_in_4bit:
        merge_gguf_gb = math.ceil(merge_gguf_gb * 1.25)
    if any(q.lower() in {"f16", "bf16", "q8_0"} for q in cfg.training.quants):
        merge_gguf_gb += 6
    headroom_gb = 10 if max_local_llm_b > 0 else 8
    raw_ram = max(ollama_peak_gb, merge_gguf_gb) + headroom_gb
    min_ram_gb = rec_ram_gb = max(24, int(math.ceil(raw_ram / 8.0) * 8))
    shard_ram_gb = max(16, int(math.ceil((ollama_peak_gb + 5) / 8.0) * 8)) if ollama_peak_gb > 0 else 16

    # CPU cores
    if max_student_b >= 12.0 or max_local_llm_b >= 60.0:
        cpus_rec = 12
    elif max_student_b <= 2.0 and max_local_llm_b <= 10.0:
        cpus_rec = 4
    else:
        cpus_rec = 8

    # GPU VRAM
    teacher_vram = 0 if max_local_llm_b == 0 else math.ceil(max_local_llm_b * 0.65 + 3.0)
    student_vram = max((m.est_train_vram_gb for m in ordered), default=8.0) * (1.8 if not cfg.training.load_in_4bit else 1.0)
    min_vram_gb = math.ceil(max(teacher_vram, student_vram) / num_gpus)
    gpu_hint = _gpu_vram_hint(min_vram_gb)

    # Walltime estimation
    sec_per_gen_row = 3.5 if teacher_b >= 60 else (1.8 if teacher_b >= 24 else (1.1 if teacher_b >= 11 else 0.7))
    data_gen_min_single = math.ceil(gen_rows * sec_per_gen_row / 60.0) if gen_rows > 0 else 0
    rec_shards = recommend_shards(data_gen_min_single, gen_rows)
    data_gen_min = math.ceil(data_gen_min_single / shards) if gen_rows > 0 else 0

    train_eval_float = 0.0
    row_scale = max(0.5, total_rows / 1000.0)
    for m in ordered:
        sft_m = (1.5 + m.params_b * 1.2) * (cfg.training.sft_epochs / 3.0) * row_scale * (1.3 if not cfg.training.load_in_4bit else 1.0)
        gguf_m = (1.5 + m.params_b * 1.1) * max(1, len(cfg.training.quants))
        stud_eval_m = eval_rows_est * (0.005 + 0.002 * m.params_b)
        judge_eval_m = (
            eval_rows_est * (0.045 if judge_b >= 60 else (0.025 if judge_b >= 24 else 0.012))
            if cfg.validation.semantic_judge
            else 0.0
        )
        eval_m = stud_eval_m + judge_eval_m
        loops_est = (
            1.5
            if (len(ordered) > 1 and m.params_b <= 1.5 and cfg.targets.min_accuracy_pct >= 80.0)
            else float(max(1, cfg.targets.max_loops_per_model))
        )
        dpo_loops = max(0.0, loops_est - 1.0)
        inq_m = (
            cfg.training.inquisitor_probes_per_loop * (0.14 if teacher_b >= 60 else (0.08 if teacher_b >= 24 else 0.03))
            if cfg.training.inquisitor_enabled
            else 0.0
        )
        dpo_loop_m = (0.7 * eval_m) + inq_m + (0.5 * sft_m) + gguf_m + eval_m
        train_eval_float += sft_m + gguf_m + eval_m + (dpo_loops * dpo_loop_m)

    if cfg.targets.search_strategy == "binary" and len(ordered) > 2:
        train_eval_float *= math.ceil(math.log2(len(ordered))) / len(ordered)
    if cfg.router.enabled:
        train_eval_float += 15.0

    train_eval_min = math.ceil(train_eval_float)
    est_minutes = math.ceil(max(data_gen_min, train_eval_min) if shards > 1 else (data_gen_min + train_eval_min))
    min_time_min = max(60, est_minutes)
    rec_time_str = format_slurm_time(math.ceil(est_minutes * 1.35))

    judge_note = (
        f" + Gate-2 judge ({eff_judge.model})"
        if cfg.validation.semantic_judge
        else " (Gate-1 deterministic only)"
    )
    gen_note = f", teacher gen ~{gen_rows} rows" + (f"/{shards} shards" if shards > 1 else "") if gen_rows > 0 else ""
    summary_lines = [
        f"Workload: {n_students} student(s) (max {max_student_b}B), ~{total_rows} rows{gen_note}, "
        f"max {cfg.targets.max_loops_per_model} loops{judge_note}.",
        f"Suggested minimum: GPU VRAM >= {gpu_hint} | RAM >= {rec_ram_gb}G | CPUs = {cpus_rec} | "
        f"Time >= {rec_time_str} (--resume auto-saves after every loop).",
    ]

    return ResourceEstimate(
        min_ram_gb=min_ram_gb,
        rec_ram_gb=rec_ram_gb,
        min_vram_gb=min_vram_gb,
        gpu_hint=gpu_hint,
        cpus_rec=cpus_rec,
        est_minutes=est_minutes,
        min_time_min=min_time_min,
        rec_time_str=rec_time_str,
        data_gen_min=data_gen_min,
        train_eval_min=train_eval_min,
        total_rows=total_rows,
        gen_rows=gen_rows,
        n_students=n_students,
        max_student_b=max_student_b,
        teacher_b=teacher_b,
        judge_b=judge_b,
        summary_lines=summary_lines,
        rec_shards=rec_shards,
        shard_ram_gb=shard_ram_gb,
    )


def pick_safe_default_mem(saved: str | None, est: ResourceEstimate) -> tuple[str, str | None]:
    """Return saved RAM if >= est.min_ram_gb, else bump to est.rec_ram_gb with an explanation note."""
    parsed = parse_mem_gb(saved)
    if saved and parsed is not None and parsed >= est.min_ram_gb:
        norm = saved.strip().upper()
        return (f"{norm}G" if norm.isdigit() else norm), None
    if saved and parsed is not None and parsed < est.min_ram_gb:
        return (
            f"{est.rec_ram_gb}G",
            f"Previous saved RAM ({saved}) is below suggested minimum {est.min_ram_gb}G — defaulting to {est.rec_ram_gb}G.",
        )
    return f"{est.rec_ram_gb}G", None


def pick_safe_default_time(saved: str | None, est: ResourceEstimate) -> tuple[str, str | None]:
    """Return saved walltime if >= est.min_time_min, else bump to est.rec_time_str with an explanation note."""
    parsed = parse_time_minutes(saved)
    if saved and parsed is not None and parsed >= est.min_time_min:
        return saved.strip(), None
    if saved and parsed is not None and parsed < est.min_time_min:
        return (
            est.rec_time_str,
            f"Previous saved time ({saved}) is below estimated workload ({est.min_time_min}m) — defaulting to {est.rec_time_str}.",
        )
    return est.rec_time_str, None
