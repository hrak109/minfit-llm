"""Adaptive model-sizing and iterative SFT/DPO orchestration."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from minfit_llm.config import ExperimentConfig, expand_path
from minfit_llm.data.dataset_builder import DatasetBundle, build_or_load_dataset
from minfit_llm.engine.inquisitor import InquisitorProbe, generate_inquisitor_probes
from minfit_llm.eval.leakage import LeakageGuard
from minfit_llm.eval.validators import evaluate_two_gate
from minfit_llm.llm.client import LLMClient
from minfit_llm.models.registry import ModelSpec, order_students_by_size
from minfit_llm.reporting.report import render_leaderboard_md, render_research_report_md
from minfit_llm.reporting.stats import (
    bootstrap_ci,
    latency_summary,
    mcnemar_test,
    paired_bootstrap_delta_ci,
)
from minfit_llm.router.onnx_router import format_router_input, train_and_export_router
from minfit_llm.task import TaskSample, TaskSpec, load_task_spec
from minfit_llm.train.qlora import run_in_subprocess


def _resolve_row_category(meta: dict[str, Any] | None) -> str:
    m = meta or {}
    raw_cat = str(m.get("category") or "").strip()
    raw_role = str(m.get("role") or "").strip()
    if (not raw_cat or raw_cat.lower() == "general") and raw_role:
        return raw_role
    return raw_cat or "general"


def _select_stratified_mining_subset(
    train_rows: list[dict],
    limit: int,
    loop_idx: int,
    category_failure_weights: dict[str, float] | None = None,
) -> list[dict]:
    """Select up to `limit` training rows stratified across categories, optionally weighted by failure rate."""
    if limit <= 0:
        return list(train_rows)
    if len(train_rows) <= limit:
        return list(train_rows[:limit])
    buckets: dict[str, list[dict]] = defaultdict(list)
    for r in train_rows:
        cat = _resolve_row_category(r.get("meta"))
        buckets[cat].append(r)
    cat_keys = sorted(buckets.keys())
    step = max(1, limit // max(1, len(cat_keys)))
    rotated_map: dict[str, list[dict]] = {}
    for k in cat_keys:
        items = buckets[k]
        off = ((max(1, loop_idx) - 1) * step) % len(items)
        rotated_map[k] = items[off:] + items[:off]

    if category_failure_weights:
        weights = {k: max(0.05, float(category_failure_weights.get(k, 0.25))) for k in cat_keys}
        total_w = sum(weights.values())
        floor_q = max(1, int(0.05 * limit / max(1, len(cat_keys))))
        quotas: dict[str, int] = {}
        for k in cat_keys:
            q = max(floor_q, int(round(limit * (weights[k] / total_w))))
            quotas[k] = min(q, len(rotated_map[k]))
        out: list[dict] = []
        used: dict[str, int] = {k: 0 for k in cat_keys}
        # Fill failure-weighted quotas first
        for k in sorted(cat_keys, key=lambda c: -weights[c]):
            take = min(quotas[k], max(0, limit - len(out)))
            out.extend(rotated_map[k][:take])
            used[k] = take
        # Top up any remaining budget via round-robin across non-exhausted buckets
        while len(out) < limit:
            added = False
            for k in cat_keys:
                u = used[k]
                if u < len(rotated_map[k]):
                    out.append(rotated_map[k][u])
                    used[k] = u + 1
                    added = True
                    if len(out) >= limit:
                        break
            if not added:
                break
        return out

    rotated = [rotated_map[k] for k in cat_keys]
    out = []
    idx = 0
    while len(out) < limit:
        added = False
        for items in rotated:
            if idx < len(items):
                out.append(items[idx])
                added = True
                if len(out) >= limit:
                    break
        if not added:
            break
        idx += 1
    return out


@dataclass
class EvalOutput:
    pass_rate_pct: float
    ci_low_pct: float
    ci_high_pct: float
    gate1_pct: float
    gate2_pct: float
    p95_latency_ms: float
    avg_latency_ms: float
    outcomes: list[bool]
    by_category: dict[str, dict[str, Any]]
    error_breakdown: dict[str, int]
    sample_failures: list[dict[str, Any]]
    all_rows: list[dict[str, Any]] = field(default_factory=list)
    avg_tokens_per_sec: float = 0.0
    avg_prompt_tokens: float = 0.0
    avg_completion_tokens: float = 0.0
    avg_ttft_ms: float = 0.0
    p95_ttft_ms: float = 0.0
    peak_vram_gb: float = 0.0


@dataclass
class DpoMiningStats:
    total_pairs: int = 0
    mined_pairs: int = 0
    inquisitor_probes: int = 0
    inquisitor_pairs: int = 0
    extra_pairs: int = 0


@dataclass
class LoopRecord:
    model_key: str
    params_b: float
    quant: str
    loop: int
    pass_rate_pct: float
    ci_low_pct: float
    ci_high_pct: float
    gate1_pct: float
    gate2_pct: float
    p95_latency_ms: float
    avg_latency_ms: float
    weights_gb: float
    decision: str
    loop_type: str = "sft"
    dpo_pairs: int = 0
    inquisitor_probes: int = 0
    inquisitor_pairs: int = 0
    avg_tokens_per_sec: float = 0.0
    delta_pct: float = 0.0
    mcnemar: dict[str, Any] | None = None
    by_category: dict[str, dict[str, Any]] = field(default_factory=dict)
    error_breakdown: dict[str, int] = field(default_factory=dict)
    sample_failures: list[dict[str, Any]] = field(default_factory=list)
    artifact_dir: str = ""
    avg_prompt_tokens: float = 0.0
    avg_completion_tokens: float = 0.0
    avg_ttft_ms: float = 0.0
    p95_ttft_ms: float = 0.0
    peak_vram_gb: float = 0.0
    total_params_b: float | None = None
    export_warnings: list[str] = field(default_factory=list)


def _select_best_prior_train(prior_train: list[LoopRecord], targets: Any) -> LoopRecord:
    """Replay the live promotion rule across resumed LoopRecords so --resume never overrides rollback."""
    ordered = sorted(prior_train, key=lambda r: r.loop)
    best = ordered[0]
    for r in ordered[1:]:
        delta = round(r.pass_rate_pct - best.pass_rate_pct, 2)
        if r.decision == "SLA_MET" or r.loop == 0:
            best = r
        else:
            gain_ok = delta >= float(targets.min_marginal_gain_pct)
            sig_ok = (not bool(targets.require_significant_promotion)) or bool((r.mcnemar or {}).get("significant_05"))
            if gain_ok and sig_ok:
                best = r
    return best


def _extract_sample_history(msgs: list[dict[str, str]]) -> list[dict[str, str]]:
    """Extract prior user/assistant turns preceding the final (user, assistant) pair."""
    non_sys = [m for m in (msgs or []) if m.get("role") in ("user", "assistant")]
    return non_sys[:-2] if len(non_sys) >= 3 else []


def _extract_pair_user_prompt(pair: dict[str, Any]) -> str:
    """Extract the final user prompt text from a DPO pair record (supports list or str prompt)."""
    p_raw = pair.get("prompt")
    if isinstance(p_raw, list):
        for m in reversed(p_raw):
            if isinstance(m, dict) and m.get("role") == "user":
                return str(m.get("content") or "").strip()
        if p_raw and isinstance(p_raw[-1], dict):
            return str(p_raw[-1].get("content") or "").strip()
    if isinstance(p_raw, str):
        return p_raw.strip()
    return str((pair.get("meta") or {}).get("prompt") or "").strip()


class ModelBackend(Protocol):
    """Pluggable backend for training, exporting, and evaluating student models."""

    def preflight_check(self, spec: ModelSpec, eval_rows: list[dict]) -> tuple[bool, float, str]:
        """Return (feasible, p95_latency_ms, reason) before spending GPU time training."""
        ...

    def train_sft(self, spec: ModelSpec, train_jsonl: Path, out_dir: Path) -> Path:
        """Train Loop-0 SFT adapter and return adapter_dir."""
        ...

    def train_dpo(self, spec: ModelSpec, dpo_jsonl: Path, base_adapter: Path, out_dir: Path) -> Path:
        """Train Loop-k DPO adapter and return adapter_dir."""
        ...

    def export_student(self, spec: ModelSpec, adapter_dir: Path, out_dir: Path, tag: str) -> tuple[str, float]:
        """Export GGUF/model and register for inference. Returns (served_model_tag, weights_gb)."""
        ...

    def generate_reply(self, served_tag: str, messages: list[dict[str, str]]) -> tuple[str, float]:
        """Generate a reply from the served student model. Returns (text, latency_ms)."""
        ...


class LocalQLoRABackend:
    """Default NVIDIA QLoRA + Unsloth GGUF + Ollama/vLLM inference backend."""

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.client = LLMClient(config.student_inference)
        self._last_export_warnings: list[str] = []

    def warmup_model(self, tag: str) -> None:
        """Load model weights into GPU/RAM once untimed so cold-start load doesn't skew latency or tok/s."""
        if not tag or self.config.student_inference.provider != "ollama":
            return
        for attempt in range(2):
            try:
                self.client.chat([{"role": "user", "content": "hi"}], model=tag, max_tokens=1, temperature=0.0)
                return
            except Exception:
                if attempt == 0:
                    time.sleep(1.0)

    def preflight_check(self, spec: ModelSpec, eval_rows: list[dict]) -> tuple[bool, float, str]:
        if self.config.targets.max_weights_gb and spec.est_q4_size_gb > self.config.targets.max_weights_gb:
            return False, 0.0, f"est_weights_{spec.est_q4_size_gb}gb_exceeds_{self.config.targets.max_weights_gb}gb"
        if not self.config.targets.preflight_latency_check or not eval_rows:
            return True, 0.0, "ok"
        if self.config.student_inference.provider != "ollama":
            return True, 0.0, "ok"
        self.warmup_model(spec.ollama_tag)
        # Quick 5-sample latency/throughput/TTFT probe if base tag is already present in Ollama
        probe_max_tokens = min(
            int(getattr(self.config.targets, "preflight_probe_max_tokens", 64)),
            self.config.student_inference.max_tokens,
        )
        lats: list[float] = []
        tps_vals: list[float] = []
        ttft_vals: list[float] = []
        for row in eval_rows[:5]:
            try:
                res = self.client.chat(
                    row["student_messages"],
                    model=spec.ollama_tag,
                    temperature=0.0,
                    max_tokens=probe_max_tokens,
                )
                lats.append(res.latency_ms)
                tps_val = getattr(res, "tokens_per_sec", None)
                if tps_val is not None and float(tps_val) > 0:
                    tps_vals.append(float(tps_val))
                ttft_val = getattr(res, "ttft_ms", None)
                if ttft_val is not None and float(ttft_val) > 0:
                    ttft_vals.append(float(ttft_val))
            except Exception:
                return True, 0.0, "base_not_pulled_skip_preflight"
        # Drop sample 0 when >=4 probes ran so a single cold-start/KV-compile spike can't false-prune a fast model
        steady_lats = lats[1:] if len(lats) >= 4 else lats
        steady_tps = tps_vals[1:] if len(tps_vals) >= 4 else tps_vals
        steady_ttft = ttft_vals[1:] if len(ttft_vals) >= 4 else ttft_vals
        p95 = latency_summary(steady_lats)["p95_ms"]
        if self.config.targets.min_tokens_per_sec is not None and steady_tps:
            avg_tps = round(sum(steady_tps) / len(steady_tps), 2)
            if avg_tps < self.config.targets.min_tokens_per_sec * 0.75:
                return False, p95, f"preflight_tps_{avg_tps}_below_limit"
        if self.config.targets.max_p95_ttft_ms is not None and steady_ttft:
            p95_ttft = latency_summary(steady_ttft)["p95_ms"]
            if p95_ttft > self.config.targets.max_p95_ttft_ms * 1.25:
                return False, p95, f"preflight_ttft_{p95_ttft}ms_exceeds_limit"
        if self.config.targets.max_p95_latency_ms is not None and p95 > self.config.targets.max_p95_latency_ms * 1.25:
            return False, p95, f"preflight_p95_{p95}ms_exceeds_limit"
        return True, p95, "ok"

    def train_sft(self, spec: ModelSpec, train_jsonl: Path, out_dir: Path) -> Path:
        res = run_in_subprocess(
            "sft",
            {
                "model_spec": asdict(spec),
                "train_cfg": self.config.training.model_dump(mode="json"),
                "train_jsonl": str(train_jsonl),
                "out_dir": str(out_dir),
            },
            timeout_sec=self.config.training.subprocess_timeout_sec,
        )
        return Path(res["adapter_dir"])

    def train_dpo(self, spec: ModelSpec, dpo_jsonl: Path, base_adapter: Path, out_dir: Path) -> Path:
        res = run_in_subprocess(
            "dpo",
            {
                "model_spec": asdict(spec),
                "train_cfg": self.config.training.model_dump(mode="json"),
                "dpo_jsonl": str(dpo_jsonl),
                "base_adapter": str(base_adapter),
                "out_dir": str(out_dir),
            },
            timeout_sec=self.config.training.subprocess_timeout_sec,
        )
        return Path(res["adapter_dir"])

    def export_student(
        self,
        spec: ModelSpec,
        adapter_dir: Path,
        out_dir: Path,
        tag: str,
        calib_path: Path | None = None,
    ) -> tuple[str, float]:
        payload: dict[str, Any] = {
            "model_spec": asdict(spec),
            "train_cfg": self.config.training.model_dump(mode="json"),
            "adapter_dir": str(adapter_dir),
            "out_dir": str(out_dir),
        }
        if calib_path is not None:
            payload["calib_path"] = str(calib_path)
        res = run_in_subprocess("export", payload, timeout_sec=self.config.training.subprocess_timeout_sec)
        if self.config.student_inference.provider == "ollama":
            scratch_bin = Path(os.environ.get("SCRATCH", str(Path.home() / "scratch"))) / "ollama" / "bin" / "ollama"
            local_bin = Path.home() / ".local" / "ollama" / "bin" / "ollama"
            ollama_bin = (
                os.environ.get("OLLAMA_BIN")
                or shutil.which("ollama")
                or (str(scratch_bin) if scratch_bin.exists() else None)
                or (str(local_bin) if local_bin.exists() else None)
                or "ollama"
            )
            proc = subprocess.run(
                [ollama_bin, "create", tag, "-f", "Modelfile"],
                cwd=str(out_dir),
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"ollama create '{tag}' failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}")
        self._last_export_warnings = list(res.get("export_warnings") or [])
        return tag, float(res["weights_gb"])

    def _eval_seed(self) -> int | None:
        return self.config.training.seed if self.config.validation.eval_temperature == 0.0 else None

    def generate_reply(self, served_tag: str, messages: list[dict[str, str]]) -> tuple[str, float]:
        res = self.client.chat(
            messages,
            model=served_tag,
            temperature=self.config.validation.eval_temperature,
            seed=self._eval_seed(),
        )
        return res.text, res.latency_ms

    def generate_reply_detailed(self, served_tag: str, messages: list[dict[str, str]]) -> tuple[str, float, float | None]:
        """Return (reply_text, latency_ms, exact_tokens_per_sec) using engine telemetry when available."""
        res = self.client.chat(
            messages,
            model=served_tag,
            temperature=self.config.validation.eval_temperature,
            seed=self._eval_seed(),
        )
        return res.text, res.latency_ms, res.tokens_per_sec

    def generate_reply_with_usage(
        self, served_tag: str, messages: list[dict[str, str]]
    ) -> tuple[str, float, float | None, int, int, float | None]:
        """Return (reply_text, latency_ms, tok_s, prompt_tokens, completion_tokens, ttft_ms)."""
        res = self.client.chat(
            messages,
            model=served_tag,
            temperature=self.config.validation.eval_temperature,
            seed=self._eval_seed(),
        )
        return (
            res.text,
            res.latency_ms,
            res.tokens_per_sec,
            int(res.prompt_tokens),
            int(res.completion_tokens),
            res.ttft_ms,
        )

    def cleanup_tag(self, tag: str) -> None:
        """Evict and delete a superseded temporary Ollama tag to save scratch disk space."""
        if not tag or self.config.student_inference.provider != "ollama":
            return
        self.client.unload_model(tag)
        self.client.delete_model(tag)

    def ensure_tag(self, tag: str, gguf_dir: Path) -> None:
        """Re-register a saved Ollama Modelfile tag if missing after a Slurm restart."""
        if not tag or self.config.student_inference.provider != "ollama":
            return
        try:
            resp = self.client._client.get(f"{self.client._ollama_root()}/api/tags", timeout=5.0)
            if resp.status_code == 200:
                names = {m.get("name", "") for m in (resp.json().get("models") or [])}
                if tag in names or f"{tag}:latest" in names:
                    return
        except Exception:
            pass
        modelfile = Path(gguf_dir) / "Modelfile"
        if not modelfile.exists():
            return
        scratch_bin = Path(os.environ.get("SCRATCH", str(Path.home() / "scratch"))) / "ollama" / "bin" / "ollama"
        local_bin = Path.home() / ".local" / "ollama" / "bin" / "ollama"
        ollama_bin = (
            os.environ.get("OLLAMA_BIN")
            or shutil.which("ollama")
            or (str(scratch_bin) if scratch_bin.exists() else None)
            or (str(local_bin) if local_bin.exists() else None)
            or "ollama"
        )
        subprocess.run([ollama_bin, "create", tag, "-f", "Modelfile"], cwd=str(gguf_dir), capture_output=True, text=True)

    def ensure_base_model(self, spec: ModelSpec) -> bool:
        """Ensure the untuned base Ollama tag is available locally for optional Loop -1 baseline eval."""
        if self.config.student_inference.provider != "ollama":
            return True
        tag = spec.ollama_tag
        try:
            resp = self.client._client.get(f"{self.client._ollama_root()}/api/tags", timeout=5.0)
            if resp.status_code == 200:
                names = {m.get("name", "") for m in (resp.json().get("models") or [])}
                if tag in names or f"{tag}:latest" in names:
                    return True
        except Exception:
            pass
        scratch_bin = Path(os.environ.get("SCRATCH", str(Path.home() / "scratch"))) / "ollama" / "bin" / "ollama"
        local_bin = Path.home() / ".local" / "ollama" / "bin" / "ollama"
        ollama_bin = (
            os.environ.get("OLLAMA_BIN")
            or shutil.which("ollama")
            or (str(scratch_bin) if scratch_bin.exists() else None)
            or (str(local_bin) if local_bin.exists() else None)
            or "ollama"
        )
        proc = subprocess.run([ollama_bin, "pull", tag], capture_output=True, text=True)
        return proc.returncode == 0


class AdaptiveSizingEngine:
    """Orchestrates dataset prep, iterative SFT/DPO sizing, verification, reporting, and optional routing."""

    def __init__(
        self,
        config: ExperimentConfig,
        task: TaskSpec | None = None,
        backend: ModelBackend | None = None,
        teacher_fn: Callable[[list[dict[str, str]]], str] | None = None,
        judge_fn: Callable[[list[dict[str, str]]], str] | None = None,
        progress_cb: Callable[[str], None] | None = None,
    ):
        self.config = config
        self.task = task or load_task_spec(config)
        self.backend = backend or LocalQLoRABackend(config)
        self._teacher_client = None if teacher_fn else LLMClient(config.teacher)
        self._judge_client = None if judge_fn else LLMClient(config.effective_judge())
        self.teacher_fn = teacher_fn or (lambda msgs: self._teacher_client.chat(msgs).text)  # type: ignore[union-attr]
        self.judge_fn = judge_fn or (
            lambda msgs: self._judge_client.chat(msgs, temperature=0.0, seed=config.training.seed).text
        )  # type: ignore[union-attr]
        self.progress = progress_cb or print
        self.run_dir = Path(config.output_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._overall_best_pass_rate: float = -1.0

    def _free_ollama_vram(self, extra_tag: str | None = None) -> None:
        """Evict all loaded Ollama models from host RAM & GPU VRAM before PyTorch training or GGUF export."""
        evicted: list[str] = []
        seen_roots: set[str] = set()
        candidates: list[LLMClient] = []
        for client in (
            self._teacher_client,
            self._judge_client,
            getattr(self.backend, "client", None) if hasattr(self.backend, "client") else None,
        ):
            if isinstance(client, LLMClient):
                root = client._ollama_root()
                if root not in seen_roots:
                    seen_roots.add(root)
                    candidates.append(client)
        for client in candidates:
            evicted.extend(client.unload_all_models())
        # Explicit fallback unloads if /api/ps was unavailable
        if self._teacher_client:
            self._teacher_client.unload_model(self.config.teacher.model)
        if self._judge_client:
            self._judge_client.unload_model(self.config.effective_judge().model)
        if extra_tag and hasattr(self.backend, "client") and isinstance(self.backend.client, LLMClient):
            self.backend.client.unload_model(extra_tag)
        if evicted:
            time.sleep(0.5)

    def _evaluate_served_model(self, served_tag: str, eval_rows: list[dict]) -> EvalOutput:
        # Warm up model weights before timing Phase 1 so disk-to-VRAM cold load doesn't distort P95/tok/s
        if hasattr(self.backend, "warmup_model"):
            self.backend.warmup_model(served_tag)

        # Phase 1: Generate all student replies while student stays hot in VRAM (zero model-swapping)
        def _gen_one(idx: int, row: dict) -> tuple[int, str, float, float | None, int, int, float | None]:
            if hasattr(self.backend, "generate_reply_with_usage"):
                raw_usage = self.backend.generate_reply_with_usage(served_tag, row["student_messages"])
                if len(raw_usage) == 6:
                    reply, lat_ms, tps, p_tok, c_tok, ttft_ms = raw_usage
                else:
                    reply, lat_ms, tps, p_tok, c_tok = raw_usage
                    ttft_ms = None
            elif hasattr(self.backend, "generate_reply_detailed"):
                reply, lat_ms, tps = self.backend.generate_reply_detailed(served_tag, row["student_messages"])
                p_tok, c_tok, ttft_ms = 0, 0, None
            else:
                reply, lat_ms = self.backend.generate_reply(served_tag, row["student_messages"])
                tps, p_tok, c_tok, ttft_ms = None, 0, 0, None
            return idx, reply, lat_ms, tps, p_tok, c_tok, ttft_ms

        replies_by_idx: dict[int, tuple[str, float, float | None, int, int, float | None]] = {}
        with ThreadPoolExecutor(max_workers=max(1, self.config.workers)) as pool:
            futs = [pool.submit(_gen_one, idx, r) for idx, r in enumerate(eval_rows)]
            for fut in as_completed(futs):
                idx, reply, lat_ms, tps, p_tok, c_tok, ttft_ms = fut.result()
                replies_by_idx[idx] = (reply, lat_ms, tps, p_tok, c_tok, ttft_ms)

        # Sample peak resident VRAM before unloading the student model for Gate-2 judging
        peak_vram_gb = 0.0
        if hasattr(self.backend, "client") and isinstance(self.backend.client, LLMClient):
            vram_gb, _ = self.backend.client.get_loaded_model_memory_gb(served_tag)
            if vram_gb is not None and vram_gb > 0:
                peak_vram_gb = float(vram_gb)

        # Free student VRAM and give Ollama a moment to reclaim GPU before loading Gate-2 judge
        if self.config.validation.semantic_judge and hasattr(self.backend, "client") and isinstance(self.backend.client, LLMClient):
            self.backend.client.unload_model(served_tag)
            time.sleep(1.0)

        # Phase 2: Grade all replies (Gate 1 deterministic + optional Gate 2 judge)
        def _grade_one(idx: int, row: dict) -> tuple[int, dict[str, Any]]:
            s_msgs = row.get("student_messages") or []
            sys_p = s_msgs[0]["content"] if (s_msgs and s_msgs[0].get("role") == "system") else None
            sample = TaskSample(
                prompt=row["prompt"],
                answer=row.get("answer"),
                category=row.get("category", "general"),
                history=row.get("history") or [],
                metadata=row.get("metadata") or {},
                system_prompt=sys_p,
            )
            reply, lat_ms, tps, p_tok, c_tok, ttft_ms = replies_by_idx[idx]
            verdict = evaluate_two_gate(
                self.task,
                sample,
                reply,
                judge_fn=self.judge_fn if self.config.validation.semantic_judge else None,
                use_semantic_judge=self.config.validation.semantic_judge,
            )
            return idx, {
                "prompt": sample.prompt,
                "expected": sample.answer or "",
                "category": sample.category,
                "reply": reply,
                "latency_ms": lat_ms,
                "ttft_ms": ttft_ms,
                "tokens_per_sec": tps,
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "passed": verdict.passed,
                "gate1_ok": verdict.gate1_ok,
                "gate2_ok": verdict.gate2_ok,
                "errors": verdict.gate1_errors + ([verdict.gate2_reason] if not verdict.gate2_ok and verdict.gate1_ok else []),
            }

        results_by_idx: dict[int, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=self.config.effective_judge_workers()) as pool:
            futs = [pool.submit(_grade_one, idx, r) for idx, r in enumerate(eval_rows)]
            for fut in as_completed(futs):
                idx, res = fut.result()
                results_by_idx[idx] = res

        # Preserve exact deterministic row ordering (supports duplicate prompts across different roles/tones)
        ordered = [results_by_idx[idx] for idx in range(len(eval_rows)) if idx in results_by_idx]

        outcomes = [bool(r["passed"]) for r in ordered]
        mean_pct, lo_pct, hi_pct = bootstrap_ci(outcomes)
        g1_pct = round(100.0 * sum(1 for r in ordered if r["gate1_ok"]) / max(len(ordered), 1), 2)
        g2_pct = round(100.0 * sum(1 for r in ordered if r["gate2_ok"]) / max(len(ordered), 1), 2)
        lats = latency_summary([r["latency_ms"] for r in ordered])
        ttft_list = [float(r["ttft_ms"]) for r in ordered if r.get("ttft_ms") is not None and float(r["ttft_ms"]) > 0]
        ttft_stats = latency_summary(ttft_list) if ttft_list else {"avg_ms": 0.0, "p95_ms": 0.0}
        tps_vals = [
            float(r["tokens_per_sec"])
            if (r.get("tokens_per_sec") is not None and float(r["tokens_per_sec"]) > 0)
            else max(1.0, len(str(r.get("reply", "")).strip()) / 4.0) / max(float(r["latency_ms"]) / 1000.0, 0.001)
            for r in ordered
        ]
        avg_tps = round(sum(tps_vals) / max(len(tps_vals), 1), 1)
        p_tok_vals = [int(r.get("prompt_tokens") or 0) for r in ordered if int(r.get("prompt_tokens") or 0) > 0]
        c_tok_vals = [int(r.get("completion_tokens") or 0) for r in ordered if int(r.get("completion_tokens") or 0) > 0]
        avg_p_tok = round(sum(p_tok_vals) / len(p_tok_vals), 1) if p_tok_vals else 0.0
        avg_c_tok = round(sum(c_tok_vals) / len(c_tok_vals), 1) if c_tok_vals else 0.0

        cat_map: dict[str, list[bool]] = defaultdict(list)
        err_counter: Counter[str] = Counter()
        fails: list[dict[str, Any]] = []
        judge_err_count = 0
        for r in ordered:
            cat_map[r["category"]].append(bool(r["passed"]))
            if not r["passed"]:
                for e in r["errors"]:
                    err_k = e.split(":")[0]
                    err_counter[err_k] += 1
                    if err_k == "judge_error":
                        judge_err_count += 1
                fails.append(r)

        if ordered and judge_err_count > (len(ordered) * 0.5):
            self.progress(
                f"[WARN] Gate-2 judge failed on {judge_err_count}/{len(ordered)} eval rows for {served_tag} "
                "(Ollama HTTP 500 / timeout) — pass rate reflects judge outage, not model quality."
            )

        by_cat = {
            k: {
                "passed": sum(v),
                "total": len(v),
                "pass_rate_pct": round(100.0 * sum(v) / max(len(v), 1), 2),
            }
            for k, v in sorted(cat_map.items())
        }
        return EvalOutput(
            pass_rate_pct=mean_pct,
            ci_low_pct=lo_pct,
            ci_high_pct=hi_pct,
            gate1_pct=g1_pct,
            gate2_pct=g2_pct,
            p95_latency_ms=lats["p95_ms"],
            avg_latency_ms=lats["avg_ms"],
            avg_tokens_per_sec=avg_tps,
            avg_prompt_tokens=avg_p_tok,
            avg_completion_tokens=avg_c_tok,
            avg_ttft_ms=ttft_stats["avg_ms"],
            p95_ttft_ms=ttft_stats["p95_ms"],
            peak_vram_gb=peak_vram_gb,
            outcomes=outcomes,
            by_category=by_cat,
            error_breakdown=dict(err_counter.most_common()),
            sample_failures=fails[:15],
            all_rows=ordered,
        )

    def _mine_dpo_pairs(
        self,
        served_tag: str,
        train_rows: list[dict],
        out_path: Path,
        max_prompts: int | None = None,
        inquisitor_probes: list[InquisitorProbe] | None = None,
        loop_idx: int = 1,
        leakage_guard_rows: list[dict] | None = None,
        category_failure_weights: dict[str, float] | None = None,
    ) -> DpoMiningStats:
        limit = self.config.training.dpo_mine_max_prompts if max_prompts is None else max_prompts
        subset = _select_stratified_mining_subset(
            train_rows, limit, loop_idx, category_failure_weights=category_failure_weights
        )
        combined: list[tuple[dict, str]] = [(r, "train_mine") for r in subset]
        probe_list = list(inquisitor_probes or [])
        for probe in probe_list:
            combined.append(
                (
                    {
                        "messages": probe.messages,
                        "meta": {
                            "prompt": probe.prompt,
                            "category": probe.category,
                            "target_error": probe.target_error,
                            "source": "inquisitor",
                        },
                    },
                    "inquisitor",
                )
            )

        if not combined:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text("", encoding="utf-8")
            return DpoMiningStats(inquisitor_probes=len(probe_list))

        # Phase 1: Generate all student replies while student stays hot in VRAM
        def _gen_one(idx: int, row: dict) -> tuple[int, str]:
            reply, _ = self.backend.generate_reply(served_tag, row["messages"][:-1])
            return idx, reply

        replies_by_idx: dict[int, str] = {}
        with ThreadPoolExecutor(max_workers=self.config.effective_judge_workers()) as pool:
            futs = [pool.submit(_gen_one, idx, r) for idx, (r, _) in enumerate(combined)]
            for fut in as_completed(futs):
                idx, reply = fut.result()
                replies_by_idx[idx] = reply

        if self.config.validation.semantic_judge and hasattr(self.backend, "client") and isinstance(self.backend.client, LLMClient):
            self.backend.client.unload_model(served_tag)
            time.sleep(0.5)

        # Phase 2: Grade all replies (Gate 1 + optional Gate 2 judge) and collect DPO pairs
        def _grade_one(idx: int, row: dict, source: str) -> tuple[int, dict | None, str]:
            msgs = row["messages"]
            prompt_msgs = msgs[:-1]
            chosen = msgs[-1]["content"]
            meta = dict(row.get("meta") or {})
            meta["source"] = source
            sys_p = msgs[0]["content"] if (msgs and msgs[0].get("role") == "system") else None
            history = _extract_sample_history(msgs)
            sample = TaskSample(
                prompt=meta.get("prompt", msgs[-2]["content"]),
                answer=chosen,
                category=meta.get("category", "general"),
                history=history,
                metadata=meta,
                system_prompt=sys_p,
            )
            reply = replies_by_idx[idx]
            verdict = evaluate_two_gate(
                self.task,
                sample,
                reply,
                judge_fn=self.judge_fn if self.config.validation.semantic_judge else None,
                use_semantic_judge=self.config.validation.semantic_judge,
            )
            rejected = None
            if not verdict.passed and reply.strip() and reply.strip() != chosen.strip():
                rejected = reply.strip()
            elif self.config.training.dpo_allow_synthetic_negatives:
                syn = self.task.build_synthetic_negative(chosen, sample)
                if syn and syn.strip() != chosen.strip():
                    rejected = syn.strip()
            if not rejected:
                return idx, None, source
            return (
                idx,
                {
                    "prompt": prompt_msgs,
                    "chosen": [{"role": "assistant", "content": chosen}],
                    "rejected": [{"role": "assistant", "content": rejected}],
                    "meta": meta,
                },
                source,
            )

        graded_by_idx: dict[int, tuple[dict | None, str]] = {}
        with ThreadPoolExecutor(max_workers=self.config.effective_judge_workers()) as pool:
            futs = [pool.submit(_grade_one, idx, r, src) for idx, (r, src) in enumerate(combined)]
            for fut in as_completed(futs):
                idx, pair, src = fut.result()
                graded_by_idx[idx] = (pair, src)

        pairs: list[dict] = []
        mined_cnt = 0
        inq_cnt = 0
        for i in range(len(combined)):
            pair, src = graded_by_idx.get(i, (None, ""))
            if pair is not None:
                pairs.append(pair)
                if src == "inquisitor":
                    inq_cnt += 1
                else:
                    mined_cnt += 1

        extra_cnt = 0
        extra_path = self.config.training.extra_dpo_path
        if extra_path:
            ep = expand_path(extra_path)
            if ep.exists():
                extra_rows = [json.loads(line) for line in ep.read_text(encoding="utf-8").splitlines() if line.strip()]
                if leakage_guard_rows:
                    guard_prompts = [str(r.get("prompt") or "") for r in leakage_guard_rows if r.get("prompt")]
                    guard = LeakageGuard(guard_prompts)
                    extra_rows, dropped_extra = guard.filter_clean_records(extra_rows, _extract_pair_user_prompt)
                    if dropped_extra > 0:
                        self.progress(
                            f"[LeakageGuard] Dropped {dropped_extra} overlapping row(s) from extra_dpo_path ({ep.name})."
                        )
                for _ in range(max(1, self.config.training.extra_dpo_repeat)):
                    pairs.extend(extra_rows)
                    extra_cnt += len(extra_rows)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            for p in pairs:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        return DpoMiningStats(
            total_pairs=len(pairs),
            mined_pairs=mined_cnt,
            inquisitor_probes=len(probe_list),
            inquisitor_pairs=inq_cnt,
            extra_pairs=extra_cnt,
        )

    def _build_fair_base_eval_rows(self, eval_rows: list[dict]) -> list[dict]:
        """Use full system prompt for untuned Loop -1 base eval whenever available (no compact strawman)."""
        fair_rows: list[dict] = []
        has_compact_cfg = bool(
            self.config.student_system_prompt
            and self.config.student_system_prompt.strip() != self.config.system_prompt.strip()
        )
        for row in eval_rows:
            meta = dict(row.get("metadata") or {})
            full_sys = str(meta.get("full_system_prompt") or meta.get("teacher_system_prompt") or "").strip()
            if full_sys:
                new_msgs = [dict(m) for m in (row.get("student_messages") or [])]
                if new_msgs and new_msgs[0].get("role") == "system":
                    new_msgs[0]["content"] = full_sys
                else:
                    new_msgs.insert(0, {"role": "system", "content": full_sys})
                fair_rows.append({**row, "student_messages": new_msgs})
            elif has_compact_cfg:
                sample = TaskSample(
                    prompt=str(row.get("prompt") or ""),
                    answer=row.get("answer"),
                    category=str(row.get("category") or "general"),
                    history=list(row.get("history") or []),
                    metadata=meta,
                    system_prompt=self.config.system_prompt,
                )
                fair_rows.append({**row, "student_messages": self.task.build_teacher_messages(sample)})
            else:
                fair_rows.append(row)
        return fair_rows

    def _evaluate_student_candidate(
        self,
        spec: ModelSpec,
        bundle: DatasetBundle,
        train_rows: list[dict],
        eval_rows: list[dict],
        history: list[LoopRecord],
        completed_map: dict[tuple[str, int], LoopRecord] | None = None,
        resume: bool = False,
        has_larger_candidate: bool = True,
        leakage_guard_rows: list[dict] | None = None,
    ) -> tuple[bool, LoopRecord | None, str]:
        """Run SFT + iterative DPO loops for one student model. Returns (met_sla, best_record, best_tag)."""
        targets = self.config.targets
        completed = completed_map or {}
        guard_rows = leakage_guard_rows if leakage_guard_rows is not None else eval_rows

        # Reuse cached records if resuming an interrupted run
        prior_for_model = sorted(
            [rec for (mk, _), rec in completed.items() if mk == spec.key],
            key=lambda r: r.loop,
        )
        prior_base = [r for r in prior_for_model if r.loop == -1 or r.loop_type == "base_zero_shot"]
        prior_train = [r for r in prior_for_model if r.loop >= 0 and r.loop_type != "base_zero_shot"]

        if any(r.decision == "SLA_MET_ZERO_SHOT" for r in prior_base):
            base_win = next(r for r in prior_base if r.decision == "SLA_MET_ZERO_SHOT")
            self.progress(f"[RESUME] {spec.key} already met SLA zero-shot ({base_win.pass_rate_pct}%).")
            return True, base_win, spec.ollama_tag

        if prior_train:
            best_prev = _select_best_prior_train(prior_train, targets)
            last_prev = prior_train[-1]
            if last_prev.decision == "SLA_MET":
                tag = f"{self.config.name}-{spec.key}-l{best_prev.loop}".lower().replace("_", "-")
                if hasattr(self.backend, "ensure_tag"):
                    self.backend.ensure_tag(tag, self.run_dir / "models" / spec.key / f"loop_{best_prev.loop}" / "gguf")
                self.progress(f"[RESUME] {spec.key} already met SLA at loop {best_prev.loop} ({best_prev.pass_rate_pct}%).")
                return True, best_prev, tag
            if last_prev.decision in {"early_escalate_too_far", "marginal_stop", "max_loops_reached"} or last_prev.decision.startswith("pruned:"):
                tag = f"{self.config.name}-{spec.key}-l{best_prev.loop}".lower().replace("_", "-")
                if not last_prev.decision.startswith("pruned:") and hasattr(self.backend, "ensure_tag"):
                    self.backend.ensure_tag(tag, self.run_dir / "models" / spec.key / f"loop_{best_prev.loop}" / "gguf")
                self.progress(f"[RESUME] Skipping completed {spec.key} (decision={last_prev.decision}).")
                return False, best_prev, tag

        model_root = self.run_dir / "models" / spec.key
        best_rec: LoopRecord | None = None
        best_tag = ""
        best_outcomes: list[bool] | None = None
        best_adapter: Path | None = None
        current_adapter: Path | None = None
        no_improve_streak = 0
        start_loop = 0

        # Optional Loop -1: Zero-shot untuned base model evaluation (proves distillation lift or exits early)
        if targets.eval_zero_shot_base and not prior_base and not prior_train:
            base_ready = True
            if hasattr(self.backend, "ensure_base_model"):
                base_ready = bool(self.backend.ensure_base_model(spec))
            if base_ready:
                self.progress(f"[{spec.key} | Base (0-shot)] Evaluating untuned '{spec.ollama_tag}' baseline...")
                try:
                    fair_base_rows = self._build_fair_base_eval_rows(eval_rows)
                    ev_base = self._evaluate_served_model(spec.ollama_tag, fair_base_rows)
                    base_dir = model_root / "loop_-1"
                    base_dir.mkdir(parents=True, exist_ok=True)
                    with (base_dir / "eval_outputs.jsonl").open("w", encoding="utf-8") as bef:
                        for er in ev_base.all_rows:
                            bef.write(
                                json.dumps(
                                    {"model_key": spec.key, "loop": -1, "loop_type": "base_zero_shot", **er},
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                    b_acc = ev_base.pass_rate_pct >= targets.min_accuracy_pct
                    b_tps = (targets.min_tokens_per_sec is None) or (ev_base.avg_tokens_per_sec >= targets.min_tokens_per_sec)
                    b_lat = (targets.max_p95_latency_ms is None) or (ev_base.p95_latency_ms <= targets.max_p95_latency_ms)
                    b_wt = (targets.max_weights_gb is None) or (spec.est_q4_size_gb <= targets.max_weights_gb)
                    b_met = b_acc and b_tps and b_lat and b_wt
                    base_rec = LoopRecord(
                        model_key=spec.key,
                        params_b=spec.params_b,
                        quant=self.config.training.quants[0],
                        loop=-1,
                        pass_rate_pct=ev_base.pass_rate_pct,
                        ci_low_pct=ev_base.ci_low_pct,
                        ci_high_pct=ev_base.ci_high_pct,
                        gate1_pct=ev_base.gate1_pct,
                        gate2_pct=ev_base.gate2_pct,
                        p95_latency_ms=ev_base.p95_latency_ms,
                        avg_latency_ms=ev_base.avg_latency_ms,
                        avg_tokens_per_sec=ev_base.avg_tokens_per_sec,
                        weights_gb=spec.est_q4_size_gb,
                        decision="SLA_MET_ZERO_SHOT" if b_met else "base_baseline",
                        loop_type="base_zero_shot",
                        by_category=ev_base.by_category,
                        error_breakdown=ev_base.error_breakdown,
                        sample_failures=ev_base.sample_failures,
                        avg_prompt_tokens=ev_base.avg_prompt_tokens,
                        avg_completion_tokens=ev_base.avg_completion_tokens,
                        avg_ttft_ms=ev_base.avg_ttft_ms,
                        p95_ttft_ms=ev_base.p95_ttft_ms,
                        peak_vram_gb=ev_base.peak_vram_gb,
                        total_params_b=spec.total_params_b,
                    )
                    history.append(base_rec)
                    self._persist_reports(bundle, history, base_rec if b_met else None, base_rec)
                    self.progress(
                        f"[{spec.key} | Base (0-shot)] Pass={ev_base.pass_rate_pct}% "
                        f"[{ev_base.ci_low_pct}-{ev_base.ci_high_pct}%] | Speed={ev_base.avg_tokens_per_sec} tok/s "
                        f"-> {base_rec.decision}"
                    )
                    if b_met:
                        return True, base_rec, spec.ollama_tag
                    best_rec = base_rec
                    best_outcomes = list(ev_base.outcomes)
                except Exception as exc:
                    self.progress(f"[{spec.key} | Base (0-shot)] Skipping base baseline eval ({exc}).")
            else:
                self.progress(f"[{spec.key} | Base (0-shot)] Could not pull '{spec.ollama_tag}'; skipping base baseline.")

        feasible, pre_p95, pre_reason = self.backend.preflight_check(spec, eval_rows)
        if not feasible:
            rec = LoopRecord(
                model_key=spec.key,
                params_b=spec.params_b,
                quant=self.config.training.quants[0],
                loop=0,
                pass_rate_pct=0.0,
                ci_low_pct=0.0,
                ci_high_pct=0.0,
                gate1_pct=0.0,
                gate2_pct=0.0,
                p95_latency_ms=pre_p95,
                avg_latency_ms=pre_p95,
                weights_gb=spec.est_q4_size_gb,
                decision=f"pruned:{pre_reason}",
                loop_type="pruned",
            )
            history.append(rec)
            self._persist_reports(bundle, history, None, None)
            self.progress(f"[PRUNED] {spec.key} ({spec.params_b}B): {pre_reason}")
            return False, None, ""

        if prior_train:
            last_prev = prior_train[-1]
            best_prev = _select_best_prior_train(prior_train, targets)
            cand_adapter = model_root / f"loop_{last_prev.loop}" / ("sft" if last_prev.loop == 0 else "dpo") / "final"
            best_cand_adapter = model_root / f"loop_{best_prev.loop}" / ("sft" if best_prev.loop == 0 else "dpo") / "final"
            if best_cand_adapter.exists() or cand_adapter.exists():
                start_loop = last_prev.loop + 1
                current_adapter = cand_adapter if cand_adapter.exists() else best_cand_adapter
                best_adapter = best_cand_adapter if best_cand_adapter.exists() else current_adapter
                best_rec = best_prev
                best_eval_path = model_root / f"loop_{best_prev.loop}" / "eval_outputs.jsonl"
                if best_eval_path.exists():
                    best_outcomes = [
                        bool(json.loads(ln).get("passed", False))
                        for ln in best_eval_path.read_text(encoding="utf-8").splitlines()
                        if ln.strip()
                    ]
                best_tag = f"{self.config.name}-{spec.key}-l{best_prev.loop}".lower().replace("_", "-")
                for prev_r in reversed(prior_train):
                    if prev_r.decision == "marginal_continue":
                        no_improve_streak += 1
                    else:
                        break
                if best_tag and hasattr(self.backend, "ensure_tag"):
                    self.backend.ensure_tag(best_tag, model_root / f"loop_{best_prev.loop}" / "gguf")
                self.progress(f"[RESUME] Continuing {spec.key} from loop {start_loop} (prior best={best_prev.pass_rate_pct}%).")

        for loop_idx in range(start_loop, targets.max_loops_per_model):
            loop_dir = model_root / f"loop_{loop_idx}"
            tag = f"{self.config.name}-{spec.key}-l{loop_idx}".lower().replace("_", "-")
            dpo_stats = DpoMiningStats()
            loop_type = "sft"
            if loop_idx == 0:
                saved_sft = loop_dir / "sft" / "final"
                if resume and (saved_sft / "adapter_config.json").exists():
                    self.progress(f"[RESUME] [{spec.key} | Loop 0] Reusing existing SFT adapter -> {saved_sft}")
                    current_adapter = saved_sft
                else:
                    self._free_ollama_vram(extra_tag=best_tag or None)
                    self.progress(f"[{spec.key} | Loop 0] Running QLoRA SFT...")
                    current_adapter = self.backend.train_sft(spec, bundle.train_path, loop_dir / "sft")
            else:
                base_adapter = best_adapter or current_adapter
                assert base_adapter is not None
                saved_dpo = loop_dir / "dpo" / "final"
                dpo_path = loop_dir / "dpo_pairs.jsonl"
                inq_path = loop_dir / "inquisitor_probes.jsonl"
                if resume and (saved_dpo / "adapter_config.json").exists():
                    self.progress(f"[RESUME] [{spec.key} | Loop {loop_idx}] Reusing existing DPO adapter -> {saved_dpo}")
                    current_adapter = saved_dpo
                    inq_cnt = (
                        sum(1 for ln in inq_path.read_text(encoding="utf-8").splitlines() if ln.strip())
                        if inq_path.exists()
                        else 0
                    )
                    dpo_cnt = 0
                    mined_cnt = 0
                    inq_pair_cnt = 0
                    if dpo_path.exists():
                        for ln in dpo_path.read_text(encoding="utf-8").splitlines():
                            if not ln.strip():
                                continue
                            dpo_cnt += 1
                            try:
                                src = str((json.loads(ln).get("meta") or {}).get("source") or "")
                            except json.JSONDecodeError:
                                src = ""
                            if src == "inquisitor":
                                inq_pair_cnt += 1
                            elif src == "train_mine":
                                mined_cnt += 1
                    extra_cnt = max(0, dpo_cnt - inq_pair_cnt - mined_cnt)
                    dpo_stats = DpoMiningStats(
                        total_pairs=dpo_cnt,
                        mined_pairs=mined_cnt,
                        inquisitor_probes=inq_cnt,
                        inquisitor_pairs=inq_pair_cnt,
                        extra_pairs=extra_cnt,
                    )
                    loop_type = "dpo+inquisitor" if (inq_cnt > 0 or inq_pair_cnt > 0) else "dpo"
                else:
                    inq_probes: list[InquisitorProbe] = []
                    if (
                        self.config.training.inquisitor_enabled
                        and self.config.training.inquisitor_probes_per_loop > 0
                        and best_rec is not None
                        and (best_rec.error_breakdown or best_rec.sample_failures)
                    ):
                        self._free_ollama_vram(extra_tag=best_tag or None)
                        self.progress(
                            f"[{spec.key} | Loop {loop_idx}] Inquisitor synthesizing up to "
                            f"{self.config.training.inquisitor_probes_per_loop} adversarial probes..."
                        )
                        inq_probes = generate_inquisitor_probes(
                            task=self.task,
                            teacher_fn=self.teacher_fn,
                            error_breakdown=best_rec.error_breakdown,
                            sample_failures=best_rec.sample_failures,
                            train_rows=train_rows,
                            eval_rows=guard_rows,
                            num_probes=self.config.training.inquisitor_probes_per_loop,
                            workers=self.config.effective_judge_workers(),
                            seed=self.config.training.seed + loop_idx,
                            judge_fn=(
                                self.judge_fn
                                if (
                                    self.config.validation.semantic_judge
                                    and self.config.training.inquisitor_verify_with_judge
                                )
                                else None
                            ),
                            verify_with_judge=bool(
                                self.config.validation.semantic_judge
                                and self.config.training.inquisitor_verify_with_judge
                            ),
                        )
                        if inq_probes:
                            loop_dir.mkdir(parents=True, exist_ok=True)
                            with inq_path.open("w", encoding="utf-8") as ipf:
                                for pr in inq_probes:
                                    ipf.write(json.dumps(asdict(pr), ensure_ascii=False) + "\n")
                        # Evict both teacher and judge (e.g. large cross-family judge) before DPO mining
                        self._free_ollama_vram(extra_tag=best_tag or None)

                    cat_weights = None
                    if best_rec is not None and best_rec.by_category:
                        cat_weights = {
                            cat: max(0.10, 1.0 - float(d.get("pass_rate_pct", 100.0)) / 100.0)
                            for cat, d in best_rec.by_category.items()
                        }
                    dpo_stats = self._mine_dpo_pairs(
                        best_tag,
                        train_rows,
                        dpo_path,
                        inquisitor_probes=inq_probes,
                        loop_idx=loop_idx,
                        leakage_guard_rows=guard_rows,
                        category_failure_weights=cat_weights,
                    )
                    loop_type = "dpo+inquisitor" if dpo_stats.inquisitor_probes > 0 else "dpo"
                    if dpo_stats.total_pairs == 0:
                        self.progress(f"[{spec.key} | Loop {loop_idx}] No DPO failure pairs mined; stopping loops.")
                        break
                    self._free_ollama_vram(extra_tag=best_tag or None)
                    self.progress(
                        f"[{spec.key} | Loop {loop_idx}] Running DPO ({loop_type}) on {dpo_stats.total_pairs} pairs "
                        f"(mined={dpo_stats.mined_pairs}, inquisitor={dpo_stats.inquisitor_pairs}/{dpo_stats.inquisitor_probes} probes)..."
                    )
                    current_adapter = self.backend.train_dpo(spec, dpo_path, base_adapter, loop_dir / "dpo")

            self._free_ollama_vram(extra_tag=best_tag or None)
            if hasattr(self.backend, "_last_export_warnings"):
                self.backend._last_export_warnings = []
            if isinstance(self.backend, LocalQLoRABackend):
                served_tag, weights_gb = self.backend.export_student(
                    spec, current_adapter, loop_dir / "gguf", tag, calib_path=bundle.train_path
                )
            else:
                served_tag, weights_gb = self.backend.export_student(spec, current_adapter, loop_dir / "gguf", tag)
            export_warnings = list(getattr(self.backend, "_last_export_warnings", []) or [])
            ev = self._evaluate_served_model(served_tag, eval_rows)

            # Archive per-loop outputs so any (model, loop) checkpoint can be inspected later
            loop_dir.mkdir(parents=True, exist_ok=True)
            loop_eval_path = loop_dir / "eval_outputs.jsonl"
            with loop_eval_path.open("w", encoding="utf-8") as lef:
                for er in ev.all_rows:
                    lef.write(
                        json.dumps(
                            {
                                "model_key": spec.key,
                                "loop": loop_idx,
                                "loop_type": loop_type,
                                **er,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

            delta_pct = round(ev.pass_rate_pct - best_rec.pass_rate_pct, 2) if best_rec else 0.0
            mc = mcnemar_test(best_outcomes, ev.outcomes) if best_outcomes else None

            meets_acc = ev.pass_rate_pct >= targets.min_accuracy_pct
            meets_tps = (targets.min_tokens_per_sec is None) or (ev.avg_tokens_per_sec >= targets.min_tokens_per_sec)
            meets_lat = (targets.max_p95_latency_ms is None) or (ev.p95_latency_ms <= targets.max_p95_latency_ms)
            meets_ttft = (
                (targets.max_p95_ttft_ms is None)
                or (ev.p95_ttft_ms <= 0)
                or (ev.p95_ttft_ms <= targets.max_p95_ttft_ms)
            )
            meets_size = (targets.max_weights_gb is None) or (weights_gb <= targets.max_weights_gb)
            meets_vram = (
                (targets.max_vram_gb is None)
                or (ev.peak_vram_gb <= 0)
                or (ev.peak_vram_gb <= targets.max_vram_gb)
            )

            if meets_acc and meets_tps and meets_lat and meets_ttft and meets_size and meets_vram:
                decision = "SLA_MET"
            elif has_larger_candidate and loop_idx == 0 and ev.pass_rate_pct < (targets.min_accuracy_pct - targets.early_escalate_gap_pct):
                decision = "early_escalate_too_far"
            elif best_rec and best_rec.loop >= 0 and delta_pct < targets.min_marginal_gain_pct:
                no_improve_streak += 1
                if no_improve_streak >= targets.patience:
                    decision = "marginal_stop"
                elif loop_idx + 1 >= targets.max_loops_per_model:
                    decision = "max_loops_reached"
                else:
                    decision = "marginal_continue"
            else:
                no_improve_streak = 0
                decision = "continue" if loop_idx + 1 < targets.max_loops_per_model else "max_loops_reached"

            rec = LoopRecord(
                model_key=spec.key,
                params_b=spec.params_b,
                quant=self.config.training.quants[0],
                loop=loop_idx,
                pass_rate_pct=ev.pass_rate_pct,
                ci_low_pct=ev.ci_low_pct,
                ci_high_pct=ev.ci_high_pct,
                gate1_pct=ev.gate1_pct,
                gate2_pct=ev.gate2_pct,
                p95_latency_ms=ev.p95_latency_ms,
                avg_latency_ms=ev.avg_latency_ms,
                avg_tokens_per_sec=ev.avg_tokens_per_sec,
                weights_gb=weights_gb,
                decision=decision,
                loop_type=loop_type,
                dpo_pairs=dpo_stats.total_pairs,
                inquisitor_probes=dpo_stats.inquisitor_probes,
                inquisitor_pairs=dpo_stats.inquisitor_pairs,
                delta_pct=delta_pct,
                mcnemar=mc,
                by_category=ev.by_category,
                error_breakdown=ev.error_breakdown,
                sample_failures=ev.sample_failures,
                artifact_dir=str(loop_dir / "gguf"),
                avg_prompt_tokens=ev.avg_prompt_tokens,
                avg_completion_tokens=ev.avg_completion_tokens,
                avg_ttft_ms=ev.avg_ttft_ms,
                p95_ttft_ms=ev.p95_ttft_ms,
                peak_vram_gb=ev.peak_vram_gb,
                total_params_b=spec.total_params_b,
                export_warnings=export_warnings,
            )
            history.append(rec)
            if best_rec is None or best_rec.loop < 0 or decision == "SLA_MET" or loop_idx == 0:
                promote = True
            else:
                gain_ok = delta_pct >= targets.min_marginal_gain_pct
                sig_ok = (not targets.require_significant_promotion) or bool(mc and mc.get("significant_05"))
                promote = bool(gain_ok and sig_ok)

            loop_best = rec if promote else best_rec
            self._persist_reports(bundle, history, rec if decision == "SLA_MET" else None, loop_best)
            self.progress(
                f"[{spec.key} | Loop {loop_idx} ({loop_type})] Pass={ev.pass_rate_pct}% [{ev.ci_low_pct}-{ev.ci_high_pct}%] "
                f"| Speed={ev.avg_tokens_per_sec} tok/s | P95={ev.p95_latency_ms}ms | Size={weights_gb}GB -> {decision}"
            )

            if promote:
                prev_best_tag = best_tag
                best_rec = rec
                best_tag = served_tag
                best_outcomes = ev.outcomes
                best_adapter = current_adapter
                if prev_best_tag and prev_best_tag != served_tag and hasattr(self.backend, "cleanup_tag"):
                    self.backend.cleanup_tag(prev_best_tag)
            elif served_tag != best_tag and hasattr(self.backend, "cleanup_tag"):
                self.backend.cleanup_tag(served_tag)

            if promote and (ev.pass_rate_pct > self._overall_best_pass_rate or decision == "SLA_MET"):
                self._overall_best_pass_rate = ev.pass_rate_pct
                shutil.copyfile(loop_eval_path, self.run_dir / "eval_outputs.jsonl")

            if decision == "SLA_MET":
                return True, best_rec, best_tag
            if decision in {"early_escalate_too_far", "marginal_stop"}:
                break

        return False, best_rec, best_tag

    @staticmethod
    def _build_loop_summary(history: list[LoopRecord]) -> dict[str, Any]:
        non_pruned = [
            h
            for h in history
            if not h.decision.startswith("pruned:")
            and h.loop_type not in ("pruned", "base_zero_shot")
            and h.loop >= 0
        ]
        sft_loops = sum(1 for h in non_pruned if h.loop == 0)
        dpo_inq_loops = sum(1 for h in non_pruned if h.loop >= 1)
        total_inq_probes = sum(h.inquisitor_probes for h in non_pruned)
        total_inq_pairs = sum(h.inquisitor_pairs for h in non_pruned)

        per_model_map: dict[str, dict[str, Any]] = {}
        for h in history:
            entry = per_model_map.setdefault(
                h.model_key,
                {
                    "model_key": h.model_key,
                    "sft_loops": 0,
                    "dpo_loops": 0,
                    "inquisitor_loops": 0,
                    "inquisitor_probes": 0,
                    "inquisitor_pairs": 0,
                    "best_pass_rate_pct": 0.0,
                    "final_decision": h.decision,
                },
            )
            is_pruned = h.decision.startswith("pruned:") or h.loop_type == "pruned"
            is_base = h.loop_type == "base_zero_shot" or h.loop < 0
            if not is_pruned and not is_base:
                if h.loop == 0:
                    entry["sft_loops"] += 1
                else:
                    entry["dpo_loops"] += 1
                    if h.loop_type == "dpo+inquisitor" or h.inquisitor_probes > 0:
                        entry["inquisitor_loops"] += 1
                entry["inquisitor_probes"] += h.inquisitor_probes
                entry["inquisitor_pairs"] += h.inquisitor_pairs
                if h.pass_rate_pct > entry["best_pass_rate_pct"]:
                    entry["best_pass_rate_pct"] = h.pass_rate_pct
            entry["final_decision"] = h.decision

        return {
            "total_loops": len(non_pruned),
            "sft_generator_loops": sft_loops,
            "dpo_inquisitor_loops": dpo_inq_loops,
            "total_inquisitor_probes": total_inq_probes,
            "total_inquisitor_pairs": total_inq_pairs,
            "per_model": list(per_model_map.values()),
        }

    def _persist_reports(
        self,
        bundle: DatasetBundle,
        history: list[LoopRecord],
        winner: LoopRecord | None,
        selected: LoopRecord | None,
        router_metrics: dict[str, Any] | None = None,
        locked_test_record: LoopRecord | None = None,
        locked_test_loop0_record: LoopRecord | None = None,
        locked_test_l0_vs_best: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        summary: dict[str, Any] = {
            "name": self.config.name,
            "teacher": self.config.teacher.model,
            "search_strategy": self.config.targets.search_strategy,
            "targets": self.config.targets.model_dump(mode="json"),
            "dataset_sha256": bundle.dataset_sha256,
            "train_count": bundle.train_count,
            "val_count": bundle.val_count,
            "eval_count": bundle.eval_count,
            "has_locked_test": bundle.has_locked_test,
            "leakage": asdict(bundle.leakage),
            "winner_model": winner.model_key if winner else None,
            "winner_loop": winner.loop if winner else None,
            "loop_summary": self._build_loop_summary(history),
            "best_record": asdict(selected) if selected else None,
            "locked_test_record": asdict(locked_test_record) if locked_test_record else None,
            "locked_test_loop0_record": asdict(locked_test_loop0_record) if locked_test_loop0_record else None,
            "locked_test_l0_vs_best": locked_test_l0_vs_best,
            "history": [asdict(h) for h in history],
            "router_metrics": router_metrics,
        }
        (self.run_dir / "run_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (self.run_dir / "LEADERBOARD.md").write_text(render_leaderboard_md(summary), encoding="utf-8")
        (self.run_dir / "REPORT.md").write_text(render_research_report_md(summary), encoding="utf-8")
        return summary

    def _close_clients(self) -> None:
        if self._teacher_client:
            self._teacher_client.close()
        if self._judge_client:
            self._judge_client.close()
        if isinstance(self.backend, LocalQLoRABackend):
            self.backend.client.close()

    def run(self, resume: bool = False) -> dict[str, Any]:
        """Execute full constraint-driven sizing pipeline and write verifiable reports."""
        try:
            return self._run_pipeline(resume=resume)
        finally:
            self._close_clients()

    def _is_hardware_infeasible(self, rec: LoopRecord | None) -> bool:
        """Return True if a candidate failed latency, throughput, or weight-size constraints (move smaller)."""
        if rec is None or rec.decision.startswith("pruned:") or rec.loop_type == "pruned":
            return True
        targets = self.config.targets
        if targets.max_p95_latency_ms is not None and rec.p95_latency_ms > targets.max_p95_latency_ms:
            return True
        if targets.max_p95_ttft_ms is not None and rec.p95_ttft_ms > 0 and rec.p95_ttft_ms > targets.max_p95_ttft_ms:
            return True
        if targets.min_tokens_per_sec is not None and rec.avg_tokens_per_sec < targets.min_tokens_per_sec:
            return True
        if targets.max_vram_gb is not None and rec.peak_vram_gb > 0 and rec.peak_vram_gb > targets.max_vram_gb:
            return True
        return bool(targets.max_weights_gb is not None and rec.weights_gb > targets.max_weights_gb)

    def _run_pipeline(self, resume: bool = False) -> dict[str, Any]:
        bundle = build_or_load_dataset(self.config, self.task, teacher_fn=self.teacher_fn, work_dir=self.run_dir)
        train_rows = [json.loads(line) for line in bundle.train_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        eval_rows = [json.loads(line) for line in bundle.eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        val_rows = (
            [json.loads(line) for line in bundle.val_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if (bundle.has_locked_test and bundle.val_path and bundle.val_path.exists())
            else []
        )
        selection_rows = val_rows if (bundle.has_locked_test and val_rows) else eval_rows
        leakage_guard_rows = (val_rows + eval_rows) if (bundle.has_locked_test and val_rows) else eval_rows

        candidates = order_students_by_size(self.config.students, max_params_b=self.config.targets.max_params_b)
        if not candidates:
            raise ValueError("No candidate student models fit within targets.max_params_b.")

        history: list[LoopRecord] = []
        completed_map: dict[tuple[str, int], LoopRecord] = {}
        prev_locked_test_record: LoopRecord | None = None
        prev_locked_test_loop0_record: LoopRecord | None = None
        prev_locked_test_l0_vs_best: dict[str, Any] | None = None
        summary_path = self.run_dir / "run_summary.json"
        if resume and summary_path.exists():
            prev = json.loads(summary_path.read_text(encoding="utf-8"))
            prev_sha = prev.get("dataset_sha256")
            if prev_sha and prev_sha != bundle.dataset_sha256:
                self.progress(
                    f"[RESUME] Dataset changed (prior sha256={prev_sha}, current={bundle.dataset_sha256}) — "
                    "ignoring stale prior checkpoints and training fresh."
                )
                resume = False
                self._overall_best_pass_rate = -1.0
            else:
                valid_fields = set(LoopRecord.__dataclass_fields__.keys())
                for item in prev.get("history", []):
                    rec = LoopRecord(**{k: v for k, v in item.items() if k in valid_fields})
                    history.append(rec)
                    completed_map[(rec.model_key, rec.loop)] = rec
                if isinstance(prev.get("locked_test_record"), dict):
                    prev_locked_test_record = LoopRecord(
                        **{k: v for k, v in prev["locked_test_record"].items() if k in valid_fields}
                    )
                if isinstance(prev.get("locked_test_loop0_record"), dict):
                    prev_locked_test_loop0_record = LoopRecord(
                        **{k: v for k, v in prev["locked_test_loop0_record"].items() if k in valid_fields}
                    )
                if isinstance(prev.get("locked_test_l0_vs_best"), dict):
                    prev_locked_test_l0_vs_best = dict(prev["locked_test_l0_vs_best"])
                self._overall_best_pass_rate = max((h.pass_rate_pct for h in history), default=-1.0)
                self.progress(f"[RESUME] Loaded {len(history)} prior loop record(s) from {summary_path}")
        else:
            self._overall_best_pass_rate = -1.0

        winner: LoopRecord | None = None
        winner_tag = ""
        overall_best: LoopRecord | None = None
        overall_best_tag = ""

        def _keep_only(cand_tag: str, prev_best_tag: str) -> None:
            if prev_best_tag and prev_best_tag not in {cand_tag, winner_tag, overall_best_tag} and hasattr(self.backend, "cleanup_tag"):
                self.backend.cleanup_tag(prev_best_tag)
            if cand_tag and cand_tag not in {winner_tag, overall_best_tag} and hasattr(self.backend, "cleanup_tag"):
                self.backend.cleanup_tag(cand_tag)

        if self.config.targets.search_strategy == "binary" and len(candidates) > 2:
            lo, hi = 0, len(candidates) - 1
            while lo <= hi:
                mid = (lo + hi) // 2
                met, best_r, best_t = self._evaluate_student_candidate(
                    candidates[mid],
                    bundle,
                    train_rows,
                    selection_rows,
                    history,
                    completed_map=completed_map,
                    resume=resume,
                    has_larger_candidate=(mid < hi),
                    leakage_guard_rows=leakage_guard_rows,
                )
                prev_overall = overall_best_tag
                prev_winner = winner_tag
                if best_r and (overall_best is None or best_r.pass_rate_pct > overall_best.pass_rate_pct):
                    overall_best, overall_best_tag = best_r, best_t
                if met and best_r:
                    winner, winner_tag = best_r, best_t
                    hi = mid - 1
                elif self._is_hardware_infeasible(best_r):
                    # Hardware SLA failed (too slow / too big) — search smaller models, not larger ones
                    hi = mid - 1
                else:
                    lo = mid + 1
                _keep_only(best_t, prev_overall)
                if prev_winner and prev_winner != prev_overall:
                    _keep_only("", prev_winner)
                self._persist_reports(bundle, history, winner, winner or overall_best)
        else:
            for idx, spec in enumerate(candidates):
                met, best_r, best_t = self._evaluate_student_candidate(
                    spec,
                    bundle,
                    train_rows,
                    selection_rows,
                    history,
                    completed_map=completed_map,
                    resume=resume,
                    has_larger_candidate=(idx + 1 < len(candidates)),
                    leakage_guard_rows=leakage_guard_rows,
                )
                prev_overall = overall_best_tag
                if best_r and (overall_best is None or best_r.pass_rate_pct > overall_best.pass_rate_pct):
                    overall_best, overall_best_tag = best_r, best_t
                if met and best_r:
                    winner, winner_tag = best_r, best_t
                    _keep_only(best_t, prev_overall)
                    self._persist_reports(bundle, history, winner, winner)
                    break
                _keep_only(best_t, prev_overall)
                self._persist_reports(bundle, history, winner, overall_best)

        selected = winner or overall_best
        selected_tag = winner_tag or overall_best_tag

        locked_test_record: LoopRecord | None = None
        locked_test_loop0_record: LoopRecord | None = None
        locked_test_l0_vs_best: dict[str, Any] | None = None
        if (
            bundle.has_locked_test
            and val_rows
            and selected
            and selected_tag
            and resume
            and prev_locked_test_record is not None
            and (self.run_dir / "locked_test_eval_outputs.jsonl").exists()
            and prev_locked_test_record.model_key == selected.model_key
            and prev_locked_test_record.loop == selected.loop
        ):
            locked_test_record = prev_locked_test_record
            locked_test_loop0_record = prev_locked_test_loop0_record
            locked_test_l0_vs_best = prev_locked_test_l0_vs_best
            self.progress(
                f"[RESUME] Reusing completed locked-test evaluation for '{selected.model_key}' "
                f"(loop {selected.loop}: {locked_test_record.pass_rate_pct}%)."
            )
        elif bundle.has_locked_test and val_rows and selected and selected_tag:
            selected_gguf = (
                Path(selected.artifact_dir)
                if selected.artifact_dir
                else (self.run_dir / "models" / selected.model_key / f"loop_{selected.loop}" / "gguf")
            )
            if hasattr(self.backend, "ensure_tag"):
                self.backend.ensure_tag(selected_tag, selected_gguf)
            self.progress(
                f"[Locked Test] Evaluating final selected checkpoint '{selected.model_key}' "
                f"(loop {selected.loop}) ONCE on {len(eval_rows)} locked test rows..."
            )
            ev_test = self._evaluate_served_model(selected_tag, eval_rows)
            locked_test_path = self.run_dir / "locked_test_eval_outputs.jsonl"
            with locked_test_path.open("w", encoding="utf-8") as ltf:
                for er in ev_test.all_rows:
                    ltf.write(
                        json.dumps(
                            {
                                "model_key": selected.model_key,
                                "loop": selected.loop,
                                "loop_type": "locked_test",
                                **er,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            locked_test_record = LoopRecord(
                model_key=selected.model_key,
                params_b=selected.params_b,
                quant=selected.quant,
                loop=selected.loop,
                pass_rate_pct=ev_test.pass_rate_pct,
                ci_low_pct=ev_test.ci_low_pct,
                ci_high_pct=ev_test.ci_high_pct,
                gate1_pct=ev_test.gate1_pct,
                gate2_pct=ev_test.gate2_pct,
                p95_latency_ms=ev_test.p95_latency_ms,
                avg_latency_ms=ev_test.avg_latency_ms,
                avg_tokens_per_sec=ev_test.avg_tokens_per_sec,
                weights_gb=selected.weights_gb,
                decision=selected.decision,
                loop_type="locked_test",
                by_category=ev_test.by_category,
                error_breakdown=ev_test.error_breakdown,
                sample_failures=ev_test.sample_failures,
                artifact_dir=selected.artifact_dir,
                avg_prompt_tokens=ev_test.avg_prompt_tokens,
                avg_completion_tokens=ev_test.avg_completion_tokens,
                avg_ttft_ms=ev_test.avg_ttft_ms,
                p95_ttft_ms=ev_test.p95_ttft_ms,
                peak_vram_gb=ev_test.peak_vram_gb,
                total_params_b=selected.total_params_b,
                export_warnings=list(selected.export_warnings),
            )
            self.progress(
                f"[Locked Test] {selected.model_key} L{selected.loop}: "
                f"Pass={ev_test.pass_rate_pct}% [{ev_test.ci_low_pct}-{ev_test.ci_high_pct}%] "
                f"| Gate-1={ev_test.gate1_pct}% | Gate-2={ev_test.gate2_pct}%"
            )

            # Post-hoc read-only Loop 0 SFT locked-test evaluation (strictly AFTER val selection finished)
            if selected.loop > 0:
                l0_hist = next(
                    (
                        h
                        for h in history
                        if h.model_key == selected.model_key and h.loop == 0 and h.loop_type == "sft"
                    ),
                    None,
                )
                l0_gguf = self.run_dir / "models" / selected.model_key / "loop_0" / "gguf"
                l0_tag = f"{self.config.name}-{selected.model_key}-l0".lower().replace("_", "-")
                can_eval_l0 = (l0_gguf / "Modelfile").exists() or (
                    not isinstance(self.backend, LocalQLoRABackend) and l0_hist is not None
                )
                if can_eval_l0:
                    try:
                        if (l0_gguf / "Modelfile").exists() and hasattr(self.backend, "ensure_tag"):
                            self.backend.ensure_tag(l0_tag, l0_gguf)
                        self.progress(
                            f"[Locked Test L0] Post-hoc read-only eval of '{selected.model_key}' "
                            f"Loop 0 SFT on {len(eval_rows)} locked test rows..."
                        )
                        ev_l0_test = self._evaluate_served_model(l0_tag, eval_rows)
                        l0_test_path = self.run_dir / "locked_test_loop0_eval_outputs.jsonl"
                        with l0_test_path.open("w", encoding="utf-8") as l0f:
                            for er in ev_l0_test.all_rows:
                                l0f.write(
                                    json.dumps(
                                        {
                                            "model_key": selected.model_key,
                                            "loop": 0,
                                            "loop_type": "locked_test_loop0",
                                            **er,
                                        },
                                        ensure_ascii=False,
                                    )
                                    + "\n"
                                )
                        locked_test_loop0_record = LoopRecord(
                            model_key=selected.model_key,
                            params_b=selected.params_b,
                            quant=selected.quant,
                            loop=0,
                            pass_rate_pct=ev_l0_test.pass_rate_pct,
                            ci_low_pct=ev_l0_test.ci_low_pct,
                            ci_high_pct=ev_l0_test.ci_high_pct,
                            gate1_pct=ev_l0_test.gate1_pct,
                            gate2_pct=ev_l0_test.gate2_pct,
                            p95_latency_ms=ev_l0_test.p95_latency_ms,
                            avg_latency_ms=ev_l0_test.avg_latency_ms,
                            avg_tokens_per_sec=ev_l0_test.avg_tokens_per_sec,
                            weights_gb=l0_hist.weights_gb if l0_hist else selected.weights_gb,
                            decision="loop0_sft_reference",
                            loop_type="locked_test_loop0",
                            by_category=ev_l0_test.by_category,
                            error_breakdown=ev_l0_test.error_breakdown,
                            sample_failures=ev_l0_test.sample_failures,
                            artifact_dir=l0_hist.artifact_dir if l0_hist else str(l0_gguf),
                            avg_prompt_tokens=ev_l0_test.avg_prompt_tokens,
                            avg_completion_tokens=ev_l0_test.avg_completion_tokens,
                            avg_ttft_ms=ev_l0_test.avg_ttft_ms,
                            p95_ttft_ms=ev_l0_test.p95_ttft_ms,
                            peak_vram_gb=ev_l0_test.peak_vram_gb,
                            total_params_b=selected.total_params_b,
                            export_warnings=list(l0_hist.export_warnings) if l0_hist else [],
                        )
                        mc_l0 = mcnemar_test(ev_l0_test.outcomes, ev_test.outcomes)
                        d_mean, d_lo, d_hi = paired_bootstrap_delta_ci(ev_test.outcomes, ev_l0_test.outcomes)
                        locked_test_l0_vs_best = {
                            "loop0_pass_rate_pct": ev_l0_test.pass_rate_pct,
                            "best_loop": selected.loop,
                            "best_pass_rate_pct": ev_test.pass_rate_pct,
                            "delta_pct": d_mean,
                            "delta_ci_low_pct": d_lo,
                            "delta_ci_high_pct": d_hi,
                            "mcnemar": mc_l0,
                        }
                        self.progress(
                            f"[Locked Test L0 -> L{selected.loop}] "
                            f"{ev_l0_test.pass_rate_pct}% -> {ev_test.pass_rate_pct}% "
                            f"(delta={d_mean:+.2f}%, 95% CI [{d_lo:+.2f}, {d_hi:+.2f}], p={mc_l0['p_value']})"
                        )
                        if hasattr(self.backend, "cleanup_tag"):
                            self.backend.cleanup_tag(l0_tag)
                    except Exception as exc:
                        self.progress(f"[Locked Test L0] Skipped ({exc})")

        router_metrics_dict = None
        if self.config.router.enabled and selected and selected_tag:
            use_val_probes = bool(bundle.has_locked_test and val_rows)
            probe_source = "val_out_of_sample" if use_val_probes else "train_in_sample"
            raw_probe_pool = val_rows if use_val_probes else train_rows
            self.progress(
                f"[Router] Probing {selected.model_key} ({probe_source}) to train optional ONNX INT8 complexity router..."
            )
            probe_rows = raw_probe_pool[: self.config.router.max_probes]
            labels_path = self.run_dir / "router" / "router_labels.jsonl"
            labels_path.parent.mkdir(parents=True, exist_ok=True)
            already_probed: set[tuple[str, str, str]] = set()
            if resume and labels_path.exists():
                for line in labels_path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        obj = json.loads(line)
                        already_probed.add(
                            (
                                str(obj.get("category", "general")),
                                str(obj.get("system_prompt_header", "")),
                                str(obj.get("prompt", "")),
                            )
                        )

            def _extract_probe_fields(row: dict) -> tuple[list[dict[str, str]], str, str, str, str, list[dict[str, str]], dict[str, Any]]:
                if "student_messages" in row:
                    p_msgs = list(row.get("student_messages") or [])
                    meta_d = dict(row.get("metadata") or {})
                    p_txt = str(row.get("prompt") or "")
                    ans_txt = str(row.get("answer") or "")
                    cat_txt = str(row.get("category") or meta_d.get("category") or "general")
                    hist_l = list(row.get("history") or _extract_sample_history(p_msgs))
                else:
                    full_msgs = list(row.get("messages") or [])
                    p_msgs = full_msgs[:-1]
                    meta_d = dict(row.get("meta") or {})
                    p_txt = str(meta_d.get("prompt") or (full_msgs[-2]["content"] if len(full_msgs) >= 2 else ""))
                    ans_txt = str(full_msgs[-1]["content"] if full_msgs else "")
                    cat_txt = str(meta_d.get("category") or "general")
                    hist_l = _extract_sample_history(full_msgs)
                sys_p = p_msgs[0]["content"] if (p_msgs and p_msgs[0].get("role") == "system") else None
                sys_hdr = next((ln.strip() for ln in (sys_p or "").splitlines() if ln.strip()), "")[:120]
                return p_msgs, p_txt, ans_txt, cat_txt, sys_hdr, hist_l, meta_d

            pending_rows: list[dict] = []
            for row in probe_rows:
                _, p_txt, _, cat_txt, sys_hdr, _, _ = _extract_probe_fields(row)
                if (cat_txt, sys_hdr, p_txt) not in already_probed:
                    pending_rows.append(row)

            # Phase 1: Student replies (hot in VRAM)
            probe_replies: list[tuple[dict, str]] = []
            for row in pending_rows:
                p_msgs, *_ = _extract_probe_fields(row)
                reply, _ = self.backend.generate_reply(selected_tag, p_msgs)
                probe_replies.append((row, reply))
            if self.config.validation.semantic_judge and hasattr(self.backend, "client") and isinstance(self.backend.client, LLMClient):
                self.backend.client.unload_model(selected_tag)

            # Phase 2: Grade & write labels, then free Ollama VRAM before PyTorch router training
            mode_open = "a" if (resume and labels_path.exists()) else "w"
            with labels_path.open(mode_open, encoding="utf-8") as f:
                for row, reply in probe_replies:
                    p_msgs, p_txt, ans_txt, cat_txt, sys_header, hist_l, meta_d = _extract_probe_fields(row)
                    sys_p = p_msgs[0]["content"] if (p_msgs and p_msgs[0].get("role") == "system") else None
                    num_turns = max(0, len([m for m in hist_l if m.get("role") in ("user", "assistant")]) // 2)
                    sample = TaskSample(
                        prompt=p_txt,
                        answer=ans_txt or None,
                        category=cat_txt,
                        history=hist_l,
                        metadata=meta_d,
                        system_prompt=sys_p,
                    )
                    verdict = evaluate_two_gate(
                        self.task,
                        sample,
                        reply,
                        judge_fn=self.judge_fn if self.config.validation.semantic_judge else None,
                        use_semantic_judge=self.config.validation.semantic_judge,
                    )
                    f.write(
                        json.dumps(
                            {
                                "category": sample.category,
                                "prompt": sample.prompt,
                                "system_prompt_header": sys_header,
                                "num_history_turns": num_turns,
                                "router_input": format_router_input(
                                    sample.category,
                                    sample.prompt,
                                    system_prompt=sys_p,
                                    num_history_turns=num_turns,
                                ),
                                "label": 1 if verdict.passed else 0,
                                "student_reply": reply,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    f.flush()
            self._free_ollama_vram(extra_tag=selected_tag)
            rm = train_and_export_router(
                labels_jsonl=labels_path,
                out_dir=self.run_dir / "router" / "onnx",
                encoder_name=self.config.router.encoder,
                max_length=self.config.router.max_length,
                target_e2e_quality_pct=self.config.router.target_e2e_quality_pct,
                epochs=self.config.router.epochs,
                seed=self.config.training.seed,
            )
            router_metrics_dict = asdict(rm)
            router_metrics_dict["probe_source"] = probe_source

        return self._persist_reports(
            bundle,
            history,
            winner,
            selected,
            router_metrics=router_metrics_dict,
            locked_test_record=locked_test_record,
            locked_test_loop0_record=locked_test_loop0_record,
            locked_test_l0_vs_best=locked_test_l0_vs_best,
        )
