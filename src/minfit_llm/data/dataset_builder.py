"""Pre-existing dataset ingestion, manifest resolution, and leakage-free train/eval splitting."""
from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from minfit_llm.config import ExperimentConfig, expand_path
from minfit_llm.data.dataset_validator import (
    ANSWER_FIELD_ALIASES,
    PROMPT_FIELD_ALIASES,
    resolve_dataset_input,
)
from minfit_llm.eval.leakage import LeakageGuard, LeakageReport
from minfit_llm.task import TaskSample, TaskSpec, extract_json_payload

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*\n?([\s\S]*?)```", re.IGNORECASE)


def minify_json_blocks_in_text(text: str) -> str:
    """Normalize fenced ```json ... ``` blocks into compact single-line JSON while preserving prose."""
    if not text or "```" not in text:
        return text

    def _repl(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        try:
            parsed = json.loads(inner)
        except Exception:
            return match.group(0)
        compact = json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
        return f"```json\n{compact}\n```"

    return _FENCED_JSON_RE.sub(_repl, text)


def _stratified_train_eval_split(
    samples: list[TaskSample],
    n_eval: int,
    rng: random.Random,
) -> tuple[list[TaskSample], list[TaskSample]]:
    """Split into (eval_samples, train_samples) preserving proportional category coverage."""
    if len(samples) < 2:
        return list(samples), list(samples)
    target_eval = min(max(1, n_eval), len(samples) - 1)
    by_cat: dict[str, list[TaskSample]] = {}
    for s in samples:
        by_cat.setdefault(s.category or "general", []).append(s)

    cats = list(by_cat.keys())
    rng.shuffle(cats)
    for c in cats:
        rng.shuffle(by_cat[c])

    eval_counts: dict[str, int] = {c: 0 for c in cats}
    for c in cats:
        if sum(eval_counts.values()) >= target_eval:
            break
        if len(by_cat[c]) >= 2:
            eval_counts[c] = 1

    remaining_budget = target_eval - sum(eval_counts.values())
    if remaining_budget > 0:
        remainders: list[tuple[float, str]] = []
        for c in cats:
            cap = max(0, len(by_cat[c]) - 1 - eval_counts[c])
            if cap <= 0:
                continue
            ideal_extra = (target_eval * len(by_cat[c]) / len(samples)) - eval_counts[c]
            whole = min(cap, max(0, int(ideal_extra)))
            eval_counts[c] += whole
            remainders.append((ideal_extra - whole, c))
        rem_left = target_eval - sum(eval_counts.values())
        remainders.sort(key=lambda x: x[0], reverse=True)
        for _, c in remainders:
            if rem_left <= 0:
                break
            cap = max(0, len(by_cat[c]) - 1 - eval_counts[c])
            if cap > 0:
                eval_counts[c] += 1
                rem_left -= 1
        while rem_left > 0:
            progressed = False
            for c in cats:
                if rem_left <= 0:
                    break
                if len(by_cat[c]) - 1 - eval_counts[c] > 0:
                    eval_counts[c] += 1
                    rem_left -= 1
                    progressed = True
            if not progressed:
                break

    eval_out: list[TaskSample] = []
    train_out: list[TaskSample] = []
    for c in cats:
        k = eval_counts[c]
        eval_out.extend(by_cat[c][:k])
        train_out.extend(by_cat[c][k:])
    rng.shuffle(eval_out)
    rng.shuffle(train_out)
    return eval_out, train_out


@dataclass
class DatasetBundle:
    train_path: Path
    eval_path: Path
    train_count: int
    eval_count: int
    leakage: LeakageReport
    dataset_sha256: str


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _load_records(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    suf = path.suffix.lower()
    if suf == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if suf == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, list):
            return obj
        raise ValueError(f"Expected JSON array in {path}")
    if suf == ".csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    if suf == ".txt":
        return [{"prompt": line.strip()} for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    raise ValueError(f"Unsupported dataset format '{suf}'. Use .jsonl, .json, .csv, or .txt.")


def _record_to_sample(rec: dict, cfg: ExperimentConfig) -> TaskSample:
    dcfg = cfg.data
    if "messages" in rec and isinstance(rec["messages"], list):
        msgs = rec["messages"]
        sys_msgs = [m for m in msgs if m.get("role") == "system" and str(m.get("content", "")).strip()]
        user_msgs = [m for m in msgs if m.get("role") == "user"]
        asst_msgs = [m for m in msgs if m.get("role") == "assistant"]
        prompt = user_msgs[-1]["content"] if user_msgs else ""
        answer = asst_msgs[-1]["content"] if asst_msgs else None
        non_sys = [m for m in msgs if m.get("role") in {"user", "assistant"}]
        cutoff = len(non_sys) - (2 if answer is not None else 1)
        history = non_sys[: max(0, cutoff)]
        meta = rec.get("meta") or rec.get("metadata") or {}
        return TaskSample(
            prompt=prompt,
            answer=answer,
            category=str(meta.get(dcfg.category_field, rec.get(dcfg.category_field, "general"))),
            history=history,
            metadata=meta,
            system_prompt=str(sys_msgs[0]["content"]).strip() if sys_msgs else None,
        )
    p_val = rec.get(dcfg.prompt_field)
    if p_val is None:
        for alias in PROMPT_FIELD_ALIASES:
            if rec.get(alias) is not None:
                p_val = rec.get(alias)
                break
    a_val = rec.get(dcfg.answer_field)
    if a_val is None:
        for alias in ANSWER_FIELD_ALIASES:
            if rec.get(alias) is not None:
                a_val = rec.get(alias)
                break
    sys_val = str(rec.get("system_prompt") or "").strip() or None
    if not sys_val and isinstance(rec.get("student_messages"), list):
        sys_msgs = [
            m
            for m in rec["student_messages"]
            if isinstance(m, dict) and m.get("role") == "system" and str(m.get("content", "")).strip()
        ]
        if sys_msgs:
            sys_val = str(sys_msgs[0]["content"]).strip()
    if isinstance(rec.get("metadata"), dict):
        meta_out = dict(rec["metadata"])
    else:
        meta_out = {
            k: v
            for k, v in rec.items()
            if k not in {dcfg.prompt_field, dcfg.answer_field, "history", "student_messages", "system_prompt"}
        }
    return TaskSample(
        prompt=str(p_val or "").strip(),
        answer=str(a_val).strip() if a_val is not None else None,
        category=str(rec.get(dcfg.category_field, "general")),
        history=list(rec.get("history") or []),
        metadata=meta_out,
        system_prompt=sys_val,
    )


def _sample_to_sft_row(sample: TaskSample, task: TaskSpec) -> dict:
    assert sample.answer is not None
    msgs = [*task.build_student_messages(sample), {"role": "assistant", "content": sample.answer}]
    return {
        "messages": msgs,
        "meta": {
            "category": sample.category,
            "prompt": sample.prompt,
            **sample.metadata,
        },
    }


def _sample_to_eval_row(sample: TaskSample, task: TaskSpec) -> dict:
    return {
        "prompt": sample.prompt,
        "answer": sample.answer,
        "category": sample.category,
        "history": sample.history,
        "student_messages": task.build_student_messages(sample),
        "metadata": sample.metadata,
    }


def _split_eval_train(
    samples: list[TaskSample],
    n_eval: int,
    stratified: bool,
    rng: random.Random,
) -> tuple[list[TaskSample], list[TaskSample]]:
    if stratified:
        return _stratified_train_eval_split(samples, n_eval, rng)
    shuffled = list(samples)
    rng.shuffle(shuffled)
    if len(shuffled) < 2:
        return list(shuffled), list(shuffled)
    k = min(max(1, n_eval), len(shuffled) - 1)
    return shuffled[:k], shuffled[k:]


def _verify_eval_split_with_teacher(
    eval_samples: list[TaskSample],
    task: TaskSpec,
    teacher_fn: Callable[[list[dict[str, str]]], str],
) -> list[TaskSample]:
    """Optional teacher verification of the frozen eval split to remove noisy labels."""
    if len(eval_samples) <= 1:
        return eval_samples
    verified: list[TaskSample] = []
    for s in eval_samples:
        sys_txt = str(s.metadata.get("teacher_system_prompt") or s.system_prompt or task.config.system_prompt).strip()
        try:
            raw = teacher_fn(
                [
                    {
                        "role": "system",
                        "content": (
                            "Check whether this evaluation (prompt, gold_answer) pair is factually accurate, "
                            "complete, and strictly obeys the System Instructions.\n"
                            'Return ONLY JSON: {"ok": true/false}.'
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"SYSTEM INSTRUCTIONS:\n{sys_txt}\n\nPROMPT:\n{s.prompt}\n\nGOLD ANSWER:\n{s.answer}",
                    },
                ]
            )
            parsed, err = extract_json_payload(raw)
            if not err and isinstance(parsed, dict) and parsed.get("ok") is False:
                continue
        except Exception:
            pass
        verified.append(s)
    return verified or eval_samples[:1]


def build_or_load_dataset(
    config: ExperimentConfig,
    task: TaskSpec,
    teacher_fn: Callable[[list[dict[str, str]]], str] | None = None,
    work_dir: Path | None = None,
) -> DatasetBundle:
    """Load a pre-existing dataset (or autogen-datasets folder) and create leakage-free train/eval splits."""
    out_root = (work_dir or Path(config.output_dir)) / "data"
    out_root.mkdir(parents=True, exist_ok=True)
    train_path = out_root / "sft_train.jsonl"
    eval_path = out_root / "eval_set.jsonl"

    dcfg = config.data
    rng = random.Random(dcfg.seed)

    if train_path.exists() and eval_path.exists():
        tr_lines = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        ev_lines = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        guard = LeakageGuard([e["prompt"] for e in ev_lines])
        leak = guard.audit([t.get("meta", {}).get("prompt", "") for t in tr_lines])
        return DatasetBundle(
            train_path=train_path,
            eval_path=eval_path,
            train_count=len(tr_lines),
            eval_count=len(ev_lines),
            leakage=leak,
            dataset_sha256=_sha256_file(train_path),
        )

    if dcfg.mode not in {"direct_dataset", "prompt_answer_pairs"}:
        raise ValueError(
            f"Mode '{dcfg.mode}' is not a pre-existing dataset mode. "
            "Use autogen-datasets first to generate or augment a dataset, then load its output in minfit-llm."
        )
    if not dcfg.train_path:
        raise ValueError(
            f"Mode '{dcfg.mode}' requires data.train_path. "
            "Need to create or augment a dataset first? Run `autogen-datasets ui`."
        )

    train_src, _ = resolve_dataset_input(expand_path(dcfg.train_path))
    all_samples = [_record_to_sample(r, config) for r in _load_records(train_src)]
    valid_samples: list[TaskSample] = []
    for s in all_samples:
        if not s.prompt or not s.answer:
            continue
        if dcfg.minify_json_blocks:
            s.answer = minify_json_blocks_in_text(s.answer)
        if task.validate_deterministic(s.answer, s).ok:
            valid_samples.append(s)

    if dcfg.eval_path:
        eval_src, _ = resolve_dataset_input(expand_path(dcfg.eval_path))
        ev_all = [_record_to_sample(r, config) for r in _load_records(eval_src)]
        raw_eval = [s for s in ev_all if s.prompt]
        raw_train = valid_samples
    else:
        n_eval = max(1, int(len(valid_samples) * dcfg.eval_split_ratio))
        raw_eval, raw_train = _split_eval_train(valid_samples, n_eval, dcfg.balanced_quotas, rng)

    if dcfg.verify_eval_with_judge and teacher_fn is not None and raw_eval:
        raw_eval = _verify_eval_split_with_teacher(raw_eval, task, teacher_fn)

    guard = LeakageGuard([s.prompt for s in raw_eval])
    clean_train = [s for s in raw_train if not guard.is_overlap(s.prompt)[0]]
    if not clean_train:
        raise ValueError(
            "0 valid training examples remained after filtering & leakage check. "
            "Verify your dataset format and Gate-1 validation settings."
        )
    leak_report = guard.audit([s.prompt for s in clean_train])

    with train_path.open("w", encoding="utf-8") as f:
        for s in clean_train:
            f.write(json.dumps(_sample_to_sft_row(s, task), ensure_ascii=False) + "\n")

    with eval_path.open("w", encoding="utf-8") as f:
        for s in raw_eval:
            f.write(json.dumps(_sample_to_eval_row(s, task), ensure_ascii=False) + "\n")

    return DatasetBundle(
        train_path=train_path,
        eval_path=eval_path,
        train_count=len(clean_train),
        eval_count=len(raw_eval),
        leakage=leak_report,
        dataset_sha256=_sha256_file(train_path),
    )
