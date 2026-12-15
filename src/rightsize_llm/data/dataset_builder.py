"""Four-mode dataset ingestion, synthetic teacher distillation, and leakage-free train/eval splitting."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Callable

from rightsize_llm.config import ExperimentConfig, expand_path
from rightsize_llm.data.dataset_validator import (
    ANSWER_FIELD_ALIASES,
    PROMPT_FIELD_ALIASES,
    generate_domain_knowledge_batch,
    generate_few_shot_batch,
    generate_from_system_prompts_batch,
    load_domain_knowledge,
    load_system_prompts_file,
    parse_messy_file_with_teacher,
)
from rightsize_llm.eval.leakage import LeakageGuard, LeakageReport, _token_set, normalize_text
from rightsize_llm.task import TaskSample, TaskSpec, extract_json_payload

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


def _repair_teacher_answer(
    sample: TaskSample,
    bad_reply: str,
    errors: list[str],
    task: TaskSpec,
    teacher_fn: Callable[[list[dict[str, str]]], str],
) -> str:
    """Run one targeted repair turn with exact Gate-1 validation errors before discarding a row."""
    msgs = task.build_teacher_messages(sample)
    msgs.append({"role": "assistant", "content": bad_reply})
    msgs.append(
        {
            "role": "user",
            "content": (
                f"Your response failed validation ({'; '.join(errors)}). "
                "Fix these issues strictly and output ONLY the corrected response."
            ),
        }
    )
    try:
        return (teacher_fn(msgs) or "").strip()
    except Exception:
        return ""


def _intra_train_fuzzy_dedup(samples: list[TaskSample], threshold: float = 0.85) -> list[TaskSample]:
    """Remove near-duplicate prompts within each (system_prompt, category) bucket."""
    kept: list[TaskSample] = []
    seen_norms: dict[tuple[str, str], set[str]] = {}
    seen_toks: dict[tuple[str, str], list[set[str]]] = {}
    for s in samples:
        bucket = ((s.system_prompt or "")[:120], s.category)
        norm = normalize_text(s.prompt)
        b_norms = seen_norms.setdefault(bucket, set())
        b_toks = seen_toks.setdefault(bucket, [])
        if norm and norm in b_norms:
            continue
        toks = _token_set(s.prompt)
        is_dup = False
        if len(toks) >= 6:
            for prev in b_toks:
                inter = len(toks & prev)
                union = len(toks | prev)
                if union > 0 and (inter / union) >= threshold:
                    is_dup = True
                    break
        if is_dup:
            continue
        if norm:
            b_norms.add(norm)
        if len(toks) >= 6:
            b_toks.append(toks)
        kept.append(s)
    return kept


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
    # First ensure every category with >=2 rows gets at least 1 eval item if budget allows
    for c in cats:
        if sum(eval_counts.values()) >= target_eval:
            break
        if len(by_cat[c]) >= 2:
            eval_counts[c] = 1

    # Allocate remaining budget proportionally across categories while keeping >=1 train item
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
        # Final sweep if rounding left eval slots open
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
        # History is everything before the final (user, assistant) pair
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
    return TaskSample(
        prompt=str(p_val or "").strip(),
        answer=str(a_val).strip() if a_val is not None else None,
        category=str(rec.get(dcfg.category_field, "general")),
        history=list(rec.get("history") or []),
        metadata={k: v for k, v in rec.items() if k not in {dcfg.prompt_field, dcfg.answer_field}},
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


def preview_goal_examples(
    config: ExperimentConfig,
    task: TaskSpec,
    teacher_fn: Callable[[list[dict[str, str]]], str],
    count: int | None = None,
) -> list[TaskSample]:
    """Generate a small batch of synthetic (prompt, answer) examples for user preview & approval."""
    n = count or config.data.num_preview_examples
    sys_msg = (
        "You are an expert dataset designer. Given a developer's task description, generate diverse, "
        "realistic user prompts covering easy, typical, and edge-case inputs.\n"
        f'Return ONLY a JSON array of {n} objects: [{{"prompt": "...", "category": "..."}}].'
    )
    usr_msg = (
        f"TASK DESCRIPTION:\n{config.data.goal_description}\n\n"
        f"SYSTEM PROMPT:\n{config.system_prompt}\n\n"
        f"Generate {n} distinct, realistic user prompts."
    )
    raw = teacher_fn([{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}])
    parsed, err = extract_json_payload(raw)
    prompts: list[tuple[str, str]] = []
    if not err and isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, dict) and item.get("prompt"):
                prompts.append((str(item["prompt"]).strip(), str(item.get("category", "general"))))
    if not prompts:
        prompts = [(f"Example request #{i + 1} for: {config.data.goal_description}", "general") for i in range(n)]

    examples: list[TaskSample] = []
    for p_text, cat in prompts[:n]:
        sample = TaskSample(prompt=p_text, category=cat)
        ans = teacher_fn(task.build_teacher_messages(sample))
        sample.answer = ans.strip()
        examples.append(sample)
    return examples


def _distill_answers(
    samples: list[TaskSample],
    task: TaskSpec,
    teacher_fn: Callable[[list[dict[str, str]]], str],
    workers: int = 4,
    max_attempts: int = 3,
    self_repair_retries: int = 1,
    minify_json: bool = False,
) -> list[TaskSample]:
    def _one(s: TaskSample) -> TaskSample | None:
        if s.answer:
            ans0 = minify_json_blocks_in_text(s.answer) if minify_json else s.answer
            ver = task.validate_deterministic(ans0, s)
            if ver.ok:
                s.answer = ans0
                return s
        msgs = task.build_teacher_messages(s)
        for _ in range(max_attempts):
            try:
                ans = teacher_fn(msgs).strip()
            except Exception:
                continue
            if minify_json and ans:
                ans = minify_json_blocks_in_text(ans)
            v = task.validate_deterministic(ans, s)
            if not v.ok and ans and self_repair_retries > 0:
                for _rep in range(self_repair_retries):
                    ans = _repair_teacher_answer(s, ans, v.errors, task, teacher_fn)
                    if minify_json and ans:
                        ans = minify_json_blocks_in_text(ans)
                    v = task.validate_deterministic(ans, s)
                    if v.ok:
                        break
            if v.ok:
                return TaskSample(
                    prompt=s.prompt,
                    answer=ans,
                    category=s.category,
                    history=s.history,
                    metadata=s.metadata,
                    system_prompt=s.system_prompt,
                )
        return None

    kept: list[TaskSample] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_one, s) for s in samples]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                kept.append(res)
    return kept


def _generate_system_prompts_samples(
    entries: list[dict[str, Any]],
    config: ExperimentConfig,
    task: TaskSpec,
    teacher_fn: Callable[[list[dict[str, str]]], str],
    target_count: int,
    rng: random.Random,
    ref_chunks: list[dict[str, str]],
) -> list[TaskSample]:
    """Generate diverse, balanced, deterministically valid TaskSamples up to `target_count`."""
    dcfg = config.data
    generated: list[TaskSample] = []
    seen_keys: set[tuple[str, str]] = set()
    seen_prompts_by_cat: dict[str, list[str]] = {}

    def _entry_key(e: dict[str, Any]) -> tuple[str, str]:
        return (str(e.get("category") or "general"), str(e.get("student_system_prompt") or e.get("system_prompt") or "")[:120])

    total_weight = sum(max(0.1, float(e.get("weight", 1.0) or 1.0)) for e in entries) or 1.0
    quotas: dict[tuple[str, str], int] = {
        _entry_key(e): max(1, math.ceil(target_count * max(0.1, float(e.get("weight", 1.0) or 1.0)) / total_weight))
        for e in entries
    }
    counts: dict[tuple[str, str], int] = {_entry_key(e): 0 for e in entries}

    round_cap = max(16, min(len(entries) * 2, 64))
    max_rounds = max(6, (target_count // max(1, min(len(entries) * 3, 64)) + 1) * 4)
    zero_streak = 0

    for _ in range(max_rounds):
        if len(generated) >= target_count:
            break
        if dcfg.balanced_quotas:
            pool = [e for e in entries if counts.get(_entry_key(e), 0) < quotas.get(_entry_key(e), 1)]
            if not pool:
                pool = list(entries)
        else:
            pool = list(entries)
        rng.shuffle(pool)
        n_req = min(round_cap, target_count - len(generated))
        raw_pairs = generate_from_system_prompts_batch(
            pool,
            teacher_fn=teacher_fn,
            count=n_req,
            reference_chunks=ref_chunks,
            reference_note=dcfg.reference_knowledge_note,
            workers=max(1, config.workers),
            seen_prompts_by_cat=seen_prompts_by_cat if dcfg.diversity_memory else None,
            reference_categories=dcfg.reference_categories,
            use_idf=dcfg.idf_reference_retrieval,
            multiturn_ratio=dcfg.multiturn_ratio,
            rng=rng,
        )
        added = 0
        for item in raw_pairs:
            sp_eff = item.get("system") or config.system_prompt
            key = (sp_eff[:120], item["prompt"].strip().lower())
            if key in seen_keys:
                continue
            teacher_sys = str(item.get("teacher_system") or "").strip()
            meta = {"teacher_system_prompt": teacher_sys} if (teacher_sys and teacher_sys != sp_eff) else {}
            cat = str(item.get("category") or "general")
            ans = str(item.get("response") or "").strip()
            if dcfg.minify_json_blocks and ans:
                ans = minify_json_blocks_in_text(ans)
            sample = TaskSample(
                prompt=item["prompt"],
                answer=ans,
                category=cat,
                history=list(item.get("history") or []),
                metadata=meta,
                system_prompt=sp_eff,
            )
            if not sample.answer:
                continue
            v = task.validate_deterministic(sample.answer, sample)
            if not v.ok and dcfg.self_repair_retries > 0:
                for _rep in range(dcfg.self_repair_retries):
                    repaired = _repair_teacher_answer(sample, sample.answer, v.errors, task, teacher_fn)
                    if dcfg.minify_json_blocks and repaired:
                        repaired = minify_json_blocks_in_text(repaired)
                    if repaired:
                        sample.answer = repaired
                        v = task.validate_deterministic(sample.answer, sample)
                        if v.ok:
                            break
            if v.ok:
                seen_keys.add(key)
                seen_prompts_by_cat.setdefault(cat, []).append(sample.prompt)
                ek = (cat, sp_eff[:120])
                counts[ek] = counts.get(ek, 0) + 1
                generated.append(sample)
                added += 1
        if added == 0:
            zero_streak += 1
            if zero_streak >= 2:
                break
        else:
            zero_streak = 0
    if dcfg.diversity_memory:
        generated = _intra_train_fuzzy_dedup(generated)
    return generated


def _generate_domain_knowledge_samples(
    chunks: list[dict[str, str]],
    config: ExperimentConfig,
    task: TaskSpec,
    teacher_fn: Callable[[list[dict[str, str]]], str],
    target_count: int,
    rng: random.Random,
    ref_chunks: list[dict[str, str]],
) -> list[TaskSample]:
    """Generate unique, deterministically valid TaskSamples from domain chunks across multiple rounds."""
    dcfg = config.data
    generated: list[TaskSample] = []
    seen_prompts: set[str] = set()
    pool = list(chunks)
    batch_sz = 15
    max_rounds = max(5, (target_count // batch_sz + 1) * 3)
    zero_streak = 0
    for _ in range(max_rounds):
        if len(generated) >= target_count:
            break
        rng.shuffle(pool)
        n_req = min(batch_sz, target_count - len(generated))
        raw_pairs = generate_domain_knowledge_batch(
            pool[: max(3, n_req)],
            instructions=dcfg.goal_description,
            system_prompt=config.system_prompt,
            teacher_fn=teacher_fn,
            count=n_req,
            reference_chunks=ref_chunks,
            reference_note=dcfg.reference_knowledge_note,
        )
        added = 0
        for item in raw_pairs:
            p_key = item["prompt"].strip().lower()
            if p_key in seen_prompts:
                continue
            ans = str(item.get("response") or "").strip()
            if dcfg.minify_json_blocks and ans:
                ans = minify_json_blocks_in_text(ans)
            ex = TaskSample(prompt=item["prompt"], answer=ans, category=item.get("category", "general"))
            if not ex.answer:
                continue
            v = task.validate_deterministic(ex.answer, ex)
            if not v.ok and dcfg.self_repair_retries > 0:
                for _rep in range(dcfg.self_repair_retries):
                    repaired = _repair_teacher_answer(ex, ex.answer, v.errors, task, teacher_fn)
                    if dcfg.minify_json_blocks and repaired:
                        repaired = minify_json_blocks_in_text(repaired)
                    if repaired:
                        ex.answer = repaired
                        v = task.validate_deterministic(ex.answer, ex)
                        if v.ok:
                            break
            if v.ok:
                seen_prompts.add(p_key)
                generated.append(ex)
                added += 1
        if added == 0:
            zero_streak += 1
            if zero_streak >= 2:
                break
        else:
            zero_streak = 0
    if dcfg.diversity_memory:
        generated = _intra_train_fuzzy_dedup(generated)
    return generated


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
    """Optional teacher verification of the frozen eval split to remove noisy synthetic labels."""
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
    """Build or load leakage-free train (`sft_train.jsonl`) and frozen eval (`eval_set.jsonl`)."""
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

    raw_train: list[TaskSample] = []
    raw_eval: list[TaskSample] = []
    ref_chunks = (
        load_domain_knowledge(expand_path(dcfg.reference_knowledge_path)).chunks
        if dcfg.reference_knowledge_path
        else []
    )
    ref_note = dcfg.reference_knowledge_note

    if dcfg.mode == "goal_description":
        if teacher_fn is None:
            raise ValueError("Mode 'goal_description' requires an active teacher endpoint.")
        total_needed = dcfg.num_synthetic_train + dcfg.num_synthetic_eval
        batch_sz = 20
        max_rounds = max(5, (total_needed // batch_sz + 1) * 3)
        generated: list[TaskSample] = []
        seen_prompts: set[str] = set()
        for _ in range(max_rounds):
            if len(generated) >= total_needed:
                break
            n_req = min(batch_sz, total_needed - len(generated))
            batch = preview_goal_examples(config, task, teacher_fn, count=n_req)
            added = 0
            for ex in batch:
                if ex.prompt not in seen_prompts and ex.answer and task.validate_deterministic(ex.answer, ex).ok:
                    seen_prompts.add(ex.prompt)
                    generated.append(ex)
                    added += 1
            if added == 0:
                break
        n_ev_target = min(dcfg.num_synthetic_eval, max(1, len(generated) - 1)) if generated else 1
        raw_eval, raw_train = _split_eval_train(generated, n_ev_target, dcfg.balanced_quotas, rng)

    elif dcfg.mode == "system_prompts":
        if not dcfg.train_path:
            raise ValueError("Mode 'system_prompts' requires data.train_path.")
        if teacher_fn is None:
            raise ValueError("Mode 'system_prompts' requires an active teacher endpoint.")
        entries, sp_errs = load_system_prompts_file(expand_path(dcfg.train_path))
        if not entries:
            raise ValueError("; ".join(sp_errs or ["No system prompts loaded."]))
        total_needed = dcfg.num_synthetic_train + dcfg.num_synthetic_eval
        generated = _generate_system_prompts_samples(
            entries=entries,
            config=config,
            task=task,
            teacher_fn=teacher_fn,
            target_count=total_needed,
            rng=rng,
            ref_chunks=ref_chunks,
        )
        n_eval = max(1, min(dcfg.num_synthetic_eval, int(len(generated) * dcfg.eval_split_ratio))) if generated else 0
        raw_eval, raw_train = _split_eval_train(generated, n_eval, dcfg.balanced_quotas, rng)

    elif dcfg.mode == "prompts_only":
        if not dcfg.train_path:
            raise ValueError("Mode 'prompts_only' requires data.train_path.")
        if teacher_fn is None:
            raise ValueError("Mode 'prompts_only' requires an active teacher endpoint.")
        all_samples = [_record_to_sample(r, config) for r in _load_records(expand_path(dcfg.train_path))]
        distilled = _distill_answers(
            all_samples,
            task,
            teacher_fn,
            workers=config.workers,
            self_repair_retries=dcfg.self_repair_retries,
            minify_json=dcfg.minify_json_blocks,
        )
        if dcfg.eval_path:
            ev_raw = [_record_to_sample(r, config) for r in _load_records(expand_path(dcfg.eval_path))]
            raw_eval = _distill_answers(
                ev_raw,
                task,
                teacher_fn,
                workers=config.workers,
                self_repair_retries=dcfg.self_repair_retries,
                minify_json=dcfg.minify_json_blocks,
            )
            raw_train = distilled
        else:
            n_eval = max(1, int(len(distilled) * dcfg.eval_split_ratio))
            raw_eval, raw_train = _split_eval_train(distilled, n_eval, dcfg.balanced_quotas, rng)

    elif dcfg.mode == "teacher_parsed_file":
        if not dcfg.train_path:
            raise ValueError("Mode 'teacher_parsed_file' requires data.train_path.")
        if teacher_fn is None:
            raise ValueError("Mode 'teacher_parsed_file' requires an active teacher endpoint.")
        ref_chunks = (
            load_domain_knowledge(expand_path(dcfg.reference_knowledge_path)).chunks
            if dcfg.reference_knowledge_path
            else []
        )
        total_needed = dcfg.num_synthetic_train + dcfg.num_synthetic_eval
        raw_pairs = parse_messy_file_with_teacher(
            expand_path(dcfg.train_path),
            instructions=dcfg.goal_description,
            system_prompt=config.system_prompt,
            teacher_fn=teacher_fn,
            count=total_needed,
            reference_chunks=ref_chunks,
        )
        valid_samples = [
            TaskSample(
                prompt=item["prompt"],
                answer=minify_json_blocks_in_text(item["response"]) if dcfg.minify_json_blocks else item["response"],
                category=item.get("category", "parsed"),
            )
            for item in raw_pairs
            if item.get("prompt") and item.get("response")
        ]
        n_eval = max(1, int(len(valid_samples) * dcfg.eval_split_ratio))
        raw_eval, raw_train = _split_eval_train(valid_samples, n_eval, dcfg.balanced_quotas, rng)

    elif dcfg.mode == "domain_knowledge":
        if not dcfg.context_path:
            raise ValueError("Mode 'domain_knowledge' requires data.context_path.")
        if teacher_fn is None:
            raise ValueError("Mode 'domain_knowledge' requires an active teacher endpoint.")
        doc_rep = load_domain_knowledge(expand_path(dcfg.context_path))
        if not doc_rep.ok:
            raise ValueError("; ".join(doc_rep.errors))
        total_needed = dcfg.num_synthetic_train + dcfg.num_synthetic_eval
        generated = _generate_domain_knowledge_samples(
            chunks=doc_rep.chunks,
            config=config,
            task=task,
            teacher_fn=teacher_fn,
            target_count=total_needed,
            rng=rng,
            ref_chunks=ref_chunks,
        )
        n_eval = min(dcfg.num_synthetic_eval, max(1, int(len(generated) * dcfg.eval_split_ratio)))
        raw_eval, raw_train = _split_eval_train(generated, n_eval, dcfg.balanced_quotas, rng)

    elif dcfg.mode == "few_shot_examples":
        if teacher_fn is None:
            raise ValueError("Mode 'few_shot_examples' requires an active teacher endpoint.")
        seeds = list(dcfg.few_shot_pairs)
        if not seeds and dcfg.train_path:
            loaded = [_record_to_sample(r, config) for r in _load_records(expand_path(dcfg.train_path))]
            seeds = [{"prompt": s.prompt, "response": s.answer or ""} for s in loaded if s.prompt and s.answer]
        if not seeds:
            raise ValueError("Mode 'few_shot_examples' requires data.few_shot_pairs or data.train_path.")
        total_needed = dcfg.num_synthetic_train + dcfg.num_synthetic_eval
        generated = [TaskSample(prompt=s["prompt"], answer=s["response"], category="seed") for s in seeds]
        seen_prompts = {s.prompt for s in generated}
        batch_sz = 15
        max_rounds = max(5, (total_needed // batch_sz + 1) * 3)
        for rnd in range(max_rounds):
            if len(generated) >= total_needed:
                break
            n_req = min(batch_sz, total_needed - len(generated))
            raw_pairs = generate_few_shot_batch(
                seeds,
                instructions=dcfg.goal_description,
                system_prompt=config.system_prompt,
                teacher_fn=teacher_fn,
                count=n_req,
                reference_chunks=ref_chunks,
                reference_note=ref_note,
            )
            added = 0
            for item in raw_pairs:
                ans_f = minify_json_blocks_in_text(item["response"]) if dcfg.minify_json_blocks else item["response"]
                ex = TaskSample(prompt=item["prompt"], answer=ans_f, category=item.get("category", "general"))
                if ex.prompt not in seen_prompts and ex.answer and task.validate_deterministic(ex.answer, ex).ok:
                    seen_prompts.add(ex.prompt)
                    generated.append(ex)
                    added += 1
            if added == 0 and rnd >= 2:
                break
        if dcfg.diversity_memory:
            generated = _intra_train_fuzzy_dedup(generated)
        n_eval = min(dcfg.num_synthetic_eval, max(1, int(len(generated) * dcfg.eval_split_ratio)))
        raw_eval, raw_train = _split_eval_train(generated, n_eval, dcfg.balanced_quotas, rng)

    elif dcfg.mode in {"prompt_answer_pairs", "direct_dataset"}:
        if not dcfg.train_path:
            raise ValueError(f"Mode '{dcfg.mode}' requires data.train_path.")
        all_samples = [_record_to_sample(r, config) for r in _load_records(expand_path(dcfg.train_path))]
        valid_samples = [
            s for s in all_samples if s.prompt and s.answer and task.validate_deterministic(s.answer, s).ok
        ]
        if dcfg.augment_with_teacher and teacher_fn is not None:
            target_total = max(len(valid_samples), dcfg.num_synthetic_train + dcfg.num_synthetic_eval)
            seeds = [{"prompt": s.prompt, "response": s.answer or ""} for s in valid_samples[:8]]
            seen_prompts = {s.prompt for s in valid_samples}
            batch_sz = 15
            max_rounds = max(5, ((target_total - len(valid_samples)) // batch_sz + 1) * 3)
            for rnd in range(max_rounds):
                if len(valid_samples) >= target_total:
                    break
                n_req = min(batch_sz, target_total - len(valid_samples))
                raw_pairs = generate_few_shot_batch(
                    seeds,
                    instructions=dcfg.goal_description,
                    system_prompt=config.system_prompt,
                    teacher_fn=teacher_fn,
                    count=n_req,
                    reference_chunks=ref_chunks,
                    reference_note=ref_note,
                )
                added = 0
                for item in raw_pairs:
                    ans_a = minify_json_blocks_in_text(item["response"]) if dcfg.minify_json_blocks else item["response"]
                    ex = TaskSample(prompt=item["prompt"], answer=ans_a, category=item.get("category", "augmented"))
                    if ex.prompt not in seen_prompts and ex.answer and task.validate_deterministic(ex.answer, ex).ok:
                        seen_prompts.add(ex.prompt)
                        valid_samples.append(ex)
                        added += 1
                if added == 0 and rnd >= 2:
                    break
        if dcfg.eval_path:
            ev_all = [_record_to_sample(r, config) for r in _load_records(expand_path(dcfg.eval_path))]
            raw_eval = [s for s in ev_all if s.prompt]
            raw_train = valid_samples
        else:
            n_eval = max(1, int(len(valid_samples) * dcfg.eval_split_ratio))
            raw_eval, raw_train = _split_eval_train(valid_samples, n_eval, dcfg.balanced_quotas, rng)
    else:
        raise ValueError(f"Unknown data mode: {dcfg.mode}")

    if dcfg.verify_eval_with_judge and teacher_fn is not None and raw_eval:
        raw_eval = _verify_eval_split_with_teacher(raw_eval, task, teacher_fn)

    # Enforce strict zero-leakage between train and frozen eval
    guard = LeakageGuard([s.prompt for s in raw_eval])
    clean_train = [s for s in raw_train if not guard.is_overlap(s.prompt)[0]]
    if not clean_train:
        raise ValueError(
            "0 valid training examples remained after filtering & leakage check. "
            "Verify your dataset format and Gate-1 validation settings (e.g. require_json)."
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


def generate_dataset_shard(
    config: ExperimentConfig,
    task: TaskSpec,
    teacher_fn: Callable[[list[dict[str, str]]], str],
    shard_id: int,
    num_shards: int,
    work_dir: Path | None = None,
) -> Path:
    """Distill one shard (`shard_id` of `num_shards`) for parallel multi-GPU teacher generation."""
    if not (0 <= shard_id < num_shards):
        raise ValueError(f"shard_id ({shard_id}) must satisfy 0 <= shard_id < num_shards ({num_shards}).")

    shards_dir = (work_dir or Path(config.output_dir)) / "data" / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    shard_path = shards_dir / f"shard_{shard_id}_of_{num_shards}.jsonl"

    dcfg = config.data
    samples: list[TaskSample] = []
    if dcfg.mode == "prompts_only":
        if not dcfg.train_path:
            raise ValueError("Mode 'prompts_only' requires data.train_path.")
        all_samples = [_record_to_sample(r, config) for r in _load_records(expand_path(dcfg.train_path))]
        slice_samples = [s for idx, s in enumerate(all_samples) if idx % num_shards == shard_id]
        samples = _distill_answers(
            slice_samples,
            task,
            teacher_fn,
            workers=config.workers,
            self_repair_retries=dcfg.self_repair_retries,
            minify_json=dcfg.minify_json_blocks,
        )
    elif dcfg.mode == "system_prompts":
        if not dcfg.train_path:
            raise ValueError("Mode 'system_prompts' requires data.train_path.")
        entries, sp_errs = load_system_prompts_file(expand_path(dcfg.train_path))
        if not entries:
            raise ValueError("; ".join(sp_errs or ["No system prompts loaded."]))
        shard_entries = [e for idx, e in enumerate(entries) if idx % num_shards == shard_id] or entries
        ref_chunks = (
            load_domain_knowledge(expand_path(dcfg.reference_knowledge_path)).chunks
            if dcfg.reference_knowledge_path
            else []
        )
        total = dcfg.num_synthetic_train + dcfg.num_synthetic_eval
        target_for_shard = (total + num_shards - 1) // num_shards
        samples = _generate_system_prompts_samples(
            entries=shard_entries,
            config=config,
            task=task,
            teacher_fn=teacher_fn,
            target_count=target_for_shard,
            rng=random.Random(dcfg.seed + shard_id * 997),
            ref_chunks=ref_chunks,
        )
    elif dcfg.mode == "goal_description":
        total = dcfg.num_synthetic_train + dcfg.num_synthetic_eval
        target_for_shard = (total + num_shards - 1) // num_shards
        batch_sz = 20
        max_rounds = max(5, (target_for_shard // batch_sz + 1) * 3)
        seen: set[str] = set()
        for _ in range(max_rounds):
            if len(samples) >= target_for_shard:
                break
            n_req = min(batch_sz, target_for_shard - len(samples))
            batch = preview_goal_examples(config, task, teacher_fn, count=n_req)
            added = 0
            for ex in batch:
                if ex.prompt not in seen and ex.answer and task.validate_deterministic(ex.answer, ex).ok:
                    seen.add(ex.prompt)
                    samples.append(ex)
                    added += 1
            if added == 0:
                break
    elif dcfg.mode == "domain_knowledge":
        if not dcfg.context_path:
            raise ValueError("Mode 'domain_knowledge' requires data.context_path.")
        doc_rep = load_domain_knowledge(expand_path(dcfg.context_path))
        if not doc_rep.ok:
            raise ValueError("; ".join(doc_rep.errors))
        shard_chunks = [c for idx, c in enumerate(doc_rep.chunks) if idx % num_shards == shard_id] or doc_rep.chunks
        ref_chunks = (
            load_domain_knowledge(expand_path(dcfg.reference_knowledge_path)).chunks
            if dcfg.reference_knowledge_path
            else []
        )
        total = dcfg.num_synthetic_train + dcfg.num_synthetic_eval
        target_for_shard = (total + num_shards - 1) // num_shards
        samples = _generate_domain_knowledge_samples(
            chunks=shard_chunks,
            config=config,
            task=task,
            teacher_fn=teacher_fn,
            target_count=target_for_shard,
            rng=random.Random(dcfg.seed + shard_id * 997),
            ref_chunks=ref_chunks,
        )
    else:
        raise ValueError(
            f"Sharded teacher generation applies to 'goal_description', 'system_prompts', 'prompts_only', or 'domain_knowledge' (got '{dcfg.mode}')."
        )

    with shard_path.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(
                json.dumps(
                    {
                        "prompt": s.prompt,
                        "answer": s.answer,
                        "category": s.category,
                        "history": s.history,
                        "metadata": s.metadata,
                        "system_prompt": s.system_prompt,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    return shard_path


def merge_dataset_shards(
    config: ExperimentConfig,
    task: TaskSpec,
    work_dir: Path | None = None,
) -> DatasetBundle:
    """Merge all generated shards, deduplicate, split frozen eval, and run leakage audit."""
    data_dir = (work_dir or Path(config.output_dir)) / "data"
    shards_dir = data_dir / "shards"
    shard_files = sorted(shards_dir.glob("shard_*.jsonl"))
    if not shard_files:
        raise FileNotFoundError(f"No shard files found in {shards_dir}")

    seen_keys: set[tuple[str, str]] = set()
    all_samples: list[TaskSample] = []
    for sf in shard_files:
        for line in sf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            p_txt = str(rec.get("prompt", "")).strip()
            ans = rec.get("answer")
            sys_txt = str(rec.get("system_prompt") or "")
            dedup_key = (sys_txt[:120], p_txt.lower())
            if not p_txt or not ans or dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            all_samples.append(
                TaskSample(
                    prompt=p_txt,
                    answer=str(ans),
                    category=str(rec.get("category", "general")),
                    history=list(rec.get("history") or []),
                    metadata=dict(rec.get("metadata") or {}),
                    system_prompt=rec.get("system_prompt"),
                )
            )

    if config.data.diversity_memory:
        all_samples = _intra_train_fuzzy_dedup(all_samples)

    rng = random.Random(config.data.seed)
    if config.data.mode == "goal_description":
        n_eval = min(config.data.num_synthetic_eval, max(1, len(all_samples) // 5))
    else:
        n_eval = max(1, int(len(all_samples) * config.data.eval_split_ratio))

    raw_eval, raw_train = _split_eval_train(all_samples, n_eval, config.data.balanced_quotas, rng)

    guard = LeakageGuard([s.prompt for s in raw_eval])
    clean_train = [s for s in raw_train if not guard.is_overlap(s.prompt)[0]]
    leak_report = guard.audit([s.prompt for s in clean_train])

    train_path = data_dir / "sft_train.jsonl"
    eval_path = data_dir / "eval_set.jsonl"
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
