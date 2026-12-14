"""Adversarial hard-probe generator ("Inquisitor") for targeted DPO refinement."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import random
import re
from typing import Any, Callable

from rightsize_llm.eval.leakage import LeakageGuard, normalize_text
from rightsize_llm.task import TaskSample, TaskSpec

_JSON_ARRAY_RE = re.compile(r"\[[\s\S]*\]")
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


@dataclass
class InquisitorProbe:
    """One teacher-synthesized hard prompt + verified ground-truth answer."""

    prompt: str
    system_prompt: str | None
    category: str
    target_error: str
    chosen: str
    messages: list[dict[str, str]]


def _parse_probe_specs(raw: str) -> list[dict[str, str]]:
    """Parse JSON array of probe dicts or plain strings, recovering completed objects on truncation."""
    cleaned = _CODE_FENCE_RE.sub("", (raw or "").strip()).strip()
    arr: list[Any] | None = None
    m = _JSON_ARRAY_RE.search(cleaned)
    if m:
        try:
            loaded = json.loads(m.group(0))
            if isinstance(loaded, list):
                arr = loaded
        except json.JSONDecodeError:
            arr = None

    if arr is None:
        # Recover individual complete JSON objects when the array closing bracket is truncated
        decoder = json.JSONDecoder()
        arr = []
        pos = 0
        while pos < len(cleaned):
            brace = cleaned.find("{", pos)
            if brace < 0:
                break
            try:
                obj, end_idx = decoder.raw_decode(cleaned, brace)
                arr.append(obj)
                pos = max(end_idx, brace + 1)
            except json.JSONDecodeError:
                pos = brace + 1

    out: list[dict[str, str]] = []
    for item in arr:
        if isinstance(item, dict):
            p = str(item.get("prompt") or "").strip()
            if p:
                out.append(
                    {
                        "prompt": p,
                        "category": str(item.get("category") or "general").strip() or "general",
                        "target_error": str(item.get("target_error") or "").strip(),
                    }
                )
        elif isinstance(item, str) and item.strip():
            out.append({"prompt": item.strip(), "category": "general", "target_error": ""})
    return out


def _pick_system_prompt(
    category: str,
    by_cat_sys: dict[str, list[str]],
    all_sys: list[str],
    default_sys: str,
    rng: random.Random,
) -> str | None:
    pool = by_cat_sys.get(category) or all_sys
    if pool:
        return rng.choice(pool)
    return default_sys or None


def generate_inquisitor_probes(
    task: TaskSpec,
    teacher_fn: Callable[[list[dict[str, str]]], str],
    error_breakdown: dict[str, int],
    sample_failures: list[dict[str, Any]],
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    num_probes: int = 30,
    workers: int = 4,
    seed: int = 42,
) -> list[InquisitorProbe]:
    """Synthesize leakage-free adversarial prompts targeting observed student failure modes."""
    if num_probes <= 0 or (not error_breakdown and not sample_failures):
        return []

    rng = random.Random(seed)
    eval_prompts: list[str] = []
    for r in eval_rows:
        p = str((r.get("meta") or {}).get("prompt") or r.get("prompt") or "").strip()
        if not p:
            msgs = r.get("student_messages") or r.get("messages") or []
            if len(msgs) >= 2:
                p = str(msgs[-2].get("content") or "").strip()
            elif msgs:
                p = str(msgs[-1].get("content") or "").strip()
        if p:
            eval_prompts.append(p)
    guard = LeakageGuard(eval_prompts)

    # Collect prompt conventions & per-sample system prompts (plus richer teacher prompts) from train_rows
    by_cat_sys: dict[str, list[str]] = {}
    all_sys: list[str] = []
    teacher_sys_by_student_sys: dict[str, str] = {}
    train_examples: list[tuple[str, str]] = []
    for r in train_rows:
        msgs = r.get("messages") or []
        meta = r.get("meta") or {}
        cat = str(meta.get("category") or "general")
        if msgs and msgs[0].get("role") == "system" and msgs[0].get("content"):
            sys_txt = str(msgs[0]["content"])
            by_cat_sys.setdefault(cat, []).append(sys_txt)
            all_sys.append(sys_txt)
            rich_teacher = str(meta.get("teacher_system_prompt") or "").strip()
            if rich_teacher and rich_teacher != sys_txt:
                teacher_sys_by_student_sys.setdefault(sys_txt, rich_teacher)
        if len(msgs) >= 2:
            p_txt = str(meta.get("prompt") or msgs[-2].get("content") or "").strip()
            if p_txt:
                train_examples.append((cat, p_txt))

    top_errors = list(error_breakdown.items())[:8]
    err_lines = [f"- {err} (count={cnt})" for err, cnt in top_errors]
    fail_snippets: list[str] = []
    for fl in sample_failures[:6]:
        f_cat = str(fl.get("category") or "general")
        f_errs = "; ".join(str(e) for e in (fl.get("errors") or [])[:3])
        if f_errs:
            fail_snippets.append(f"- [{f_cat}] {f_errs}")

    default_sys = task.config.effective_student_prompt()
    seen_norms: set[str] = set()
    candidate_samples: list[tuple[TaskSample, str]] = []
    chunk_size = 15
    max_attempts = max(1, (num_probes + chunk_size - 1) // chunk_size + 1)

    for _attempt in range(max_attempts):
        if len(candidate_samples) >= num_probes:
            break
        batch_need = min(chunk_size, num_probes - len(candidate_samples))
        sampled_train = rng.sample(train_examples, k=min(4, len(train_examples))) if train_examples else []
        style_lines = [f"- [{c}] {p[:180]}" for c, p in sampled_train]

        sys_msg = (
            "You are an adversarial QA red-teamer creating targeted training test cases for an AI model.\n"
            f"Generate exactly {batch_need} brand-new, realistic user prompts that stress-test the failure modes below.\n"
            "IMPORTANT RULES:\n"
            "- Do NOT copy or lightly rephrase evaluation questions; invent fresh scenarios, inputs, and edge cases.\n"
            "- Match the dataset's languages, formatting conventions, prefixes, and domain style shown in the style examples.\n"
            '- Return ONLY a valid JSON array of objects: [{"prompt": "...", "category": "...", "target_error": "..."}].'
        )
        user_parts = []
        if task.config.data.goal_description.strip():
            user_parts.append(f"Task context:\n{task.config.data.goal_description.strip()}")
        if err_lines:
            user_parts.append("Top observed failure modes:\n" + "\n".join(err_lines))
        if fail_snippets:
            user_parts.append("Specific recent error descriptions:\n" + "\n".join(fail_snippets))
        if style_lines:
            user_parts.append("Representative training prompt format & language conventions:\n" + "\n".join(style_lines))
        user_msg = "\n\n".join(user_parts) or f"Generate {batch_need} challenging edge-case prompts."

        try:
            raw_specs = teacher_fn(
                [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg},
                ]
            )
        except Exception:
            break

        parsed = _parse_probe_specs(raw_specs)
        if not parsed:
            break

        added_here = 0
        for spec in parsed:
            p = spec["prompt"]
            norm = normalize_text(p)
            if not norm or norm in seen_norms:
                continue
            leaked, _ = guard.is_overlap(p)
            if leaked:
                continue
            seen_norms.add(norm)
            sys_p = _pick_system_prompt(spec["category"], by_cat_sys, all_sys, default_sys, rng)
            meta_sample = (
                {"teacher_system_prompt": teacher_sys_by_student_sys[sys_p]}
                if (sys_p and sys_p in teacher_sys_by_student_sys)
                else {}
            )
            sample = TaskSample(
                prompt=p,
                answer=None,
                category=spec["category"],
                metadata=meta_sample,
                system_prompt=sys_p,
            )
            candidate_samples.append((sample, spec["target_error"]))
            added_here += 1
            if len(candidate_samples) >= num_probes:
                break
        if added_here == 0:
            break

    if not candidate_samples:
        return []

    def _solve_one(item: tuple[int, TaskSample, str]) -> tuple[int, InquisitorProbe | None]:
        idx, sample, target_err = item
        try:
            chosen = (teacher_fn(task.build_teacher_messages(sample)) or "").strip()
        except Exception:
            return idx, None
        if not chosen:
            return idx, None
        # sample.answer is None so auto_json won't reject non-JSON teacher answers, while safety/format guards still run
        v_res = task.validate_deterministic(chosen, sample)
        if not v_res.ok:
            return idx, None
        msgs = [*task.build_student_messages(sample), {"role": "assistant", "content": chosen}]
        return idx, InquisitorProbe(
            prompt=sample.prompt,
            system_prompt=sample.system_prompt,
            category=sample.category,
            target_error=target_err,
            chosen=chosen,
            messages=msgs,
        )

    probes_by_idx: dict[int, InquisitorProbe] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [
            pool.submit(_solve_one, (idx, smp, terr))
            for idx, (smp, terr) in enumerate(candidate_samples)
        ]
        for fut in as_completed(futs):
            idx, probe = fut.result()
            if probe is not None:
                probes_by_idx[idx] = probe

    return [probes_by_idx[i] for i in sorted(probes_by_idx)]
