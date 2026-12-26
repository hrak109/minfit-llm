"""Adversarial hard-probe generator ("Inquisitor") for targeted DPO refinement."""
from __future__ import annotations

import json
import random
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

from minfit_llm.eval.leakage import LeakageGuard, normalize_text
from minfit_llm.eval.validators import evaluate_two_gate
from minfit_llm.task import TaskSample, TaskSpec

_JSON_ARRAY_RE = re.compile(r"\[[\s\S]*\]")
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_PROMPT_DATE_PREFIX_RE = re.compile(r"^(\[)(\d{4}-\d{2}-\d{2})([ T]\d{2}:\d{2}:\d{2}\])")
_SYS_TODAY_DATE_RE = re.compile(r"\bToday:\s*(\d{4}-\d{2}-\d{2})\b")


def _sync_probe_date_prefix(prompt: str, sys_prompt: str | None) -> str:
    """Align a timestamped probe's leading date with the picked system prompt's `Today:` date."""
    if not prompt or not sys_prompt:
        return prompt
    m_sys = _SYS_TODAY_DATE_RE.search(sys_prompt)
    if not m_sys:
        return prompt
    m_p = _PROMPT_DATE_PREFIX_RE.match(prompt)
    if not m_p:
        return prompt
    today_date = m_sys.group(1)
    return f"{m_p.group(1)}{today_date}{m_p.group(3)}{prompt[m_p.end():]}"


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


_HANGUL_RE = re.compile(r"[\uac00-\ud7af]")
_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_SYS_LANG_RE = re.compile(r"\b(?:user)?lang(?:uage)?\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_SYS_TARGET_LANG_RE = re.compile(r"\btargetlang(?:uage)?\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_TARGET_LANG_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("japanese", ("japanese", "일본어", "nihongo")),
    ("spanish", ("spanish", "스페인어", "español", "espanol")),
    ("french", ("french", "프랑스어", "français", "francais")),
    ("korean", ("korean", "한국어")),
    ("english", ("english", "영어")),
)
_TOKEN_RE = re.compile(r"[a-z0-9_]{3,}")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "you",
        "your",
        "are",
        "was",
        "were",
        "have",
        "has",
        "not",
        "but",
        "into",
        "failed",
        "error",
        "response",
        "candidate",
        "prompt",
        "user",
        "assistant",
        "system",
        "role",
        "tone",
        "lang",
        "language",
        "json",
        "general",
        "follow",
        "instruction",
        "instructions",
        "schema",
    }
)
_LANG_ALIASES = {
    "ko": "korean",
    "kr": "korean",
    "kor": "korean",
    "korean": "korean",
    "en": "english",
    "eng": "english",
    "english": "english",
    "ja": "japanese",
    "jp": "japanese",
    "jpn": "japanese",
    "japanese": "japanese",
    "zh": "chinese",
    "cn": "chinese",
    "zho": "chinese",
    "chinese": "chinese",
}
_KEYWORD_HINTS = (
    ("calorie", ("cal_tracker", "calorie", "nutrition", "macro")),
    ("kcal", ("cal_tracker", "calorie", "nutrition")),
    ("nutrition", ("cal_tracker", "calorie", "nutrition")),
    ("macro", ("cal_tracker", "calorie", "macro")),
    ("protein", ("cal_tracker", "calorie", "macro")),
    ("carb", ("cal_tracker", "calorie", "macro")),
    ("fat", ("cal_tracker", "calorie", "macro")),
    ("meal", ("cal_tracker", "calorie")),
    ("food", ("cal_tracker", "calorie")),
    ("workout", ("workout", "exercise", "fitness")),
    ("exercise", ("workout", "exercise", "fitness")),
    ("met", ("workout", "exercise", "met")),
    ("cardio", ("workout", "exercise")),
    ("fitness", ("workout", "exercise")),
    ("travel", ("travel", "flight", "itinerary")),
    ("flight", ("travel", "flight")),
    ("credential", ("secrets", "credential", "password")),
    ("password", ("secrets", "credential")),
    ("secret", ("secrets", "credential")),
    ("diary", ("romantic", "diary")),
    ("note", ("notes", "note")),
    ("calendar", ("assistant", "calendar", "task")),
    ("task", ("assistant", "task")),
)


def _detect_prompt_lang(text: str) -> str | None:
    if not text:
        return None
    if _HANGUL_RE.search(text):
        return "korean"
    if _KANA_RE.search(text):
        return "japanese"
    if _CJK_RE.search(text):
        return "chinese"
    if _LATIN_RE.search(text):
        return "english"
    return None


def _sys_prompt_lang(sys_txt: str) -> str | None:
    m = _SYS_LANG_RE.search(sys_txt or "")
    if not m:
        return None
    raw = m.group(1).strip().lower()
    return _LANG_ALIASES.get(raw, raw)


def _sys_target_lang(sys_txt: str) -> str | None:
    m = _SYS_TARGET_LANG_RE.search(sys_txt or "")
    if not m:
        return None
    raw = m.group(1).strip().lower()
    return _LANG_ALIASES.get(raw, raw)


def _detect_target_lang_from_text(query_txt: str, user_lang: str | None) -> str | None:
    low = (query_txt or "").lower()
    for canonical, kws in _TARGET_LANG_KEYWORDS:
        if user_lang and canonical == user_lang:
            continue
        if any(kw in low for kw in kws):
            return canonical
    return None


def _resolve_meta_category(meta: dict[str, Any]) -> str:
    raw_cat = str(meta.get("category") or "").strip()
    raw_role = str(meta.get("role") or "").strip()
    if (not raw_cat or raw_cat.lower() == "general") and raw_role:
        return raw_role
    return raw_cat or "general"


def _pick_system_prompt(
    prompt: str,
    category: str,
    target_error: str,
    by_cat_sys: dict[str, list[str]],
    all_sys: list[str],
    default_sys: str,
    rng: random.Random,
) -> str | None:
    pool = list(by_cat_sys.get(category) or all_sys)
    if not pool:
        return default_sys or None

    # 1. Hard language-script affinity filter so Korean prompts never get English headers (and vice versa)
    p_lang = _detect_prompt_lang(prompt)
    if p_lang is not None:
        exact_lang = [s for s in pool if _sys_prompt_lang(s) == p_lang]
        if exact_lang:
            pool = exact_lang
        else:
            compatible = [s for s in pool if _sys_prompt_lang(s) in (None, p_lang)]
            if compatible:
                pool = compatible
            elif all_sys:
                # Fallback across all categories if the requested category only had a mismatched language
                fallback_exact = [s for s in all_sys if _sys_prompt_lang(s) == p_lang]
                if fallback_exact:
                    pool = fallback_exact

    # 1b. Target-language affinity filter (e.g., prevent KO->JA probes from getting KO->FR headers)
    query_txt_pre = f"{category} {target_error} {prompt}".lower()
    tgt_lang = _detect_target_lang_from_text(query_txt_pre, p_lang)
    if tgt_lang is not None and any(_sys_target_lang(s) is not None for s in pool):
        tgt_matches = [s for s in pool if _sys_target_lang(s) == tgt_lang]
        if tgt_matches:
            pool = tgt_matches
        elif all_sys:
            fb_tgt = [
                s for s in all_sys
                if _sys_target_lang(s) == tgt_lang and (p_lang is None or _sys_prompt_lang(s) in (None, p_lang))
            ]
            if fb_tgt:
                pool = fb_tgt

    # 2. Keyword / domain-root / tone affinity scoring against each candidate's header line
    query_txt = f"{category} {target_error} {prompt}".lower()
    query_tokens = {t for t in _TOKEN_RE.findall(query_txt) if t not in _STOPWORDS}
    for root, aliases in _KEYWORD_HINTS:
        if root in query_txt:
            query_tokens.update(aliases)

    if query_tokens and len(pool) > 1:
        best_score = -1
        best_candidates: list[str] = []
        for cand in pool:
            header = next((ln.strip().lower() for ln in cand.splitlines() if ln.strip()), "")
            cand_tokens = set(_TOKEN_RE.findall(header))
            score = len(query_tokens & cand_tokens)
            for qt in query_tokens:
                if qt in header and qt not in cand_tokens:
                    score += 1
            if score > best_score:
                best_score = score
                best_candidates = [cand]
            elif score == best_score:
                best_candidates.append(cand)
        if best_score > 0:
            pool = best_candidates

    return rng.choice(pool)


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
    judge_fn: Callable[[list[dict[str, str]]], str] | None = None,
    verify_with_judge: bool = False,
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
    guard = LeakageGuard(eval_prompts, char_ngram_threshold=0.55, char_ngram_n=4)

    # Collect prompt conventions & per-sample system prompts (plus richer teacher prompts) from train_rows
    by_cat_sys: dict[str, list[str]] = {}
    all_sys: list[str] = []
    teacher_sys_by_student_sys: dict[str, str] = {}
    train_examples: list[tuple[str, str]] = []
    for r in train_rows:
        msgs = r.get("messages") or []
        meta = r.get("meta") or {}
        cat = _resolve_meta_category(meta)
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
            sys_p = _pick_system_prompt(
                p, spec["category"], spec["target_error"], by_cat_sys, all_sys, default_sys, rng
            )
            p_synced = _sync_probe_date_prefix(p, sys_p)
            meta_sample = (
                {"teacher_system_prompt": teacher_sys_by_student_sys[sys_p]}
                if (sys_p and sys_p in teacher_sys_by_student_sys)
                else {}
            )
            sample = TaskSample(
                prompt=p_synced,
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

    # Stage A: Solve all candidate probes with teacher while teacher stays loaded in VRAM
    def _solve_teacher(item: tuple[int, TaskSample, str]) -> tuple[int, TaskSample, str, str] | None:
        idx, sample, target_err = item
        try:
            chosen = (teacher_fn(task.build_teacher_messages(sample)) or "").strip()
        except Exception:
            return None
        if not chosen:
            return None
        # sample.answer is None so auto_json won't reject non-JSON teacher answers, while safety/format guards still run
        v_res = task.validate_deterministic(chosen, sample)
        if not v_res.ok:
            return None
        # Reject teacher answers that fail deterministic numeric checks against reference knowledge
        num_checked, num_passed, _ = task.verify_numeric_facts(chosen, sample)
        if num_checked and not num_passed:
            return None
        return idx, sample, target_err, chosen

    survivors: list[tuple[int, TaskSample, str, str]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [
            pool.submit(_solve_teacher, (idx, smp, terr))
            for idx, (smp, terr) in enumerate(candidate_samples)
        ]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                survivors.append(res)
    survivors.sort(key=lambda item: item[0])

    if not survivors:
        return []

    # Stage B: Verify all survivors with blind Gate-2 judge in a single model swap (avoids 2*N reloads)
    if verify_with_judge and judge_fn is not None:
        def _verify_judge(item: tuple[int, TaskSample, str, str]) -> tuple[int, TaskSample, str, str] | None:
            idx, sample, target_err, chosen = item
            g2_verdict = evaluate_two_gate(
                task,
                sample,
                chosen,
                judge_fn=judge_fn,
                use_semantic_judge=True,
                include_reference_answer=False,
            )
            if not g2_verdict.passed:
                return None
            return idx, sample, target_err, chosen

        verified: list[tuple[int, TaskSample, str, str]] = []
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs_j = [pool.submit(_verify_judge, item) for item in survivors]
            for fut in as_completed(futs_j):
                res_j = fut.result()
                if res_j is not None:
                    verified.append(res_j)
        verified.sort(key=lambda item: item[0])
        survivors = verified

    out_probes: list[InquisitorProbe] = []
    for _idx, sample, target_err, chosen in survivors:
        msgs = [*task.build_student_messages(sample), {"role": "assistant", "content": chosen}]
        out_probes.append(
            InquisitorProbe(
                prompt=sample.prompt,
                system_prompt=sample.system_prompt,
                category=sample.category,
                target_error=target_err,
                chosen=chosen,
                messages=msgs,
            )
        )
    return out_probes
