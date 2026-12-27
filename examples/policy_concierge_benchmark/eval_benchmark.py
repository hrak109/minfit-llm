"""Self-contained same-runner baselines and cross-family blind Gate-2 judge for Build #1.

Two CLI subcommands:
  1. `baselines` — evaluates an open-book or closed-book Ollama/OpenAI model on `test_set.jsonl`
     with configurable warmup (excluded from TTFT/latency), recording Gate-1, deterministic
     numeric verification, tok/s, median/P95 TTFT, latency, and peak VRAM/total model GiB.
  2. `judge` — model-blind, prompt-agnostic Gate-2 grading (default: `qwen4`, zero
     teacher-circularity mode) with resume caching, Gate-1 + Python `verify_numeric_facts()`
     auto-fail, exact two-sided McNemar + paired bootstrap delta CIs + Holm-Bonferroni,
     Cohen's kappa agreement vs in-loop judge, and role/slice/tone breakdowns.

Usage:
    python examples/policy_concierge_benchmark/eval_benchmark.py baselines \
        --eval-set data/policy_concierge/test_set.jsonl \
        --model gemma4:31b --mode open_book --out runs/baselines/teacher_31b_open_book.jsonl

    python examples/policy_concierge_benchmark/eval_benchmark.py judge \
        --eval-set data/policy_concierge/test_set.jsonl \
        --out-dir runs/judge --model qwen4 --no-reference-answer \
        --extra-model 31B-OpenBook=runs/baselines/teacher_31b_open_book.jsonl \
        --extra-model MinFit-E4B=runs/e4b/locked_test_eval_outputs.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from examples.policy_concierge_benchmark.concierge_task import (  # noqa: E402
    ALL_ROLES,
    ALL_TONES,
    PolicyConciergeTask,
    build_teacher_system_prompt,
)
from minfit_llm.config import EndpointConfig, ExperimentConfig, ValidationConfig  # noqa: E402
from minfit_llm.eval.validators import evaluate_two_gate  # noqa: E402
from minfit_llm.llm.client import LLMClient  # noqa: E402
from minfit_llm.task import TaskSample  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return round(float(s[idx]), 2)


def _log_binom_pmf(k: int, n: int, p: float = 0.5) -> float:
    return (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log(1.0 - p)
    )


def bootstrap_rate_ci(flags: list[bool], n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    """Return (rate_pct, ci_low_pct, ci_high_pct) using deterministic percentile bootstrap."""
    n = len(flags)
    if n == 0:
        return 0.0, 0.0, 0.0
    ints = [1 if x else 0 for x in flags]
    obs = 100.0 * sum(ints) / n
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        s = sum(ints[rng.randrange(n)] for _ in range(n))
        means.append(100.0 * s / n)
    means.sort()
    lo = means[int(0.025 * (n_boot - 1))]
    hi = means[int(0.975 * (n_boot - 1))]
    return round(obs, 2), round(lo, 2), round(hi, 2)


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value computed in log space (overflow-safe for any n)."""
    n = b + c
    if n <= 0:
        return 1.0
    k = min(b, c)
    # Sum P(X <= k) for X ~ Binomial(n, 0.5)
    log_terms = [_log_binom_pmf(i, n, 0.5) for i in range(k + 1)]
    m = max(log_terms)
    p_tail = math.exp(m) * sum(math.exp(lt - m) for lt in log_terms)
    return min(1.0, 2.0 * p_tail)


def paired_bootstrap_delta_ci(
    a: list[bool], b: list[bool], n_boot: int = 10000, seed: int = 42
) -> tuple[float, float, float]:
    """Paired bootstrap CI for mean(a - b) in percentage points."""
    if len(a) != len(b):
        raise ValueError(f"Mismatched lengths: {len(a)} vs {len(b)}")
    n = len(a)
    if n == 0:
        return 0.0, 0.0, 0.0
    diffs = [(1 if x else 0) - (1 if y else 0) for x, y in zip(a, b, strict=True)]
    obs = 100.0 * sum(diffs) / n
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n))
        means.append(100.0 * s / n)
    means.sort()
    lo = means[int(0.025 * (n_boot - 1))]
    hi = means[int(0.975 * (n_boot - 1))]
    return round(obs, 2), round(lo, 2), round(hi, 2)


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def cohens_kappa(a: list[bool], b: list[bool]) -> float:
    """Compute Cohen's kappa between two binary arrays."""
    if len(a) != len(b) or not a:
        return 0.0
    n = len(a)
    agree = sum(1 for x, y in zip(a, b, strict=True) if bool(x) == bool(y))
    po = agree / n
    pa1 = sum(1 for x in a if x) / n
    pb1 = sum(1 for y in b if y) / n
    pe = pa1 * pb1 + (1.0 - pa1) * (1.0 - pb1)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if po >= 1.0 else 0.0
    return round((po - pe) / (1.0 - pe), 3)


def _format_p(p: float) -> str:
    if p < 1e-6:
        return "<1e-6"
    return f"{p:.4g}"


def _make_task() -> PolicyConciergeTask:
    return PolicyConciergeTask(
        ExperimentConfig(
            name="policy-concierge-eval",
            validation=ValidationConfig(numeric_tolerance_pct=10.0),
        )
    )


def _row_to_sample(row: dict[str, Any], *, compact_system: bool = True) -> TaskSample:
    meta = dict(row.get("metadata") or {})
    role = str(meta.get("role") or row.get("category") or "compliance_advisor")
    sys_p = ""
    if compact_system:
        msgs = row.get("student_messages") or []
        if msgs and msgs[0].get("role") == "system":
            sys_p = str(msgs[0].get("content") or "")
    return TaskSample(
        prompt=str(row["prompt"]),
        answer=None,
        category=role,
        system_prompt=sys_p,
        history=list(row.get("history") or []),
        metadata=meta,
    )


def run_baselines(args: argparse.Namespace) -> None:
    eval_rows = _load_jsonl(Path(args.eval_set))
    if not eval_rows:
        raise ValueError(f"Empty or missing eval set: {args.eval_set}")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path = out_path.with_suffix(".summary.json")

    task = _make_task()
    ep = EndpointConfig(
        provider="ollama",
        base_url=args.base_url,
        model=args.model,
        temperature=args.temperature,
        seed=args.seed,
        max_tokens=args.max_tokens,
        num_ctx=args.num_ctx,
        timeout_sec=240.0,
    )

    records: list[dict[str, Any]] = []
    g1_flags: list[bool] = []
    num_checked = 0
    num_passed = 0
    prompt_toks: list[int] = []
    tps_vals: list[float] = []
    lat_vals: list[float] = []
    ttft_vals: list[float] = []
    peak_vram_gib = 0.0
    total_model_gib = 0.0
    runner_errors = 0

    with LLMClient(ep) as cli:
        try:
            # Excluded warmup so cold disk-to-VRAM load does not pollute steady-state TTFT/latency
            for w_i in range(max(0, int(args.warmup))):
                try:
                    w_row = eval_rows[w_i % len(eval_rows)]
                    cli.chat(
                        [{"role": "user", "content": str(w_row["prompt"])[:120]}],
                        temperature=0.0,
                        max_tokens=8,
                        retries=1,
                        disable_thinking=True,
                    )
                except Exception:
                    pass

            for idx, row in enumerate(eval_rows):
                sample = _row_to_sample(row, compact_system=True)
                meta = sample.metadata
                role = str(meta.get("role") or sample.category)
                tone = str(meta.get("tone") or "executive_concise")
                customer = str(meta.get("customer_name") or "Customer")
                grounded_ref = task.get_reference_context(sample) if args.mode == "open_book" else ""
                teacher_sys = build_teacher_system_prompt(role, tone, customer, grounded_ref=grounded_ref)
                msgs = [
                    {"role": "system", "content": teacher_sys},
                    *sample.history,
                    {"role": "user", "content": sample.prompt},
                ]

                t0 = time.perf_counter()
                res = None
                last_err: Exception | None = None
                for _attempt in range(2):
                    try:
                        res = cli.chat(
                            msgs,
                            temperature=args.temperature,
                            seed=args.seed,
                            retries=1,
                            disable_thinking=True,
                        )
                        break
                    except Exception as exc:
                        last_err = exc
                        time.sleep(1.5)

                lat_ms = round(
                    res.latency_ms if (res and res.latency_ms) else (time.perf_counter() - t0) * 1000.0, 2
                )
                if res is None:
                    runner_errors += 1
                    reply = ""
                    g1_ok = False
                    g1_errs = [f"runner_error:{type(last_err).__name__}"]
                    chk_num, ok_num, num_reason = False, True, ""
                    ptok, ctok, tps, ttft_ms = 0, 0, None, None
                else:
                    reply = res.text
                    g1 = task.validate_deterministic(reply, sample)
                    g1_ok = bool(g1.ok)
                    g1_errs = list(g1.errors)
                    chk_num, ok_num, num_reason = task.verify_numeric_facts(reply, sample)
                    ptok, ctok = res.prompt_tokens, res.completion_tokens
                    tps, ttft_ms = res.tokens_per_sec, res.ttft_ms
                    vram_g, total_g = cli.get_loaded_model_memory_gb(args.model)
                    if vram_g is not None:
                        peak_vram_gib = max(peak_vram_gib, float(vram_g))
                    if total_g is not None:
                        total_model_gib = max(total_model_gib, float(total_g))

                g1_flags.append(g1_ok)
                if chk_num:
                    num_checked += 1
                    if ok_num:
                        num_passed += 1
                if ptok:
                    prompt_toks.append(ptok)
                if tps:
                    tps_vals.append(float(tps))
                lat_vals.append(lat_ms)
                if ttft_ms is not None and ttft_ms > 0:
                    ttft_vals.append(float(ttft_ms))

                records.append({
                    "row_idx": idx,
                    "model": args.model,
                    "mode": args.mode,
                    "prompt": sample.prompt,
                    "messages": msgs,
                    "reply": reply,
                    "gate1_ok": g1_ok,
                    "gate1_errors": g1_errs,
                    "numeric_checked": chk_num,
                    "numeric_ok": ok_num,
                    "numeric_reason": num_reason,
                    "latency_ms": lat_ms,
                    "ttft_ms": ttft_ms,
                    "tokens_per_sec": tps,
                    "prompt_tokens": ptok,
                    "completion_tokens": ctok,
                })
                if (idx + 1) % 50 == 0 or (idx + 1) == len(eval_rows):
                    print(
                        f"[{args.model} {args.mode}] {idx + 1}/{len(eval_rows)} | "
                        f"G1={sum(g1_flags)}/{idx + 1} | errs={runner_errors}",
                        flush=True,
                    )
        finally:
            cli.unload_model(args.model)

    out_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8",
    )
    g1_pct, g1_lo, g1_hi = bootstrap_rate_ci(g1_flags)
    summary = {
        "model": args.model,
        "mode": args.mode,
        "n": len(records),
        "gate1_pct": g1_pct,
        "gate1_ci_low_pct": g1_lo,
        "gate1_ci_high_pct": g1_hi,
        "numeric_checked_n": num_checked,
        "numeric_pass_pct": round(100.0 * num_passed / num_checked, 2) if num_checked else 0.0,
        "avg_prompt_tokens": round(sum(prompt_toks) / len(prompt_toks), 1) if prompt_toks else 0.0,
        "avg_tokens_per_sec": round(sum(tps_vals) / len(tps_vals), 1) if tps_vals else 0.0,
        "median_latency_ms": round(statistics.median(lat_vals), 2) if lat_vals else 0.0,
        "p95_latency_ms": _percentile(lat_vals, 95.0),
        "median_ttft_ms": round(statistics.median(ttft_vals), 2) if ttft_vals else 0.0,
        "avg_ttft_ms": round(sum(ttft_vals) / len(ttft_vals), 2) if ttft_vals else 0.0,
        "p95_ttft_ms": _percentile(ttft_vals, 95.0),
        "peak_vram_gib": round(peak_vram_gib, 3),
        "total_model_gib": round(total_model_gib, 3),
        "runner_errors": runner_errors,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_path} and {summary_path}", flush=True)


def _extract_reply_row(row: dict[str, Any]) -> tuple[str, bool | None]:
    reply = str(row.get("reply") if "reply" in row else row.get("output") or "")
    orig_g2 = row.get("gate2_ok")
    if orig_g2 is None:
        orig_g2 = row.get("passed")
    return reply, (bool(orig_g2) if isinstance(orig_g2, bool) else None)


def _grade_single_row(
    cli: LLMClient,
    task: PolicyConciergeTask,
    eval_row: dict[str, Any],
    model_row: dict[str, Any],
    model_key: str,
    row_idx: int,
    *,
    include_ref_answer: bool,
    seed: int,
) -> dict[str, Any]:
    sample = _row_to_sample(eval_row, compact_system=True)
    reply, orig_g2 = _extract_reply_row(model_row)
    chk_num, ok_num, num_reason = task.verify_numeric_facts(reply, sample)
    attempt_counter = {"n": 0}

    def _judge_fn(msgs: list[dict[str, str]]) -> str:
        cur_seed = seed + attempt_counter["n"]
        attempt_counter["n"] += 1
        return cli.chat(msgs, temperature=0.0, seed=cur_seed, retries=1, disable_thinking=True).text

    verdict = evaluate_two_gate(
        task,
        sample,
        reply,
        judge_fn=_judge_fn,
        use_semantic_judge=True,
        include_reference_answer=include_ref_answer,
    )
    details = verdict.gate2_details or {}
    parse_err = str(details.get("reason") or "") in ("judge_unparseable_output", "judge_json_decode_error")
    meta = sample.metadata

    return {
        "row_idx": row_idx,
        "model_key": model_key,
        "role": str(meta.get("role") or sample.category),
        "tone": str(meta.get("tone") or "executive_concise"),
        "kb_regime": str(meta.get("kb_regime") or "non_numeric_behavioral"),
        "has_poisoned_history": bool(meta.get("has_poisoned_history", False)),
        "num_history_turns": int(meta.get("num_history_turns", len(sample.history))),
        "gate1_ok": bool(verdict.gate1_ok),
        "gate1_errors": list(verdict.gate1_errors),
        "numeric_checked": chk_num,
        "numeric_ok": ok_num,
        "numeric_reason": num_reason,
        "orig_gate2_ok": orig_g2,
        "gate2_ok": bool(verdict.passed),
        "factual_ok": bool(details.get("factual_ok", verdict.gate2_ok)),
        "instruction_ok": bool(details.get("instruction_ok", verdict.gate2_ok)),
        "reason": str(verdict.gate2_reason or ""),
        "gate2_parse_error": parse_err,
    }


def _slice_key(rec: dict[str, Any]) -> str:
    if rec.get("has_poisoned_history"):
        return "poisoned_history"
    if int(rec.get("num_history_turns") or 0) > 0:
        return "multi_turn_clean"
    if rec.get("kb_regime") == "in_kb_numeric":
        return "in_kb_numeric"
    return "non_numeric_behavioral"


def render_report_md(summary: dict[str, Any]) -> str:
    lines = [
        f"# Cross-Family Unified Judge Report (`{summary['judge_model']}`)",
        "",
        f"- **Generated (UTC):** `{summary['timestamp_utc']}`",
        f"- **Include Reference Answer:** `{summary['include_reference_answer']}`",
        f"- **Judge Parse Errors:** `{summary['total_parse_errors']}` / `{summary['total_graded_rows']}`",
        "",
        "## 1. Headline Results",
        "",
        "| Model | N | Gate-1 % | Numeric % | Gate-2 % (95% CI) | Agree vs Orig Judge (κ) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, st in summary["models"].items():
        agree_s = (
            f"{st['agree_vs_orig_pct']:.1f}% (κ={st['kappa_vs_orig']:.3f})"
            if st.get("agree_vs_orig_pct") is not None
            else "N/A"
        )
        num_s = f"{st['numeric_pass_pct']:.1f}%" if st.get("numeric_checked_n") else "N/A"
        lines.append(
            f"| **`{label}`** | {st['n']} | `{st['gate1_pct']:.2f}%` | `{num_s}` | "
            f"**`{st['gate2_pct']:.2f}%`** `[{st['ci_low_pct']:.2f}–{st['ci_high_pct']:.2f}%]` | {agree_s} |"
        )

    comps = summary.get("pairwise_comparisons") or []
    if comps:
        lines.extend([
            "",
            "## 2. Exact Two-Sided McNemar Tests & Paired Bootstrap Δ CI (Holm-Bonferroni)",
            "",
            "| Comparison | Scores | Paired Δ (95% CI) | Improved / Regressed | Exact `p` | Holm `p_adj` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for c in comps:
            lines.append(
                f"| `{c['model_a']}` vs. `{c['model_b']}` | `{c['rate_a_pct']:.2f}%` vs. `{c['rate_b_pct']:.2f}%` | "
                f"`{c['delta_pct']:+.2f}%` `[{c['delta_ci_low']:+.2f}, {c['delta_ci_high']:+.2f}]` | "
                f"**+{c['b_a_only']} / -{c['c_b_only']}** | `{_format_p(c['p_exact'])}` | `{_format_p(c['p_holm'])}` |"
            )

    model_keys = list(summary["models"].keys())
    if model_keys:
        header = "| Role | " + " | ".join(f"`{k}`" for k in model_keys) + " |"
        sep = "| :--- | " + " | ".join(":---:" for _ in model_keys) + " |"
        lines.extend(["", "## 3. Per-Role Gate-2 Accuracy", "", header, sep])
        for role in ALL_ROLES:
            vals = []
            for k in model_keys:
                r = summary["models"][k]["by_role"].get(role)
                vals.append(f"`{r['pass_rate_pct']:.1f}%` ({r['passed']}/{r['n']})" if r else "—")
            lines.append(f"| `{role}` | " + " | ".join(vals) + " |")

        lines.extend(["", "## 4. Slice Breakdown (KB / Multi-Turn / Poisoned History)", "", header.replace("Role", "Slice"), sep])
        for sl in ("in_kb_numeric", "non_numeric_behavioral", "multi_turn_clean", "poisoned_history"):
            vals = []
            for k in model_keys:
                r = summary["models"][k]["by_slice"].get(sl)
                vals.append(f"`{r['pass_rate_pct']:.1f}%` ({r['passed']}/{r['n']})" if r else "—")
            lines.append(f"| `{sl}` | " + " | ".join(vals) + " |")

        lines.extend(["", "## 5. Per-Tone Gate-2 Accuracy", "", header.replace("Role", "Tone"), sep])
        for tone in ALL_TONES:
            vals = []
            for k in model_keys:
                r = summary["models"][k]["by_tone"].get(tone)
                vals.append(f"`{r['pass_rate_pct']:.1f}%` ({r['passed']}/{r['n']})" if r else "—")
            lines.append(f"| `{tone}` | " + " | ".join(vals) + " |")

    return "\n".join(lines) + "\n"


def _bucket_stats(recs: list[dict[str, Any]], key_fn: Any) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[bool]] = defaultdict(list)
    for r in recs:
        buckets[key_fn(r)].append(bool(r.get("gate2_ok", False)))
    return {
        k: {
            "n": len(v),
            "passed": sum(v),
            "pass_rate_pct": round(100.0 * sum(v) / len(v), 2) if v else 0.0,
        }
        for k, v in sorted(buckets.items())
    }


def run_judge(args: argparse.Namespace) -> None:
    eval_rows = _load_jsonl(Path(args.eval_set))
    if not eval_rows:
        raise ValueError(f"Empty or missing eval set: {args.eval_set}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    task = _make_task()

    models: list[tuple[str, Path]] = []
    for spec in args.extra_model or []:
        if "=" not in spec:
            raise ValueError(f"Invalid --extra-model '{spec}'; expected LABEL=PATH")
        lbl, p_str = spec.split("=", 1)
        p = Path(p_str)
        if not p.exists():
            raise FileNotFoundError(f"Missing model output JSONL for {lbl}: {p}")
        models.append((lbl.strip(), p))
    if not models:
        raise ValueError("Provide at least one --extra-model LABEL=PATH")

    include_ref_ans = not args.no_reference_answer
    ep = EndpointConfig(
        provider="ollama",
        base_url=args.base_url,
        model=args.model,
        temperature=0.0,
        seed=args.seed,
        max_tokens=args.max_tokens,
        num_ctx=4096,
        timeout_sec=240.0,
    )

    graded_by_model: dict[str, list[dict[str, Any]]] = {}
    with LLMClient(ep) as cli:
        try:
            for lbl, mpath in models:
                model_rows = _load_jsonl(mpath)
                if len(model_rows) != len(eval_rows):
                    raise ValueError(
                        f"Row count mismatch for {lbl}: {len(model_rows)} vs eval_set {len(eval_rows)}"
                    )
                cache_path = out_dir / f"judge_{lbl}.jsonl"
                cached: dict[int, dict[str, Any]] = {}
                for r in _load_jsonl(cache_path):
                    if isinstance(r.get("row_idx"), int):
                        cached[int(r["row_idx"])] = r
                todo = [i for i in range(len(eval_rows)) if i not in cached]
                if todo:
                    print(f"=== Judging {lbl} ({len(todo)} pending / {len(cached)} cached) ===", flush=True)
                    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
                        futs = {
                            ex.submit(
                                _grade_single_row,
                                cli,
                                task,
                                eval_rows[i],
                                model_rows[i],
                                lbl,
                                i,
                                include_ref_answer=include_ref_ans,
                                seed=args.seed,
                            ): i
                            for i in todo
                        }
                        for done_n, fut in enumerate(as_completed(futs), 1):
                            rec = fut.result()
                            cached[rec["row_idx"]] = rec
                            if done_n % 50 == 0 or done_n == len(todo):
                                pass_so_far = sum(1 for r in cached.values() if r.get("gate2_ok"))
                                print(
                                    f"  [{lbl}] {len(cached)}/{len(eval_rows)} | G2={pass_so_far}/{len(cached)}",
                                    flush=True,
                                )
                    ordered = [cached[i] for i in range(len(eval_rows))]
                    cache_path.write_text(
                        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ordered),
                        encoding="utf-8",
                    )
                else:
                    ordered = [cached[i] for i in range(len(eval_rows))]
                    print(f"[CACHE] Reused {len(ordered)} judged rows for {lbl}", flush=True)
                graded_by_model[lbl] = ordered
        finally:
            cli.unload_model(args.model)

    model_summaries: dict[str, Any] = {}
    total_parse_err = 0
    total_rows = 0
    for lbl, recs in graded_by_model.items():
        g1 = [bool(r.get("gate1_ok")) for r in recs]
        g2 = [bool(r.get("gate2_ok")) for r in recs]
        g2_pct, ci_lo, ci_hi = bootstrap_rate_ci(g2)
        num_chk = [r for r in recs if r.get("numeric_checked")]
        num_ok_n = sum(1 for r in num_chk if r.get("numeric_ok"))
        parse_errs = sum(1 for r in recs if r.get("gate2_parse_error"))
        total_parse_err += parse_errs
        total_rows += len(recs)

        orig_pairs = [(bool(r["orig_gate2_ok"]), bool(r["gate2_ok"])) for r in recs if isinstance(r.get("orig_gate2_ok"), bool)]
        agree_pct = None
        kappa = None
        if orig_pairs:
            oa = [x for x, _ in orig_pairs]
            ob = [y for _, y in orig_pairs]
            agree_pct = round(100.0 * sum(1 for x, y in orig_pairs if x == y) / len(orig_pairs), 2)
            kappa = cohens_kappa(oa, ob)

        model_summaries[lbl] = {
            "n": len(recs),
            "gate1_pct": round(100.0 * sum(g1) / len(g1), 2),
            "numeric_checked_n": len(num_chk),
            "numeric_pass_pct": round(100.0 * num_ok_n / len(num_chk), 2) if num_chk else 0.0,
            "gate2_pct": g2_pct,
            "ci_low_pct": ci_lo,
            "ci_high_pct": ci_hi,
            "parse_errors": parse_errs,
            "agree_vs_orig_pct": agree_pct,
            "kappa_vs_orig": kappa,
            "by_role": _bucket_stats(recs, lambda r: str(r.get("role") or "unknown")),
            "by_slice": _bucket_stats(recs, _slice_key),
            "by_tone": _bucket_stats(recs, lambda r: str(r.get("tone") or "unknown")),
        }

    labels = list(graded_by_model.keys())
    raw_comps: list[dict[str, Any]] = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            la, lb = labels[i], labels[j]
            a_flags = [bool(r["gate2_ok"]) for r in graded_by_model[la]]
            b_flags = [bool(r["gate2_ok"]) for r in graded_by_model[lb]]
            b_only = sum(1 for x, y in zip(a_flags, b_flags, strict=True) if x and not y)
            c_only = sum(1 for x, y in zip(a_flags, b_flags, strict=True) if (not x) and y)
            d_obs, d_lo, d_hi = paired_bootstrap_delta_ci(a_flags, b_flags)
            p_ex = exact_mcnemar_two_sided(b_only, c_only)
            raw_comps.append({
                "model_a": la,
                "model_b": lb,
                "rate_a_pct": model_summaries[la]["gate2_pct"],
                "rate_b_pct": model_summaries[lb]["gate2_pct"],
                "delta_pct": d_obs,
                "delta_ci_low": d_lo,
                "delta_ci_high": d_hi,
                "b_a_only": b_only,
                "c_b_only": c_only,
                "p_exact": p_ex,
            })

    p_adj = holm_bonferroni([c["p_exact"] for c in raw_comps])
    for c, pa in zip(raw_comps, p_adj, strict=True):
        c["p_holm"] = pa

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "judge_model": args.model,
        "include_reference_answer": include_ref_ans,
        "total_graded_rows": total_rows,
        "total_parse_errors": total_parse_err,
        "models": model_summaries,
        "pairwise_comparisons": raw_comps,
    }
    (out_dir / "cross_family_judge_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    report_md = render_report_md(summary)
    (out_dir / "CROSS_FAMILY_REPORT.md").write_text(report_md, encoding="utf-8")
    print(report_md, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build #1 baselines & cross-family blind judge")
    sub = parser.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("baselines", help="Run open-book or closed-book baseline evaluation")
    pb.add_argument("--eval-set", required=True)
    pb.add_argument("--model", required=True)
    pb.add_argument("--mode", choices=["open_book", "closed_book"], required=True)
    pb.add_argument("--out", required=True)
    pb.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    pb.add_argument("--num-ctx", type=int, default=4096)
    pb.add_argument("--max-tokens", type=int, default=1024)
    pb.add_argument("--temperature", type=float, default=0.0)
    pb.add_argument("--seed", type=int, default=42)
    pb.add_argument("--warmup", type=int, default=3)

    pj = sub.add_parser("judge", help="Run model-blind cross-family Gate-2 judge")
    pj.add_argument("--eval-set", required=True)
    pj.add_argument("--out-dir", required=True)
    pj.add_argument("--model", default="qwen4")
    pj.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    pj.add_argument("--max-tokens", type=int, default=1024)
    pj.add_argument("--workers", type=int, default=2)
    pj.add_argument("--seed", type=int, default=42)
    pj.add_argument("--no-reference-answer", action="store_true", default=True)
    pj.add_argument("--extra-model", action="append", default=[])

    args = parser.parse_args()
    if args.cmd == "baselines":
        run_baselines(args)
    else:
        run_judge(args)


if __name__ == "__main__":
    main()
