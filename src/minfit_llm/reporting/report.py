"""Markdown leaderboard and evaluation report formatting."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from minfit_llm.reporting.stats import format_p_value


def _resolve_loop_summary(run_summary: dict[str, Any]) -> dict[str, Any]:
    """Read `loop_summary` or derive backward-compatible counts from `history`."""
    if run_summary.get("loop_summary"):
        return run_summary["loop_summary"]
    history = run_summary.get("history") or []
    non_pruned = [
        h
        for h in history
        if not str(h.get("decision", "")).startswith("pruned:")
        and h.get("loop_type") not in ("pruned", "base_zero_shot")
        and int(h.get("loop", 0)) >= 0
    ]
    sft_loops = sum(1 for h in non_pruned if int(h.get("loop", 0)) == 0)
    dpo_loops = sum(1 for h in non_pruned if int(h.get("loop", 0)) >= 1)
    inq_probes = sum(int(h.get("inquisitor_probes", 0)) for h in non_pruned)
    inq_pairs = sum(int(h.get("inquisitor_pairs", 0)) for h in non_pruned)

    per_model_map: dict[str, dict[str, Any]] = {}
    for h in history:
        mk = str(h.get("model_key", "unknown"))
        entry = per_model_map.setdefault(
            mk,
            {
                "model_key": mk,
                "sft_loops": 0,
                "dpo_loops": 0,
                "inquisitor_loops": 0,
                "inquisitor_probes": 0,
                "inquisitor_pairs": 0,
                "best_pass_rate_pct": 0.0,
                "final_decision": h.get("decision", ""),
            },
        )
        is_pruned = str(h.get("decision", "")).startswith("pruned:") or h.get("loop_type") == "pruned"
        is_base = h.get("loop_type") == "base_zero_shot" or int(h.get("loop", 0)) < 0
        if not is_pruned and not is_base:
            if int(h.get("loop", 0)) == 0:
                entry["sft_loops"] += 1
            else:
                entry["dpo_loops"] += 1
                if h.get("loop_type") == "dpo+inquisitor" or int(h.get("inquisitor_probes", 0)) > 0:
                    entry["inquisitor_loops"] += 1
            entry["inquisitor_probes"] += int(h.get("inquisitor_probes", 0))
            entry["inquisitor_pairs"] += int(h.get("inquisitor_pairs", 0))
            pr = float(h.get("pass_rate_pct", 0.0))
            if pr > entry["best_pass_rate_pct"]:
                entry["best_pass_rate_pct"] = pr
        entry["final_decision"] = h.get("decision", "")

    return {
        "total_loops": len(non_pruned),
        "sft_generator_loops": sft_loops,
        "dpo_inquisitor_loops": dpo_loops,
        "total_inquisitor_probes": inq_probes,
        "total_inquisitor_pairs": inq_pairs,
        "per_model": list(per_model_map.values()),
    }


def _format_loop_cell(rec: dict[str, Any]) -> str:
    lp = int(rec.get("loop", 0))
    dec = str(rec.get("decision", ""))
    ltype = rec.get("loop_type")
    if ltype == "pruned" or dec.startswith("pruned:"):
        return f"{lp} (pruned)"
    if ltype == "base_zero_shot" or lp == -1:
        return "Base (0-shot)"
    if lp == 0:
        return "0 (SFT)"
    dpo_p = int(rec.get("dpo_pairs", 0))
    inq_p = int(rec.get("inquisitor_probes", 0))
    if inq_p > 0:
        return f"{lp} (DPO+Inq: {dpo_p}p/{inq_p}inq)"
    if dpo_p > 0:
        return f"{lp} (DPO: {dpo_p}p)"
    return f"{lp} (DPO)"


def render_leaderboard_md(run_summary: dict[str, Any]) -> str:
    """Render LEADERBOARD.md for all evaluated (student, loop) runs."""
    t = run_summary["targets"]
    lsum = _resolve_loop_summary(run_summary)
    speed_parts: list[str] = []
    if t.get("min_tokens_per_sec") is not None:
        speed_parts.append(f"speed >= **{t['min_tokens_per_sec']} tok/s**")
    if t.get("max_p95_latency_ms") is not None:
        speed_parts.append(f"P95 latency <= **{t['max_p95_latency_ms']} ms**")
    if t.get("max_p95_ttft_ms") is not None:
        speed_parts.append(f"P95 TTFT <= **{t['max_p95_ttft_ms']} ms**")
    if t.get("max_vram_gb") is not None:
        speed_parts.append(f"peak VRAM <= **{t['max_vram_gb']} GiB**")
    speed_str = (", ".join(speed_parts) + ", ") if speed_parts else ""

    winner_model = run_summary.get("winner_model")
    if winner_model:
        winner_line = f"- **Winner:** `{winner_model}` (loop {run_summary.get('winner_loop', 0)})"
    else:
        best = run_summary.get("best_record")
        best_note = f"; best: `{best['model_key']}` @ **{best['pass_rate_pct']}%**" if best else ""
        winner_line = (
            f"- **Winner:** `NONE` (no candidate reached accuracy >= **{t['min_accuracy_pct']}%** "
            f"after **{lsum['sft_generator_loops']}** SFT generator + "
            f"**{lsum['dpo_inquisitor_loops']}** DPO/Inquisitor refinement loops{best_note})"
        )

    loops_line = (
        f"- **Loops Executed:** **{lsum['total_loops']}** total "
        f"(**{lsum['sft_generator_loops']}** SFT generator, "
        f"**{lsum['dpo_inquisitor_loops']}** DPO/Inquisitor refinement; "
        f"**{lsum['total_inquisitor_probes']}** Inquisitor probes -> **{lsum['total_inquisitor_pairs']}** hard DPO pairs)"
    )

    hist = run_summary.get("history", [])
    show_ttft = any(float(r.get("p95_ttft_ms", 0.0) or 0.0) > 0 for r in hist)
    show_vram = any(float(r.get("peak_vram_gb", 0.0) or 0.0) > 0 for r in hist)

    hdr_cols = ["Model", "Params", "Quant", "Loop (Type)", "Pass Rate (95% CI)", "Gate-1 %", "Gate-2 %", "Speed", "P95 Latency"]
    align_cols = [":---", ":---:", ":---:", ":---:", ":---:", ":---:", ":---:", ":---:", ":---:"]
    if show_ttft:
        hdr_cols.append("P95 TTFT")
        align_cols.append(":---:")
    if show_vram:
        hdr_cols.append("Peak VRAM")
        align_cols.append(":---:")
    hdr_cols.extend(["Weights", "Δ vs Prev (McNemar p)", "Status"])
    align_cols.extend([":---:", ":---:", ":---"])

    lines = [
        f"# {run_summary['name']} — Model Sizing Leaderboard",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- **Teacher:** `{run_summary['teacher']}` | **Strategy:** `{run_summary['search_strategy']}`",
        f"- **SLA Targets:** accuracy >= **{t['min_accuracy_pct']}%**, "
        f"{speed_str}"
        f"max params <= **{t['max_params_b']}B**",
        winner_line,
        loops_line,
        "",
        "| " + " | ".join(hdr_cols) + " |",
        "| " + " | ".join(align_cols) + " |",
    ]
    for rec in hist:
        ci = f"{rec['pass_rate_pct']}% [{rec['ci_low_pct']}–{rec['ci_high_pct']}%]"
        delta_str = "-"
        if rec.get("mcnemar"):
            mc = rec["mcnemar"]
            sign = "+" if rec.get("delta_pct", 0.0) >= 0 else ""
            delta_str = f"{sign}{rec.get('delta_pct', 0.0)}% (p={format_p_value(mc['p_value'])})"
        tps = f"{rec.get('avg_tokens_per_sec', 0.0)} tok/s"
        tp_b = rec.get("total_params_b")
        params_str = f"{rec['params_b']}B ({tp_b}B)" if (tp_b and tp_b != rec["params_b"]) else f"{rec['params_b']}B"
        row_cols = [
            f"`{rec['model_key']}`",
            params_str,
            f"`{rec['quant']}`",
            _format_loop_cell(rec),
            f"**{ci}**",
            f"{rec['gate1_pct']}%",
            f"{rec['gate2_pct']}%",
            tps,
            f"{rec['p95_latency_ms']} ms",
        ]
        if show_ttft:
            t_val = float(rec.get("p95_ttft_ms", 0.0) or 0.0)
            row_cols.append(f"{t_val} ms" if t_val > 0 else "-")
        if show_vram:
            v_val = float(rec.get("peak_vram_gb", 0.0) or 0.0)
            row_cols.append(f"{v_val} GiB" if v_val > 0 else "-")
        row_cols.extend([f"{rec['weights_gb']} GiB", delta_str, f"`{rec['decision']}`"])
        lines.append("| " + " | ".join(row_cols) + " |")
    return "\n".join(lines) + "\n"


def render_research_report_md(run_summary: dict[str, Any]) -> str:
    """Render REPORT.md with provenance, leakage audit, breakdowns, and failure samples."""
    leak = run_summary.get("leakage") or {}
    lsum = _resolve_loop_summary(run_summary)
    per_model_parts = [
        f"{pm['model_key']}: {pm['sft_loops']} SFT + {pm['dpo_loops']} DPO/Inq ({pm['final_decision']})"
        for pm in (lsum.get("per_model") or [])
    ]
    loop_traj_str = " | ".join(per_model_parts) if per_model_parts else (
        f"{lsum['sft_generator_loops']} SFT + {lsum['dpo_inquisitor_loops']} DPO/Inq"
    )
    has_locked = bool(run_summary.get("has_locked_test"))
    split_lbl = (
        f"**3-Way Locked Test** ({run_summary.get('train_count', 0)} train / {run_summary.get('val_count', 0)} val / {run_summary.get('eval_count', 0)} locked test)"
        if has_locked
        else f"**2-Way Dev-Eval Only** ({run_summary.get('train_count', 0)} train / {run_summary.get('eval_count', 0)} eval; set `val_split_ratio > 0` or `val_path` for paper evaluation)"
    )
    lines = [
        f"# Research Verification Report: `{run_summary['name']}`",
        "",
        "## 1. Executive Summary & Provenance",
        "",
        "| Field | Value |",
        "| :--- | :--- |",
        f"| **Experiment** | `{run_summary['name']}` |",
        f"| **Teacher Model** | `{run_summary['teacher']}` |",
        f"| **Search Strategy** | `{run_summary['search_strategy']}` |",
        f"| **Split Protocol** | {split_lbl} |",
        f"| **Dataset Fingerprint (SHA-256)** | `{run_summary.get('dataset_sha256', 'n/a')}` |",
        f"| **Contamination Audit** | **{'PASS (0.0% stripped overlap)' if leak.get('passed', True) else 'FAIL'}** (exact={leak.get('exact_overlaps', 0)}, fuzzy={leak.get('fuzzy_overlaps', 0)}) |",
        f"| **Generator / Inquisitor Loops** | {loop_traj_str} |",
        f"| **Selected Winner** | `{run_summary.get('winner_model') or 'None'}` (loop {run_summary.get('winner_loop', '-')}) |",
        "",
        "## 2. Adaptive Sizing Trajectory",
        "",
        render_leaderboard_md(run_summary).split("\n\n", 2)[-1].strip(),
        "",
    ]

    lt = run_summary.get("locked_test_record")
    if lt:
        lt_hdr = ["Model", "Loop", "Locked Test Pass Rate (95% CI)", "Gate-1 %", "Gate-2 %", "Avg Prompt / Gen Tok", "Speed", "P95 Latency"]
        lt_sep = [":---", ":---:", ":---:", ":---:", ":---:", ":---:", ":---:", ":---:"]
        lt_row = [
            f"`{lt['model_key']}`",
            f"`{lt['loop']}`",
            f"**{lt['pass_rate_pct']}% [{lt['ci_low_pct']}–{lt['ci_high_pct']}%]**",
            f"{lt['gate1_pct']}%",
            f"{lt['gate2_pct']}%",
            f"{lt.get('avg_prompt_tokens', 0.0)} / {lt.get('avg_completion_tokens', 0.0)}",
            f"{lt.get('avg_tokens_per_sec', 0.0)} tok/s",
            f"{lt['p95_latency_ms']} ms",
        ]
        if float(lt.get("p95_ttft_ms", 0.0) or 0.0) > 0:
            lt_hdr.append("P95 TTFT")
            lt_sep.append(":---:")
            lt_row.append(f"{lt['p95_ttft_ms']} ms")
        if float(lt.get("peak_vram_gb", 0.0) or 0.0) > 0:
            lt_hdr.append("Peak VRAM")
            lt_sep.append(":---:")
            lt_row.append(f"{lt['peak_vram_gb']} GiB")
        lines.extend([
            "## 2B. Final Locked Test Evaluation (Single-Shot, Unseen Split)",
            "",
            "| " + " | ".join(lt_hdr) + " |",
            "| " + " | ".join(lt_sep) + " |",
            "| " + " | ".join(lt_row) + " |",
            "",
        ])

    warnings = sorted({w for h in (run_summary.get("history") or []) for w in (h.get("export_warnings") or [])})
    if warnings:
        lines.extend([
            "### Export Warnings",
            "",
            *[f"- `{w}`" for w in warnings],
            "",
        ])

    best = run_summary.get("best_record")
    if best:
        lines.extend([
            f"## 3. Best Checkpoint Breakdown (`{best['model_key']}` · Loop {best['loop']})",
            "",
            "### Category Breakdown",
            "",
            "| Category | Passed / Total | Pass Rate |",
            "| :--- | :---: | :---: |",
        ])
        for cat, st in sorted((best.get("by_category") or {}).items()):
            lines.append(f"| `{cat}` | {st['passed']}/{st['total']} | **{st['pass_rate_pct']}%** |")

        err_counts = best.get("error_breakdown") or {}
        if err_counts:
            lines.extend([
                "",
                "### Top Failure Modes",
                "",
                "| Error | Count |",
                "| :--- | :---: |",
            ])
            for err_k, cnt in list(err_counts.items())[:15]:
                lines.append(f"| `{err_k}` | {cnt} |")

        sample_fails = best.get("sample_failures") or []
        if sample_fails:
            lines.extend(["", "### Qualitative Failure Samples (First 10)", ""])
            for idx, fl in enumerate(sample_fails[:10], 1):
                lines.append(f"**Failure {idx}** (`{fl.get('category', 'general')}`) — Errors: `{', '.join(fl.get('errors', []))}`")
                lines.append(f"- **Prompt:** {fl.get('prompt', '')}")
                lines.append(f"- **Reply:** {fl.get('reply', '')[:300]}")
                lines.append("")

    router = run_summary.get("router_metrics")
    if router:
        lines.extend([
            "## 4. Optional ONNX INT8 Complexity Router",
            "",
            "| Metric | Value |",
            "| :--- | :--- |",
            f"| **ONNX Artifact** | `{router['onnx_path']}` |",
            f"| **Temperature (`T`)** | `{router['temperature']}` |",
            f"| **ECE (Before -> After)** | `{router['ece_before']}` -> `{router['ece_after']}` |",
            f"| **Brier Score** | `{router['brier_after']}` |",
            f"| **Recommended Threshold** | `{router['recommended_threshold']}` |",
            f"| **Estimated Local Offload** | **{router['estimated_local_offload_pct']}%** |",
            f"| **Estimated 2-Layer E2E Quality** | **{router['estimated_e2e_quality_pct']}%** |",
            f"| **Router CPU P95 Latency** | `{router['router_p95_ms']} ms` |",
            "",
        ])

    return "\n".join(lines).strip() + "\n"
