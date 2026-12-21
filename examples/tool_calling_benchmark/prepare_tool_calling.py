"""Prepare free, Apache-2.0 `glaiveai/glaive-function-calling-v2` splits + tool catalog.

By default (`canonical_schema_only=True`), filters each top-K tool to its single most
frequent parameter schema so the benchmark reflects real production APIs (where a tool
name has one fixed contract) rather than unlearnable per-row parameter renames.

Usage:
    python examples/tool_calling_benchmark/prepare_tool_calling.py \
        --out-dir data/tool_calling --max-scan 113000 --top-k 25 --train-size 1200 --eval-size 500
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from tool_calling_task import (
    COMPACT_SYSTEM_PROMPT,
    extract_first_single_turn_call,
    format_hybrid_tool_system_prompt,
    parse_glaive_tool_schemas,
)


def _approx_tokens(text: str) -> int:
    return max(1, len(text or "") // 4)


def schema_prop_signature(schema: dict[str, Any]) -> tuple[str, ...]:
    """Return a canonical sorted tuple of parameter property names for a tool schema."""
    props = (schema.get("parameters") or {}).get("properties") or {}
    if not isinstance(props, dict):
        return ()
    return tuple(sorted(str(k) for k in props))


def select_canonical_candidates(
    candidates: list[dict[str, Any]],
    top_k: int,
    canonical_schema_only: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Deduplicate by user prompt, optionally enforce 1 canonical schema/tool, and keep top-K tools."""
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for c in candidates:
        key = " ".join(str(c["user_q"]).lower().split())
        if key in seen:
            continue
        seen.add(key)
        unique.append(c)

    if canonical_schema_only:
        by_tool_sig: dict[str, dict[tuple[str, ...], list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        for c in unique:
            tname = str(c["call"]["name"])
            sig = schema_prop_signature(c["schema"])
            by_tool_sig[tname][sig].append(c)

        canonical_rows: list[dict[str, Any]] = []
        canon_schema_by_tool: dict[str, dict[str, Any]] = {}
        for tname, sig_map in by_tool_sig.items():
            best_sig, best_rows = max(sig_map.items(), key=lambda item: (len(item[1]), item[0]))
            _ = best_sig
            canonical_rows.extend(best_rows)
            canon_schema_by_tool[tname] = best_rows[0]["schema"]
        pool = canonical_rows
        schema_lookup = canon_schema_by_tool
    else:
        pool = unique
        schema_lookup = {}
        for c in pool:
            schema_lookup.setdefault(str(c["call"]["name"]), c["schema"])

    counts = Counter(str(c["call"]["name"]) for c in pool)
    top_tools = {name for name, _ in counts.most_common(top_k)}
    filtered = [c for c in pool if str(c["call"]["name"]) in top_tools]
    catalog = {name: schema_lookup[name] for name in sorted(top_tools) if name in schema_lookup}
    return filtered, catalog


def prepare_tool_calling(
    out_dir: Path,
    max_scan: int = 113000,
    top_k: int = 25,
    train_size: int = 1200,
    eval_size: int = 500,
    seed: int = 42,
    hybrid_top_k: int = 0,
    canonical_schema_only: bool = True,
) -> tuple[Path, Path, Path]:
    from datasets import load_dataset

    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("glaiveai/glaive-function-calling-v2", split=f"train[:{max_scan}]")

    candidates: list[dict[str, Any]] = []
    for row in ds:
        sys_txt = str(row.get("system") or "")
        chat_txt = str(row.get("chat") or "")
        extracted = extract_first_single_turn_call(chat_txt)
        if extracted is None:
            continue
        user_q, call_obj = extracted
        schemas = parse_glaive_tool_schemas(sys_txt)
        if not schemas or not user_q:
            continue
        tool_name = call_obj["name"]
        matching = [sc for sc in schemas if sc.get("name") == tool_name]
        if not matching:
            continue
        candidates.append({
            "user_q": user_q,
            "call": call_obj,
            "schema": matching[0],
            "full_sys": sys_txt.strip(),
            "full_sys_tokens": _approx_tokens(sys_txt),
            "compact_sys_tokens": _approx_tokens(COMPACT_SYSTEM_PROMPT),
        })

    unique, catalog = select_canonical_candidates(
        candidates,
        top_k=top_k,
        canonical_schema_only=canonical_schema_only,
    )

    rng = random.Random(seed)
    rng.shuffle(unique)
    need = train_size + eval_size
    if len(unique) < need:
        raise RuntimeError(
            f"Only {len(unique)} unique rows found for top_k={top_k} "
            f"(canonical_schema_only={canonical_schema_only}) in first {max_scan} rows; "
            "increase --max-scan or --top-k."
        )
    eval_items = unique[:eval_size]
    train_items = unique[eval_size:need]

    catalog_path = out_dir / "tool_catalog.json"
    catalog_path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def _student_sys(item: dict[str, Any]) -> str:
        if hybrid_top_k > 0:
            return format_hybrid_tool_system_prompt(item["user_q"], catalog, top_k=hybrid_top_k)
        return COMPACT_SYSTEM_PROMPT

    def _row(item: dict[str, Any], split_name: str) -> dict[str, Any]:
        ans = json.dumps(item["call"], ensure_ascii=False, separators=(",", ":"))
        sys_prompt = _student_sys(item)
        meta: dict[str, Any] = {
            "category": item["call"]["name"],
            "split": split_name,
        }
        if split_name == "eval":
            meta["full_system_prompt"] = item["full_sys"]
        return {
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": item["user_q"]},
                {"role": "assistant", "content": ans},
            ],
            "meta": meta,
        }

    train_path = out_dir / "train.jsonl"
    eval_path = out_dir / "eval.jsonl"

    with train_path.open("w", encoding="utf-8") as f:
        for item in train_items:
            f.write(json.dumps(_row(item, "train"), ensure_ascii=False) + "\n")
    with eval_path.open("w", encoding="utf-8") as f:
        for item in eval_items:
            f.write(json.dumps(_row(item, "eval"), ensure_ascii=False) + "\n")

    avg_full = sum(x["full_sys_tokens"] for x in eval_items) / len(eval_items)
    avg_cmp = sum(_approx_tokens(_student_sys(x)) for x in eval_items) / len(eval_items)
    red_pct = 100.0 * (1.0 - avg_cmp / avg_full) if avg_full > 0 else 0.0
    stats_payload: dict[str, object] = {
        "dataset": "glaiveai/glaive-function-calling-v2",
        "top_k": len(catalog),
        "canonical_schema_only": bool(canonical_schema_only),
        "hybrid_top_k": int(hybrid_top_k),
        "n_train": len(train_items),
        "n_eval": len(eval_items),
        "avg_full_sys_tokens": round(avg_full, 1),
        "avg_compact_sys_tokens": round(avg_cmp, 1),
        "token_reduction_pct": round(red_pct, 1),
    }
    if hybrid_top_k > 0:
        stats_payload["avg_hybrid_sys_tokens"] = round(avg_cmp, 1)
    stats_path = out_dir / "eval_stats.json"
    stats_path.write_text(json.dumps(stats_payload, indent=2) + "\n", encoding="utf-8")
    mode_lbl = "canonical single-schema" if canonical_schema_only else "all raw schemas"
    print(f"Selected top {len(catalog)} tools ({mode_lbl}) -> {catalog_path}")
    print(f"Wrote {len(train_items)} train -> {train_path} | {len(eval_items)} eval -> {eval_path}")
    print(f"Avg system tokens: full={avg_full:.1f} vs compact={avg_cmp:.1f} ({red_pct:.1f}% reduction)")
    return train_path, eval_path, catalog_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Glaive v2 function-calling benchmark")
    parser.add_argument("--out-dir", type=Path, default=Path("data/tool_calling"))
    parser.add_argument("--max-scan", type=int, default=113000)
    parser.add_argument("--top-k", type=int, default=25)
    parser.add_argument("--train-size", type=int, default=1200)
    parser.add_argument("--eval-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--hybrid-top-k",
        type=int,
        default=0,
        help="When >0, retrieve top-k compact tool signatures per prompt via 0 ms lexical IDF.",
    )
    parser.add_argument(
        "--allow-mutated-schemas",
        action="store_true",
        help="Disable canonical single-schema filtering and keep conflicting schemas per tool name.",
    )
    args = parser.parse_args()
    prepare_tool_calling(
        args.out_dir,
        max_scan=args.max_scan,
        top_k=args.top_k,
        train_size=args.train_size,
        eval_size=args.eval_size,
        seed=args.seed,
        hybrid_top_k=args.hybrid_top_k,
        canonical_schema_only=not args.allow_mutated_schemas,
    )


if __name__ == "__main__":
    main()
