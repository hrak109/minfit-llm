"""Prepare free, Apache-2.0 `glaiveai/glaive-function-calling-v2` splits + tool catalog.

Builds a leakage-free train/eval benchmark plus `tool_catalog.json` (top-K tool schemas)
so you can run an apples-to-apples WITH vs. WITHOUT `reference_knowledge_path` ablation.

Usage:
    python examples/tool_calling_benchmark/prepare_tool_calling.py \
        --out-dir data/tool_calling --max-scan 30000 --top-k 25 --train-size 1200 --eval-size 500
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from tool_calling_task import (
    COMPACT_SYSTEM_PROMPT,
    extract_first_single_turn_call,
    format_hybrid_tool_system_prompt,
    parse_glaive_tool_schemas,
)


def _approx_tokens(text: str) -> int:
    return max(1, len(text or "") // 4)


def prepare_tool_calling(
    out_dir: Path,
    max_scan: int = 30000,
    top_k: int = 25,
    train_size: int = 1200,
    eval_size: int = 500,
    seed: int = 42,
    hybrid_top_k: int = 0,
) -> tuple[Path, Path, Path]:
    from datasets import load_dataset

    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("glaiveai/glaive-function-calling-v2", split=f"train[:{max_scan}]")

    candidates: list[dict] = []
    schema_by_name: dict[str, dict] = {}
    tool_counts: Counter[str] = Counter()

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
        schema_by_name.setdefault(tool_name, matching[0])
        tool_counts[tool_name] += 1
        candidates.append({
            "user_q": user_q,
            "call": call_obj,
            "full_sys": sys_txt.strip(),
            "full_sys_tokens": _approx_tokens(sys_txt),
            "compact_sys_tokens": _approx_tokens(COMPACT_SYSTEM_PROMPT),
        })

    top_tools = {name for name, _ in tool_counts.most_common(top_k)}
    filtered = [c for c in candidates if c["call"]["name"] in top_tools]

    # Deduplicate by normalized user prompt to guarantee zero train/eval overlap
    seen: set[str] = set()
    unique: list[dict] = []
    for c in filtered:
        key = " ".join(c["user_q"].lower().split())
        if key in seen:
            continue
        seen.add(key)
        unique.append(c)

    rng = random.Random(seed)
    rng.shuffle(unique)
    need = train_size + eval_size
    if len(unique) < need:
        raise RuntimeError(
            f"Only {len(unique)} unique rows found for top_k={top_k} in first {max_scan} rows; "
            "increase --max-scan or --top-k."
        )
    eval_items = unique[:eval_size]
    train_items = unique[eval_size:need]

    catalog_path = out_dir / "tool_catalog.json"
    catalog = {name: schema_by_name[name] for name in sorted(top_tools) if name in schema_by_name}
    catalog_path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def _student_sys(item: dict) -> str:
        if hybrid_top_k > 0:
            return format_hybrid_tool_system_prompt(item["user_q"], catalog, top_k=hybrid_top_k)
        return COMPACT_SYSTEM_PROMPT

    def _row(item: dict, split_name: str) -> dict:
        ans = json.dumps(item["call"], ensure_ascii=False, separators=(",", ":"))
        sys_prompt = _student_sys(item)
        meta: dict = {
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
    print(f"Selected top {len(catalog)} tools -> {catalog_path}")
    print(f"Wrote {len(train_items)} train -> {train_path} | {len(eval_items)} eval -> {eval_path}")
    print(f"Avg system tokens: full={avg_full:.1f} vs compact={avg_cmp:.1f} ({red_pct:.1f}% reduction)")
    return train_path, eval_path, catalog_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Glaive v2 function-calling benchmark")
    parser.add_argument("--out-dir", type=Path, default=Path("data/tool_calling"))
    parser.add_argument("--max-scan", type=int, default=30000)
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
    args = parser.parse_args()
    prepare_tool_calling(
        args.out_dir,
        max_scan=args.max_scan,
        top_k=args.top_k,
        train_size=args.train_size,
        eval_size=args.eval_size,
        seed=args.seed,
        hybrid_top_k=args.hybrid_top_k,
    )


if __name__ == "__main__":
    main()
