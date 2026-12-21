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
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from tool_calling_task import (
    COMPACT_SYSTEM_PROMPT,
    extract_first_single_turn_call,
    format_hybrid_tool_system_prompt,
    parse_glaive_tool_schemas,
)

from minfit_llm.eval.leakage import LeakageGuard, normalize_text


def _approx_tokens(text: str) -> int:
    return max(1, len(text or "") // 4)


def schema_prop_signature(schema: dict[str, Any]) -> tuple[str, ...]:
    """Return a canonical sorted tuple of parameter property names for a tool schema."""
    props = (schema.get("parameters") or {}).get("properties") or {}
    if not isinstance(props, dict):
        return ()
    return tuple(sorted(str(k) for k in props))


_GENERIC_TOOL_VERBS = frozenset({
    "get", "fetch", "find", "search", "lookup", "retrieve", "check", "show",
    "list", "calculate", "compute", "convert", "create", "generate", "make",
})
_TOOL_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _stem_token(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "i"
    if len(tok) > 3 and tok.endswith("ie"):
        return tok[:-2] + "i"
    if len(tok) > 3 and tok.endswith("y"):
        return tok[:-1] + "i"
    if len(tok) > 5 and tok.endswith("ed"):
        return tok[:-2]
    if len(tok) > 4 and tok.endswith(("ches", "shes", "xes", "ses")):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us")):
        return tok[:-1]
    return tok


def _tool_semantic_tokens(tool_name: str) -> tuple[frozenset[str], frozenset[str]]:
    """Return (full_stemmed_tokens, core_noun_tokens) for synonym collision detection."""
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", (tool_name or "").replace("_", " "))
    raw = [_stem_token(t) for t in _TOOL_TOKEN_RE.findall(spaced.lower()) if t]
    full = frozenset(raw)
    nouns = frozenset(t for t in raw if t not in _GENERIC_TOOL_VERBS)
    return full, (nouns or full)


def _are_synonym_tools(name_a: str, name_b: str) -> bool:
    """True when two tool names collide semantically (e.g. search_recipe vs search_recipes, get_news vs get_news_headlines)."""
    full_a, noun_a = _tool_semantic_tokens(name_a)
    full_b, noun_b = _tool_semantic_tokens(name_b)
    if not full_a or not full_b:
        return False
    if full_a == full_b:
        return True
    return bool(noun_a and noun_b and (noun_a <= noun_b or noun_b <= noun_a) and noun_a & noun_b)


def cluster_by_jaccard(
    items: list[dict[str, Any]],
    threshold: float = 0.80,
) -> list[list[dict[str, Any]]]:
    """Group items via greedy leader clustering (avoids single-linkage chaining; all leaders have Jaccard < threshold)."""
    if not items:
        return []
    clusters: list[list[dict[str, Any]]] = []
    leader_tok_sets: list[frozenset[str]] = []
    leader_inv: dict[str, list[int]] = defaultdict(list)

    for it in items:
        ts = frozenset(normalize_text(str(it["user_q"]), strip_timestamps=True).split())
        if not ts:
            clusters.append([it])
            continue
        candidates: set[int] = set()
        for tok in ts:
            candidates.update(leader_inv.get(tok, ()))
        len_i = len(ts)
        best_idx = -1
        best_score = threshold
        for j in candidates:
            lts = leader_tok_sets[j]
            len_l = len(lts)
            # Necessary bound: |A∩B|/|A∪B| <= min(|A|,|B|)/max(|A|,|B|)
            if min(len_i, len_l) < threshold * max(len_i, len_l):
                continue
            inter = len(ts & lts)
            union = len_i + len_l - inter
            if union > 0:
                score = inter / union
                if score >= best_score:
                    best_score = score
                    best_idx = j
        if best_idx >= 0:
            clusters[best_idx].append(it)
        else:
            new_idx = len(leader_tok_sets)
            leader_tok_sets.append(ts)
            for tok in ts:
                leader_inv[tok].append(new_idx)
            clusters.append([it])
    return clusters


def split_tool_clusters(
    by_tool: dict[str, list[dict[str, Any]]],
    train_size: int,
    val_size: int,
    eval_size: int,
    rng: random.Random,
    fuzzy_threshold: float = 0.80,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Cluster each tool first so train/val/eval stay balanced AND zero-leakage (Jaccard < threshold)."""
    tools = sorted(by_tool)
    n_tools = max(1, len(tools))
    eval_cap = max(1, eval_size // n_tools)
    val_cap = max(1, val_size // n_tools) if val_size > 0 else 0
    max_train_per_tool = max(1, (train_size // n_tools) + 20)

    eval_pool: dict[str, list[dict[str, Any]]] = {}
    val_pool: dict[str, list[dict[str, Any]]] = {}
    train_pool: dict[str, list[dict[str, Any]]] = {}
    clusters_by_tool: dict[str, int] = {}

    for t in tools:
        clusters = cluster_by_jaccard(by_tool[t], threshold=fuzzy_threshold)
        rng.shuffle(clusters)
        c = len(clusters)
        clusters_by_tool[t] = c
        if c == 0:
            eval_pool[t], val_pool[t], train_pool[t] = [], [], []
            continue
        max_heldout = max(2, int(c * 0.45)) if c >= 5 else max(1, c - 1)
        n_eval_c = min(eval_cap, max(1, int(round(max_heldout * 0.67))))
        n_val_c = min(val_cap, max(0, max_heldout - n_eval_c)) if val_size > 0 else 0
        if c >= 2 and (c - n_eval_c - n_val_c) < 1:
            if n_val_c > 0:
                n_val_c = max(0, c - 1 - n_eval_c)
            if (c - n_eval_c - n_val_c) < 1:
                n_eval_c = max(1, c - 1)

        eval_clusters = clusters[:n_eval_c]
        val_clusters = clusters[n_eval_c : n_eval_c + n_val_c]
        train_clusters = clusters[n_eval_c + n_val_c :]
        for cl in train_clusters:
            rng.shuffle(cl)

        # Keep cl[0] as the true greedy leader (pairwise Jaccard < threshold across all eval & val)
        eval_pool[t] = [cl[0] for cl in eval_clusters]
        val_pool[t] = [cl[0] for cl in val_clusters]

        # Round-robin across train clusters up to max_train_per_tool
        t_items: list[dict[str, Any]] = []
        idx = 0
        while len(t_items) < max_train_per_tool and train_clusters:
            progressed = False
            for cl in train_clusters:
                if idx < len(cl):
                    t_items.append(cl[idx])
                    progressed = True
                    if len(t_items) >= max_train_per_tool:
                        break
            if not progressed:
                break
            idx += 1
        train_pool[t] = t_items

    eval_items, _ = _balanced_take_by_tool(eval_pool, eval_size, tools)
    test_guard = LeakageGuard([x["user_q"] for x in eval_items])
    dropped_val = 0
    clean_val_pool: dict[str, list[dict[str, Any]]] = {}
    for t in tools:
        kept_t, drop_t = test_guard.filter_clean_records(val_pool.get(t, []), lambda x: x["user_q"])
        clean_val_pool[t] = kept_t
        dropped_val += drop_t
    val_items, _ = _balanced_take_by_tool(clean_val_pool, max(0, val_size), tools)

    heldout_guard = LeakageGuard([x["user_q"] for x in eval_items] + [x["user_q"] for x in val_items])
    dropped_train = 0
    raw_train_count = sum(len(train_pool.get(t, [])) for t in tools)
    clean_train_pool: dict[str, list[dict[str, Any]]] = {}
    for t in tools:
        kept_t, drop_t = heldout_guard.filter_clean_records(train_pool.get(t, []), lambda x: x["user_q"])
        clean_train_pool[t] = kept_t
        dropped_train += drop_t
    train_items, _ = _balanced_take_by_tool(clean_train_pool, train_size, tools)

    rng.shuffle(eval_items)
    rng.shuffle(val_items)
    rng.shuffle(train_items)
    meta_stats: dict[str, Any] = {
        "dropped_val": dropped_val,
        "dropped_train": dropped_train,
        "raw_train_count": raw_train_count,
        "clusters_by_tool": clusters_by_tool,
    }
    return train_items, val_items, eval_items, meta_stats


def select_canonical_candidates(
    candidates: list[dict[str, Any]],
    top_k: int,
    canonical_schema_only: bool = True,
    dedupe_synonym_tools: bool = True,
    rank_by_clusters: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Deduplicate by canonical prompt, optionally enforce 1 schema/tool & drop synonym tool collisions."""
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for c in candidates:
        key = normalize_text(str(c["user_q"]), strip_timestamps=True)
        if not key or key in seen:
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

    if rank_by_clusters:
        by_tool_pool: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for c in pool:
            by_tool_pool[str(c["call"]["name"])].append(c)

        def _tool_rank_key(kv: tuple[str, list[dict[str, Any]]]) -> tuple[int, int, int, int, int, str]:
            name, rows = kv
            n_clusters = len(cluster_by_jaccard(rows, threshold=0.80))
            n_rows = len(rows)
            tier = 0 if (n_clusters >= 22 and n_rows >= 40) else 1
            return (tier, -min(n_clusters, 40), -min(n_rows, 120), -n_clusters, -n_rows, name)

        ordered_items = sorted(by_tool_pool.items(), key=_tool_rank_key)
        ordered_names = [name for name, _ in ordered_items]
    else:
        counts = Counter(str(c["call"]["name"]) for c in pool)
        ordered_names = [name for name, _cnt in counts.most_common()]

    selected_tools: list[str] = []
    for name in ordered_names:
        if len(selected_tools) >= top_k:
            break
        if dedupe_synonym_tools and any(_are_synonym_tools(name, prev) for prev in selected_tools):
            continue
        selected_tools.append(name)
    top_tools = set(selected_tools)
    filtered = [c for c in pool if str(c["call"]["name"]) in top_tools]
    catalog = {name: schema_lookup[name] for name in sorted(top_tools) if name in schema_lookup}
    return filtered, catalog


def _balanced_take_by_tool(
    by_tool: dict[str, list[dict[str, Any]]],
    target_total: int,
    tools: list[str],
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Take balanced per-tool quotas up to target_total, topping up round-robin from remaining pools."""
    if target_total <= 0 or not tools:
        return [], by_tool
    per_tool = max(1, target_total // len(tools))
    taken: list[dict[str, Any]] = []
    leftover: dict[str, list[dict[str, Any]]] = {}
    for t in tools:
        items = list(by_tool.get(t) or [])
        k = min(per_tool, len(items))
        taken.extend(items[:k])
        leftover[t] = items[k:]
    # Round-robin top-up if target_total wasn't met cleanly
    while len(taken) < target_total:
        progressed = False
        for t in tools:
            if len(taken) >= target_total:
                break
            if leftover.get(t):
                taken.append(leftover[t].pop(0))
                progressed = True
        if not progressed:
            break
    return taken[:target_total], leftover


def prepare_tool_calling(
    out_dir: Path,
    max_scan: int = 113000,
    top_k: int = 12,
    train_size: int = 720,
    eval_size: int = 120,
    val_size: int = 60,
    seed: int = 42,
    hybrid_top_k: int = 0,
    canonical_schema_only: bool = True,
    balanced_per_tool: bool = True,
    dedupe_synonym_tools: bool = True,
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
        dedupe_synonym_tools=dedupe_synonym_tools,
        rank_by_clusters=balanced_per_tool,
    )

    rng = random.Random(seed)
    tool_names = sorted(catalog)
    dropped_val = 0
    dropped_train = 0
    clusters_by_tool: dict[str, int] = {}
    if balanced_per_tool and tool_names:
        by_tool: dict[str, list[dict[str, Any]]] = {t: [] for t in tool_names}
        for item in unique:
            by_tool[str(item["call"]["name"])].append(item)
        train_items, val_items, eval_items, split_stats = split_tool_clusters(
            by_tool,
            train_size=train_size,
            val_size=max(0, val_size),
            eval_size=eval_size,
            rng=rng,
            fuzzy_threshold=0.80,
        )
        dropped_val = int(split_stats["dropped_val"])
        dropped_train = int(split_stats["dropped_train"])
        raw_train_count = int(split_stats["raw_train_count"])
        clusters_by_tool = dict(split_stats["clusters_by_tool"])
    else:
        rng.shuffle(unique)
        need = train_size + eval_size + max(0, val_size)
        if len(unique) < eval_size + max(0, val_size) + 1:
            raise RuntimeError(
                f"Only {len(unique)} unique rows found for top_k={top_k} "
                f"(canonical_schema_only={canonical_schema_only}) in first {max_scan} rows; "
                "increase --max-scan or --top-k."
            )
        eval_items = unique[:eval_size]
        val_items = unique[eval_size : eval_size + max(0, val_size)]
        raw_train_items = unique[eval_size + max(0, val_size) : min(need, len(unique))]
        raw_train_count = len(raw_train_items)

        test_guard = LeakageGuard([x["user_q"] for x in eval_items])
        val_items, dropped_val = test_guard.filter_clean_records(val_items, lambda x: x["user_q"])
        all_heldout_prompts = [x["user_q"] for x in eval_items] + [x["user_q"] for x in val_items]
        guard = LeakageGuard(all_heldout_prompts)
        train_items, dropped_train = guard.filter_clean_records(raw_train_items, lambda x: x["user_q"])
        if not train_items:
            extra_pool = unique[min(need, len(unique)) :]
            extra_clean, extra_drop = guard.filter_clean_records(extra_pool, lambda x: x["user_q"])
            train_items.extend(extra_clean[:train_size])
            dropped_train += extra_drop
    if not train_items:
        raise RuntimeError("0 clean training rows remained after LeakageGuard filtering.")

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
        if split_name in {"eval", "val"}:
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
    val_path = out_dir / "val.jsonl"

    with train_path.open("w", encoding="utf-8") as f:
        for item in train_items:
            f.write(json.dumps(_row(item, "train"), ensure_ascii=False) + "\n")
    with eval_path.open("w", encoding="utf-8") as f:
        for item in eval_items:
            f.write(json.dumps(_row(item, "eval"), ensure_ascii=False) + "\n")
    if val_items:
        with val_path.open("w", encoding="utf-8") as f:
            for item in val_items:
                f.write(json.dumps(_row(item, "val"), ensure_ascii=False) + "\n")

    avg_full = sum(x["full_sys_tokens"] for x in eval_items) / len(eval_items)
    avg_cmp = sum(_approx_tokens(_student_sys(x)) for x in eval_items) / len(eval_items)
    red_pct = 100.0 * (1.0 - avg_cmp / avg_full) if avg_full > 0 else 0.0
    stats_payload: dict[str, object] = {
        "dataset": "glaiveai/glaive-function-calling-v2",
        "top_k": len(catalog),
        "canonical_schema_only": bool(canonical_schema_only),
        "dedupe_synonym_tools": bool(dedupe_synonym_tools),
        "balanced_per_tool": bool(balanced_per_tool),
        "hybrid_top_k": int(hybrid_top_k),
        "n_train": len(train_items),
        "n_train_raw": raw_train_count,
        "n_train_dropped_leakage": dropped_train,
        "n_val": len(val_items),
        "n_val_dropped_leakage": dropped_val,
        "n_eval": len(eval_items),
        "clusters_by_tool": dict(sorted(clusters_by_tool.items())),
        "per_tool_train_counts": dict(sorted(Counter(str(x["call"]["name"]) for x in train_items).items())),
        "per_tool_val_counts": dict(sorted(Counter(str(x["call"]["name"]) for x in val_items).items())),
        "per_tool_eval_counts": dict(sorted(Counter(str(x["call"]["name"]) for x in eval_items).items())),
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
    print(
        f"Wrote {len(train_items)} train (dropped {dropped_train} overlaps) | "
        f"{len(val_items)} val | {len(eval_items)} eval -> {out_dir}"
    )
    print(f"Avg system tokens: full={avg_full:.1f} vs compact={avg_cmp:.1f} ({red_pct:.1f}% reduction)")
    return train_path, eval_path, catalog_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Glaive v2 function-calling benchmark")
    parser.add_argument("--out-dir", type=Path, default=Path("data/tool_calling"))
    parser.add_argument("--max-scan", type=int, default=113000)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--train-size", type=int, default=720)
    parser.add_argument("--val-size", type=int, default=60)
    parser.add_argument("--eval-size", type=int, default=120)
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
    parser.add_argument(
        "--allow-synonym-tools",
        action="store_true",
        help="Disable synonym tool-name deduplication (e.g. search_recipe vs search_recipes).",
    )
    parser.add_argument(
        "--unbalanced",
        action="store_true",
        help="Disable balanced per-tool quotas across train/val/eval.",
    )
    args = parser.parse_args()
    prepare_tool_calling(
        args.out_dir,
        max_scan=args.max_scan,
        top_k=args.top_k,
        train_size=args.train_size,
        val_size=args.val_size,
        eval_size=args.eval_size,
        seed=args.seed,
        hybrid_top_k=args.hybrid_top_k,
        canonical_schema_only=not args.allow_mutated_schemas,
        balanced_per_tool=not args.unbalanced,
        dedupe_synonym_tools=not args.allow_synonym_tools,
    )


if __name__ == "__main__":
    main()
