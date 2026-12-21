"""Unit tests for the public Glaive v2 function-calling benchmark TaskSpec."""
from __future__ import annotations

import importlib.util
from pathlib import Path

from minfit_llm.config import ExperimentConfig
from minfit_llm.task import TaskSample

_TASK_FILE = Path(__file__).resolve().parents[1] / "examples" / "tool_calling_benchmark" / "tool_calling_task.py"
_SPEC = importlib.util.spec_from_file_location("tool_calling_task_test_mod", _TASK_FILE)
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)

ToolCallingTask = _MOD.ToolCallingTask
extract_first_single_turn_call = _MOD.extract_first_single_turn_call
format_hybrid_tool_system_prompt = _MOD.format_hybrid_tool_system_prompt
parse_glaive_function_call = _MOD.parse_glaive_function_call
parse_glaive_tool_schemas = _MOD.parse_glaive_tool_schemas
retrieve_top_k_tools = _MOD.retrieve_top_k_tools


def test_parse_glaive_schemas_and_single_turn_call():
    sys_txt = (
        "SYSTEM: You have access to:\n"
        '{"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}\n'
        '{"name": "get_stock", "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}}}}'
    )
    schemas = parse_glaive_tool_schemas(sys_txt)
    assert [s["name"] for s in schemas] == ["get_weather", "get_stock"]

    chat = (
        "USER: What's the weather in Seattle?\n"
        "ASSISTANT: <functioncall> {\"name\": \"get_weather\", \"arguments\": '{\"city\": \"Seattle\"}'} <|endoftext|>\n"
        'FUNCTION RESPONSE: {"temp": 55}'
    )
    ext = extract_first_single_turn_call(chat)
    assert ext is not None
    q, call = ext
    assert q == "What's the weather in Seattle?"
    assert call == {"name": "get_weather", "arguments": {"city": "Seattle"}}

    # Single-quoted python-dict style fallback
    parsed_sq = parse_glaive_function_call("{'name': 'get_stock', 'arguments': {'ticker': 'AAPL'}}")
    assert parsed_sq == {"name": "get_stock", "arguments": {"ticker": "AAPL"}}


def test_tool_calling_validate_deterministic():
    task = ToolCallingTask(ExperimentConfig(name="tc-test"))
    sample = TaskSample(
        prompt="Convert 100 USD to EUR",
        answer='{"name":"convert_currency","arguments":{"amount":100,"from":"USD","to":"EUR"}}',
        category="convert_currency",
    )

    assert task.validate_deterministic('{"name":"convert_currency","arguments":{"amount":100.0,"from":"usd","to":"EUR"}}', sample).ok is True
    wrong_tool = task.validate_deterministic('{"name":"get_rate","arguments":{"amount":100,"from":"USD","to":"EUR"}}', sample)
    assert wrong_tool.ok is False and any("wrong_tool" in e for e in wrong_tool.errors)

    missing_arg = task.validate_deterministic('{"name":"convert_currency","arguments":{"amount":100,"from":"USD"}}', sample)
    assert missing_arg.ok is False and "missing_args:to" in missing_arg.errors

    wrong_val = task.validate_deterministic('{"name":"convert_currency","arguments":{"amount":50,"from":"USD","to":"EUR"}}', sample)
    assert wrong_val.ok is False and "wrong_arg_value:amount" in wrong_val.errors

    bad_json = task.validate_deterministic("Sorry, I can't call tools.", sample)
    assert bad_json.ok is False and "invalid_tool_call_json" in bad_json.errors


def test_retrieve_top_k_tools_and_hybrid_prompt():
    catalog = {
        "get_weather": {
            "name": "get_weather",
            "description": "Get the current weather forecast for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "City name"}},
                "required": ["city"],
            },
        },
        "convert_currency": {
            "name": "convert_currency",
            "description": "Convert an amount from one currency to another",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number"},
                    "from_currency": {"type": "string"},
                    "to_currency": {"type": "string"},
                },
                "required": ["amount", "from_currency", "to_currency"],
            },
        },
        "search_movies": {
            "name": "search_movies",
            "description": "Search movies by title or genre",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
        },
        "book_flight": {
            "name": "book_flight",
            "description": "Book an airline flight ticket",
            "parameters": {"type": "object", "properties": {"destination": {"type": "string"}}},
        },
    }
    top = retrieve_top_k_tools("Can you convert 50 USD currency to EUR?", catalog, top_k=2)
    assert len(top) == 2
    assert top[0]["name"] == "convert_currency"

    prompt = format_hybrid_tool_system_prompt("What is the weather in Tokyo?", catalog, top_k=2)
    assert "Tools:" in prompt
    assert "- get_weather(city*:string)" in prompt
    assert len(prompt) < 420


def test_select_canonical_candidates_drops_mutated_schemas():
    import sys

    bench_dir = str(_TASK_FILE.parent)
    if bench_dir not in sys.path:
        sys.path.insert(0, bench_dir)
    prep_file = _TASK_FILE.parent / "prepare_tool_calling.py"
    p_spec = importlib.util.spec_from_file_location("prepare_tool_calling_test_mod", prep_file)
    assert p_spec and p_spec.loader
    p_mod = importlib.util.module_from_spec(p_spec)
    p_spec.loader.exec_module(p_mod)

    canon_schema = {
        "name": "calculate_discount",
        "parameters": {"type": "object", "properties": {"price": {"type": "number"}, "discount": {"type": "number"}}},
    }
    mutated_schema = {
        "name": "calculate_discount",
        "parameters": {
            "type": "object",
            "properties": {"original_price": {"type": "number"}, "discount_percentage": {"type": "number"}},
        },
    }
    candidates = [
        {"user_q": f"Discount on ${100 + i} at 10%", "call": {"name": "calculate_discount", "arguments": {}}, "schema": canon_schema}
        for i in range(3)
    ] + [
        {"user_q": "Discount on $999 at 25%", "call": {"name": "calculate_discount", "arguments": {}}, "schema": mutated_schema}
    ]

    kept_canon, cat_canon = p_mod.select_canonical_candidates(candidates, top_k=5, canonical_schema_only=True)
    assert len(kept_canon) == 3
    assert set(cat_canon["calculate_discount"]["parameters"]["properties"].keys()) == {"price", "discount"}

    kept_all, _ = p_mod.select_canonical_candidates(candidates, top_k=5, canonical_schema_only=False)
    assert len(kept_all) == 4


def test_synonym_tool_deduplication():
    import sys

    bench_dir = str(_TASK_FILE.parent)
    if bench_dir not in sys.path:
        sys.path.insert(0, bench_dir)
    prep_file = _TASK_FILE.parent / "prepare_tool_calling.py"
    p_spec = importlib.util.spec_from_file_location("prepare_tool_calling_syn_mod", prep_file)
    assert p_spec and p_spec.loader
    p_mod = importlib.util.module_from_spec(p_spec)
    p_spec.loader.exec_module(p_mod)

    assert p_mod._are_synonym_tools("search_recipe", "search_recipes") is True
    assert p_mod._are_synonym_tools("get_news", "get_news_headlines") is True
    assert p_mod._are_synonym_tools("calculate_discount", "calculate_discounted_price") is True
    assert p_mod._are_synonym_tools("search_movie", "search_movies") is True
    assert p_mod._are_synonym_tools("search_book", "search_books") is True
    assert p_mod._are_synonym_tools("get_weather", "convert_currency") is False
    assert p_mod._are_synonym_tools("calculate_discount", "calculate_tip") is False

    sc = {"parameters": {"type": "object", "properties": {}}}
    candidates = [
        {"user_q": f"Recipe query {i}", "call": {"name": "search_recipes", "arguments": {}}, "schema": {"name": "search_recipes", **sc}}
        for i in range(4)
    ] + [
        {"user_q": f"Single recipe query {i}", "call": {"name": "search_recipe", "arguments": {}}, "schema": {"name": "search_recipe", **sc}}
        for i in range(3)
    ] + [
        {"user_q": f"News headline query {i}", "call": {"name": "get_news_headlines", "arguments": {}}, "schema": {"name": "get_news_headlines", **sc}}
        for i in range(3)
    ] + [
        {"user_q": f"News query {i}", "call": {"name": "get_news", "arguments": {}}, "schema": {"name": "get_news", **sc}}
        for i in range(2)
    ] + [
        {"user_q": f"Weather query {i}", "call": {"name": "get_weather", "arguments": {}}, "schema": {"name": "get_weather", **sc}}
        for i in range(2)
    ]
    kept, cat = p_mod.select_canonical_candidates(candidates, top_k=3, dedupe_synonym_tools=True)
    assert set(cat.keys()) == {"search_recipes", "get_news_headlines", "get_weather"}
    assert len(kept) == 9


def test_cluster_first_split_prevents_tool_starvation_and_leakage():
    import random
    import sys
    from collections import Counter

    from minfit_llm.eval.leakage import LeakageGuard

    bench_dir = str(_TASK_FILE.parent)
    if bench_dir not in sys.path:
        sys.path.insert(0, bench_dir)
    prep_file = _TASK_FILE.parent / "prepare_tool_calling.py"
    p_spec = importlib.util.spec_from_file_location("prepare_tool_calling_cluster_mod", prep_file)
    assert p_spec and p_spec.loader
    p_mod = importlib.util.module_from_spec(p_spec)
    p_spec.loader.exec_module(p_mod)

    # 4 distinct tools x 30 distinct template clusters x 3 near-duplicate phrasings (Jaccard >= 0.80)
    by_tool = {}
    tool_templates = {
        "tool_0": "compute discount invoice price for {a} item using {b} coupon and {c} tier",
        "tool_1": "convert currency exchange rate from {a} bank to {b} market with {c} fee",
        "tool_2": "search cinema movies directed by {a} featuring {b} actor during {c} decade",
        "tool_3": "analyze customer sentiment review about {a} product citing {b} topic and {c} tone",
    }
    vocab = [
        "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
        "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
        "quebec", "romeo", "sierra", "tango", "uniform", "victor", "whiskey", "xray",
        "yankee", "zulu", "amber", "cobalt", "jade", "quartz",
    ]
    for tname, tmpl in tool_templates.items():
        items = []
        for c_idx in range(30):
            base = tmpl.format(a=vocab[c_idx], b=vocab[(c_idx + 7) % 30], c=vocab[(c_idx + 13) % 30])
            for v_idx in range(3):
                q = f"{base} v{v_idx}"
                items.append({"user_q": q, "call": {"name": tname, "arguments": {}}, "schema": {"name": tname}})
        by_tool[tname] = items

    tr, va, ev, stats = p_mod.split_tool_clusters(
        by_tool,
        train_size=120,
        val_size=20,
        eval_size=32,
        rng=random.Random(42),
        fuzzy_threshold=0.80,
    )
    tr_cnt = Counter(x["call"]["name"] for x in tr)
    va_cnt = Counter(x["call"]["name"] for x in va)
    ev_cnt = Counter(x["call"]["name"] for x in ev)
    assert set(tr_cnt) == set(va_cnt) == set(ev_cnt) == {"tool_0", "tool_1", "tool_2", "tool_3"}
    assert min(tr_cnt.values()) >= 15
    assert max(ev_cnt.values()) - min(ev_cnt.values()) <= 2
    assert all(c == 30 for c in stats["clusters_by_tool"].values())

    # Greedy leader clustering must NOT chain A-B-C when Jaccard(A, B) >= 0.8, Jaccard(B, C) >= 0.8, Jaccard(A, C) < 0.8
    chain_items = [
        {"user_q": "w0 w1 w2 w3 w4 w5 w6 w7 w8 w9"},
        {"user_q": "w0 w1 w2 w3 w4 w5 w6 w7 w8 x0"},
        {"user_q": "w0 w1 w2 w3 w4 w5 w6 w7 x0 x1"},
        {"user_q": "w0 w1 w2 w3 w4 w5 w6 x0 x1 x2"},
    ]
    chain_clusters = p_mod.cluster_by_jaccard(chain_items, threshold=0.80)
    assert len(chain_clusters) >= 2

    eval_guard = LeakageGuard([x["user_q"] for x in ev])
    val_rep = eval_guard.audit([x["user_q"] for x in va])
    assert val_rep.passed is True and val_rep.exact_overlaps == 0 and val_rep.fuzzy_overlaps == 0

    held_guard = LeakageGuard([x["user_q"] for x in ev] + [x["user_q"] for x in va])
    tr_rep = held_guard.audit([x["user_q"] for x in tr])
    assert tr_rep.passed is True and tr_rep.exact_overlaps == 0 and tr_rep.fuzzy_overlaps == 0
