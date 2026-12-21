"""Tests for deterministic dataset validation, reference-knowledge retrieval, and per-sample system prompts."""
from __future__ import annotations

import json
from pathlib import Path

from minfit_llm.config import DataConfig, ExperimentConfig
from minfit_llm.data.dataset_builder import build_or_load_dataset
from minfit_llm.data.dataset_validator import (
    load_domain_knowledge,
    retrieve_reference_context,
    validate_dataset_file,
)
from minfit_llm.eval.validators import evaluate_two_gate
from minfit_llm.task import TaskSample, TaskSpec


def test_validate_openai_chat_multiturn_and_per_sample_system(tmp_path: Path):
    p = tmp_path / "chat.jsonl"
    rows = [
        {
            "messages": [
                {"role": "system", "content": "Role: notes | Tone: casual"},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
                {"role": "user", "content": "Save milk to groceries"},
                {"role": "assistant", "content": "Saved milk!"},
            ]
        },
        {
            "messages": [
                {"role": "system", "content": "Role: calendar | Tone: formal"},
                {"role": "user", "content": "Add dentist at 3pm"},
                {"role": "assistant", "content": "Added dentist at 3pm."},
            ]
        },
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    rep = validate_dataset_file(p, require_answers=True, small_threshold=300)
    assert rep.ok is True
    assert rep.detected_format == "openai_chat"
    assert rep.valid_rows == 2
    assert rep.has_multiturn is True
    assert rep.has_per_sample_system is True
    assert rep.is_small is True

    cfg = ExperimentConfig(
        name="preserve-sys",
        output_dir=str(tmp_path / "run"),
        system_prompt="GLOBAL_FALLBACK",
        data=DataConfig(mode="direct_dataset", train_path=str(p), eval_split_ratio=0.5),
    )
    bundle = build_or_load_dataset(cfg, TaskSpec(cfg), work_dir=tmp_path / "run")
    sft_rows = [json.loads(line) for line in bundle.train_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(sft_rows) == 1
    sys_content = sft_rows[0]["messages"][0]["content"]
    assert sys_content != "GLOBAL_FALLBACK"
    assert sys_content.startswith("Role:")


def test_validate_catches_bad_jsonl_and_missing_fields(tmp_path: Path):
    p = tmp_path / "broken.jsonl"
    p.write_text('{"prompt": "hi", "response": "ok"}\nnot-json\n{"prompt": ""}\n', encoding="utf-8")
    rep = validate_dataset_file(p, require_answers=True, small_threshold=300)
    assert rep.ok is False
    assert rep.valid_rows == 1
    assert any("Line 2" in e for e in rep.errors)
    assert any("Row 3" in e for e in rep.errors)


def test_reference_knowledge_addon_context_distillation_and_gate2(tmp_path: Path):
    ref_csv = tmp_path / "usda_calories.csv"
    ref_csv.write_text(
        "food,calories_kcal,protein_g\nbanana_medium,105,1.3\nchicken_breast_100g,165,31\n",
        encoding="utf-8",
    )
    cfg = ExperimentConfig(
        name="ref-addon",
        output_dir=str(tmp_path / "run"),
        data=DataConfig(
            mode="direct_dataset",
            goal_description="Calorie tracker assistant",
            reference_knowledge_path=str(ref_csv),
            reference_knowledge_note="USDA calorie lookup",
        ),
    )
    task = TaskSpec(cfg)
    sample = TaskSample(prompt="How many calories in a medium banana?", answer="A medium banana has 105 kcal.")

    teacher_msgs = task.build_teacher_messages(sample)
    student_msgs = task.build_student_messages(sample)
    assert "105" in teacher_msgs[0]["content"]
    assert "USDA calorie lookup" in teacher_msgs[0]["content"]
    assert "Calorie tracker assistant" in teacher_msgs[0]["content"]
    assert "105" not in student_msgs[0]["content"]

    seen_judge_prompts: list[str] = []

    def fake_judge(msgs: list[dict[str, str]]) -> str:
        seen_judge_prompts.append(msgs[-1]["content"])
        return '{"pass": true, "factual_ok": true, "instruction_ok": true, "reason": "matches teacher truth"}'

    verdict = evaluate_two_gate(task, sample, "105 kcal", judge_fn=fake_judge, use_semantic_judge=True)
    assert verdict.passed is True
    # Zero-circularity default hides teacher Reference Answer whenever Grounded Domain Reference is present
    assert any("Grounded Domain Reference:" in pr and "Reference Answer" not in pr for pr in seen_judge_prompts)
    # Explicit override keeps both when requested
    seen_judge_prompts.clear()
    verdict_inc = evaluate_two_gate(
        task, sample, "105 kcal", judge_fn=fake_judge, use_semantic_judge=True, include_reference_answer=True
    )
    assert verdict_inc.passed is True
    assert any("Reference Answer (benchmark" in pr and "Grounded Domain Reference:" in pr for pr in seen_judge_prompts)


def test_retrieve_reference_context_ignores_stopwords_and_unrelated_roles(tmp_path: Path):
    ref = tmp_path / "nutrition_ref.json"
    ref.write_text(
        json.dumps(
            {
                "foods": [
                    {"name_en": "Steak", "name_ko": "스테이크", "calories": 480, "protein": 52, "portions": ["Small", "Regular", "Large"]},
                    {"name_en": "Korean Ramen", "name_ko": "라면", "calories": 500, "protein": 10},
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    chunks = load_domain_knowledge(ref, chunk_chars=800).chunks
    assert chunks

    assert retrieve_reference_context("Role: notes | Tone: casual | Lang: Korean\nSchema: notes_event", chunks, min_hits=2) == ""
    assert retrieve_reference_context("Role: notes | details below | regular small large options verify", chunks, min_hits=2) == ""
    assert retrieve_reference_context("Role: christian | Tone: formal | Lang: Korean\nNo JSON.", chunks, min_hits=2) == ""
    assert retrieve_reference_context("Role: cal_tracker | calorie_event food calories protein", chunks, min_hits=2) != ""
    assert "스테이크" in retrieve_reference_context("스테이크를 150g 먹었는데 칼로리 알려줘", chunks, min_hits=1)


def test_minify_json_blocks_on_load(tmp_path: Path):
    ds = tmp_path / "pretty.jsonl"
    pretty_ans = 'Done!\n```json\n{\n  "ok": true,\n  "count": 3\n}\n```'
    rows = [{"prompt": f"Extract record {i}", "answer": pretty_ans} for i in range(6)]
    ds.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    cfg = ExperimentConfig(
        name="minify-load",
        output_dir=str(tmp_path / "run_min"),
        data=DataConfig(mode="prompt_answer_pairs", train_path=str(ds), minify_json_blocks=True),
    )
    bundle = build_or_load_dataset(cfg, TaskSpec(cfg), work_dir=tmp_path / "run_min")
    sft_rows = [json.loads(ln) for ln in bundle.train_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert '{"ok":true,"count":3}' in sft_rows[0]["messages"][-1]["content"]


def test_record_aware_json_dict_csv_and_text_chunking(tmp_path: Path):
    # 1. JSON array of records: never slices mid-object, multi-item meal retrieves all 4 hits
    arr_path = tmp_path / "foods.json"
    items = [
        {"kind": "food", "name_en": "Avocado Toast", "aliases": ["avocado toast"], "calories": 260},
        {"kind": "food", "name_en": "Eggs", "aliases": ["egg", "eggs"], "calories": 155},
        {"kind": "food", "name_en": "Bacon", "aliases": ["bacon"], "calories": 160},
        {"kind": "food", "name_en": "Orange Juice", "aliases": ["orange juice"], "calories": 112},
        {"kind": "food", "name_en": "Edamame", "aliases": ["edamame"], "calories": 190},
        {"kind": "workout", "name_en": "Walking", "aliases": ["walk", "treadmill"], "kcal_30min_moderate": 140},
        {"kind": "food", "name_en": "Soju", "aliases": ["soju"], "calories": 400},
        {"kind": "food", "name_en": "Korean Ramen", "aliases": ["ramen", "spicy ramen"], "calories": 500},
    ]
    arr_path.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    arr_rep = load_domain_knowledge(arr_path)
    assert arr_rep.ok and len(arr_rep.chunks) == len(items)
    walk_hit = retrieve_reference_context("15 mins slow treadmill walk", arr_rep.chunks)
    assert "Walking" in walk_hit and "Edamame" not in walk_hit
    meal_hit = retrieve_reference_context("Half an avocado toast, 2 eggs, bacon, and orange juice", arr_rep.chunks)
    for food in ("Avocado Toast", "Eggs", "Bacon", "Orange Juice"):
        assert food in meal_hit

    # 2. Dict-of-dicts (tool catalog style)
    cat_path = tmp_path / "catalog.json"
    cat_path.write_text(
        json.dumps(
            {
                "get_weather": {"name": "get_weather", "description": "City weather forecast"},
                "convert_currency": {"name": "convert_currency", "description": "Currency conversion"},
            }
        ),
        encoding="utf-8",
    )
    cat_rep = load_domain_knowledge(cat_path)
    assert cat_rep.ok and len(cat_rep.chunks) == 2
    assert "convert_currency" in retrieve_reference_context("convert USD currency", cat_rep.chunks)

    # 3. CSV rows preserve column headers on every record
    csv_path = tmp_path / "prices.csv"
    csv_path.write_text("item,price_usd\nWidget,19.99\nGadget,49.50\n", encoding="utf-8")
    csv_rep = load_domain_knowledge(csv_path)
    assert csv_rep.ok and len(csv_rep.chunks) == 2
    g_hit = retrieve_reference_context("How much is a Gadget?", csv_rep.chunks)
    assert "item=Gadget" in g_hit and "price_usd=49.50" in g_hit

    # 4. Plain markdown prose still chunks cleanly with zero format requirements
    md_path = tmp_path / "notes.md"
    md_path.write_text("Refund Policy\n\nCustomers may request a full refund within 30 days of purchase.\n", encoding="utf-8")
    md_rep = load_domain_knowledge(md_path)
    assert md_rep.ok and len(md_rep.chunks) == 1
    assert "30 days" in retrieve_reference_context("refund within days", md_rep.chunks)
