"""Tests for deterministic dataset validation, domain knowledge loading, teacher preview, and per-sample system prompts."""
from __future__ import annotations

import json
from pathlib import Path

from rightsize_llm.cli import slurm_gen_preview
from rightsize_llm.config import DataConfig, ExperimentConfig
from rightsize_llm.data.dataset_builder import build_or_load_dataset
from rightsize_llm.data.dataset_validator import (
    load_domain_knowledge,
    run_dataset_preview,
    validate_dataset_file,
)
from rightsize_llm.task import TaskSpec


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

    # Ensure build_or_load_dataset preserves each row's per-sample system prompt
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


def test_domain_knowledge_loading_preview_and_build(tmp_path: Path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "guide.md").write_text("# Widget Guide\nReset the widget by holding Power for 5 seconds.\n", encoding="utf-8")
    (docs_dir / "faq.txt").write_text("Battery lasts 12 hours on a full charge.\n", encoding="utf-8")

    doc_rep = load_domain_knowledge(docs_dir)
    assert doc_rep.ok is True
    assert len(doc_rep.files_loaded) == 2
    assert len(doc_rep.chunks) >= 2

    counter = {"n": 0}

    def fake_teacher(_msgs: list[dict[str, str]]) -> str:
        items = []
        for _ in range(4):
            counter["n"] += 1
            items.append(
                {
                    "prompt": f"How does feature #{counter['n']} work on the widget?",
                    "response": f"Hold Power for 5 seconds (detail #{counter['n']}).",
                    "category": "guide",
                }
            )
        return json.dumps(items)

    spec = {
        "mode": "domain_knowledge",
        "context_path": str(docs_dir),
        "goal_description": "Generate widget troubleshooting pairs.",
        "teacher_model": "gemma4:31b",
    }
    prev = run_dataset_preview(spec, fake_teacher, count=3)
    assert prev["ok"] is True
    assert len(prev["samples"]) == 3

    cfg = ExperimentConfig(
        name="dk-test",
        output_dir=str(tmp_path / "dk_run"),
        data=DataConfig(
            mode="domain_knowledge",
            context_path=str(docs_dir),
            goal_description="Widget Q&A",
            num_synthetic_train=6,
            num_synthetic_eval=2,
        ),
    )
    bundle = build_or_load_dataset(cfg, TaskSpec(cfg), teacher_fn=fake_teacher, work_dir=tmp_path / "dk_run")
    assert bundle.train_count >= 5
    assert bundle.eval_count >= 1
    assert bundle.leakage.passed is True


def test_slurm_gen_preview_creates_short_batch_script(tmp_path: Path):
    spec_p = tmp_path / "dataset_spec.json"
    spec_p.write_text(json.dumps({"mode": "domain_knowledge", "teacher_model": "gemma4:31b"}), encoding="utf-8")
    out_sb = slurm_gen_preview(
        spec_path=spec_p,
        preview_out=tmp_path / "dataset_preview.json",
        out=tmp_path / "preview_dataset.sbatch",
        gpu="l40s:1",
        count=10,
        ollama_models_dir=tmp_path / "ollama_models",
    )
    text = out_sb.read_text(encoding="utf-8")
    assert "rightsize dataset-preview" in text
    assert "--count 10" in text
    assert "gemma4:31b" in text
    assert "OLLAMA_MODELS" in text


def test_reference_knowledge_addon_context_distillation_and_gate2(tmp_path: Path):
    from rightsize_llm.eval.validators import evaluate_two_gate
    from rightsize_llm.task import TaskSample

    ref_csv = tmp_path / "usda_calories.csv"
    ref_csv.write_text(
        "food,calories_kcal,protein_g\nbanana_medium,105,1.3\nchicken_breast_100g,165,31\n",
        encoding="utf-8",
    )
    cfg = ExperimentConfig(
        name="ref-addon",
        output_dir=str(tmp_path / "run"),
        data=DataConfig(
            mode="goal_description",
            goal_description="Calorie tracker assistant",
            reference_knowledge_path=str(ref_csv),
            reference_knowledge_note="USDA calorie lookup",
        ),
    )
    task = TaskSpec(cfg)
    sample = TaskSample(prompt="How many calories in a medium banana?", answer="A medium banana has 105 kcal.")

    # Strict context distillation: ONLY the teacher sees the USDA reference row & dataset role context
    teacher_msgs = task.build_teacher_messages(sample)
    student_msgs = task.build_student_messages(sample)
    assert "105" in teacher_msgs[0]["content"]
    assert "USDA calorie lookup" in teacher_msgs[0]["content"]
    assert "Calorie tracker assistant" in teacher_msgs[0]["content"]
    assert "105" not in student_msgs[0]["content"]

    # Gate-2 judge treats teacher-verified sample.answer as ground truth (does NOT receive reference addon)
    seen_judge_prompts: list[str] = []

    def fake_judge(msgs: list[dict[str, str]]) -> str:
        seen_judge_prompts.append(msgs[-1]["content"])
        return '{"pass": true, "factual_ok": true, "instruction_ok": true, "reason": "matches teacher truth"}'

    verdict = evaluate_two_gate(task, sample, "105 kcal", judge_fn=fake_judge, use_semantic_judge=True)
    assert verdict.passed is True
    assert any("Teacher-verified ground-truth answer" in p and "Verified Reference Knowledge" not in p for p in seen_judge_prompts)


def test_teacher_parsed_messy_file_preview(tmp_path: Path):
    messy = tmp_path / "messy_notes.txt"
    messy.write_text("Q: reset password -> go to settings\nQ: export csv -> click export\n", encoding="utf-8")

    def fake_teacher(_msgs: list[dict[str, str]]) -> str:
        return json.dumps(
            [{"prompt": f"Clean prompt #{i}", "response": f"Clean response #{i}", "category": "support"} for i in range(10)]
        )

    spec = {
        "mode": "teacher_parsed_file",
        "train_path": str(messy),
        "goal_description": "Parse Q -> A lines cleanly",
        "teacher_model": "gemma4:31b",
    }
    res = run_dataset_preview(spec, fake_teacher, count=10)
    assert res["ok"] is True
    assert len(res["samples"]) == 10


def test_system_prompts_mode_preview_build_and_shards(tmp_path: Path):
    from rightsize_llm.data.dataset_builder import generate_dataset_shard
    from rightsize_llm.data.dataset_validator import load_system_prompts_file

    sp_file = tmp_path / "system_prompts.jsonl"
    sp_file.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "system_prompt": "Full detailed cloud nutrition prompt with rules.",
                        "student_system_prompt": "Role: cal_tracker | Compact",
                        "category": "cal_tracker_en",
                    }
                ),
                json.dumps(
                    {
                        "system_prompt": "Full detailed workout coach prompt.",
                        "student_system_prompt": "Role: workout | Compact",
                        "category": "workout_en",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    entries, errs = load_system_prompts_file(sp_file)
    assert not errs
    assert len(entries) == 2

    call_idx = 0

    def fake_teacher(msgs: list[dict[str, str]]) -> str:
        nonlocal call_idx
        call_idx += 1
        sys_txt = msgs[0]["content"]
        if "Return ONLY a JSON array of user prompt strings" in sys_txt:
            return json.dumps([f"Unique user msg {call_idx}_{i}" for i in range(6)])
        # Step B: assistant reply with embedded ```json [...] ``` block preserved verbatim
        return f'Ideal grounded reply for {msgs[-1]["content"]}\n```json\n[{{"ok": true}}]\n```'

    prev = run_dataset_preview({"mode": "system_prompts", "train_path": str(sp_file)}, fake_teacher, count=6)
    assert prev["ok"] is True
    assert len(prev["samples"]) == 6
    assert prev["samples"][0]["system"] in {"Role: cal_tracker | Compact", "Role: workout | Compact"}
    assert "```json" in prev["samples"][0]["response"]

    cfg = ExperimentConfig(
        name="sys-prompts-test",
        output_dir=str(tmp_path / "run"),
        data=DataConfig(
            mode="system_prompts",
            train_path=str(sp_file),
            has_per_sample_system=True,
            num_synthetic_train=10,
            num_synthetic_eval=2,
        ),
    )
    bundle = build_or_load_dataset(cfg, TaskSpec(cfg), teacher_fn=fake_teacher)
    assert bundle.train_count + bundle.eval_count == 12
    assert bundle.eval_count >= 1
    first_row = json.loads(bundle.train_path.read_text(encoding="utf-8").splitlines()[0])
    assert first_row["messages"][0]["content"] in {"Role: cal_tracker | Compact", "Role: workout | Compact"}

    # Verify sharded generation loops across multiple rounds to hit target_for_shard (>= 10 rows)
    cfg_shard = ExperimentConfig(
        name="sys-prompts-shard",
        output_dir=str(tmp_path / "run_shard"),
        data=DataConfig(
            mode="system_prompts",
            train_path=str(sp_file),
            has_per_sample_system=True,
            num_synthetic_train=16,
            num_synthetic_eval=4,
        ),
    )
    shard_p = generate_dataset_shard(cfg_shard, TaskSpec(cfg_shard), fake_teacher, shard_id=0, num_shards=2)
    shard_lines = [ln for ln in shard_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(shard_lines) >= 10


def test_retrieve_reference_context_ignores_stopwords_and_unrelated_roles(tmp_path: Path):
    from rightsize_llm.data.dataset_validator import load_domain_knowledge, retrieve_reference_context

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

    # Unrelated role prompts must NOT match generic stopwords or portion labels ("Small", "Regular", "Large", "options")
    assert retrieve_reference_context("Role: notes | Tone: casual | Lang: Korean\nSchema: notes_event", chunks, min_hits=2) == ""
    assert retrieve_reference_context("Role: notes | details below | regular small large options verify", chunks, min_hits=2) == ""
    assert retrieve_reference_context("Role: christian | Tone: formal | Lang: Korean\nNo JSON.", chunks, min_hits=2) == ""
    # Nutrition role prompt & Korean particle user query must match accurately
    assert retrieve_reference_context("Role: cal_tracker | calorie_event food calories protein", chunks, min_hits=2) != ""
    assert "스테이크" in retrieve_reference_context("스테이크를 150g 먹었는데 칼로리 알려줘", chunks, min_hits=1)


def test_merge_shards_composite_dedup_and_domain_knowledge_shard_looping(tmp_path: Path):
    from rightsize_llm.data.dataset_builder import generate_dataset_shard, merge_dataset_shards

    # 1. merge_dataset_shards preserves identical user prompt when system_prompt differs
    shards_dir = tmp_path / "run_merge" / "data" / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    row_a = {
        "prompt": "Log 2 eggs for breakfast",
        "answer": "Answer A",
        "category": "cal_roast",
        "history": [],
        "metadata": {},
        "system_prompt": "Role: cal_tracker | Tone: roast | Lang: English",
    }
    row_b = {
        "prompt": "Log 2 eggs for breakfast",
        "answer": "Answer B",
        "category": "cal_loving",
        "history": [],
        "metadata": {},
        "system_prompt": "Role: cal_tracker | Tone: loving | Lang: English",
    }
    row_dup = {**row_a, "answer": "Dup answer"}
    # Add extra rows so train/eval split + leakage guard keeps both distinct system_prompt rows
    extra_rows = [
        {
            "prompt": f"Unique workout #{i}",
            "answer": f"Workout reply #{i}",
            "category": "workout",
            "history": [],
            "metadata": {},
            "system_prompt": "Role: workout",
        }
        for i in range(10)
    ]
    (shards_dir / "shard_0_of_2.jsonl").write_text(
        "\n".join(json.dumps(r) for r in [row_a, row_b, row_dup, *extra_rows]) + "\n",
        encoding="utf-8",
    )
    cfg_m = ExperimentConfig(
        name="merge-dedup",
        output_dir=str(tmp_path / "run_merge"),
        data=DataConfig(mode="system_prompts", has_per_sample_system=True, eval_split_ratio=0.15),
    )
    bundle_m = merge_dataset_shards(cfg_m, TaskSpec(cfg_m), work_dir=tmp_path / "run_merge")
    # 12 unique (system_prompt, prompt) pairs total (dup removed, row_a + row_b kept)
    assert bundle_m.train_count + bundle_m.eval_count == 12

    # 2. domain_knowledge sharding loops multiple rounds to hit target_for_shard
    doc = tmp_path / "guide.md"
    doc.write_text("# Section 1\nUse TLS 1.3 everywhere.\n\n# Section 2\nRotate keys every 90 days.\n", encoding="utf-8")
    cfg_dk = ExperimentConfig(
        name="dk-shard",
        output_dir=str(tmp_path / "run_dk"),
        data=DataConfig(
            mode="domain_knowledge",
            context_path=str(doc),
            num_synthetic_train=16,
            num_synthetic_eval=4,
        ),
    )
    dk_call = 0

    def fake_dk_teacher(_msgs: list[dict[str, str]]) -> str:
        nonlocal dk_call
        dk_call += 1
        return json.dumps(
            [{"prompt": f"DK Question {dk_call}_{i}?", "response": f"DK Answer {dk_call}_{i}.", "category": "sec"} for i in range(4)]
        )

    shard_p = generate_dataset_shard(cfg_dk, TaskSpec(cfg_dk), fake_dk_teacher, shard_id=0, num_shards=2)
    dk_lines = [ln for ln in shard_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(dk_lines) >= 10
    assert dk_call >= 3


def test_generic_autogen_upgrades_idf_diversity_quotas_repair_minify_and_multiturn(tmp_path: Path):
    import random
    from rightsize_llm.config import ValidationConfig
    from rightsize_llm.data.dataset_builder import (
        _intra_train_fuzzy_dedup,
        _stratified_train_eval_split,
        minify_json_blocks_in_text,
    )
    from rightsize_llm.data.dataset_validator import (
        generate_from_system_prompts_batch,
        load_system_prompts_file,
        retrieve_reference_context,
    )
    from rightsize_llm.task import TaskSample

    # 1. BM25-lite IDF scores rare specific terms above common boilerplate across multiple chunks
    chunks = [
        {"source": "r.json#0", "text": "format standard billing account details summary alpha"},
        {"source": "r.json#1", "text": "format standard billing account details cinnamon_latte 210"},
        {"source": "r.json#2", "text": "format standard billing account details beta"},
    ]
    hit_txt = retrieve_reference_context("format standard cinnamon_latte", chunks, top_k=1, min_hits=1, use_idf=True)
    assert "cinnamon_latte" in hit_txt

    # 2. Diversity memory + reference_categories / use_reference scoping + multi-turn history synthesis
    sp_p = tmp_path / "sp_opts.jsonl"
    sp_p.write_text(
        "\n".join(
            [
                json.dumps({"system_prompt": "Nutrition role", "category": "cal_tracker", "weight": 2.0, "use_reference": True}),
                json.dumps({"system_prompt": "Notes role", "category": "notes", "weight": 1.0, "use_reference": False}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    entries, errs = load_system_prompts_file(sp_p)
    assert not errs and entries[0]["weight"] == 2.0 and entries[1]["use_reference"] is False

    seen_step_a: list[str] = []
    seen_step_b_sys: list[tuple[str, str]] = []

    def fake_mt_teacher(msgs: list[dict[str, str]]) -> str:
        sys_txt = msgs[0]["content"]
        usr_txt = msgs[-1]["content"]
        if "Return ONLY a JSON array of user prompt strings" in sys_txt:
            seen_step_a.append(usr_txt)
            return json.dumps(["Log a cinnamon_latte please" if "cal_tracker" in usr_txt else "Note my meeting at 3pm"])
        if "prior conversation context" in sys_txt:
            return json.dumps([{"role": "user", "content": "Hi there!"}, {"role": "assistant", "content": "Hey, how can I help?"}])
        seen_step_b_sys.append((usr_txt, sys_txt))
        return "Done!\n```json\n{\n  \"ok\": true\n}\n```"

    batch = generate_from_system_prompts_batch(
        entries,
        fake_mt_teacher,
        count=2,
        reference_chunks=chunks,
        seen_prompts_by_cat={"cal_tracker": ["Already asked about oatmeal"]},
        reference_categories=["cal_tracker"],
        multiturn_ratio=1.0,
        rng=random.Random(42),
    )
    assert any("Already asked about oatmeal" in u for u in seen_step_a)
    assert all("history" in item and len(item["history"]) == 2 for item in batch)
    assert any("cinnamon_latte" in s for u, s in seen_step_b_sys if "cinnamon_latte" in u)
    assert all("cinnamon_latte" not in s for u, s in seen_step_b_sys if "meeting" in u)

    # 3. Intra-train fuzzy dedup removes near-duplicate prompts in same category
    deduped = _intra_train_fuzzy_dedup(
        [
            TaskSample(prompt="What is the return policy for damaged electronics?", answer="ok", category="faq"),
            TaskSample(prompt="What is the return policy for damaged electronics today?", answer="ok", category="faq"),
            TaskSample(prompt="How do I cancel my monthly gym subscription?", answer="ok", category="faq"),
        ],
        threshold=0.75,
    )
    assert len(deduped) == 2

    # 4. Stratified split preserves every category across eval and train
    pool = [TaskSample(prompt=f"catA #{i}", answer="ok", category="catA") for i in range(6)] + [
        TaskSample(prompt=f"catB #{i}", answer="ok", category="catB") for i in range(6)
    ]
    ev, tr = _stratified_train_eval_split(pool, n_eval=4, rng=random.Random(7))
    assert {s.category for s in ev} == {"catA", "catB"}
    assert {s.category for s in tr} == {"catA", "catB"}
    assert len(ev) == 4 and len(tr) == 8

    # 5. JSON minification + Gate-1 self-repair retry recovers malformed teacher output
    minified = minify_json_blocks_in_text('Sure!\n```json\n{\n  "a": 1,\n  "b": "x"\n}\n```')
    assert '{"a":1,"b":"x"}' in minified

    cfg_rep = ExperimentConfig(
        name="repair-test",
        output_dir=str(tmp_path / "run_rep"),
        data=DataConfig(
            mode="system_prompts",
            train_path=str(sp_p),
            has_per_sample_system=True,
            self_repair_retries=1,
            minify_json_blocks=True,
            num_synthetic_train=3,
            num_synthetic_eval=1,
        ),
        validation=ValidationConfig(require_json=True, json_required_keys=["ok"]),
    )
    rep_turn = 0

    def fake_repair_teacher(msgs: list[dict[str, str]]) -> str:
        nonlocal rep_turn
        rep_turn += 1
        sys_txt = msgs[0]["content"]
        if "Return ONLY a JSON array of user prompt strings" in sys_txt:
            return json.dumps([f"Unique repair prompt #{rep_turn}_{i}" for i in range(3)])
        if len(msgs) >= 3 and "failed validation" in msgs[-1]["content"]:
            return 'Fixed!\n```json\n{\n  "ok": true\n}\n```'
        return "Not valid JSON on first attempt"

    bundle_rep = build_or_load_dataset(cfg_rep, TaskSpec(cfg_rep), teacher_fn=fake_repair_teacher)
    assert bundle_rep.train_count + bundle_rep.eval_count >= 3
    first_train = json.loads(bundle_rep.train_path.read_text(encoding="utf-8").splitlines()[0])
    assert '{"ok":true}' in first_train["messages"][-1]["content"]
