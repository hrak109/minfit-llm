"""Tests for pre-existing dataset loading, manifest resolution, LeakageGuard, and Two-Gate validators."""
from __future__ import annotations

import json
from pathlib import Path

from minfit_llm.config import DataConfig, ExperimentConfig, ValidationConfig
from minfit_llm.data.dataset_builder import build_or_load_dataset
from minfit_llm.data.dataset_validator import load_dataset_manifest, resolve_dataset_input
from minfit_llm.eval.leakage import LeakageGuard
from minfit_llm.eval.validators import build_gate2_messages, evaluate_two_gate
from minfit_llm.task import TaskSample, TaskSpec


def test_leakage_guard_catches_exact_and_fuzzy_overlaps():
    guard = LeakageGuard(["Extract receipt total for Coffee Shop on March 14"], jaccard_threshold=0.75)
    assert guard.is_overlap("extract receipt total for coffee shop on march 14")[0] is True
    assert guard.is_overlap("Extract receipt total for Coffee Shop on March 15")[0] is True
    assert guard.is_overlap("Summarize quarterly financial report for Acme Corp")[0] is False

    rep = guard.audit(["Extract receipt total for Coffee Shop on March 14", "Completely unrelated prompt here"])
    assert rep.exact_overlaps == 1
    assert rep.passed is False


def test_prompt_answer_pairs_build_and_two_gate_evaluation(tmp_path: Path):
    src = tmp_path / "pairs.jsonl"
    src.write_text(
        "\n".join(
            json.dumps(
                {
                    "prompt": f"Summarize unique article topic #{i}",
                    "answer": "Clean concise summary.",
                    "category": "news",
                }
            )
            for i in range(8)
        )
        + "\n",
        encoding="utf-8",
    )
    cfg = ExperimentConfig(
        name="pairs-two-gate",
        output_dir=str(tmp_path / "run"),
        data=DataConfig(mode="prompt_answer_pairs", train_path=str(src), eval_split_ratio=0.25),
        validation=ValidationConfig(min_response_chars=5, semantic_judge=True),
    )
    task = TaskSpec(cfg)
    bundle = build_or_load_dataset(cfg, task, work_dir=tmp_path / "run")
    assert bundle.train_count == 6
    assert bundle.eval_count == 2
    assert bundle.leakage.passed is True

    sample = TaskSample(prompt="Summarize unique article topic #1", answer="Clean concise summary.")
    v_pass = evaluate_two_gate(
        task,
        sample,
        "Clean concise summary.",
        judge_fn=lambda _: '{"pass": true, "factual_ok": true, "instruction_ok": true, "reason": "accurate"}',
        use_semantic_judge=True,
    )
    assert v_pass.passed is True

    v_fail = evaluate_two_gate(
        task,
        sample,
        "Off-topic answer.",
        judge_fn=lambda _: '{"pass": false, "factual_ok": false, "instruction_ok": false, "reason": "off topic"}',
        use_semantic_judge=True,
    )
    assert v_fail.gate1_ok is True
    assert v_fail.gate2_ok is False
    assert v_fail.passed is False


def test_load_dataset_manifest_and_autogen_folder(tmp_path: Path):
    ds_dir = tmp_path / "autogen_out"
    ds_dir.mkdir()
    ds_file = ds_dir / "dataset.jsonl"
    topics = [
        ("photosynthesis in green leaves", "Plants convert sunlight into glucose."),
        ("binary search time complexity", "O(log n) on sorted arrays."),
        ("French Revolution storming Bastille", "Occurred on July 14, 1789."),
        ("HTTP status code 404 meaning", "Indicates resource not found."),
        ("mitochondria cellular respiration", "Generates ATP energy for cells."),
        ("Pythagorean theorem right triangle", "a^2 + b^2 = c^2."),
        ("boiling point of water Celsius", "100 degrees C at 1 atm."),
        ("DNS domain name resolution", "Translates hostnames into IP addresses."),
        ("gravity acceleration near Earth", "Approximately 9.81 m/s^2."),
        ("SQL inner join tables", "Returns matching rows from both tables."),
    ]
    rows = [
        {
            "messages": [
                {"role": "system", "content": "Be exact."},
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ],
            "meta": {"category": "general"},
        }
        for q, a in topics
    ]
    ds_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (ds_dir / "dataset_manifest.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "name": "math-ds",
                "dataset_file": "dataset.jsonl",
                "row_count": 10,
                "teacher_model": "gemma4:31b",
                "categories": ["math"],
            }
        ),
        encoding="utf-8",
    )

    manifest = load_dataset_manifest(ds_dir)
    assert manifest is not None
    assert manifest["row_count"] == 10
    resolved, m2 = resolve_dataset_input(ds_dir)
    assert resolved == ds_file.resolve()
    assert m2 is not None and m2["teacher_model"] == "gemma4:31b"

    cfg = ExperimentConfig(
        name="from-autogen",
        output_dir=str(tmp_path / "run_ag"),
        data=DataConfig(mode="direct_dataset", train_path=str(ds_dir), eval_split_ratio=0.2),
    )
    bundle = build_or_load_dataset(cfg, TaskSpec(cfg), work_dir=tmp_path / "run_ag")
    assert bundle.train_count == 8
    assert bundle.eval_count == 2
    assert bundle.leakage.passed is True


def test_universal_gate1_checks_and_toggleability():
    cfg = ExperimentConfig(name="g1-defaults")
    task = TaskSpec(cfg)

    plain = TaskSample(
        prompt="Give me a quick encouraging quote for my exam tomorrow.",
        answer="You've got this! Stay calm and focused.",
    )
    assert task.validate_deterministic("Stay calm and trust your prep!", plain).ok is True
    assert "leaked_special_token" in task.validate_deterministic("Hello there <|im_end|>", plain).errors
    assert "garbled_or_control_chars" in task.validate_deterministic("Hello \ufffd world", plain).errors
    loop_txt = " ".join(["this is a loop"] * 7)
    assert "repetition_loop" in task.validate_deterministic(loop_txt, plain).errors
    assert "prompt_echo_collapse" in task.validate_deterministic(plain.prompt, plain).errors
    assert "unclosed_code_fence" in task.validate_deterministic("Here is code:\n```python\nprint(1)", plain).errors

    json_sample = TaskSample(prompt="Log 2 eggs", answer='Logged!\n```json\n[{"type":"calorie_event"}]\n```')
    assert task.validate_deterministic('Done!\n```json\n[{"type":"calorie_event"}]\n```', json_sample).ok is True
    assert task.validate_deterministic("Done, no json here!", json_sample).ok is False

    relaxed_cfg = ExperimentConfig(
        name="g1-relaxed",
        validation=ValidationConfig(
            check_repetition=False,
            check_special_tokens=False,
            check_garbled=False,
            check_prompt_echo=False,
            check_balanced_fences=False,
            auto_json=False,
            max_length_ratio=None,
        ),
    )
    relaxed = TaskSpec(relaxed_cfg)
    assert relaxed.validate_deterministic("Hello <|im_end|>", plain).ok is True
    assert relaxed.validate_deterministic(loop_txt, plain).ok is True
    assert relaxed.validate_deterministic("Done, no json here!", json_sample).ok is True


def test_gate2_messages_include_system_instructions_and_benchmark_tolerance():
    sample = TaskSample(
        prompt="Had a banana",
        answer="Logged banana (105 kcal).",
        category="calorie",
        system_prompt="Role: cal_tracker | Tone: casual | Lang: English",
    )
    msgs = build_gate2_messages(sample, "Sure thing! Banana is ~100 kcal.", "Verify accuracy and tone.")
    assert "strict binary qa judge" in msgs[0]["content"].lower()
    assert "paraphrases" in msgs[0]["content"].lower()
    assert "Task Specification:\nRole: cal_tracker | Tone: casual | Lang: English" in msgs[1]["content"]
    assert "Reference Answer (benchmark" in msgs[1]["content"]


def test_reload_exported_eval_set_preserves_system_history_and_metadata(tmp_path: Path):
    import json

    tr_path = tmp_path / "train.jsonl"
    ev_path = tmp_path / "eval_set.jsonl"
    tr_path.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "system", "content": "Role: helper | Tone: concise"},
                    {"role": "user", "content": "What is 2 + 2?"},
                    {"role": "assistant", "content": "4"},
                ],
                "meta": {"category": "math", "language": "English"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ev_path.write_text(
        json.dumps(
            {
                "prompt": "What is 3 + 5?",
                "answer": "8",
                "category": "math",
                "history": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],
                "student_messages": [
                    {"role": "system", "content": "Role: helper | Tone: formal"},
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello"},
                    {"role": "user", "content": "What is 3 + 5?"},
                ],
                "metadata": {"role": "helper", "tone": "formal", "language": "English"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    cfg = ExperimentConfig(
        name="reload-eval",
        output_dir=str(tmp_path / "run_reload"),
        data=DataConfig(mode="direct_dataset", train_path=str(tr_path), eval_path=str(ev_path)),
    )
    bundle = build_or_load_dataset(cfg, TaskSpec(cfg), work_dir=tmp_path / "run_reload")
    assert bundle.eval_count == 1
    reloaded = json.loads(bundle.eval_path.read_text(encoding="utf-8").strip())
    assert reloaded["student_messages"][0] == {"role": "system", "content": "Role: helper | Tone: formal"}
    assert reloaded["history"] == [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
    assert reloaded["metadata"] == {"role": "helper", "tone": "formal", "language": "English"}
    assert "metadata" not in reloaded["metadata"]
