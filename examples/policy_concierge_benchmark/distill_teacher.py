"""Resumable Open-Book teacher distillation for the Enterprise Policy & Pricing Concierge benchmark.

Calls an Open-Book teacher (with NovaStack SKU/policy reference context injected), validates every
reply through Gate-1 (`validate_deterministic`) + Python `verify_numeric_facts()`, strips all
runtime reference context, merges with `cpu_numeric_drills.jsonl`, verifies zero leakage against
`val_set.jsonl` + `test_set.jsonl`, and writes pure closed-book `sft_train.jsonl`.

Usage:
    python examples/policy_concierge_benchmark/distill_teacher.py \
        --data-dir data/policy_concierge --model gemma4:31b --workers 2
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from examples.policy_concierge_benchmark.concierge_task import PolicyConciergeTask  # noqa: E402
from minfit_llm.config import EndpointConfig, ExperimentConfig, ValidationConfig  # noqa: E402
from minfit_llm.eval.leakage import LeakageGuard  # noqa: E402
from minfit_llm.llm.client import LLMClient  # noqa: E402
from minfit_llm.task import TaskSample  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def distill_dataset(
    data_dir: Path,
    model: str = "gemma4:31b",
    base_url: str = "http://127.0.0.1:11434/v1",
    workers: int = 2,
    numeric_tol_pct: float = 10.0,
    seed: int = 42,
    resume: bool = True,
) -> dict[str, int]:
    seeds = _load_jsonl(data_dir / "distill_seeds.jsonl")
    drills = _load_jsonl(data_dir / "cpu_numeric_drills.jsonl")
    val_rows = _load_jsonl(data_dir / "val_set.jsonl")
    test_rows = _load_jsonl(data_dir / "test_set.jsonl")
    if not seeds:
        raise FileNotFoundError(f"Missing or empty distill_seeds.jsonl in {data_dir}; run prepare_benchmark.py first.")

    guard = LeakageGuard(
        [str(r["prompt"]) for r in val_rows + test_rows],
        strip_timestamps=True,
        char_ngram_threshold=0.55,
        char_ngram_n=4,
    )
    task = PolicyConciergeTask(
        ExperimentConfig(name="concierge-distill", validation=ValidationConfig(numeric_tolerance_pct=numeric_tol_pct))
    )

    cache_path = data_dir / "teacher_distilled.jsonl"
    cached_by_prompt: dict[str, dict[str, Any]] = {}
    if resume and cache_path.exists():
        for obj in _load_jsonl(cache_path):
            p = str((obj.get("meta") or {}).get("prompt") or "")
            if p:
                cached_by_prompt[p] = obj

    pending = [s for s in seeds if s["prompt"] not in cached_by_prompt and not guard.is_overlap(s["prompt"])[0]]
    rejected = 0
    cfg = EndpointConfig(
        provider="ollama",
        base_url=base_url,
        model=model,
        temperature=0.2,
        max_tokens=768,
        num_ctx=4096,
        seed=seed,
        timeout_sec=180.0,
    )
    mode = "a" if (resume and cache_path.exists()) else "w"
    with LLMClient(cfg) as cli, cache_path.open(mode, encoding="utf-8") as fh:
        try:
            def _solve(item: dict[str, Any]) -> dict[str, Any] | None:
                p = str(item["prompt"])
                t_sys = str(item["teacher_system_prompt"])
                c_sys = str(item["student_system_prompt"])
                role = str(item["category"])
                history = list(item.get("history") or [])
                teacher_sample = TaskSample(
                    prompt=p,
                    category=role,
                    system_prompt=c_sys,
                    history=history,
                    metadata={**dict(item.get("metadata") or {}), "teacher_system_prompt": t_sys},
                )
                eval_sample = TaskSample(
                    prompt=p,
                    category=role,
                    system_prompt=c_sys,
                    history=history,
                    metadata=dict(item.get("metadata") or {}),
                )
                teacher_msgs = task.build_teacher_messages(teacher_sample)
                for attempt in range(2):
                    reply = cli.chat(
                        teacher_msgs,
                        temperature=0.2 + 0.2 * attempt,
                        disable_thinking=True,
                    ).text.strip()
                    if not task.validate_deterministic(reply, eval_sample).ok:
                        continue
                    chk, ok, _det = task.verify_numeric_facts(reply, eval_sample)
                    if chk and not ok:
                        continue
                    return {
                        "messages": [
                            {"role": "system", "content": c_sys},
                            *history,
                            {"role": "user", "content": p},
                            {"role": "assistant", "content": reply},
                        ],
                        "meta": {
                            **dict(item.get("metadata") or {}),
                            "category": role,
                            "prompt": p,
                            "teacher_model": model,
                            "teacher_system_prompt": t_sys,
                            "source": "teacher_distilled",
                        },
                    }
                return None

            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                futs = [pool.submit(_solve, item) for item in pending]
                for idx, fut in enumerate(as_completed(futs), start=1):
                    rec = fut.result()
                    if rec is None:
                        rejected += 1
                    else:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                        cached_by_prompt[rec["meta"]["prompt"]] = rec
                    if idx % 50 == 0 or idx == len(pending):
                        print(f"[distill] {idx}/{len(pending)} | kept={len(cached_by_prompt)} | rejected={rejected}", flush=True)
        finally:
            cli.unload_model(model)

    combined = list(cached_by_prompt.values()) + drills
    random.Random(seed).shuffle(combined)
    sft_path = data_dir / "sft_train.jsonl"
    sft_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in combined), encoding="utf-8")
    stats = {
        "model": model,
        "teacher_kept": len(cached_by_prompt),
        "teacher_rejected": rejected,
        "cpu_drills": len(drills),
        "sft_train_total": len(combined),
    }
    (data_dir / "distill_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill grounded Open-Book teacher targets for the Policy Concierge benchmark.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/policy_concierge"))
    parser.add_argument("--model", default="gemma4:31b")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--numeric-tol-pct", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    stats = distill_dataset(
        args.data_dir,
        model=args.model,
        base_url=args.base_url,
        workers=args.workers,
        numeric_tol_pct=args.numeric_tol_pct,
        seed=args.seed,
        resume=not args.no_resume,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
