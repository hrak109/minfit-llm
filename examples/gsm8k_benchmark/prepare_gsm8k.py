"""Download and format public `openai/gsm8k` splits into minfit-llm OpenAI-chat JSONLs.

Usage:
    python examples/gsm8k_benchmark/prepare_gsm8k.py --out-dir data/gsm8k --train-size 1000 --eval-size 250
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from gsm8k_task import SYSTEM_PROMPT


def _to_chat_row(question: str, answer: str, split_name: str, idx: int) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question.strip()},
            {"role": "assistant", "content": answer.strip()},
        ],
        "meta": {
            "category": "gsm8k",
            "split": split_name,
            "row_id": idx,
        },
    }


def prepare_gsm8k(
    out_dir: Path,
    train_size: int = 1000,
    val_size: int = 200,
    eval_size: int = 250,
    seed: int = 42,
) -> tuple[Path, Path]:
    from datasets import load_dataset

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    eval_path = out_dir / "eval.jsonl"

    rng = random.Random(seed)
    ds = load_dataset("openai/gsm8k", "main")

    all_train_idx = list(range(len(ds["train"])))
    rng.shuffle(all_train_idx)
    val_idx = all_train_idx[: max(0, min(val_size, len(all_train_idx)))]
    rem_train_idx = all_train_idx[len(val_idx) :]
    train_idx = rem_train_idx[: min(train_size, len(rem_train_idx))] if train_size > 0 else rem_train_idx

    test_idx = list(range(len(ds["test"])))
    rng.shuffle(test_idx)
    if eval_size > 0:
        test_idx = test_idx[: min(eval_size, len(test_idx))]

    with train_path.open("w", encoding="utf-8") as f:
        for i in train_idx:
            row = ds["train"][i]
            f.write(json.dumps(_to_chat_row(row["question"], row["answer"], "train", i), ensure_ascii=False) + "\n")

    if val_idx:
        with val_path.open("w", encoding="utf-8") as f:
            for i in val_idx:
                row = ds["train"][i]
                f.write(json.dumps(_to_chat_row(row["question"], row["answer"], "val", i), ensure_ascii=False) + "\n")

    with eval_path.open("w", encoding="utf-8") as f:
        for i in test_idx:
            row = ds["test"][i]
            f.write(json.dumps(_to_chat_row(row["question"], row["answer"], "test", i), ensure_ascii=False) + "\n")

    print(f"Wrote {len(train_idx)} train -> {train_path}")
    if val_idx:
        print(f"Wrote {len(val_idx)} val   -> {val_path}")
    print(f"Wrote {len(test_idx)} eval  -> {eval_path}")
    return train_path, eval_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare public GSM8K JSONL splits for minfit-llm")
    parser.add_argument("--out-dir", type=Path, default=Path("data/gsm8k"))
    parser.add_argument("--train-size", type=int, default=1000)
    parser.add_argument("--val-size", type=int, default=200)
    parser.add_argument("--eval-size", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare_gsm8k(
        args.out_dir,
        train_size=args.train_size,
        val_size=args.val_size,
        eval_size=args.eval_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
