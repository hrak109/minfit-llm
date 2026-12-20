"""Zero-GPU end-to-end demo of rightsize-llm's adaptive sizing loop, custom TaskSpec,
leakage audit, DPO + Inquisitor refinement, and statistical report generation.

Runs in <1 second with no GPU, no Ollama server, and no API keys:
    python examples/receipt_extractor/run_demo.py
    rightsize inspect runs/demo-receipt-extractor --status all
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from rightsize_llm.config import ExperimentConfig
from rightsize_llm.engine.orchestrator import AdaptiveSizingEngine
from rightsize_llm.models.registry import ModelSpec

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CFG = _REPO_ROOT / "examples" / "receipt_extractor" / "experiment.yaml"
_SAMPLE_DATA = _REPO_ROOT / "examples" / "receipt_extractor" / "sample_data.jsonl"


def _load_gold_lookup() -> dict[str, str]:
    lookup: dict[str, str] = {}
    for line in _SAMPLE_DATA.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        lookup[row["prompt"].strip()] = row["answer"]
    return lookup


class _DemoReceiptBackend:
    """Deterministic simulator exercising real orchestrator, validators, and reporting."""

    def __init__(self, gold_by_prompt: dict[str, str]) -> None:
        self.gold_by_prompt = gold_by_prompt
        self._call_idx: dict[str, int] = {}

    def preflight_check(self, spec: ModelSpec, eval_rows: list[dict[str, Any]]) -> tuple[bool, float, str]:
        base_lat = 110.0 if spec.params_b < 1.0 else (185.0 if spec.params_b < 2.0 else 320.0)
        return True, base_lat, "ok (demo)"

    def train_sft(self, spec: ModelSpec, train_jsonl: Path, out_dir: Path) -> Path:
        adapter = out_dir / "final"
        adapter.mkdir(parents=True, exist_ok=True)
        return adapter

    def train_dpo(self, spec: ModelSpec, dpo_jsonl: Path, base_adapter: Path, out_dir: Path) -> Path:
        adapter = out_dir / "final"
        adapter.mkdir(parents=True, exist_ok=True)
        return adapter

    def export_student(self, spec: ModelSpec, adapter_dir: Path, out_dir: Path, tag: str) -> tuple[str, float]:
        out_dir.mkdir(parents=True, exist_ok=True)
        return tag, round(spec.est_q4_size_gb, 3)

    def generate_reply(self, served_tag: str, messages: list[dict[str, str]]) -> tuple[str, float]:
        idx = self._call_idx.get(served_tag, 0)
        self._call_idx[served_tag] = idx + 1
        prompt = messages[-1]["content"].strip() if messages else ""
        gold = self.gold_by_prompt.get(
            prompt,
            '```json\n{"merchant": "Corner Bakery", "total": 12.5, "currency": "USD", "date": "2026-08-01"}\n```',
        )

        # Simulate realistic progression:
        #   - 0.5B Loop 0 -> 0% on eval (negative total & bad ISO date -> early_escalate_too_far)
        #   - 1.5B Loop 0 -> 50% on eval (bad ISO date on alternate rows -> triggers DPO + Inquisitor)
        #   - 1.5B Loop 1 -> 100% on eval (SLA_MET!)
        if "qwen2.5-0.5b" in served_tag:
            return (
                '```json\n{"merchant": "Unknown", "total": -5.0, "currency": "USD", "date": "03/14/2026"}\n```',
                108.0,
            )
        if "qwen2.5-1.5b" in served_tag and served_tag.endswith("-l0"):
            if idx % 2 == 0:
                return gold, 182.0
            return (
                '```json\n{"merchant": "Shop", "total": 12.5, "currency": "USD", "date": "2026/05/01"}\n```',
                194.0,
            )
        return gold, 186.0


def _demo_teacher(messages: list[dict[str, str]]) -> str:
    sys_txt = messages[0]["content"] if messages else ""
    if "adversarial QA red-teamer" in sys_txt:
        return json.dumps(
            [
                {
                    "prompt": "Corner Bakery receipt 12.50 USD dated 2026-08-01",
                    "category": "dining",
                    "target_error": "invalid_iso_date",
                },
                {
                    "prompt": "Stationery Depot invoice 38.90 EUR on 2026-09-12",
                    "category": "retail",
                    "target_error": "total_must_be_positive",
                },
            ]
        )
    return '```json\n{"merchant": "Corner Bakery", "total": 12.5, "currency": "USD", "date": "2026-08-01"}\n```'


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-GPU rightsize-llm receipt extractor demo")
    parser.add_argument("--out", default="runs/demo-receipt-extractor", help="Output directory for demo artifacts")
    args = parser.parse_args()

    cfg = ExperimentConfig.load(_DEFAULT_CFG)
    cfg.output_dir = str(args.out)
    cfg.data.train_path = str(_SAMPLE_DATA)
    cfg.task_plugin = str(_REPO_ROOT / "examples" / "receipt_extractor" / "custom_validator.py") + ":ReceiptTaskSpec"
    cfg.workers = 1
    cfg.training.inquisitor_enabled = True
    cfg.training.inquisitor_probes_per_loop = 2
    cfg.targets.early_escalate_gap_pct = 45.0  # 0.5B (0%) early-escalates; 1.5B (50%) refines via DPO+Inquisitor

    gold_lookup = _load_gold_lookup()
    backend = _DemoReceiptBackend(gold_lookup)
    engine = AdaptiveSizingEngine(
        cfg,
        backend=backend,
        teacher_fn=_demo_teacher,
        progress_cb=lambda msg: print(f"[demo] {msg}"),
    )
    summary = engine.run(resume=False)

    run_dir = Path(cfg.output_dir)
    print("\n" + (run_dir / "LEADERBOARD.md").read_text(encoding="utf-8"))
    print(f"Winner: {summary['winner_model']} (loop {summary['winner_loop']})")
    print(f"Artifacts: {run_dir / 'REPORT.md'} | {run_dir / 'eval_outputs.jsonl'}")
    print(f"Browse outputs with: rightsize inspect {run_dir} --status all")


if __name__ == "__main__":
    main()
