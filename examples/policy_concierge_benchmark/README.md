# Enterprise Product & Policy Concierge Benchmark *(Apache-2.0)*

A 100% open-source, self-contained benchmark exercising the full **`minfit-llm`** stack end-to-end:

- **Teacher → Student Distillation:** Grounded Open-Book teacher (`gemma4:31b`, full `~350–450`-token prompt + KB) → compact Closed-Book edge student (`~50–65`-token prompt, **zero runtime lookup**).
- **Rich Multi-Attribute Reference Knowledge (`policy_kb.py` / `policy_kb.json`):** `18` fictional `NovaStack` cloud/SaaS/hardware SKUs (monthly prices, annual & volume-tier discounts, quotas, overages) + `12` enterprise policies (return windows, restocking fees, warranties, RMA fees, uptime SLA credits, P1–P4 response SLAs) + `5` compliance facts.
- **4 Roles × 4 Tones + Multi-Turn / Poisoned-History Turns:**
  1. `pricing_quote` — structured JSON quote matching the customer's exact SKU, seat/unit count, and billing cycle with multiplicative discount/arithmetic invariants.
  2. `policy_action` — refund, RMA, SLA-credit, upgrade, and escalation JSON decisions.
  3. `ticket_triage` — queue, priority (`p1–p4`), and exact SLA response minutes JSON routing.
  4. `compliance_advisor` — plain-prose compliance & tier guidance (no JSON).
- **Two-Gate Verification:** Gate 1 (Pydantic schema, unit-price/total arithmetic invariants, premature-execution guard) + deterministic Python `verify_numeric_facts()` (`±10%` default tolerance) + Gate 2 cross-family blind judge (`qwen4`, `--no-reference-answer`).
- **Strict Zero-Leakage 3-Way Splits (`seed=42`):** `val_set.jsonl` (`120`, `30`/role) / locked `test_set.jsonl` (`200`, `50`/role) / `extra_dpo.jsonl` (`12`), verified `exact=0, fuzzy=0` across all split pairs.

## 3-Command End-to-End Reproduction

```bash
# 1. Generate zero-leakage KB, splits, CPU numeric drills, distillation seeds & extra DPO (<1s, CPU)
python examples/policy_concierge_benchmark/prepare_benchmark.py --out-dir data/policy_concierge

# 2. Distill grounded teacher targets and assemble pure closed-book sft_train.jsonl
python examples/policy_concierge_benchmark/distill_teacher.py \
  --data-dir data/policy_concierge --model gemma4:31b --workers 2

# 3. Run full adaptive distillation + Two-Gate evaluation + stratified llama-imatrix export
minfit run examples/policy_concierge_benchmark/experiment.yaml --resume
```

## Same-Runner Baselines & Blind Cross-Family Judge (`eval_benchmark.py`)

```bash
# Run warmed-up open-book or closed-book baseline (excludes warmup from TTFT/latency)
python examples/policy_concierge_benchmark/eval_benchmark.py baselines \
  --eval-set data/policy_concierge/test_set.jsonl \
  --model gemma4:31b --mode open_book --warmup 3 \
  --out runs/baselines/teacher_31b_open_book.jsonl

# Run model-blind cross-family Gate-2 judge with exact McNemar + Holm-Bonferroni
python examples/policy_concierge_benchmark/eval_benchmark.py judge \
  --eval-set data/policy_concierge/test_set.jsonl \
  --out-dir runs/judge --model qwen4 --no-reference-answer \
  --extra-model 31B-OpenBook=runs/baselines/teacher_31b_open_book.jsonl \
  --extra-model MinFit-E4B=runs/e4b/locked_test_eval_outputs.jsonl
```

## Google Colab (3 Self-Healing Cells, A100 / L4)

Upload [`minfit_colab_policy_concierge.ipynb`](./minfit_colab_policy_concierge.ipynb) and a zipped copy of this repository (`minfit_policy_concierge_bundle.zip`) to Google Drive (`MyDrive/`), then run:
1. **Cell 1** — Setup, unit tests, CUDA `llama-quantize`/`llama-imatrix` build, Ollama (`q8_0` KV), `gemma4:31b` + `qwen4`, same-runner `base-gguf-e4b`/`e2b`, and live smoke checks.
2. **Cell 2** — Dataset prep, teacher distillation, 6 same-runner `2×2` baselines, `MinFit-E2B`, and midway blind `qwen4` judge.
3. **Cell 3** — `MinFit-E4B`, unified `qwen4` judge, Stage 5 6-quant + `llama-imatrix` sweep (`warmup=3`, Median/P95 TTFT), and ultra-lean `minfit_policy_concierge_v2_results.zip`.
