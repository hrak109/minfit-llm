<div align="center">

# MinFit-LLM

**Distill grounded teacher knowledge into the smallest, fastest open-weight LLM that clears your SLA.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB.svg)](pyproject.toml)
[![CI](https://github.com/hrak109/minfit-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/hrak109/minfit-llm/actions/workflows/ci.yml)
[![CLI](https://img.shields.io/badge/CLI-minfit-2ea44f.svg)](#quickstart)

</div>

---

Give `minfit-llm` a dataset, optional verified reference knowledge (data), and hard SLA targets (`min_accuracy_pct`, `min_tokens_per_sec`, `max_params_b`). It automatically searches your candidate model ladder (`0.5B–72B`), runs **4-bit QLoRA SFT (`packing=False`) + configurable Inquisitor-Generator SFT-anchored DPO refinement loops** (with strict rollback keeping the best checkpoint whenever a loop ties or regresses), exports quantized **GGUF (`Q4_K_M` default, with built-in `llama-imatrix` calibration) + Ollama `Modelfile`** artifacts, and verifies the final winner **once** on a locked, leakage-audited test split.

*(Inspired by Wong et al.'s [Generative Synthesis](https://arxiv.org/abs/1809.05904) framework — iterative generator–inquisitor synthesis under operational constraints.)*

### Quick Definitions (How We Measure Everything)

- **Open-Book vs. Closed-Book:**
  - **Open-Book:** Task prompt **plus** injected reference knowledge (data) at inference time (`415–934` input tokens).
  - **Closed-Book:** **No runtime reference knowledge (data) lookup** — the model relies purely on its learned weights. Untuned `Base` and `Teacher` closed-book baselines receive the full task instructions (`~400` tokens) without reference knowledge, while `MinFit` closed-book students run on a compact prompt (`73–148` tokens).
- **Two-Gate Evaluation (every model is graded identically, greedy `temperature=0.0`):**
  - **Gate 1 (Deterministic, 0 ms):** Automated code checks — valid JSON syntax & required keys, no repetition/garbled output/prompt echo, exact tool-call or math match, and optional reference knowledge numerical value tolerance verification (`validation.numeric_tolerance_pct`, default `±20%`).
  - **Gate 2 (Semantic Judge, optional):** An independent LLM (recommended from a different model family than your teacher and students to prevent self-judge bias) that uses your reference knowledge (data) (when provided, without seeing any teacher reference answer) to grade factual accuracy, tone, language, and completeness on responses that clear Gate 1.
- **Model Naming:** **`Base`** = untuned off-the-shelf model · **`Teacher`** = larger reference model · **`MinFit`** = student model fine-tuned with `minfit-llm`. All default exports are **4-bit `Q4_K_M` GGUF**.

### Experimental Setup (Models, Reference DB & Settings Used Below)

`minfit-llm` is **model-agnostic** (works with any Ollama, vLLM, or OpenAI-compatible model). The benchmark results below use the specific experimental setup in the table; additional experiments on more open, reproducible datasets will be added in future updates.

| Component | Production Assistant Benchmark *(Main)* | Public Benchmarks *(Reproducible)* |
| :--- | :--- | :--- |
| **Teacher Model** | `gemma4:31b` | `qwen3.8:27b` |
| **Student Models** | `Gemma-4 E2B` (`2.3B` active / `5.15B` total), `Gemma-4 E4B` (`4.5B` active / `8.0B` total) | `Qwen-2.5 1.5B` (`1.5B`) |
| **Gate-2 Judge** | Cross-family `qwen3.8:27b` *(zero shared family with `gemma4`)* | *None* (100% deterministic Gate 1) |
| **Reference Knowledge (data)** *(train/eval only)* | Verified USDA/MFDS nutrition & MET exercise reference knowledge (data) (`±20%` Python verifier) | 12-tool canonical JSON schema catalog |
| **Decoding & Hardware** | Greedy `temperature=0.0`, `seed=42` · `A100 40 GB` | Greedy `temperature=0.0`, `seed=42` · `L4 24 GB` |

---

## Headline Results (Default 4-Bit `Q4_K_M` Focus)

| Accomplishment | Result on Unseen Locked Test |
| :--- | :--- |
| **4-Bit Edge Flagship (`MinFit Gemma-4 E4B`)** | **`84.5%`** with built-in `llama-imatrix` (`81.0%` standard `Q4_K_M`, **`4.97 GiB`**) — **+20.5 pts** over untuned `Base Gemma-4 E4B` Open-Book (`64.0%`), matching `Teacher Gemma-4 31B` Closed-Book (`85.5%`) while cutting Open-Book prompt length by **65%** (`419 → 148` tokens; `-63%` vs. Closed-Book `401` tokens). |
| **Ultra-Compact Edge (`MinFit Gemma-4 E2B`)** | **`77.5%`** (`Q4_K_M`, **`3.19 GiB`**, `2.3B` active) — beats a **2× larger untuned `Base Gemma-4 E4B` Open-Book** (`64.0%`) by **+13.5 pts**. |
| **High-Precision Option (`MinFit Gemma-4 E4B Q8_0`)** | **`88.5%`** (`Q8_0`, **`7.46 GiB`**) — **+3.0 pts** above `Teacher Gemma-4 31B` Closed-Book (`85.5%`) with **2.8× higher Ref-Knowledge Recall** (`70.8%` vs. `25.0%`), and within **3.5 pts** of `Teacher Gemma-4 31B` Open-Book (`92.0%`). |
| **Public Tool Calling (`MinFit Qwen-2.5 1.5B`)** | **`85.1%`** (`Q4_K_M`, **`0.92 GiB`**) Closed-Book using **92% fewer input tokens** (`934 → 73`) — matching/exceeding 18× larger `Teacher Qwen-3.8 27B` Open-Book (`83.0%`). |

*Full 95% bootstrap confidence intervals, exact McNemar `p`-values, per-role/per-tone tables, and ablations are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).*

---

## Main Benchmark — Production Assistant *(Masked Bilingual 10-Role Dataset)*

> **What This Dataset Looks Like:** A proprietary in-production bilingual (**English + Korean**) personal assistant dataset with all sensitive user strings and branding masked. It spans **10 everyday roles** — **7 structured JSON tools** (calendar/tasks, nutrition/calorie logging, workout tracking, notes, travel log, personal diary, and credential vault) plus **3 conversational/language-tutor roles** — across **7 tones** (casual, concise, formal, hype, loving, roast, supportive) and multi-turn conversations (including adversarial history-poisoning turns).
> **Split:** **`3,231` train / `120` val / `200` unseen test** (`10 EN + 10 KO` per role, `0` exact or fuzzy overlap). All runs executed on one **`A100 40 GB`** (`temp=0.0`).

| Model | Params *(Active / Total)* | Quant / Size | Prompt Mode | Prompt Tok | Gate-1 | **Gate-2** | EN / KO | Ref-Knowledge Recall (`n=24`)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Teacher Gemma-4 31B`** | `31B` | `Q4_K_M · ~19 GiB` | Open-Book | `419` | `98.0%` | **`92.0%`** | `93% / 91%` | `83.3%` |
| **`Teacher Gemma-4 31B`** | `31B` | `Q4_K_M · ~19 GiB` | Closed-Book | `401` | `99.5%` | **`85.5%`** | `88% / 83%` | `25.0%` |
| **`Base Gemma-4 E4B`** | `4.5B / 8.0B` | `Q4_K_M · 6.13 GiB` | Open-Book | `415` | `83.5%` | `64.0%` | `62% / 66%` | `75.0%` |
| **`Base Gemma-4 E4B`** | `4.5B / 8.0B` | `Q4_K_M · 6.13 GiB` | Closed-Book | `397` | `83.5%` | `56.0%` | `52% / 60%` | `12.5%` |
| **`Base Gemma-4 E2B`** | `2.3B / 5.15B` | `Q4_K_M` | Open-Book | `415` | `71.5%` | `49.5%` | `46% / 53%` | `41.7%` |
| **`Base Gemma-4 E2B`** | `2.3B / 5.15B` | `Q4_K_M` | Closed-Book | `397` | `70.5%` | `45.0%` | `39% / 51%` | `0.0%` |
| **`MinFit Gemma-4 E2B`** | `2.3B / 5.15B` | **`Q4_K_M · 3.19 GiB`** | **Closed-Book** | **`148 (-65%)`** | `97.5%` | **`77.5%`** | `79% / 76%` | `62.5%` |
| **`MinFit Gemma-4 E4B`** | `4.5B / 8.0B` | **`Q4_K_M · 4.97 GiB`** | **Closed-Book** | **`148 (-65%)`** | **`99.0%`** | **`81.0%`** | `83% / 79%` | `54.2%` |
| **`MinFit Gemma-4 E4B`** | `4.5B / 8.0B` | **`Q4_K_M + imatrix · 4.97 GiB`** | **Closed-Book** | **`148 (-65%)`** | **`99.0%`** | **`84.5%`** | **`84% / 85%`** | `58.3%` |
| **`MinFit Gemma-4 E4B`** | `4.5B / 8.0B` | `Q8_0 · 7.46 GiB` | **Closed-Book** | **`148 (-65%)`** | **`99.5%`** | **`88.5%`** | **`88% / 89%`** | **`70.8%`** |

*\***Ref-Knowledge Recall (`n=24`)** tests the 24 unseen calorie/workout prompts whose foods or exercises appear in the verified USDA/MFDS/MET reference knowledge (data). Closed-book `MinFit` models see **no** lookup at inference — they must recall accurate values (`±20%`) strictly from learned weights. Base Ollama downloads include multimodal encoders; `MinFit` exports are text-only GGUF.*

![MinFit Closed-Book Students vs Open/Closed Baselines on Production Assistant Benchmark](docs/figures/fig1_pareto_frontier.png)

### Built-In `llama-imatrix` Calibration & Quantization Findings

Standard 4-bit rounding (`Q4_K_M`) treats every weight equally, which disproportionately erases memorized numbers (calories, MET reference values) while leaving conversational style intact. Enabling **`training.imatrix_enabled: true`** runs a fast `Q8_0`-calibrated `llama-imatrix` pass over your training data (~15 seconds, zero test rows) to protect high-activation weights during quantization:

```yaml
training:
  quants: [q4_k_m]
  imatrix_enabled: true      # Q8_0-calibrated importance matrix (falls back cleanly if llama-imatrix is absent)
  imatrix_chunks: 48
  imatrix_ctx: 512
```

To isolate quantization effects cleanly, all 6 rows below quantize the **exact same post-DPO `MinFit Gemma-4 E4B` checkpoint** (`A100 40 GB`, `N=200`; the main table above reports each tier's best checkpoint, where initial SFT reached `88.5%` at `Q8_0` and `81.0%` at naive `Q4_K_M`).

| Quantization | Size (`GiB`) | Speed | Gate-1 | **Gate-2** | Behavioral (`n=160`) | Ref-Knowledge Recall (`n=24`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Q8_0`** *(reference)* | `7.45 GiB` | `104.5 tok/s` | `99.0%` | **`87.0%`** | `89.4%` | `66.7%` |
| **`Q5_K_M`** | `5.36 GiB` | `115.5 tok/s` | `98.5%` | **`85.5%`** | `86.9%` | `66.7%` |
| **`Q4_K_M + imatrix`** *(recommended 4-bit)* | **`4.97 GiB`** | **`119.3 tok/s`** | **`99.0%`** | **`84.5%`** | **`86.9%`** | **`58.3%`** |
| **`Q4_0`** | `4.83 GiB` | `128.8 tok/s` | `99.0%` | `82.5%` | `81.9%` | `75.0%` |
| **`Q4_K_M`** *(naive, no `imatrix`)* | `4.97 GiB` | `120.6 tok/s` | `99.0%` | `77.5%` | `80.6%` | `41.7%` |
| **`Q3_K_M`** *(avoid on Gemma-4 PLE)* | `4.52 GiB` | `124.2 tok/s` | `82.5%` | **`49.0%`** | `55.6%` | `4.2%` |

- **Free +7.0 pt lift at 4-bit:** `Q4_K_M + imatrix` (`4.966 GiB`) and naive `Q4_K_M` (`4.965 GiB`) match to within `1 MB` and decode at the same speed (`~120 tok/s`).
- **Avoid 3-bit on PLE models:** `Q3_K_M` saves only `0.31 GiB` (`-6.4%`) vs. `Q4_0` because Gemma-4 keeps Per-Layer Embedding (PLE) and head tensors unquantized, yet collapses `-33.5 pts` (`4.2%` numeric, `0%` multilingual, 1 runner error).
- **When DPO helps vs. when SFT wins:** On our dense, clean 3,231-row production dataset, initial SFT already reaches near the model's ceiling overall (`Q8_0`: `88.5%` vs. post-DPO `87.0%`, `p = 0.38`). DPO specifically improved multi-turn/poisoned-history robustness at `Q4_K_M` (`81.3% → 90.6%`) and `christian` (`60% → 80%`) at a trade-off on single-turn numeric recall — which is why strict `>` rollback keeps the earlier checkpoint whenever a DPO loop ties or regresses on validation.

![6-Quantization + imatrix Pareto Frontier and Selective Forgetting](docs/figures/fig3_quant_cliff_and_router.png)

---

## Public Reproducible Benchmarks *(1-Command Repro, Gate 1 Only)*

Anyone can reproduce these using public Apache-2.0 datasets with **zero LLM judge**:

- **Function Calling ([`examples/tool_calling_benchmark/`](examples/tool_calling_benchmark/)):** Built from `glaiveai/glaive-function-calling-v2` — everyday user requests (e.g., currency conversion, loan/BMI/tip calculators, movie/restaurant search) that must output the exact JSON tool name and arguments across **12 distinct tools**. Deduplicated and template-clustered before splitting: **`467` train / `47` val / `94` unseen test** (`0` overlap).
- **Math Reasoning ([`examples/gsm8k_benchmark/`](examples/gsm8k_benchmark/)):** Multi-step grade-school word problems from `openai/gsm8k` ending with exact answer `#### <number>` (`1,000` train / `200` val / `250` unseen test). *(Untuned baselines: `40.0%` `Llama-3.2 1B`, `39.2%` `Qwen-2.5 1.5B`; full training script included.)*

| Model | Params | Quant / Size | Prompt Mode | Avg Input Tok | **Exact Match** | Speed / P95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Teacher Qwen-3.8 27B`** | `27B` | `Q4_K_M` | Open-Book | `934` | `83.0%` | `44.9 tok/s` / `1,656 ms` |
| **`Base Qwen-2.5 1.5B`** | `1.5B` | `Q4_K_M` | Open-Book | `917` | `83.0%` | `178.0 tok/s` / `207 ms` |
| **`MinFit Qwen-2.5 1.5B`** | **`1.5B`** | **`Q4_K_M · 0.92 GiB`** | **Closed-Book** | **`73 (-92%)`** | **`85.1%`** | `128.1 tok/s` / `242 ms` |

*Upper-bound Oracle reference (handed only the single gold tool schema per query): `Base Qwen-2.5 1.5B` = `89.4%` (`231 tok`, `183 ms` P95). Untuned closed-book `Base Qwen-2.5 1.5B` (`5.3%`) is omitted from the table because without the 12 tool names/keys in its prompt an untuned model can only guess exact API names; see [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md#part-a--reproducible-open-source-benchmarks-apache-20-deterministic-zero-llm-judge) for all raw baselines and the 3-arm ablation (`83.0%–86.2%`).*

```bash
python examples/tool_calling_benchmark/prepare_tool_calling.py --out-dir data/tool_calling --top-k 12
minfit run examples/tool_calling_benchmark/experiment_with_ref.yaml --resume
```

![Public glaive-v2 Benchmark and Val vs Locked-Test Selection Audit](docs/figures/fig2_inquisitor_ablation.png)

**→ Complete tables (95% CIs, exact McNemar `p`-values, all 10 roles, EN/KO matrix, all 7 tones, verifier-vs-judge audit, and forensic appendix): [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**

---

## Methodological Rigor

Every clean run enforces five automated safeguards (`pytest -q`):

1. **Zero-Overlap 3-Way Locked Splits:** `LeakageGuard` strips leading timestamps, ISO dates, and request IDs before exact + Jaccard matching; near-duplicate variants stay grouped in the same split; `val` drives selection and rollback; **`test` is evaluated once**.
2. **Explicit `packing=False` SFT & TRL 5.x RPO/SFT Anchor:** Eliminates silent final-turn loss masking across packed conversations and uses `loss_type=["sigmoid", "sft"]` + `loss_weights=[1.0, rpo_alpha]` so SFT regularization is never dropped under Unsloth/TRL 5.x.
3. **Strict Cross-Family Judging & Configurable Numeric Hook:** Uses a judge from a separate model family (`--no-reference-answer`) plus the generic `TaskSpec.verify_numeric_facts()` hook (`validation.numeric_tolerance_pct`). Raw judge verdicts remain unmodified.
4. **Greedy Determinism:** `eval_temperature: 0.0` + fixed `seed` across every baseline, student, and quantization sweep, with timed single-user inference isolated at `workers=1` (parallelism restricted to stateless `judge_workers`).
5. **Strict Rollback & Preemption Safety:** Flat (`+0.0%`) or regressed DPO loops **never** overwrite an earlier cleaner checkpoint (strict `>` tie-break hardened in `main` after our `v2.4` audit); training/export run in isolated subprocesses with automatic VRAM eviction and SHA-256 `--resume`.

---

## How It Works

![MinFit-LLM End-to-End Architecture: Reference Knowledge, Adaptive Distillation, Two-Gate Verification & GGUF Export](docs/figures/fig0_architecture.png)

- **Reference Knowledge DB *(train & eval only)*:** Optional verified reference knowledge (data) (`reference_knowledge_path`) grounds the teacher, Inquisitor probes, and eval gates — **never** injected into the deployed student at runtime.
- **Adaptive Distillation & Export:** Walks your student ladder (`0.5B–72B`) using 4-bit QLoRA SFT (`packing=False`), optional SFT-anchored Inquisitor+DPO loops with strict `>` rollback, and GGUF export (`Q4_K_M` default + optional `Q8_0`-calibrated `llama-imatrix`).
- **Two-Gate Verification:** **Gate 1** (`0 ms`, zero LLM cost) catches schema, repetition, echo, exact-match, and configurable Python numeric errors (`±numeric_tolerance_pct`); **Gate 2** (optional cross-family judge, `--no-reference-answer`) evaluates factual accuracy, tone, language, and completeness on responses that pass Gate 1.
- **Locked Test & Clean Repo Split:** The adaptive router escalates on plateaus, runs the **locked unseen test once**, and writes a full reproducible report. Create or expand synthetic datasets in companion repo [`autogen-datasets`](https://github.com/hrak109/autogen-datasets); `minfit-llm` auto-detects its output folders (`dataset_manifest.json`).

---

## Installation

```bash
git clone https://github.com/hrak109/minfit-llm.git && cd minfit-llm
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[train,router,docs]"   # or `pip install -e .` for CPU-only CLI/TUI/eval
```

<details>
<summary><b>More install options (HPC modules, rootless <code>uv</code>, PATH symlinks, GPU tier matrix)</b></summary>

- **HPC with Python &lt; 3.10:** `module load python/3.10` (or `anaconda3`) before creating `.venv`.
- **Rootless via `uv`:** `curl -LsSf https://astral.sh/uv/install.sh | sh && uv venv --python 3.11 --seed .venv && source .venv/bin/activate`.
- **Skip `source .venv/bin/activate` later:** Running `minfit ui` once auto-links `~/.local/bin/minfit` on Linux/macOS.
- **Extras:** `.[train]` (CUDA QLoRA + Unsloth + GGUF export), `.[router]` (ONNX INT8 router), `.[docs]` (PDF/DOCX), `.[dev]` (pytest/ruff).

| Hardware Tier | Recommended Workflow |
| :--- | :--- |
| **Consumer GPU (6–16 GB)** | Cloud API or 7B–14B local teacher; right-size **0.5B–4.5B** students (`minfit run`). |
| **Workstation / Cloud (24–48 GB)** | Local 27B–32B Ollama/vLLM teacher; right-size **0.5B–14B** students. |
| **Slurm HPC (no GPU on login node)** | Generate batch scripts with `minfit slurm-gen` (per-job isolated `OLLAMA_PORT`). |
| **macOS / Windows (no WSL2)** | Use CLI/TUI/eval locally; train remotely via `slurm-gen` (Windows supports training via WSL2+CUDA). |
</details>

---

## Quickstart

```bash
python examples/receipt_extractor/run_demo.py        # 2-second zero-GPU end-to-end demo
minfit inspect runs/demo-receipt-extractor --status all
```

Launch the **9-step SSH-friendly Terminal Console** (`minfit ui`) or run directly:

```bash
minfit setup-ollama --pull gemma4:31b              # (Optional, Linux/HPC)
minfit init --out experiment.yaml                  # interactive config builder
minfit doctor experiment.yaml                      # preflight config, GPU & endpoint health check
minfit run experiment.yaml --resume                # adaptive sizing loop (safe to preempt/resume)
minfit inspect runs/<name> --status fail           # browse pass/fail eval outputs
```

---

**Reference:** A. Wong, M. J. Shafiee, B. Chwyl, F. Li, *"Fermi Nets: Generative Synthesis of Deep Neural Networks"* (2018), [arXiv:1809.05904](https://arxiv.org/abs/1809.05904).  
**License:** [Apache License 2.0](LICENSE)
