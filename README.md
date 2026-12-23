<div align="center">

# MinFit-LLM

**Distill grounded teacher knowledge into the smallest, fastest open-weight LLM that clears your SLA.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB.svg)](pyproject.toml)
[![CI](https://github.com/hrak109/minfit-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/hrak109/minfit-llm/actions/workflows/ci.yml)
[![CLI](https://img.shields.io/badge/CLI-minfit-2ea44f.svg)](#quickstart)

</div>

---

Give `minfit-llm` a dataset, optional verified reference tables, and hard SLA targets (`min_accuracy_pct`, `min_tokens_per_sec`, `max_params_b`). It automatically searches your candidate model ladder (`0.5B–72B`), runs **4-bit QLoRA SFT (`packing=False`) + configurable Inquisitor-Generator SFT-anchored DPO refinement loops** (with strict rollback keeping the best checkpoint whenever a loop ties or regresses), exports quantized **GGUF (`Q4_K_M` default, with built-in `llama-imatrix` calibration) + Ollama `Modelfile`** artifacts, and verifies the final winner **once** on a locked, leakage-audited test split.

*(Inspired by Wong et al.'s [Generative Synthesis](https://arxiv.org/abs/1809.05904) framework — iterative generator–inquisitor synthesis under operational constraints.)*

### Quick Definitions (How We Measure Everything)

- **Open-Book vs. Closed-Book:**
  - **Open-Book:** Every user prompt includes full task instructions plus reference tables or tool schemas (`400–930` input tokens).
  - **Closed-Book:** Compact prompt only (`73–148` input tokens) — the model relies purely on its learned weights with **no runtime lookup**.
- **Two-Gate Evaluation (every model is graded identically, greedy `temperature=0.0`):**
  - **Gate 1 (Deterministic, 0 ms):** Automated code checks — valid JSON syntax & required keys, no repetition/garbled output/prompt echo, exact tool-call or math match, and optional domain numeric verification (`validation.numeric_tolerance_pct`, default `±20%`).
  - **Gate 2 (Semantic Judge, optional):** An independent cross-family LLM (`qwen3.8:27b`, zero shared family with `gemma4` teacher/students) that grades factual accuracy, tone, language, and completeness on responses that clear Gate 1.
- **Model Naming:** **`Base`** = untuned off-the-shelf model · **`Teacher`** = large reference model (`gemma4:31b` or `qwen3.8:27b`) · **`MinFit`** = student model fine-tuned with `minfit-llm`. All default exports are **4-bit `Q4_K_M` GGUF**.

---

## Headline Results (Default 4-Bit `Q4_K_M` Focus)

| Accomplishment | Result on Unseen Locked Test |
| :--- | :--- |
| **4-Bit Edge Flagship (`MinFit Gemma-4 E4B`)** | **`84.5%`** with built-in `llama-imatrix` (`77.5%` standard `Q4_K_M`, **`4.97 GiB`**) — **+20.5 pts** over untuned `Base Gemma-4 E4B` Open-Book (`64.0%`), matching `Teacher Gemma-4 31B` Closed-Book (`85.5%`) with **65% fewer prompt tokens** (`419 → 148`). |
| **Ultra-Compact Edge (`MinFit Gemma-4 E2B`)** | **`77.5%`** (`Q4_K_M`, **`3.19 GiB`**, `2.3B` active) — beats a **2× larger untuned `Base Gemma-4 E4B` Open-Book** (`64.0%`) by **+13.5 pts**. |
| **High-Precision Option (`MinFit Gemma-4 E4B Q8_0`)** | **`88.5%`** (`Q8_0`, **`7.46 GiB`**) — **+3.0 pts** above `Teacher Gemma-4 31B` Closed-Book (`85.5%`) with **2.8× higher memorized numeric accuracy** (`70.8%` vs. `25.0%`), and within **3.5 pts** of `Teacher Gemma-4 31B` Open-Book (`92.0%`). |
| **Public Tool Calling (`MinFit Qwen-2.5 1.5B`)** | **`85.1%`** (`Q4_K_M`, **`0.92 GiB`**) Closed-Book using **92% fewer input tokens** (`934 → 73`) — beating 18× larger `Teacher Qwen-3.8 27B` Open-Book (`83.0%`). |
| **Consumer 6 GB GPU (`GTX 1060 6 GB`)** | `MinFit Gemma-4 E4B (Q4_K_M)` runs at **100% active GPU offload** (`2.96 GB` active VRAM, **`27.6 tok/s`**), **2.34× faster TTFT** (`2.90×` P95). The `31B` teacher OOMs on `6 GB`. |

*Full 95% bootstrap confidence intervals, exact McNemar `p`-values, per-role/per-tone tables, and ablations are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).*

---

## Track 1 — Public Reproducible Benchmarks *(1-Command Repro, Gate 1 Only)*

Anyone can reproduce these using public Apache-2.0 datasets with **zero LLM judge**:

- **Function Calling ([`examples/tool_calling_benchmark/`](examples/tool_calling_benchmark/)):** Built from `glaiveai/glaive-function-calling-v2` — everyday user requests (e.g., currency conversion, loan/BMI/tip calculators, movie/restaurant search) that must output the exact JSON tool name and arguments across **12 distinct tools**. Deduplicated and template-clustered before splitting: **`467` train / `47` val / `94` unseen test** (`0` overlap).
- **Math Reasoning ([`examples/gsm8k_benchmark/`](examples/gsm8k_benchmark/)):** Multi-step grade-school word problems from `openai/gsm8k` ending with exact answer `#### <number>` (`1,000` train / `200` val / `250` unseen test). *(Untuned baselines: `40.0%` `Llama-3.2 1B`, `39.2%` `Qwen-2.5 1.5B`; full training script included.)*

| Model | Params | Quant / Size | Prompt Mode | Avg Input Tok | **Exact Match** | Speed / P95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Teacher Qwen-3.8 27B`** | `27B` | `Q4_K_M` | Open-Book | `934` | `83.0%` | `44.9 tok/s` / `1,656 ms` |
| **`Base Qwen-2.5 1.5B`** | `1.5B` | `Q4_K_M` | Open-Book | `917` | `83.0%` | `178.0 tok/s` / `207 ms` |
| **`Base Qwen-2.5 1.5B`** | `1.5B` | `Q4_K_M` | Closed-Book | `73` | `5.3%` | `180.9 tok/s` / `195 ms` |
| **`Base Llama-3.2 1B`** | `1.2B` | `Q4_K_M` | Open-Book | `927` | `0.0%` | `154.5 tok/s` / `1,070 ms` |
| **`Base Llama-3.2 1B`** | `1.2B` | `Q4_K_M` | Closed-Book | `84` | `7.5%` | `161.0 tok/s` / `1,028 ms` |
| **`MinFit Qwen-2.5 1.5B`** | **`1.5B`** | **`Q4_K_M · 0.92 GiB`** | **Closed-Book** | **`73 (-92%)`** | **`85.1%`** | `128.1 tok/s` / `242 ms` |

*See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md#part-a--reproducible-open-source-benchmarks-apache-20-deterministic-zero-llm-judge) for the 3-arm reference/Inquisitor ablation (`83.0%–86.2%`, 1-row export jitter on identical Loop 0 SFT weights) and the Oracle 1-tool upper bound (`89.4%` for `Base Qwen-2.5 1.5B`, handed only the single right schema).*

```bash
python examples/tool_calling_benchmark/prepare_tool_calling.py --out-dir data/tool_calling --top-k 12
minfit run examples/tool_calling_benchmark/experiment_with_ref.yaml --resume
```

![Track 1 Public glaive-v2 Benchmark and Val vs Locked-Test Overfitting Audit](docs/figures/fig2_inquisitor_ablation.png)

---

## Track 2 — Production Assistant Benchmark *(Masked Bilingual 10-Role Dataset)*

> **What This Dataset Looks Like:** A proprietary in-production bilingual (**English + Korean**) personal assistant dataset with all sensitive user strings and branding masked. It spans **10 everyday roles** — **7 structured JSON tools** (calendar/tasks, nutrition/calorie logging, workout tracking, notes, travel log, personal diary, and credential vault) plus **3 conversational/language-tutor roles** — across **7 tones** (casual, concise, formal, hype, loving, roast, supportive) and multi-turn conversations (including adversarial history-poisoning turns).
> **Split:** **`3,231` train / `120` val / `200` unseen test** (`10 EN + 10 KO` per role, `0` exact or fuzzy overlap). All runs executed on one **`A100 40 GB`** (`temp=0.0`).

| Model | Params *(Active / Total)* | Quant / Size | Prompt Mode | Prompt Tok | Gate-1 | **Gate-2** | EN / KO | Memorized Numeric (`n=24`) |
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

*Base Ollama downloads include multimodal encoders; `MinFit` exports are text-only GGUF. Detailed CIs and exact McNemar `p`-values are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md#b2-key-exact-two-sided-mcnemar-tests-n200-locked-test).*

![MinFit Closed-Book Students vs Open/Closed Baselines on Track 2](docs/figures/fig1_pareto_frontier.png)

### Built-In `llama-imatrix` Calibration & Quantization Findings

Standard 4-bit rounding (`Q4_K_M`) treats every weight equally, which disproportionately erases memorized numbers (calories, MET tables) while leaving conversational style intact. Enabling **`training.imatrix_enabled: true`** runs a fast `Q8_0`-calibrated `llama-imatrix` pass over your training data (~15 seconds, zero test rows) to protect high-activation weights during quantization:

```yaml
training:
  quants: [q4_k_m]
  imatrix_enabled: true      # Q8_0-calibrated importance matrix (falls back cleanly if llama-imatrix is absent)
  imatrix_chunks: 48
  imatrix_ctx: 512
```

On the **exact same `MinFit Gemma-4 E4B` checkpoint** (`A100 40 GB`, `N=200`):

| Quantization | Size (`GiB`) | Speed | Gate-1 | **Gate-2** | Behavioral (`n=160`) | Memorized Numeric (`n=24`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Q8_0`** *(reference)* | `7.45 GiB` | `104.5 tok/s` | `99.0%` | **`87.0%`** | `89.4%` | `66.7%` |
| **`Q5_K_M`** | `5.36 GiB` | `115.5 tok/s` | `98.5%` | **`85.5%`** | `86.9%` | `66.7%` |
| **`Q4_K_M + imatrix`** *(recommended 4-bit)* | **`4.97 GiB`** | **`119.3 tok/s`** | **`99.0%`** | **`84.5%`** | **`86.9%`** | **`58.3%`** |
| **`Q4_0`** | `4.83 GiB` | `128.8 tok/s` | `99.0%` | `82.5%` | `81.9%` | `75.0%` |
| **`Q4_K_M`** *(naive, no `imatrix`)* | `4.97 GiB` | `120.6 tok/s` | `99.0%` | `77.5%` | `80.6%` | `41.7%` |
| **`Q3_K_M`** *(avoid on Gemma-4 PLE)* | `4.52 GiB` | `124.2 tok/s` | `82.5%` | **`49.0%`** | `55.6%` | `4.2%` |

- **Free +7.0 pt lift at 4-bit:** `Q4_K_M + imatrix` (`4.966 GiB`) and naive `Q4_K_M` (`4.965 GiB`) match to within `1 MB` and decode at the same speed (`~120 tok/s`).
- **Avoid 3-bit on PLE models:** `Q3_K_M` saves only `0.31 GiB` (`-6.4%`) vs. `Q4_0` because Gemma-4 keeps Per-Layer Embedding (PLE) and head tensors unquantized, yet collapses `-33.5 pts` (`4.2%` numeric, `0%` multilingual, 1 runner error).
- **When DPO (`L1/L2`) helps vs. when SFT (`L0`) wins:** On dense, clean SFT data (`v2.4`), `L0` already reached the model ceiling (`Q8_0`: `88.5%` vs. `L2` `87.0%`), and strict rollback keeps `L0` whenever DPO ties or regresses. On sparser or noisier datasets (our 25-tool `glaive-v2` pilot), Inquisitor-DPO lifted `L0 → L1` by **`+10.2 pts`** (`48.2% → 58.4%`).

![6-Quantization + imatrix Pareto Frontier and Selective Forgetting](docs/figures/fig3_quant_cliff_and_router.png)

### Consumer Edge GPU (`GTX 1060 6 GB`) & All-10-Role Breakdown

On a 6 GB consumer GPU (where the `31B` teacher OOMs), compact prompts cut input tokens by **`70.3%`** (`478 → 142`), delivering **`2.34×` faster mean TTFT** (`2.90×` P95: `937 → 323 ms`). Gemma-4's `4.97 GiB` text-only `Q4_K_M` model keeps PLE lookup tables in host RAM while running **`100%` of active transformer layers (`2.96 GB` `/api/ps`, `4,969 MiB` peak `nvidia-smi`)** on GPU at **`27.6 tok/s`**. Across all 10 roles individually, `MinFit Gemma-4 E4B (Q8_0)` scores **`90–100%` on 7 of 10 roles** (`100%` `assistant`/`notes`, `95%` `romantic`/`secrets`/`travel`/`christian`, `90%` `cal_tracker`).

![Consumer Edge GPU Profiling on GTX 1060 6 GB and 10-Role Accuracy Heatmap](docs/figures/fig4_edge_gtx1060.png)

**→ Complete tables (95% CIs, exact McNemar `p`-values, all 10 roles, EN/KO matrix, all 7 tones, verifier-vs-judge audit, and forensic appendix): [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**

---

## Methodological Rigor

Every clean run enforces five automated safeguards (`pytest -q`):

1. **Zero-Overlap 3-Way Locked Splits:** `LeakageGuard` strips leading timestamps, ISO dates, and request IDs before exact + Jaccard matching; near-duplicate variants stay grouped in the same split; `val` drives selection and rollback; **`test` is evaluated once**.
2. **Explicit `packing=False` SFT & TRL 5.x RPO/SFT Anchor:** Eliminates silent final-turn loss masking across packed conversations and uses `loss_type=["sigmoid", "sft"]` + `loss_weights=[1.0, rpo_alpha]` so SFT regularization is never dropped under Unsloth/TRL 5.x.
3. **Strict Cross-Family Judging & Configurable Numeric Hook:** Track 2 uses `gemma4:31b` teacher → `gemma4` students → model-blind `qwen3.8:27b` judge (`--no-reference-answer`) plus the generic `TaskSpec.verify_numeric_facts()` hook (`validation.numeric_tolerance_pct`). Raw judge verdicts remain unmodified.
4. **Greedy Determinism:** `eval_temperature: 0.0` + fixed `seed` across every baseline, student, and quantization sweep, with timed single-user inference isolated at `workers=1` (parallelism restricted to stateless `judge_workers`).
5. **Strict Rollback & Preemption Safety:** Flat (`+0.0%`) or regressed DPO loops **never** overwrite an earlier cleaner checkpoint; training/export run in isolated subprocesses with automatic VRAM eviction and SHA-256 `--resume`.

---

## How It Works

```mermaid
flowchart LR
    D["Dataset + Opt. Ref DB<br/>(CSV / JSON / JSONL / PDF)"] --> L["Grouped 3-Way Split<br/>(train / val / locked test)"]
    L --> S["Student Ladder<br/>(0.5B -> 72B)"]
    S --> T["QLoRA SFT (packing=False)<br/>+ Opt. Inquisitor & DPO"]
    T --> G["GGUF Export<br/>(Q4_K_M + Opt. imatrix)"]
    G --> V["Two-Gate Eval on val<br/>(Gate 1 + Gate 2)"]
    V -->|"SLA Met"| F["Single-Shot Eval on<br/>Locked test + Report"]
    V -->|"Escalate / Plateau"| S
```

- **Pure Learned-Weights Distillation:** Verified reference tables (`reference_knowledge_path`) are injected **only** into the teacher, Inquisitor, and judge during training/verification.
- **Clean Repo Split:** Create or expand synthetic datasets in companion repo [`autogen-datasets`](https://github.com/hrak109/autogen-datasets); `minfit-llm` auto-detects its output folders (`dataset_manifest.json`).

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
