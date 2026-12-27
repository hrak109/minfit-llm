<div align="center">

# MinFit-LLM

**Distill grounded teacher knowledge into the smallest, fastest open-weight LLM that clears your SLA.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB.svg)](pyproject.toml)
[![CI](https://github.com/hrak109/minfit-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/hrak109/minfit-llm/actions/workflows/ci.yml)
[![CLI](https://img.shields.io/badge/CLI-minfit-2ea44f.svg)](#quickstart)

</div>

---

Give `minfit-llm` a dataset, optional verified reference knowledge (data), and hard SLA targets (`min_accuracy_pct`, `min_tokens_per_sec`, `max_params_b`). It automatically searches your candidate model ladder (`0.5B–72B`), runs **4-bit QLoRA SFT (`packing=False`) + configurable Inquisitor-Generator SFT-anchored DPO refinement loops** (with automatic rollback keeping the strongest checkpoint whenever a loop ties or regresses), exports quantized **GGUF (`Q4_K_M` default, with built-in stratified `llama-imatrix --process-output` calibration) + Ollama `Modelfile`** artifacts, and verifies the final winner **once** on a locked, leakage-audited test split.

*(Inspired by Wong et al.'s [Generative Synthesis](https://arxiv.org/abs/1809.05904) framework — iterative generator–inquisitor synthesis under operational constraints.)*

### Quick Definitions (How We Measure Everything)

- **Open-Book vs. Closed-Book:**
  - **Open-Book:** Task prompt **plus** injected reference knowledge (data) at inference time (`~415–419` input tokens in our benchmark below).
  - **Closed-Book:** **No runtime reference knowledge (data) lookup** — the model relies purely on its learned weights. Untuned `Base` and `Teacher` closed-book baselines receive the full task instructions (`~397–401` tokens) without reference knowledge, while `MinFit` closed-book students run on a compact prompt (`~148` tokens).
- **Two-Gate Evaluation (every model is graded identically, greedy `temperature=0.0`):**
  - **Gate 1 (Deterministic, 0 ms):** Automated code checks — valid JSON syntax & required keys, no repetition/garbled output/prompt echo, custom deterministic rules, and optional reference knowledge numerical value tolerance verification (`validation.numeric_tolerance_pct`, default `±20%`).
  - **Gate 2 (Semantic Judge, optional):** An independent cross-family LLM (`qwen4` below — zero shared family with `gemma4`) grading factual accuracy, tone, language, and completeness on responses that clear Gate 1 (`--no-reference-answer`).
- **Model Naming:** **`Base`** = untuned off-the-shelf model (same-runner `llama.cpp` GGUF for apples-to-apples speed/VRAM) · **`Teacher`** = larger reference model · **`MinFit`** = student model fine-tuned with `minfit-llm`. All default exports are **4-bit `Q4_K_M + imatrix` GGUF**.

### Experimental Setup (Models, Reference Knowledge & Settings Used Below)

`minfit-llm` is **model-agnostic** (works with any Ollama, vLLM, or OpenAI-compatible model). The main benchmark below uses the following setup; a **100% open-source, Apache-2.0 end-to-end reproducible benchmark (`examples/policy_concierge_benchmark/`)** is included and ready to run.

| Component | Production Assistant Benchmark *(v2.6)* |
| :--- | :--- |
| **Teacher Model** | `gemma4:31b` *(Q4, ~19.5 GiB weights)* |
| **Student Models** | `Gemma-4 E2B` (`2.3B` active / `5.15B` total), `Gemma-4 E4B` (`4.5B` active / `8.0B` total) |
| **Untuned Base Comparison** | Same-runner `llama.cpp` GGUF (`base-gguf-e2b`, `base-gguf-e4b`, `Q4_K_M`) |
| **Gate-2 Judge** | Cross-family `qwen4` (`--no-reference-answer`, `0/3,800` parse errors) |
| **Reference Knowledge (data)** *(train/eval only)* | Verified USDA/MFDS nutrition & MET exercise reference knowledge (`±20%` Python verifier) |
| **Decoding & Hardware** | Greedy `temperature=0.0`, `seed=42` · `A100 40 GB` |

---

## Headline Results (Default 4-Bit `Q4_K_M + imatrix` Focus)

| Accomplishment | Result on Unseen Locked Test (`N=200`) |
| :--- | :--- |
| **4-Bit Edge Flagship (`MinFit Gemma-4 E4B`)** | **`89.0%`** overall (`91.0%` EN / `87.0%` KO, **`92.2%`** across 9 core roles, **`96.9%`** multi-turn/poisoned) in **`4.97 GiB`** (`3.07 GiB` VRAM, **`119.5 tok/s`**, **`51.5 ms`** P95 TTFT) — **+27.5 pts** over same-runner `Base E4B Open-Book` (`61.5%`), **+3.0 pts** above `Teacher 31B Closed-Book` (`86.0%`), statistically indistinguishable from `Teacher 31B Open-Book` (`92.0%`, `p = 0.33`), with **`-64.8%` fewer input tokens** (`419 → 148`) and **`10.5×` faster P95 TTFT**. |
| **Ultra-Compact Edge (`MinFit Gemma-4 E2B`)** | **`83.5%`** overall (`86.0%` EN — **tying `Teacher 31B Closed-Book`**, **`90.0%`** across 9 core roles) in **`3.19 GiB`** (`1.55 GiB` VRAM, **`187.0 tok/s`**, **`31.1 ms`** P95 TTFT) — **+41.5 pts** over `Base E2B Closed-Book` (`42.0%`) and **+22.0 pts** over **2× larger `Base E4B Open-Book`** (`61.5%`). |
| **Built-In Stratified `llama-imatrix`** | **`+7.5 pts` free lift at 4-bit** (`81.5% → 89.0%`, **`+12.0 pts` EN** `79.0% → 91.0%`) at identical **`4.97 GiB` / `3.07 GiB` VRAM / `119.5 tok/s`** — matching and slightly exceeding **`Q8_0` (`87.5%`, `7.45 GiB`)** at **`-33%` smaller disk size**. |
| **Closed-Loop DPO + Inquisitor + Rollback** | On `MinFit Gemma-4 E2B`, Loop 1 DPO+Inquisitor (`66` pairs) lifted validation **`+5.0 pts`** (`83.3% → 88.3%`), improving Locked Test **`82.0% → 83.5%`** (`83.0% → 86.0%` EN), while Loop 2 regressed (`80.8%`) and triggered automatic rollback (`marginal_stop`). |

*Full 95% bootstrap confidence intervals, exact McNemar `p`-values with Holm-Bonferroni correction (Overall, English-Only, Korean-Only), all 10 roles, Stage 6 8-pair multilingual matrix, and quantization telemetry are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).*

---

## Main Benchmark — Production Assistant *(Masked Bilingual 10-Role Dataset, v2.6)*

> **What This Dataset Looks Like:** A proprietary in-production bilingual (**English + Korean**) personal assistant dataset with all sensitive user strings and branding masked. It spans **10 everyday roles** — **7 structured JSON tools** (calendar/tasks, nutrition/calorie logging, workout tracking, notes, travel log, personal diary, and credential vault) plus **3 conversational/language-tutor roles** — across **7 tones** (casual, concise, formal, hype, loving, roast, supportive) and multi-turn conversations (including adversarial history-poisoning turns).
> **Split:** **`3,159` train / `120` val / `200` unseen test** (`10 EN + 10 KO` per role, `0` exact or fuzzy overlap). All runs executed on one **`A100 40 GB`** (`temp=0.0`, `seed=42`).

| Model | Params *(Active / Total)* | Quant / Size | Prompt Mode | Prompt Tok | Speed / P95 TTFT | Gate-1 | **Gate-2** | EN / KO | Ref-Knowledge Recall (`n=24`)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Teacher Gemma-4 31B`** | `31B` | `Q4 · ~19.5 GiB` | Open-Book | `419` | `74.6 tok/s · 541 ms` | `97.0%` | **`92.0%`** | `92% / 92%` | `91.7%` |
| **`Teacher Gemma-4 31B`** | `31B` | `Q4 · ~19.5 GiB` | Closed-Book | `401` | `74.2 tok/s · 533 ms` | `98.0%` | **`86.0%`** | `86% / 86%` | `37.5%` |
| **`Base Gemma-4 E4B`** | `4.5B / 8.0B` | `Q4_K_M · 4.97 GiB` | Open-Book | `415` | `122.2 tok/s · 77 ms` | `83.5%` | `61.5%` | `61% / 62%` | `79.2%` |
| **`Base Gemma-4 E4B`** | `4.5B / 8.0B` | `Q4_K_M · 4.97 GiB` | Closed-Book | `397` | `122.7 tok/s · 77 ms` | `82.5%` | `54.5%` | `55% / 54%` | `12.5%` |
| **`Base Gemma-4 E2B`** | `2.3B / 5.15B` | `Q4_K_M · 3.19 GiB` | Open-Book | `415` | `188.7 tok/s · 42 ms` | `70.0%` | `49.5%` | `44% / 55%` | `66.7%` |
| **`Base Gemma-4 E2B`** | `2.3B / 5.15B` | `Q4_K_M · 3.19 GiB` | Closed-Book | `397` | `187.6 tok/s · 42 ms` | `68.5%` | `42.0%` | `38% / 46%` | `4.2%` |
| **`MinFit Gemma-4 E2B`** *(L1)* | `2.3B / 5.15B` | **`Q4_K_M + imatrix · 3.19 GiB`** | **Closed-Book** | **`148 (-65%)`** | **`187.0 tok/s · 31 ms`** | `97.0%` | **`83.5%`** | `86% / 81%` | **`79.2%`** |
| **`MinFit Gemma-4 E4B`** *(L0)* | `4.5B / 8.0B` | **`Q4_K_M + imatrix · 4.97 GiB`** | **Closed-Book** | **`148 (-65%)`** | **`119.5 tok/s · 52 ms`** | **`99.0%`** | **`89.0%`** | **`91% / 87%`** | **`79.2%`** |

*\***Ref-Knowledge Recall (`n=24`)** tests the 24 unseen calorie/workout prompts whose foods or exercises appear in the verified USDA/MFDS/MET reference knowledge (data). Closed-book `MinFit` models see **no** lookup at inference — they must recall accurate values (`±20%`) strictly from learned weights. Base and `MinFit` students run on the exact same `llama.cpp` GGUF backend for apples-to-apples speed/VRAM (`E4B`: `3.07 GiB` VRAM; `E2B`: `1.55 GiB` VRAM; Gemma-4 keeps Per-Layer Embeddings in host RAM).*

![MinFit Closed-Book Students vs Same-Runner Base and Teacher on Production Assistant Benchmark](docs/figures/fig1_pareto_frontier.png)

### Closed-Loop DPO + Inquisitor Validation & Where Small Models Hit Their Boundary

![Closed-Loop DPO and Inquisitor Trajectory and 10-Role Capacity Profile](docs/figures/fig2_inquisitor_ablation.png)

- **DPO + Inquisitor works cleanly when headroom exists:** `MinFit E2B` improved from `83.3% → 88.3%` on validation in Loop 1 (`66` pairs incl. Inquisitor hard probes), raising Locked Test `82.0% → 83.5%` (`83.0% → 86.0%` EN). On Loop 2, validation dipped to `80.8%` and `minfit-llm` automatically rolled back (`marginal_stop`).
- **Clear routing boundary on broad 8-pair multilingual tutoring:** `MinFit E4B` averages **`92.2%` across the 9 core domain roles** (`100%` on `notes`, `secrets`, `travel`; `95%` on `assistant`; `90%` on `cal_tracker`, `casual`, `christian`), while `multilingual` (`60%`; **`68.8%`** on a separate fair-prompt `N=80` 8-pair benchmark vs. `76.2%` `Base E4B` / `72.5%` `31B`) defines a natural cloud-routing boundary — see [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md#b4-all-10-role-breakdown--stage-6-8-pair-multilingual-benchmark).

### Built-In Stratified `llama-imatrix` Calibration & Quantization Findings

Standard 4-bit rounding (`Q4_K_M`) treats every weight equally, which disproportionately harms sensitive projections during quantization. Enabling **`training.imatrix_enabled: true`** and **`training.imatrix_process_output: true`** runs a fast category-stratified `Q8_0`-calibrated `llama-imatrix` pass over your training set (~15 seconds, zero test rows) to protect high-activation weights:

```yaml
training:
  quants: [q4_k_m]
  imatrix_enabled: true           # Stratified Q8_0-calibrated importance matrix
  imatrix_process_output: true    # Protect output projection weights
  imatrix_chunks: 48
  imatrix_ctx: 512
```

All 6 rows below quantize the **exact same winning `MinFit Gemma-4 E4B` checkpoint** (`A100 40 GB`, `N=200`, Median / P95 TTFT reported to exclude cold first-context allocations):

| Quantization | Size (`GiB`) | VRAM (`GiB`) | Speed | Median / P95 TTFT | Gate-1 | **Gate-2** | EN / KO |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Q4_K_M + imatrix`** *(recommended)* | **`4.97 GiB`** | **`3.07 GiB`** | **`119.5 tok/s`** | `43.7 / 51.5 ms` | **`99.0%`** | **`89.0%`** | **`91% / 87%`** |
| **`Q8_0`** *(reference)* | `7.45 GiB` | `4.93 GiB` | `105.7 tok/s` | `43.5 / 50.3 ms` | `98.5%` | `87.5%` | `89% / 86%` |
| **`Q5_K_M`** | `5.36 GiB` | `3.47 GiB` | `116.4 tok/s` | `44.9 / 53.8 ms` | `97.5%` | `84.0%` | `83% / 85%` |
| **`Q4_0`** | `4.83 GiB` | `2.94 GiB` | `130.7 tok/s` | `42.6 / 50.9 ms` | `96.5%` | `84.0%` | `83% / 85%` |
| **`Q4_K_M`** *(naive, no `imatrix`)* | `4.97 GiB` | `3.07 GiB` | `120.2 tok/s` | `44.2 / 51.9 ms` | `96.5%` | `81.5%` | `79% / 84%` |
| **`Q3_K_M`** *(avoid on Gemma-4 PLE)* | `4.52 GiB` | `2.63 GiB` | `126.1 tok/s` | `45.4 / 54.6 ms` | `76.5%` | **`47.5%`** | `49% / 46%` |

- **Free `+7.5 pts` lift at 4-bit:** `Q4_K_M + imatrix` (`4.965 GiB`) and naive `Q4_K_M` (`4.965 GiB`) match in disk size, VRAM (`3.07 GiB`), and decode speed (`~120 tok/s`), while recovering `+7.5 pts` overall (`p = 0.024`) and **`+12.0 pts` on English** (`79% → 91%`, `p = 0.012`).
- **Avoid 3-bit on PLE models:** `Q3_K_M` saves only `0.45 GiB` (`-9.0%`) vs. `Q4_K_M` because Gemma-4 keeps Per-Layer Embedding (PLE) and head tensors unquantized, yet collapses **`-41.5 pts`** (`p < 1e-6`, `21%` Ref-Knowledge recall, `5%` multilingual, 1 runner error).

![6-Quantization + Stratified imatrix Frontier and Slice Stability](docs/figures/fig3_quant_cliff_and_router.png)

---

## Open Reproducible Benchmark *(Apache-2.0, Full Stack)*

To provide a **100% public, end-to-end reproducible** counterpart to the production benchmark above — exercising **real teacher-to-student distillation**, **multi-attribute reference knowledge grounding** (`18` enterprise SKUs + `12` SLA/policy rules), **Gate-1 Pydantic + Python numeric verification**, **cross-family Gate-2 judging**, **multi-turn/poisoned-history resilience**, and **stratified `llama-imatrix`** — use [`examples/policy_concierge_benchmark/`](examples/policy_concierge_benchmark/):

```bash
# 1. Generate zero-leakage 3-way splits, KB, CPU drills & extra DPO pairs (<1s, CPU-only)
python examples/policy_concierge_benchmark/prepare_benchmark.py --out-dir data/policy_concierge

# 2. Distill grounded teacher targets (resumable, verified through Gate-1 + numeric checker)
python examples/policy_concierge_benchmark/distill_teacher.py --data-dir data/policy_concierge --model gemma4:31b --workers 2

# 3. Run full adaptive distillation + Two-Gate verification + stratified imatrix export
minfit run examples/policy_concierge_benchmark/experiment.yaml --resume
```

*(Full GPU benchmark numbers for this open suite will be published next. For a 2-second zero-GPU smoke test, run `python examples/receipt_extractor/run_demo.py`.)*

**→ Complete Production Assistant v2.6 tables (95% CIs, exact McNemar + Holm `p_adj`, EN/KO subsets, all 10 roles, Stage 6 `N=80` multilingual matrix, tones, telemetry & limitations): [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**

---

## Methodological Rigor

Every clean run enforces five automated safeguards (`pytest -q`):

1. **Zero-Overlap 3-Way Locked Splits:** `LeakageGuard` strips leading timestamps, ISO dates, and request IDs before exact + Jaccard + character n-gram matching; near-duplicate variants stay grouped in the same split; `val` drives selection and rollback; **`test` is evaluated once**.
2. **Explicit `packing=False` SFT & TRL 5.x RPO/SFT Anchor:** Eliminates silent final-turn loss masking across packed conversations and uses `loss_type=["sigmoid", "sft"]` + `loss_weights=[1.0, rpo_alpha]` so SFT regularization is never dropped under Unsloth/TRL 5.x.
3. **Strict Cross-Family Judging & Deterministic Numeric Hook:** Uses a judge from a separate model family (`--no-reference-answer`, `seed=42`) plus `TaskSpec.verify_numeric_facts()` (`validation.numeric_tolerance_pct`). When Python passes an In-KB numeric check, raw reference tables are omitted from the judge prompt so arithmetic false-negatives cannot override verified math.
4. **Same-Runner Apples-to-Apples Telemetry & Greedy Determinism:** Untuned `Base` comparisons run on the same `llama.cpp` GGUF engine with `eval_temperature: 0.0`, fixed `seed`, unmeasured warmup, TTFT, and resident `/api/ps` VRAM logging.
5. **Preemption Safety & Strict Rollback:** Flat or regressed DPO loops never overwrite a stronger checkpoint; training/export run in isolated subprocesses with full teacher+judge VRAM eviction before DPO mining and SHA-256 `--resume`.

---

## How It Works

![MinFit-LLM End-to-End Architecture: Reference Knowledge, Adaptive Distillation, Two-Gate Verification & GGUF Export](docs/figures/fig0_architecture.png)

- **Reference Knowledge DB *(train & eval only)*:** Optional verified reference knowledge (data) (`reference_knowledge_path`) grounds the teacher, Inquisitor probes, and eval gates — **never** injected into the deployed student at runtime.
- **Adaptive Distillation & Export:** Walks your student ladder (`0.5B–72B`) using 4-bit QLoRA SFT (`packing=False`), optional SFT-anchored Inquisitor+DPO loops with automatic rollback, and GGUF export (`Q4_K_M` default + stratified `Q8_0`-calibrated `llama-imatrix --process-output`).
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
