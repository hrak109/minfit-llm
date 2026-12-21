<div align="center">

# MinFit-LLM

**Distill grounded teacher knowledge into the smallest, fastest open-weight LLM that clears your SLA.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB.svg)](pyproject.toml)
[![CI](https://github.com/hrak109/minfit-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/hrak109/minfit-llm/actions/workflows/ci.yml)
[![CLI](https://img.shields.io/badge/CLI-minfit-2ea44f.svg)](#quickstart)

</div>

---

Give `minfit-llm` a dataset, optional verified reference tables, and hard SLA targets (`min_accuracy_pct`, `min_tokens_per_sec`, `max_params_b`). It automatically searches your candidate model ladder (`0.5B–72B`), runs **4-bit QLoRA SFT (`packing=False`) + up to 2 Inquisitor-Generator DPO refinement loops** (`patience=1` early stop) with rollback protection, exports quantized **GGUF + Ollama `Modelfile`** artifacts, and verifies the final winner **once** on a locked, leakage-audited test split.

*(Inspired by Wong et al.'s [Generative Synthesis](https://arxiv.org/abs/1809.05904) framework — iterative generator–inquisitor synthesis under operational constraints.)*

> **Experimental Setup:** Demonstration runs used **`gemma4:31b`** as the teacher, **`qwen3.8:27b`** as an independent cross-family judge, and student models spanning `1.2B–4.5B` effective parameters (`Llama-3.2 1B`, `Qwen-2.5 1.5B`, `Gemma-4 E2B` `[2.3B eff. / 5.15B total]`, `Gemma-4 E4B` `[4.5B eff. / 8.0B total]`). `minfit-llm` itself is model-agnostic.

> [!WARNING]
> **Methodological Transparency Notice:** A forensic self-audit of our archived v1 pilot runs uncovered five flaws — (1) leading timestamps masked multi-tone train↔eval overlap on the private pilot split, (2) duplicated prompts inside that eval set (`144` unique / `225` rows), (3) Unsloth default `packing=True` interacting with final-turn masking, (4) a `--resume` logging bug that recorded `0/20` instead of `19/20` Inquisitor pairs on ungrounded `glaive-v2` Loop 2 (where `18/19` Loop 1 probes invented off-catalog tool names), and (5) missing 3-way `train / val / locked test` splits. **All five bugs are now fixed in `main` and covered by unit tests.** Clean staged re-runs (max 2 Inquisitor-DPO loops per model) are queued next; full disclosures live in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

---

## Track 1 — Reproducible Open-Source Benchmarks *(1-Command Repro, Zero LLM Judge)*

Anyone can reproduce these public, Apache-2.0, **100% deterministic** benchmarks locally or on Colab:

- **Function Calling ([`examples/tool_calling_benchmark/`](examples/tool_calling_benchmark/)):** Built on `glaiveai/glaive-function-calling-v2` with **canonical single-schema filtering**, **synonym tool-name deduplication** (collapsing `search_recipe`/`search_recipes`, `search_movie`/`search_movies`, `get_news`/`get_news_headlines`, and `calculate_discount`/`calculate_discounted_price`), **greedy-leader cluster-first balanced per-tool quotas** (`12` mutually exclusive tools, `720` train / `60` val / `120` locked test), pre-split `LeakageGuard`, and catalog-enforced Inquisitor validation.
- **Math Reasoning ([`examples/gsm8k_benchmark/`](examples/gsm8k_benchmark/)):** Built on `openai/gsm8k` with a 3-way split (`train` / `val=200` / `test=250`) and exact numeric grading (`#### <num>`).

| Audited Pilot (`glaive-v2`, `N=500`, `L4 24 GB`, `0/500` overlap, `591` post-guard train) | Closed-Book Compact (`36` sys tok, **`-80.5%`** vs. 1-tool) | Oracle 1-Tool Full Schema (`204–214` tok) | Key Takeaway |
| :--- | :---: | :---: | :--- |
| **`Qwen-2.5 1.5B`** (`0.92 GB`, `131 tok/s`) | `48.2%` → **`58.4%`** *(L1 DPO+Inq)* | `88.4%` *(0-shot oracle 1-tool)* | **`+10.2 pts`** DPO+Inq lift (`p<1e-6`); catalog ref prevents `18/19` off-catalog hallucinations |
| **`Llama-3.2 1B`** (`0.90 GB`) | *preflight cold-spike pruned (fixed)* | `27.6%` *(0-shot oracle 1-tool)* | Clean Stage 1–2 adds **All-12 Open-Book** (`1B`, `1.5B`, `27B` Teacher) + **Closed-Book** mirror table |

```bash
python examples/tool_calling_benchmark/prepare_tool_calling.py --out-dir data/tool_calling --top-k 12
minfit run examples/tool_calling_benchmark/experiment_with_ref.yaml --resume
```

---

## Track 2 — Proprietary Production Benchmark *(Masked Bilingual 10-Role Edge Assistant)*

> **Privacy & IP Masking:** To validate `minfit-llm` on real production complexity, Track 2 evaluates a **proprietary in-production bilingual assistant dataset** with sensitive prompts, user entities, and internal product details masked. It spans **10 distinct roles** (7 structured single-line JSON event roles + 3 non-JSON conversational/language-coaching roles), **2 languages (`English` + `Korean`)**, **7 tones**, single-turn + multi-turn + history-poisoning turns, and optional verified numeric lookup tables. Refinement is capped at **max 2 Inquisitor-Generator DPO loops** (`L0 SFT + max L1–L2`, `patience=1`) to control GPU budget.

### Role-by-Role Performance *(Archived Pilot, Blind Cross-Family `qwen3.8:27b`, `N=225`, `L40S 48 GB`)*

Reporting roles **separately** makes it immediately clear which roles fit comfortably on a small `2.3B–4.5B eff.` edge student vs. which roles need table lookup or cloud routing:

| Role *(Output Type)* | N *(EN / KO)* | `31B` Teacher *(Full, Open-Book)* | Base `E4B` *(Full, Open-Book)* | `E4B` *(4.5B / 8.0B, Weights-Only)* | `E2B` *(2.3B / 5.15B, Weights-Only)* | Edge Fit Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`casual`** *(prose)* | `19` (`13/6`) | `100.0%` | `89.5%` | **`100.0%`** | **`100.0%`** | On-device ready |
| **`assistant`** *(JSON: cal/task)* | `24` (`14/10`) | `91.7%` | `54.2%` | **`95.8%`** | **`100.0%`** | On-device ready |
| **`notes`** *(JSON)* | `16` (`8/8`) | `93.8%` | `68.8%` | **`93.8%`** | **`100.0%`** | On-device ready |
| **`romantic`** *(JSON: diary)* | `23` (`8/15`) | `100.0%` | `47.8%` | **`91.3%`** | **`100.0%`** | On-device ready |
| **`secrets`** *(JSON: masked vault)* | `14` (`7/7`) | `92.9%` | `35.7%` | **`85.7%`** | `78.6%` | Strong on `4.5B eff.` |
| **`christian`** *(prose + quotes)* | `23` (`11/12`) | `100.0%` | `95.7%` | `78.3%` | `87.0%` | Quote typos in KO |
| **`travel`** *(JSON + coords)* | `3` (`2/1`) | `0.0%` | `66.7%` | `66.7%` | `33.3%` | Underpowered (`N=3`; `N=20` next) |
| **`cal_tracker`** *(JSON + macros)* | `61` (`31/30`) | **`95.1%`** | `44.3%` | `34.4%` | `19.7%` | Dense table → lookup / cloud |
| **`workout`** *(JSON + MET)* | `42` (`18/24`) | **`85.7%`** | `40.5%` | `26.2%` | `38.1%` | Dense table → lookup / cloud |
| **`multilingual`** *(2-section tutor)* | *queued* | *Stage 3* | *Stage 3* | *Stage 5* | *Stage 4* | Added to unseen `N=200` test |
| **Overall** *(155 tok vs. 533 tok)* | `225` (`112/113`) | `92.9%` | `55.6%` | `63.1%` *(EN `68.8%` / KO `57.5%`)* | `63.1%` *(EN `65.2%` / KO `61.1%`)* | **`-71.0%` input tokens** |

### Key Systems & Methodological Findings

1. **Self-judge blindness is real (`κ = 0.245`):** Original `gemma4:31b` self-judging inflated `E4B-L1` from **`63.1%` → `90.2%`**, missing numeric and factual hallucinations caught by blind `qwen3.8:27b`.
2. **`Q4_K_M` is the clear 4-bit quantization sweet spot:** Shrinks `Q8_0` by **33%** (`7.46 → 4.97 GB`) and speeds decode **1.46×** (`42.3 → 61.8 tok/s`) with minimal loss (`88.4% → 86.6%`). Uniform `Q4_0` silently loses **`-8.9 pts`** on semantic checks despite healthy Gate-1 scores, and `Q3_K_M` collapses to `40.2%` with worse P95 latency.
3. **Consumer edge GPU fit (`GTX 1060 6 GB`):** `Gemma-4 E4B` `Q4_K_M` runs at **`100%` GPU offload** (`2.96 GB` active VRAM, `28.3 tok/s`, **`2.90×` lower P95 TTFT** from compact prompts), matching L40S quality while the `31B` teacher OOMs.
4. **Simple routing beats heavy neural routers at low scale:** Deterministic `0 MB` Gate-1 fallback (`<0.2 ms`) or `0.5 MB` Meta+TF-IDF LR (`0.93 ms` P95) remain preferable until clean out-of-sample router probing runs complete.

![Blind Cross-Family Judge and Learned-Weights Memorization Boundary](docs/figures/fig1_pareto_frontier.png)
*(Archived v1 Pilot Figure — will be regenerated after Stages 1–5B)*

![Controlled Inquisitor Ablation and Public glaive-v2 Benchmark](docs/figures/fig2_inquisitor_ablation.png)
*(Archived v1 Pilot Figure — will be regenerated after Stages 1–5B)*

![4-Quantization Pareto Cliff and Metadata Router Ablation](docs/figures/fig3_quant_cliff_and_router.png)
*(Archived v1 Pilot Figure — will be regenerated after Stages 1–5B)*

**→ Full tables (all 10 roles, EN/KO matrix, all 7 tones), exact McNemar + Holm-Bonferroni, GTX 1060 profiling (`fig4`), and 6-stage re-run plan: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**

---

## How It Works

```mermaid
flowchart LR
    D["Dataset + Opt. Ref DB<br/>(CSV / JSON / JSONL / PDF)"] --> L["Grouped 3-Way Split<br/>(train / val / locked test)"]
    L --> S["Student Ladder<br/>(0.5B -> 72B)"]
    S --> T["Loop 0: QLoRA SFT (packing=False)<br/>Loop 1..2: Inquisitor + DPO on val"]
    T --> G["GGUF Export<br/>(Q4_K_M + Modelfile)"]
    G --> V["Two-Gate Eval on val<br/>(Gate 1 + Zero-Circ. Gate 2)"]
    V -->|"SLA Met"| F["Single-Shot Eval on<br/>Locked test + Report"]
    V -->|"Escalate / Plateau"| S
```

- **3-Way Locked Splits & Hardened Leakage Audit:** `LeakageGuard` strips leading timestamps, ISO dates, and request IDs before exact + Jaccard matching; auto-splits group variants of the same canonical prompt together; `val` drives Inquisitor feedback, rollback, and selection; `test` is evaluated **once** at the end; and `extra_dpo_path` is audited for zero overlap.
- **Closed-Book Learned-Weights Distillation (Zero Runtime Lookup):** Verified reference tables (`reference_knowledge_path`) are injected **only** into the teacher, Inquisitor, and judge during training/evaluation. Deployed students run pure learned weights with zero runtime retrieval or lookup, mirroring a unified **Closed-Book Student vs. Open-Book Full-Context Baseline** evaluation across both tracks.
- **Adaptive DPO (Max 2 Loops) & GPU Hygiene:** Explicit **`packing=False`**, isolated training/export subprocesses, automatic Ollama eviction, adaptive `dpo_min_steps` scheduling with TRL-version-safe RPO/NLL regularization, hardware-aware binary search, **`best_adapter` rollback**, and SHA-256 preemption-safe `--resume`.
- **Unified Two-Gate Verification:** Deterministic Gate-1 checks (JSON schema, repetition, garbled text, echo, length bounds, or custom Python `TaskSpec`) paired with a model-blind Gate-2 judge (`eval_temperature: 0.0`, automatic zero-circularity hiding of teacher answers whenever reference tables exist), emitting Bootstrap/Cluster-Bootstrap 95% CIs, exact McNemar `p`-values with Holm-Bonferroni adjustment, and token-usage telemetry.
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

## Staged Experiment Roadmap (Credit-Saving Flow)

1. **Completed in `main`:** All audit fixes (`packing=False`, grouped 3-way locked splits, timestamp-stripped `LeakageGuard`, hardware-aware binary search, `--resume` DPO recovery, catalog-enforced Inquisitor validation, zero-circularity Gate-2 judge, synonym-deduped balanced `glaive-v2`, `gsm8k` 3-way split, 2-loop cap + `patience=1`).
2. **Queued Staged GPU Verification (stop & verify after each stage):**
   - **Stage 0:** Setup + preflight audit tests (`packing=False`, 3-way split) + Ollama `qwen3.8:27b`
   - **Stage 1:** Open-source `glaive-v2` (12 balanced cluster-split canonical tools, `val=60/test=120`, **Open-Book** All-12 & Oracle 1-Tool + **Closed-Book** baselines for `llama3.2:1b`, `qwen2.5:1.5b`, `qwen3.8:27b` Teacher)
   - **Stage 2:** Open-source `glaive-v2` (**Closed-Book** pure weights-only `qwen2.5-1.5b`: `with_ref`, `no_inquisitor` plain mined DPO control, `without_ref` + locked-test `L0 SFT` & Open-Book McNemar table)
   - **Stage 3:** Proprietary 10-role bilingual `multilingual` seed (`gemma4:31b` teacher, strict cross-family separation from `qwen3.8:27b` blind judge) + 3-model `2×2` baselines (`Base-E2B`, `Base-E4B`, `31B`, `--num-ctx 4096`)
   - **Stage 4–5:** `gemma4-e2b` → `gemma4-e4b` (max 2 DPO+Inq loops each, locked-test `L0 SFT` + best) + final Role × Lang × Tone blind judge + `human_audit_sheet.csv`
   - **Stage 5B:** Greedy (`temp=0.0`) 4-quantization sweep (`Q8_0 / Q4_K_M / Q4_0 / Q3_K_M`) on locked `N=200` + download bundle

---

**Reference:** A. Wong, M. J. Shafiee, B. Chwyl, F. Li, *"Fermi Nets: Generative Synthesis of Deep Neural Networks"* (2018), [arXiv:1809.05904](https://arxiv.org/abs/1809.05904).  
**License:** [Apache License 2.0](LICENSE)
