<div align="center">

# rightsize-llm

**Grounded LLM distillation, iterative Two-Gate + DPO refinement, automated model right-sizing, and optional ONNX complexity routing.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB.svg)](pyproject.toml)
[![CI](https://github.com/hrak109/rightsize-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/hrak109/rightsize-llm/actions/workflows/ci.yml)
[![CLI](https://img.shields.io/badge/CLI-rightsize-2ea44f.svg)](#quickstart-interactive-tui-or-cli)

</div>

---

> **"Small open-weight models are too small for my specialized needs." — *Are they?***
>
> Have you been disappointed by model performance on your specialized domain prompts and strict output requirements, only to feel forced into heavier models and expensive cloud APIs?
>
> **`rightsize-llm`** takes your specialized task, optional verified reference databases, and hard SLA constraints (`min_accuracy_pct`, `max_p95_latency_ms`, `max_params_b`), and automatically discovers the **smallest, fastest fine-tuned open-weight model** that actually clears your bar — with leakage-audited validation, statistical benchmarks, and iterative **QLoRA SFT + Inquisitor DPO** refinement loops.
>
> **Downsize *and* outperform:** You don't just distill down from larger models. By feeding your own custom reference databases and domain knowledge to the teacher during synthesis and alignment, **your compact fine-tuned model can beat larger ungrounded models** — with **zero runtime RAG latency**, quantized GGUF weights, and an optional CPU ONNX complexity router.

*(Inspired by Dr. Alexander Wong et al.'s Generative Synthesis framework — generator–inquisitor synthesis under operational constraints.)*

### Headline Results

- **`90.22%` vs. `88.89%`** — Fine-tuned **4.5B `Gemma-4 E4B` (`4.97 GB` `Q4_K_M`)** matches/exceeds the **grounded 31B teacher** (`+1.33` pts; McNemar `p = 0.766` parity) and outperforms the **compact zero-shot 31B baseline** by **`+58.66` pts** (`31.56%`, McNemar `p < 1e-30`) on a leakage-audited 225-prompt bilingual benchmark.
- **`-71.0%` Input Prompt Tokens** — Context distillation compresses average prompts from **`533.4` → `154.9` tokens/request** with **zero runtime RAG**.
- **`6.9×` Smaller & `1.80×` Faster** — `4.5B` (`4.97 GB`, **`64.0 tok/s`**, `P95 6.76 s`) vs. `31B` (`~20 GB`, `35.6 tok/s`, `P95 11.99 s`).
- **`5.33 ms` P95 Calibrated ONNX INT8 CPU Router (`129.5 MB`)** — Temperature-scaled multilingual DistilBERT (`T*=1.1`, ECE `0.0374 → 0.0290`) handles **`43.8%`** of traffic on-device at **`99.17%`** estimated end-to-end quality (`tau*=0.96`).

### Why `rightsize-llm`?

| Capability | What It Does |
| :--- | :--- |
| **Grounded Distillation** | Attach verified domain reference files (`.csv`, `.json`, `.yaml`, `.md`, `.pdf`) injected **only into the teacher** at data-gen time — baking factual accuracy into the student with **zero runtime RAG latency**. |
| **Automated Model Right-Sizing** | Searches your candidate student ladder (`ascending` or `binary`) with pre-flight latency/VRAM pruning, early escalation, and marginal-gain stopping to find the smallest passing model. |
| **Two-Gate Verification & DPO Loop** | Combines toggleable deterministic Gate-1 checks (JSON schema, repetition, garbled text, echo, length bounds) with an optional Gate-2 semantic judge, mining real student failures into on-policy DPO rounds. |
| **Zero-Leakage Statistical Reports** | Freezes a held-out eval split audited for `0.0%` exact & fuzzy Jaccard overlap, reporting **Bootstrap 95% CIs**, **McNemar's paired `p`-values**, category breakdowns, and qualitative failure logs. |
| **Local GPU & Slurm HPC Ready** | Includes a 9-step SSH-friendly Terminal Console (`rightsize ui`), rootless Linux Ollama setup (`setup-ollama`), and workload-aware **Slurm** job generation (`slurm-gen`). |

---

## Empirical Benchmarks

Evaluated on a **225-prompt** bilingual (English `N=112` & Korean `N=113`; single-turn `N=199`, multi-turn `N=26`) held-out benchmark covering grounded calorie/macro estimation, workout MET estimation, strict JSON schema adherence, and 7-tone multi-role persona following (`1,266` train / `225` frozen eval, `0.0%` exact & fuzzy overlap, SHA-256 `cc7517fa3b045001`, `Q4_K_M` on NVIDIA L40S; SLA: `>= 90.0%` accuracy, `>= 30.0 tok/s`):

| Model | Params | Quant (Size) | Avg Input Tokens | Pass Rate (95% CI) | Gate-1 Schema % | Gate-2 Semantic % | Throughput | P95 Latency | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Gemma-4 31B`** *(Grounded Teacher)* | 31B | `Q4_K_M` (~20 GB) | 533.4 | **88.89%** `[84.89–92.89%]` | **97.33%** | **88.89%** | **35.6 tok/s** | 11.99 s | Full teacher prompt + Reference DB |
| **`Gemma-4 31B`** *(Compact Zero-Shot)* | 31B | `Q4_K_M` (~20 GB) | 154.9 | **31.56%** `[25.78–37.78%]` | **35.11%** | **31.56%** | **38.9 tok/s** | 11.31 s | Base `gemma4:31b` on compact runtime prompt |
| **`Gemma-4 E4B`** *(Fine-Tuned)* | 4.5B | `Q4_K_M` (4.97 GB) | **154.9 (-71.0%)** | **90.22%** `[86.22–94.22%]` | **96.44%** | **90.22%** | **64.0 tok/s** | **6.76 s** | Loop 1 (SFT + Inquisitor DPO — **`SLA_MET`**) |
| **`Gemma-4 E2B`** *(Fine-Tuned)* | 2.3B | `Q4_K_M` (3.19 GB) | **154.9 (-71.0%)** | **84.44%** `[79.56–88.89%]` | **92.00%** | **84.44%** | **87.7 tok/s** | **4.78 s** | Loop 2 (SFT + 2× Inquisitor DPO) |
| **`Llama-3.2 1B`** *(Fine-Tuned)* | 1.2B | `Q4_K_M` (0.75 GB) | **154.9 (-71.0%)** | **42.67%** `[36.44–48.89%]` | **69.78%** | **42.67%** | **242.1 tok/s** | **1.86 s** | Loop 0 SFT (`early_escalate_too_far`) |

> [!NOTE]
> **Paired McNemar Significance (`N=225`):**
> - `Gemma-4 E4B` vs. **Compact 31B Zero-Shot**: **138 improved / 6 regressed** (`p < 1e-30`, highly significant).
> - `Gemma-4 E4B` vs. **Grounded 31B Teacher**: **24 improved / 21 regressed** (`p = 0.766` — statistical parity at **`6.9×` fewer params**, **`1.80×` throughput**, and **`71.0%` fewer input tokens**). Note that `31B` missed 3/3 JSON travel rows due to single-quoted JSON syntax errors; the distilled student learned strict double-quoted JSON output (`100%` on travel).

### 1. Adaptive Sizing Trajectory & Automatic DPO Rollback

| Model | Loop (Type) | Pass Rate (95% CI) | Gate-1 % | Speed | Δ vs Best (McNemar `p`) | Decision |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `llama3.2-1b` | 0 (SFT) | 42.67% `[36.44–48.89%]` | 69.78% | 242.1 tok/s | — | `early_escalate_too_far` |
| `gemma4-e2b` | 0 (SFT) | 83.56% `[78.67–88.01%]` | 91.11% | 88.4 tok/s | — | `continue` |
| `gemma4-e2b` | 1 (DPO+Inq: 80p / 8inq) | 80.89% `[75.56–85.78%]` | 90.22% | 89.5 tok/s | -2.67% (`p=0.1796`) | `marginal_continue` *(rolled back)* |
| `gemma4-e2b` | 2 (DPO+Inq: 74p / 9inq) | 84.44% `[79.56–88.89%]` | 92.00% | 87.7 tok/s | +0.88% (`p=0.7905`) | `marginal_stop` |
| `gemma4-e4b` | 0 (SFT) | 88.89% `[84.44–93.33%]` | 96.00% | 67.6 tok/s | — | `continue` |
| **`gemma4-e4b`** | **1 (DPO+Inq: 51p / 10inq)** | **90.22% `[86.22–94.22%]`** | **96.44%** | **64.0 tok/s** | **+1.33% (`p=0.5488`)** | **`SLA_MET`** |

- **Early escalation saves GPU hours:** `llama3.2-1b` landed `> 25` pts below target at Loop 0 and immediately promoted without wasting DPO cycles.
- **`best_adapter` rollback recovers from DPO regression:** `gemma4-e2b` Loop 1 dipped `-2.67%`; Loop 2 automatically branched off Loop 0's `best_adapter` (with a rotated mining window) and recovered to **`84.44%`** (**14 improved / 6 regressed** vs. Loop 1, `p=0.1153`).
- **Targeted Inquisitor+DPO lift on `gemma4-e4b`:** `+1.33%` overall (`7` improved / `4` regressed), concentrated on the hardest slices: hardest persona tone **`68.8% → 78.1%` (`+9.3` pts)**, long-form guidance **`78.3% → 87.0%` (`+8.7` pts)**, and structured credential queries **`78.6% → 85.7%` (`+7.1` pts)**.

### 2. Cross-Lingual & Multi-Turn Breakdown (`N=225`)

| Slice | N | Grounded 31B | Compact 31B | `Gemma-4 E4B` (L1) | `Gemma-4 E2B` (L2) | `Llama-3.2 1B` (L0) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **English** | 112 | 89.29% | 39.29% | **96.43%** *(+7.14 vs 31B)* | 90.18% | 63.39% |
| **Korean** | 113 | **88.50%** | 23.89% | 84.07% | 78.76% | 22.12% |
| **Single-Turn** | 199 | 90.45% | 30.15% | **90.95%** | 83.92% | 43.72% |
| **Multi-Turn** | 26 | 76.92% | 42.31% | **84.62%** | **88.46%** | 34.62% |

- **Final-turn-only loss masking** boosts multi-turn accuracy **`+7.7` to `+11.5` pts above the grounded 31B teacher** (`84.62%` / `88.46%` vs. `76.92%`).
- Reveals a sharp **cross-lingual capacity cliff at 1B** (`63.39%` EN vs. `22.12%` KO) that closes rapidly at 2.3B (`78.76%`) and 4.5B (`84.07%`).

### 3. Quantization Sensitivity Study (`Q4_K_M` vs. `Q4_0` vs. `Q3_K_M`)

Evaluated on an archived **253-prompt** single-turn + multi-turn + adversarial poisoned-history suite (`Gemma-4 E2B`, `2.3B`):

| Quantization | Weights | Overall % | Multi-Turn % | Poisoned-History % | Numeric Estimation % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Q4_K_M`** *(default)* | 3.27 GB | **83.79%** | **84.38%** | **81.25%** | **34.09%** |
| **`Q4_0`** | 3.20 GB | 82.61% | 71.88% | **81.25%** | **34.09%** |
| **`Q3_K_M`** | 3.05 GB | **64.82%** *(-18.97 pts cliff)* | 71.88% | **50.00%** | **15.91%** |

Aggressive sub-4-bit quantization (`Q3_K_M`) saves only `0.22 GB` vs. `Q4_K_M` while collapsing poisoned-history robustness (`-31.25` pts) and numeric estimation accuracy (`-18.18` pts) — motivating `rightsize-llm`'s `Q4_K_M` default.

### 4. Calibrated Hybrid Edge–Cloud Routing (`router_int8.onnx`)

Trained on **`distilbert-base-multilingual-cased`** (`max_length=64`) using dynamic INT8 quantization:

- **Primary `Gemma-4 E4B` Router** (`600` on-policy probes, `90.33%` local pass rate): **`129.5 MB`** INT8 ONNX, **`5.33 ms` P95 CPU latency**, temperature-scaled (`T*=1.1`, ECE **`0.0374 → 0.0290`**, Brier `0.0818`), handling **`43.8%`** of traffic locally at **`99.17%`** estimated end-to-end quality (`tau*=0.96`).
- **Threshold Operating Curve** *(archived 943-probe `2.3B` checkpoint, `59.15%` test base rate, FP32 `516.3 MB` → INT8 `393.3 MB`, **`3.1 ms` avg / `3.97 ms` P95** at **`322.6 QPS`**, `92.0%` FP32/INT8 agreement, ECE `0.1511 → 0.0965` at `T*=1.5`)*:

| Threshold `tau` | Net Local Offload % | Silent Errors (`N=142`) | 2-Layer E2E Quality % |
| :---: | :---: | :---: | :---: |
| `0.50` | 73.24% | 34 | 76.06% |
| `0.60` | 50.70% | 19 | 86.62% |
| `0.70` | 27.46% | 5 | 96.48% |
| **`0.75`** *(recommended)* | **21.13%** | **1** | **99.30%** |
| `0.80` | 2.82% | 0 | 100.00% |

*(Even a weak `59.15%` local student reaches **`99.30%`** end-to-end reliability when paired with a calibrated `<4ms` CPU router and deterministic Gate-1 fallback.)*

---

## Table of Contents

1. [Empirical Benchmarks](#empirical-benchmarks)
2. [Architecture & Pipeline Flow](#architecture--pipeline-flow)
3. [Systems Engineering Highlights](#systems-engineering-highlights)
4. [Grounded Inquisitor & DPO Alignment](#grounded-inquisitor--dpo-alignment)
5. [Installation & Hardware Support](#installation--hardware-support)
6. [Quickstart: Interactive TUI or CLI](#quickstart-interactive-tui-or-cli)
7. [Dataset Input Formats & Validation](#dataset-input-formats--validation)
8. [Two-Gate Verification & Custom `TaskSpec`](#two-gate-verification--custom-taskspec)
9. [Slurm HPC & Multi-GPU Setup](#slurm-hpc--multi-gpu-setup)
10. [Optional ONNX INT8 Complexity Router](#optional-onnx-int8-complexity-router)
11. [Reports & Statistical Rigor](#reports--statistical-rigor)
12. [Threats to Validity, Limitations & Roadmap](#threats-to-validity-limitations--roadmap)
13. [Inspiration & References](#inspiration--references)
14. [License](#license)

---

## Architecture & Pipeline Flow

```mermaid
flowchart LR
    AG["autogen-datasets (Optional)<br/>Generate / Augment Dataset"] -.->|"dataset.jsonl + manifest"| D
    REF["Verified Reference DB<br/>(CSV / JSON / MD / PDF)<br/>Teacher-Only Grounding"] -.->|"RAG for Inquisitor & Judge"| V
    D["Dataset Load & Validation<br/>(JSONL / JSON / CSV / Manifest)"] --> L["Leakage Guard<br/>(Frozen Eval Split<br/>0% Exact & Fuzzy Overlap)"]
    L --> S["Student Ladder<br/>(0.5B -> 72B<br/>Ascending or Binary)"]
    S --> P["Pre-Flight Pruning<br/>(Weight Size & Latency)"]
    P -->|"Pass"| T["Loop 0: 4-bit QLoRA SFT<br/>Loop 1..N: Inquisitor + DPO<br/>(best_adapter rollback)"]
    T --> G["GGUF Export<br/>(Q4_K_M / Q8_0 / F16<br/>+ Ollama Modelfile)"]
    G --> V["Two-Gate Eval<br/>(Gate 1 Deterministic<br/>+ Opt. Gate 2 Judge)"]
    V -->|"SLA Met"| R["LEADERBOARD.md + REPORT.md<br/>+ Optional ONNX INT8 Router"]
    V -->|"Early Escalate / Plateau"| S
```

1. **Dataset Load & Leakage Audit (Run Once):** Validates a pre-existing dataset (`.jsonl`, `.json`, `.csv`) or an [`autogen-datasets`](https://github.com/hrak109/autogen-datasets) output folder (`dataset_manifest.json` + `dataset.jsonl`), splitting and auditing for `0` exact and `0` fuzzy Jaccard (`>= 0.80`) train/eval overlaps.
2. **Pre-Flight Pruning:** Checks estimated weight size and optional base inference latency before spending GPU hours on a candidate that cannot satisfy your SLA.
3. **Adaptive Sizing Loop (`ascending` or `binary`):**
   - **Loop 0 (Response-Only QLoRA SFT):** Trains a 4-bit QLoRA adapter (`train_final_turn_only: true` by default so prior assistant turns never leak into loss), exports quantized GGUF (`Q4_K_M`, etc.), and evaluates on the frozen eval set.
   - **Early Escalation:** If Loop 0 lands catastrophically below target (`< min_accuracy_pct - early_escalate_gap_pct`), skips DPO rounds and immediately promotes to the next larger student.
   - **Loops 1..N (Inquisitor + On-Policy DPO Refinement):** Uses the Inquisitor teacher probe synthesizer (optionally grounded in `reference_knowledge_path`) plus real Gate-1/Gate-2 student failures to mine on-policy DPO preference pairs, aligns from `best_adapter` (automatically rolling back if a prior DPO loop regressed), re-exports, and re-evaluates.
   - **Configurable Stopping Criteria:** Stops immediately once accuracy, speed (`min_tokens_per_sec`), and size targets are met, or advances to the next candidate when `max_loops_per_model` (default `5`) is reached or marginal gain stays below `min_marginal_gain_pct` (default `1.0%`) for `patience` (default `2`) consecutive loops.
4. **Optional ONNX INT8 Router:** When `router.enabled: true`, probes the winning student, trains a calibrated `<10ms` CPU classifier predicting `P(local_pass | prompt)`, and exports `router_int8.onnx` + `calibration.json`.

---

## Systems Engineering Highlights

- **Subprocess GPU & Host-RAM Isolation** ([`qlora.py`](src/rightsize_llm/train/qlora.py), [`orchestrator.py`](src/rightsize_llm/engine/orchestrator.py)): Isolates QLoRA SFT, DPO, and 16-bit GGUF merging in dedicated subprocesses with automatic Ollama model eviction (`_free_ollama_vram` + `OLLAMA_MAX_LOADED_MODELS=1`), avoiding CUDA OOMs and host RAM spikes on a single 48 GB GPU.
- **Final-Turn-Only Loss Masking** (`mask_to_final_response_only` in [`qlora.py`](src/rightsize_llm/train/qlora.py)): Prevents students from imitating drifted or poisoned prior assistant turns in multi-turn conversations.
- **`best_adapter` Rollback & Rotating DPO Windows** ([`orchestrator.py`](src/rightsize_llm/engine/orchestrator.py)): Branches every DPO loop off the highest-scoring adapter rather than stacking on regressed weights, and rotates the on-policy mining slice across loops (`dpo_mine_max_prompts=400`).
- **Zero-Leakage Provenance & Preemption-Safe Resume** ([`leakage.py`](src/rightsize_llm/eval/leakage.py), [`orchestrator.py`](src/rightsize_llm/engine/orchestrator.py)): Enforces `0.0%` exact and fuzzy Jaccard (`>= 0.80`) train/eval overlap, fingerprints datasets with SHA-256 (invalidating stale checkpoints automatically if data changes), and re-registers saved Ollama `Modelfile` tags (`ensure_tag`) across Slurm restarts.
- **Clean Studio / Engine Separation**: Synthetic data generation lives in companion repo [`autogen-datasets`](https://github.com/hrak109/autogen-datasets) (`dataset_manifest.json` + `dataset.jsonl`), keeping `rightsize-llm` focused strictly on ingestion, alignment, sizing, verification, and edge routing.

---

## Grounded Inquisitor & DPO Alignment

A common misconception is that a distilled student can only ever match its raw training set. By attaching a **verified reference knowledge file** (`data.reference_knowledge_path`) — such as a nutrition lookup table, pricing catalog, API specification, or policy handbook — `rightsize-llm` retrieves relevant facts **exclusively during Inquisitor hard-probe synthesis, DPO mining, and optional Gate-2 judging**:

```mermaid
flowchart LR
    Q["User Prompt"] --> T["Teacher LLM +<br/>Retrieved Reference Facts"]
    T -->|"Grounded Gold Answers"| DS["Distilled SFT / DPO Dataset"]
    DS --> ST["Compact Student (2B-8B)<br/>Zero Runtime RAG Overhead"]
    Q --> ST
```

- **Zero inference overhead:** The fine-tuned student internalizes the grounded behavior without needing a vector DB or retrieval pipeline at runtime.
- **No judge contamination:** Reference context is never leaked into the student prompt or evaluation judge.

---

## Installation & Hardware Support

### 1. Create a Python 3.10+ Environment

<details open>
<summary><b>Standard Linux / macOS / WSL2 (Python 3.10+ installed)</b></summary>

```bash
git clone https://github.com/hrak109/rightsize-llm.git
cd rightsize-llm
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```
</details>

<details>
<summary><b>HPC Cluster with Environment Modules (system python3 &lt; 3.10)</b></summary>

```bash
git clone https://github.com/hrak109/rightsize-llm.git
cd rightsize-llm
module load anaconda3   # or: module load python/3.10
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```
</details>

<details>
<summary><b>Rootless Setup via <code>uv</code> (no Python 3.10+, no modules, no sudo)</b></summary>

```bash
git clone https://github.com/hrak109/rightsize-llm.git
cd rightsize-llm
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.11 --seed .venv
source .venv/bin/activate
```
</details>

### 2. Install Package Extras

Pick **one** install command based on your workload:

```bash
pip install -e .                            # Core CLI, TUI, config, eval, reporting (no GPU required)
pip install -e ".[train]"                   # + NVIDIA QLoRA SFT/DPO & GGUF export (torch, unsloth, trl)
pip install -e ".[router]"                  # + Optional ONNX INT8 complexity router (onnxruntime, sklearn)
pip install -e ".[docs]"                    # + PDF & DOCX parsing for domain knowledge files
pip install -e ".[train,router,docs,dev]"   # Full install (training + router + docs + pytest)
```

*(Optional — run `rightsize ui` from any future shell without re-running `source .venv/bin/activate`:)*
```bash
mkdir -p ~/.local/bin
ln -sf "$(pwd)/.venv/bin/rightsize" ~/.local/bin/rightsize
ln -sf "$(pwd)/.venv/bin/rightsize-llm" ~/.local/bin/rightsize-llm
grep -q '.local/bin' ~/.bashrc || echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
export PATH="$HOME/.local/bin:$PATH"
```
*(Launching `rightsize ui` once also creates these `~/.local/bin` symlinks automatically on Linux/macOS.)*

### 3. Platform & GPU Tier Matrix

| Platform & Arch | Core CLI / TUI / Eval / Router | `setup-ollama` | QLoRA SFT/DPO + GGUF Export |
| :--- | :---: | :---: | :---: |
| **Linux `amd64` (x86_64) + NVIDIA GPU** | Full | Rootless (`amd64`) | Full (Unsloth + CUDA) |
| **Linux `arm64` (aarch64)** | Full | Rootless (`arm64`) | Requires CUDA ARM64 PyTorch wheels |
| **macOS (Apple Silicon / Intel)** | Full | `brew install ollama` or [ollama.com](https://ollama.com/download) | Use remote Linux/Slurm GPU (`slurm-gen`) |
| **Windows (`amd64`)** | Full | [ollama.com](https://ollama.com/download) | Use **WSL2 (Ubuntu)** + NVIDIA CUDA |

| GPU Tier | Example Hardware | Recommended Workflow |
| :--- | :--- | :--- |
| **Consumer Single GPU (8–16 GB)** | RTX 3060 / 4060 Ti / 4070 | Cloud API teacher or local 7B–14B teacher; right-size students **0.5B–4B** (`rightsize run`). |
| **Workstation / Cloud GPU (24–48 GB)** | RTX 3090 / 4090 / L40S / A100 | Local 27B–32B Ollama/vLLM teacher; right-size students **0.5B–14B** (`rightsize run`). |
| **Multi-GPU / Slurm HPC Cluster** | L40S / A100 / H100 (single or multi-GPU) | Generate dataset first with `autogen-datasets`, then run sizing (`rightsize slurm-gen`). |

> [!NOTE]
> **Ollama vs. HuggingFace:** Teacher inference supports **Ollama, vLLM, or any OpenAI-compatible API**. Student **fine-tuning** requires HuggingFace base weights (LoRA backprop cannot run on quantized GGUF blobs). `rightsize-llm` automatically maps Ollama tags (e.g. `gemma4:e2b`, `llama3.2:3b`) to their trainable HuggingFace repos via `models/registry.py`, fine-tunes them, and exports quantized GGUF + Ollama `Modelfile`s.

---

## Quickstart: Interactive TUI or CLI

### Option A: Interactive Terminal Console (Recommended for SSH & HPC)

```bash
rightsize ui
```

```text
╭──────────────────── rightsize-llm — Terminal Console ─────────────────────╮
│   SETUP (One-Time)                                                        │
│   1   Install Ollama & select a teacher model (Linux / HPC)   ✓ gemma4:31b│
│   2   Set HuggingFace token (gated/private models)            optional    │
│   3   Browse & select candidate student models                ✓ 3 models  │
│                                                                           │
│   DATASET & EXPERIMENT                                                    │
│   4   Load & validate dataset (file or autogen-datasets folder)   ✓ loaded    │
│   5   Configure experiment (name, gates, targets, loops/patience) ✓ ready     │
│   6   Check config, GPU & endpoint health (preflight test)    ✓ checked   │
│   7   Run fine-tuning & sizing (local GPU or HPC Slurm)                   │
│                                                                           │
│   RESULTS                                                                 │
│   8   View leaderboard & full evaluation report                           │
│   9   Inspect individual pass/fail model outputs                          │
│   q   Quit                                                                │
╰───────────────────────────────────────────────────────────────────────────╯
```

- **Persistent state:** Remembers your teacher, students, dataset, config, and cache dirs across restarts (`~/.config/rightsize-llm/tui_state.json`).
- **Smart VRAM guidance:** Auto-detects local GPU VRAM via `nvidia-smi`, badges the **`BEST FIT`** teacher model, and displays realistic **4-bit `Q4_K_M`** inference & training VRAM estimates.
- **Zero boilerplate:** Steps 5–9 automatically reuse your Step 1–4 choices; non-default providers (`vLLM`, OpenAI API, custom `TaskSpec` plugins, 16-bit LoRA, extra GGUF quants, ONNX router) live behind a single opt-in advanced prompt.

### Option B: Direct CLI Commands

```bash
# 1. (Optional, Linux/HPC) Rootless Ollama install + teacher pull
rightsize setup-ollama --pull gemma4:31b

# (Optional) Export HuggingFace token if fine-tuning gated models (e.g. Gemma, Llama)
export HF_TOKEN="hf_..."

# 2. Browse curated teacher & student models (0.5B–72B)
rightsize models --role student --max-params 8

# 3. Create config interactively & run preflight checks
rightsize init --out experiment.yaml
rightsize doctor experiment.yaml

# 4. Run (or resume) the adaptive sizing pipeline
rightsize run experiment.yaml
rightsize run experiment.yaml --resume

# 5. Inspect qualitative pass/fail outputs & re-render reports
rightsize inspect runs/<name> --status fail --limit 20
rightsize report runs/<name>/run_summary.json
```

> [!TIP]
> Need to create a synthetic dataset from a description, documents, or prompts — or augment a small existing file? Use companion repo [**`autogen-datasets`**](https://github.com/hrak109/autogen-datasets) first, then point Step 4 / `train_path` to its output folder (`dataset_manifest.json` + `dataset.jsonl` are auto-detected).

---

## Dataset Input Formats & Validation

Step 4 (`rightsize ui`) and `data.mode` in `experiment.yaml` focus on loading and validating pre-existing datasets with upfront leakage auditing:

| Mode | Best For | Input Format |
| :--- | :--- | :--- |
| **`direct_dataset`** | Multi-turn conversations, per-sample system prompts, or `autogen-datasets` folders | OpenAI chat `.jsonl` (`{"messages": [...]}`) or `autogen-datasets` output folder (`dataset_manifest.json`) — auto-detected |
| **`prompt_answer_pairs`** | Single-turn prompt/answer datasets | `.jsonl`, `.json`, or `.csv` (`prompt`, `answer`, optional `category`) |

#### Example: Grounded Inquisitor & Judge with Reference Knowledge Addon

```yaml
data:
  mode: direct_dataset
  train_path: outputs/my-dataset       # File or autogen-datasets output folder
  reference_knowledge_path: data/verified_lookup.json   # Injected ONLY into teacher & judge
  reference_knowledge_note: "Anchor numeric estimates to the verified lookup table."
  eval_split_ratio: 0.15
```

---

## Two-Gate Verification & Custom `TaskSpec`

### Gate 1 (Deterministic) & Gate 2 (Semantic Judge) — Zero Code Required

All Gate-1 sanity checks are enabled by default and individually toggleable in `experiment.yaml` (or via Step 5 in `rightsize ui`):

| Check | Config Key | Default | Purpose |
| :--- | :--- | :---: | :--- |
| **Repetition Guard** | `check_repetition` | `true` | Catches degenerate token/phrase loops |
| **Special Token Leak** | `check_special_tokens` | `true` | Catches leaked `<|eot_id|>`, `<end_of_turn>`, etc. |
| **Garbled Output** | `check_garbled` | `true` | Catches broken UTF-8 / replacement chars / mojibake |
| **Prompt Echo** | `check_prompt_echo` | `true` | Catches models parroting the user/system prompt |
| **Balanced Fences** | `check_balanced_fences` | `true` | Ensures markdown/JSON code blocks are properly closed |
| **Auto JSON Check** | `auto_json` | `true` | Enforces valid JSON on rows whose expected answer contains JSON |
| **Length Ratio Cap** | `max_length_ratio` | `6.0` | Prevents runaway rambling vs. expected length (`null` to disable) |
| **Strict Schema / Regex** | `require_json`, `json_required_keys`, `required_patterns`, `forbidden_patterns` | `false` / `[]` | Custom structural & regex enforcement |
| **Gate 2 Semantic Judge** | `semantic_judge`, `semantic_rubric` | `false` | Optional LLM-as-a-Judge grading factual accuracy & tone |

### Custom Python `TaskSpec` Plugin (Optional)

For domain-specific math checks, SQL/code execution, or custom retrieval logic, subclass `TaskSpec` (see [examples/receipt_extractor/custom_validator.py](examples/receipt_extractor/custom_validator.py)):

```python
from rightsize_llm.task import TaskSample, TaskSpec, ValidationResult

class MyTask(TaskSpec):
    def get_reference_context(self, sample: TaskSample) -> str:
        # Optional: inject grounding facts ONLY into the teacher prompt
        return ""

    def validate_deterministic(self, reply: str, sample: TaskSample) -> ValidationResult:
        base = super().validate_deterministic(reply, sample)
        # Add custom schema, arithmetic, or unit-test verification
        return base
```

Wire it in `experiment.yaml`:
```yaml
task_plugin: path/to/my_task.py:MyTask
```

---

## Slurm HPC & Multi-GPU Setup

On HPC clusters where login nodes have no GPU, `rightsize-llm` generates ready-to-submit `sbatch` scripts with isolated per-job `OLLAMA_PORT`, automatic `.venv` activation, workload-aware RAM/time recommendations, and `OLLAMA_MODELS` / `HF_HOME` exports:

```bash
# (Recommended on HPC clusters with small $HOME quotas) Point caches to scratch storage:
export OLLAMA_MODELS="/path/to/scratch/ollama_models"
export HF_HOME="/path/to/scratch/hf_cache"

# Single-GPU Slurm job (with optional GPU type constraint):
rightsize slurm-gen experiment.yaml --gpu l40s:1 --time-limit 04:00:00

# Flexible GPU allocation using Slurm --gpu-constraint:
rightsize slurm-gen experiment.yaml --gpu 1 --gpu-constraint "l40s|a100|h100" --time-limit 06:00:00

# Submit and monitor your generated job (auto-resumes safely across preemptions):
sbatch run_slurm.sbatch
squeue -u "$USER"
```

---

## Optional ONNX INT8 Complexity Router

Disabled by default (`router.enabled: false`). Enable it for hybrid **local-edge + cloud-fallback** serving:

```yaml
router:
  enabled: true
  encoder: distilbert-base-multilingual-cased
  max_length: 64
  max_probes: 600
  target_e2e_quality_pct: 98.0
  max_router_p95_ms: 15.0
```

After selecting the winning student, `rightsize` probes it, trains a binary encoder predicting `P(local_pass | prompt)`, calibrates confidence via **temperature scaling** (minimizing NLL / ECE), sweeps the optimal offload threshold, and exports:
- `runs/<name>/router/onnx/router_int8.onnx`
- `runs/<name>/router/onnx/calibration.json` (`temperature`, recommended threshold, ECE, Brier score, CPU P95 latency)
- Tokenizer assets ready for `onnxruntime` production deployment.

---

## Reports & Statistical Rigor

Every run writes reproducible artifacts under `runs/<name>/`:

| File | Contents |
| :--- | :--- |
| `LEADERBOARD.md` | Model × Quant × Loop comparison table with pass rates, **Bootstrap 95% CIs**, **McNemar's `p`-values**, P95 latency, and GGUF size. |
| `REPORT.md` | Full evaluation report: **0.0% Leakage Certificate**, per-category pass rates, Gate-1/Gate-2 error breakdown, and qualitative failure samples. |
| `run_summary.json` | Complete machine-readable provenance and checkpoint state (used by `--resume` and `rightsize report`). |
| `eval_outputs.jsonl` | Every frozen-eval prompt, model reply, and pass/fail verdict for the best checkpoint (browse with `rightsize inspect`). |
| `models/<key>/loop_<k>/gguf/` | Exported quantized GGUF weights + ready-to-import Ollama `Modelfile`. |

---

## Threats to Validity, Limitations & Roadmap

> [!WARNING]
> Keep these practical boundaries and threats to validity in mind before deploying distilled small models or citing benchmark numbers:

1. **Single-Domain Primary Benchmark & Statistical Power:** The headline 225-prompt benchmark covers one bilingual multi-role assistant domain (`N=225`, McNemar `p=0.766` parity vs. grounded 31B) and does not yet include an un-finetuned zero-shot `Gemma-4 E4B` baseline or isolated `inquisitor_enabled: false` DPO ablation.
2. **Creative Humor & Nuanced Open-Ended Writing Ceiling (0.5B–3B):** Small quantized models (`Q4_K_M`) excel at structured extraction, tool calling, classification, grounded estimation, and concise support replies, but hit a capacity ceiling on creative comedy, sarcasm, or nuanced long-form prose. Bump `max_params_b` (7B–14B+) or route creative categories to a cloud model via the ONNX router.
3. **Audit Your Semantic Judge (Gate 2):** Open-weight LLM judges (27B–32B) are strong on factual/structural checks but can be lenient on subtle tone or non-English naturalness. Spot-check 20–30 passing rows via `rightsize inspect` before shipping.
4. **Binary Search Assumption:** `search_strategy: binary` assumes accuracy scales monotonically with parameter count. When mixing different model families (e.g., Gemma, Llama, Qwen, Phi), stick with the default **`ascending`** strategy.
5. **Teacher Licensing, Privacy & Quantization:** Verify teacher model licensing before commercial distillation, never send unredacted PII to external cloud APIs, and avoid aggressive sub-4-bit quants (`Q3_K_M`, `Q2_K`) for JSON/arithmetic tasks under 4B.

**Planned Research & Engineering Roadmap:**
- Add **public reproducible benchmarks** (e.g., BFCL tool-calling subset, Spider/GSM8K with reference tables) and full 4-way ablations (`Base` → `SFT` → `SFT + Standard DPO` → `SFT + Inquisitor DPO + Grounding`).
- Add **Time-to-First-Token (TTFT)** and **peak runtime memory (RSS/VRAM)** as first-class SLA constraints in `SizingTargets`.
- Add an **Apple Silicon `MLX` (`mlx-lm`) backend** and per-task **LoRA rank sizing** (`r=8, 16, 32`) on a shared base model.

---

## Inspiration & References

The iterative **generator–inquisitor** refinement and constraint-driven model-sizing design in `rightsize-llm` is inspired by **Dr. Alexander Wong et al.'s Generative Synthesis** framework:

- Alexander Wong, Mohammad Javad Shafiee, Brendan Chwyl, and Francis Li, *"Fermi Nets: Generative Synthesis of Deep Neural Networks"* (2018), [arXiv:1809.05904](https://arxiv.org/abs/1809.05904).

---

## License

Licensed under the [Apache License 2.0](LICENSE).
