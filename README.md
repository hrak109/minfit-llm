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

- **`90.22%` vs. `88.89%*`** — Distilled **4.5B eff. (`7.5B` total) `Gemma-4 E4B` (`4.97 GB` `Q4_K_M`)** reaches statistical parity with the **grounded 31B teacher** (McNemar `p = 0.766`, **`71.0%` fewer input tokens**) and beats the **heavily prompted base `Gemma-4 E4B` (`Full+Ref`)** by **`+12.00` pts on Gate-1** (`96.44%` vs. `84.44%`, McNemar `p = 2.53e-05`) on a leakage-audited 225-prompt bilingual benchmark.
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

| Model | Params *(eff. / total)* | Quant (Size) | Avg Input Tokens | Pass Rate (95% CI) | Gate-1 Schema % | Gate-2 Semantic % | Throughput | P95 Latency | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Gemma-4 31B`** *(Grounded Teacher)* | 31B | `Q4_K_M` (~20 GB) | 533.4 | **88.89%\*** `[84.89–92.89%]` | **97.33%** | **88.89%\*** | **35.6 tok/s** | 11.99 s | Full teacher prompt + Reference DB |
| **`Gemma-4 E4B`** *(Base Prompted)* | 4.5B / 7.5B | `Q4_K_M` (6.13 GB) | 515.0 | — *(≤84.44%)* | **84.44%** `[79.54–88.89%]` | — | `20.7 tok/s`† | `22.74 s`† | Un-finetuned `gemma4:e4b` w/ full prompt + Ref DB (`81.42%` JSON G1) |
| **`Gemma-4 E4B`** *(Distilled L1)* | 4.5B / 7.5B | `Q4_K_M` (4.97 GB) | **154.9 (-71.0%)** | **90.22%** `[86.22–94.22%]` | **96.44%** | **90.22%** | **64.0 tok/s** | **6.76 s** | Loop 1 (SFT + Inquisitor DPO — **`SLA_MET`**) |
| **`Gemma-4 E2B`** *(Distilled L2)* | 2.3B / 5.1B | `Q4_K_M` (3.19 GB) | **154.9 (-71.0%)** | **84.44%** `[79.56–88.89%]` | **92.00%** | **84.44%** | **87.7 tok/s** | **4.78 s** | Loop 2 (SFT + 2× Inquisitor DPO) |
| **`Llama-3.2 1B`** *(Distilled L0)* | 1.2B | `Q4_K_M` (0.75 GB) | **154.9 (-71.0%)** | **42.67%** `[36.44–48.89%]` | **69.78%** | **42.67%** | **242.1 tok/s** | **1.86 s** | Loop 0 SFT (`early_escalate_too_far`) |

> [!NOTE]
> - **Fair comparisons only:** Un-finetuned compact-prompt runs (`31B`: `31.56%`; base `E4B`: `21.78%` Gate-1) are intentionally excluded from the headline table and figures because the compact prompt omits full schemas and reference tables designed exclusively for distilled checkpoints.
> - *\*Judge prompt-conditioning caveat:* `Gemma-4 31B` (Full+Ref) was graded against verbose teacher-prompt rules (e.g., verbatim addressing, confirmation phrasing, bilingual quote format); see [Threats to Validity](#threats-to-validity-limitations--roadmap) for audited examples.
> - *†Measured on consumer **NVIDIA GeForce GTX 1060 6 GB** (`ollama`, `num_ctx=2048`, `q8_0` KV cache); base `gemma4:e4b` GGUF (`6.13 GB`) includes multimodal projectors.*
>
> **Exact Two-Sided McNemar Paired Significance (`N=225`, fair comparisons):**
> - `Gemma-4 E4B` (L1, compact) vs. **Base `Gemma-4 E4B` Full+Ref (Gate-1)**: **`96.44%` vs. `84.44%`** (`+12.00` pts; **34 improved / 7 regressed**, `p = 2.53e-05` — distillation beats heavy prompting on the same 4.5B eff. model while cutting `~70%` of input tokens).
> - `Gemma-4 E4B` (L1) vs. **`Llama-3.2 1B` (L0)**: **109 improved / 2 regressed** (`p = 4.79e-30`).
> - `Gemma-4 E4B` (L1) vs. **`Gemma-4 E2B` (L2)**: **21 improved / 8 regressed** (`+5.78` pts, `p = 0.0241`, significant).
> - `Gemma-4 E4B` (L1) vs. **Grounded `31B` Teacher\***: **24 improved / 21 regressed** (`p = 0.766` — statistical parity at **`6.9×` fewer active params**, **`1.80×` throughput**, and **`71.0%` fewer input tokens**; caveated by judge asymmetry below).
> - `Gemma-4 E4B` (L1) vs. **`Gemma-4 E4B` (L0)**: **7 improved / 4 regressed** (`+1.33` pts, `p = 0.549`, directional / not significant at `N=225`).
> - `Gemma-4 E2B` (L2) vs. **Grounded `31B` Teacher\***: **20 improved / 30 regressed** (`-4.44` pts, `p = 0.203`).

![Fair Pareto Frontier and Gate-1 vs. Gate-2 Semantic Gap](docs/figures/fig1_pareto_frontier.png)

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

| Slice | N | Grounded `31B`\* | `Gemma-4 E4B` (L1) | `Gemma-4 E2B` (L2) | `Llama-3.2 1B` (L0) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **English** | 112 | 89.29% | **96.43%** *(+7.14 vs 31B)* | 90.18% | 63.39% |
| **Korean** | 113 | **88.50%** | 84.07% | 78.76% | 22.12% |
| **Single-Turn** | 199 | 90.45% | **90.95%** | 83.92% | 43.72% |
| **Multi-Turn / Poisoned** | 26 | 76.92% | **84.62%** | **88.46%** | 34.62% |

- **Final-turn-only loss masking** boosts multi-turn accuracy **`+7.7` to `+11.5` pts above the grounded 31B teacher** (`84.62%` / `88.46%` vs. `76.92%`).
- Reveals a sharp **cross-lingual capacity cliff at 1B** (`63.39%` EN vs. `22.12%` KO) that closes rapidly at 2.3B (`78.76%`) and 4.5B (`84.07%`).

### 3. Failure-Mode Taxonomy Across Model Scale & Loops (`N=225`)

Each failed row is assigned to a single mutually exclusive primary bucket across deterministic **Gate-1** checks (syntax/format vs. schema/domain-physics) and semantic **Gate-2** checks (tone/persona vs. factual/numeric vs. instruction/rule compliance):

| Model (Loop) | Pass | Fail | Gate-1 Syntax | Gate-1 Schema / Physics | Gate-2 Tone / Persona | Gate-2 Factual / Numeric | Gate-2 Rule / Completeness | Gate-2 Other |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Llama-3.2 1B`** *(Loop 0 SFT)* | 96 | 129 | 25 | 43 | 23 | 25 | 6 | 7 |
| **`Gemma-4 E2B`** *(Loop 0 SFT)* | 188 | 37 | 1 | 19 | 5 | 9 | 2 | 1 |
| **`Gemma-4 E2B`** *(Loop 1 DPO+Inq)* | 182 | 43 | 1 | 21 | 6 | 11 | 2 | 2 |
| **`Gemma-4 E2B`** *(Loop 2 DPO+Inq)* | 190 | 35 | **0** | 18 | 4 | 10 | 2 | 1 |
| **`Gemma-4 E4B`** *(Loop 0 SFT)* | 200 | 25 | 2 | 7 | 5 | 6 | 5 | 0 |
| **`Gemma-4 E4B`** *(Loop 1 DPO+Inq)* | **203** | **22** | **1** | **7** | **4** | **6** | **4** | **0** |
| **`Gemma-4 31B`\*** *(Grounded Full+Ref)* | 200 | 25 | 5 | 1 | 3 | 3 | 13 | 0 |

- **Gate-1 syntax errors collapse with scale:** `Llama-3.2 1B` (L0) fails `68` rows on deterministic Gate-1 checks (`25` syntax + `43` schema/physics), whereas `Gemma-4 E2B` (L2) drops syntax errors to **`0`** (`18` schema/physics) and `Gemma-4 E4B` (L1) to **`1`** (`7` schema/physics).
- **Grounded `31B`\* rule violations include judge-prompt asymmetry:** `13/25` teacher failures stem from verbose teacher-prompt rules (e.g., verbatim addressing, confirmation phrasing, single-line JSON) that were not equally enforced on compact-prompt students; `5/25` are genuine JSON syntax errors (including `3/3` single-quoted travel rows).
- **Note on multi-turn/poisoned slice:** All `26` multi-turn rows in this 225-prompt split contain adversarial poisoned history turns (`84.62%` `E4B-L1` / `88.46%` `E2B-L2` vs. `76.92%` grounded `31B`).

![Failure-Mode Collapse Across Fair Models and Per-Slice Accuracy Breakdown](docs/figures/fig2_failure_taxonomy.png)

### 4. Quantization Sensitivity Study (`Q4_K_M` vs. `Q4_0` vs. `Q3_K_M`)

Evaluated on an **earlier archived 253-prompt checkpoint** (`Gemma-4 E2B`, `2.3B eff.`, *prior to reference-DB grounding fixes* — shown solely to compare bit-width sensitivity on identical weights, not absolute accuracy vs. the current 225-prompt run where `E4B` reaches `88.52%` on numeric estimation):

| Quantization | Weights | Overall % | Multi-Turn % | Poisoned-History % | Numeric Estimation % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Q4_K_M`** *(default)* | 3.27 GB | **83.79%** | **84.38%** | **81.25%** | **34.09%** |
| **`Q4_0`** | 3.20 GB | 82.61% | 71.88% | **81.25%** | **34.09%** |
| **`Q3_K_M`** | 3.05 GB | **64.82%** *(-18.97 pts cliff)* | 71.88% | **50.00%** | **15.91%** |

Aggressive sub-4-bit quantization (`Q3_K_M`) saves only `0.22 GB` vs. `Q4_K_M` while collapsing poisoned-history robustness (`-31.25` pts) and numeric estimation accuracy (`-18.18` pts) — motivating `rightsize-llm`'s `Q4_K_M` default.

### 5. Calibrated Hybrid Edge–Cloud Routing (`router_int8.onnx`)

Trained on **`distilbert-base-multilingual-cased`** (`max_length=64`) using dynamic INT8 quantization (`129.5 MB` ONNX):

- **Validation Split (`600` on-policy probes, `121` val rows, `90.33%` local pass rate):** Temperature-scaled (`T*=1.1`, ECE `0.0374 → 0.0290`, Brier `0.0818`), **`5.33 ms` P95 CPU** on server CPU, `43.8%` offload at `99.17%` Oracle E2E (`tau*=0.96`).
- **Strictly Out-of-Sample Held-Out Test Evaluation (`N=225`, `0` exact overlap with the `600` router training prompts):**
  - `ROC-AUC = 0.7085` | `PR-AUC (pass) = 0.9554` | `PR-AUC (fail) = 0.1837`
  - Calibration (`T*=1.1`): ECE **`0.0132 → 0.0099`** | Brier `0.0848 → 0.0849`
  - Mean predicted pass probability: passed `0.8978` vs. failed `0.8453` (`gap = 0.0525`)
  - Desktop CPU latency (`Intel Core i5-8500T @ 2.10GHz`, 4 threads, `batch=1`, 200 runs): **`10.74 ms` P50 / `15.60 ms` P95 / `19.26 ms` P99** (tokenize + ONNX; ONNX-only: `10.63 ms` P50 / `15.55 ms` P95)

| Threshold `tau` / Baseline | Local Offload % (`N`) | Local Precision % | Failure Recall % | Oracle Cloud E2E % | Realistic `31B` E2E % |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`1-Line EN/KO Heuristic`** *(EN → local, KO → cloud)* | **49.78% (`112`)** | **96.43%** | **81.82%** | **98.22%** | **92.44%** |
| `0.50` | 100.00% (`225`) | 90.22% | 0.00% | 90.22% | 90.22% |
| `0.80` | 85.78% (`193`) | 91.71% | 27.27% | 92.89% | 91.56% |
| `0.85` | 68.89% (`155`) | 94.19% | 59.09% | 96.00% | 92.00% |
| **`0.90`** *(peak real E2E)* | **52.00% (`117`)** | **95.73%** | **77.27%** | **97.78%** | **92.44%** |
| `0.95` | 44.44% (`100`) | 97.00% | 86.36% | 98.67% | 92.00% |
| **`0.96`** *(val-selected `tau*`)* | **29.33% (`66`)** | **96.97%** | **90.91%** | **99.11%** | **90.67%** |
| `0.97` | 0.00% (`0`) | — | 100.00% | 100.00% | 88.89% |

- **Honest diagnostic — metadata-free router collapses to language gating:** While overall held-out `ROC-AUC = 0.7085`, **within-language `ROC-AUC` is `0.5741` (EN) and `0.5708` (KO)**, and a **1-line language heuristic (`EN → local, KO → cloud`)** matches the `129.5 MB` ONNX router (`92.44%` Realistic `31B` E2E at `49.78%` offload, `98.22%` Oracle E2E). Because `router_input` omitted role/tone metadata and only had ~58 negative training probes, it learned language difficulty (`58.93%` EN / `0.00%` KO offloaded at `tau*=0.96`) rather than fine-grained prompt complexity — feeding role/tone/history features and scaling failure probes is a key roadmap item.

![Strictly Out-of-Sample ONNX INT8 Router vs. 1-Line Language Heuristic](docs/figures/fig3_router_pareto.png)

### 6. Consumer Edge GPU Profiling (GTX 1060 6 GB)

Profiled the exported `Q4_K_M` **`Gemma-4 E4B`** (`4.97 GB` text-only GGUF) on a 2016-era **`NVIDIA GeForce GTX 1060 6 GB`** via Ollama (`num_ctx=2048`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`) across `25` stratified bilingual prompts — comparing the distilled **compact prompt** vs. the **full teacher prompt + reference DB** on the exact same model weights (the `31B` teacher at `~20 GB` OOMs on `6 GB` VRAM):

- **GPU Offload & Memory:** **`100.0%` GPU offload** (`2.957 GB` reported active allocation via Ollama `/api/ps`; peak total `nvidia-smi` VRAM **`4,958 / 6,144 MiB`** including desktop display).

| Prompt Regime (`N=25`, GTX 1060) | Avg Prompt Tokens | Prefill P50 / P95 | TTFT P50 / P95 (Mean) | Decode `tok/s` P50 (P95) | E2E P50 / P95 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Compact Student Prompt** | **148.3 (-68.9%)** | **200.8 / 303.8 ms** | **230.7 / 318.4 ms** (`241.3 ms`) | **28.34** (`29.09`) | **3.25 / 15.69 s** |
| **Full Teacher + Ref DB** | 476.7 | 475.8 / 895.4 ms | 496.9 / 924.8 ms (`567.2 ms`) | 28.09 (`28.66`) | 4.22 / 17.33 s |

- Context distillation cuts prefill work by **`68.9%`**, yielding **`2.35×` faster mean TTFT** (`2.90×` lower P95 TTFT: `318.4 ms` vs. `924.8 ms`) and saving **`~0.97 s` median E2E latency** while sustaining **`~28.3 tok/s`** on a 6 GB consumer GPU.
- **Cross-Hardware Reproducibility (`N=225`, Gate-1):** Running the full 225-prompt eval on GTX 1060 6 GB (`q8_0` KV, `num_ctx=2048`) yields **`97.33%` `[95.11–99.11%]`** (`219/225`, `26.0 tok/s`, P95 `16.44 s`) vs. datacenter NVIDIA L40S **`96.44%`** (`217/225`) — **`223/225` (`99.11%`) exact per-prompt Gate-1 agreement** (`2` GTX-only / `0` L40S-only, McNemar `p = 0.50`), confirming zero Pascal/quantized-KV degradation.

![Consumer Edge GPU Profiling on GTX 1060 6 GB](docs/figures/fig4_edge_gtx1060.png)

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

1. **Judge Prompt-Conditioning Asymmetry (Important Caveat):** Auditing all `25` `Gemma-4 31B` (Full+Ref) failures revealed that the judge penalized `31B` against verbose teacher-prompt rules (`STRICT CONFIRMATION RULE`, `Call user verbatim`, bilingual scripture quote requirement) that were not enforced symmetrically on compact-prompt `E4B-L1` replies (e.g., identical patterns passed on `E4B-L1` rows `#037`, `#073`, `#203`, `#063`, `#202`). A unified, prompt-agnostic judge rubric is needed for a fully unbiased student-vs-teacher claim; true apples-to-apples `31B-Full` accuracy is plausibly slightly higher than `88.89%` (meaning `E4B-L1` represents strong *near-parity* rather than strictly surpassing `31B`).
2. **Self-Judge Bias:** `gemma4:31b` acted as both distillation teacher and Gate-2 semantic judge. Adding an independent cross-family judge (e.g., `Qwen` or `Llama` 70B+) is a priority for publication.
3. **Router Collapses to Language Gating Without Role/Tone Features:** Although out-of-sample calibration is tight (`ECE 0.0099`, overall `ROC-AUC 0.7085`), within-language `ROC-AUC` is only `0.5741` (EN) / `0.5708` (KO), and a 1-line EN/KO heuristic matches the `129.5 MB` DistilBERT router (`92.44%` Realistic `31B` E2E). Also, validation-estimated offload (`43.8%` at `tau=0.96`) shifted to `29.33%` on held-out test.
4. **Inquisitor Probe Conditioning Mismatch & DPO Statistical Power:** In the 225-prompt run logs, `5/10` (`E4B-L1`), `6/8` (`E2B-L1`), and `6/9` (`E2B-L2`) generated Inquisitor probes paired a Korean user prompt with a mismatched English runtime system header sampled independently from training metadata. Furthermore, the `E4B L0 → L1` `+1.33%` gain is not statistically significant on `N=225` (`p = 0.549`), and small slices (e.g., travel `N=3`) carry wide variance.
5. **Single-Domain Benchmark & Unmeasured Base `E4B` Gate-2:** The headline benchmark covers one bilingual domain (`N=225`). Base `Gemma-4 E4B` (Full+Ref) Gate-1 is measured (`84.44%` vs. distilled `96.44%`, `p = 2.53e-05`, strictly upper-bounding Two-Gate below `90.22%`), while Gate-2 semantic grading of base `E4B`, an isolated `inquisitor_enabled: false` ablation, and public benchmarks remain on the roadmap.
6. **Creative Humor & Nuanced Open-Ended Writing Ceiling (0.5B–3B):** Small quantized models (`Q4_K_M`) excel at structured extraction, tool calling, classification, grounded estimation, and concise support replies, but hit a capacity ceiling on creative comedy, sarcasm, or nuanced long-form prose.
7. **Binary Search Assumption, Licensing & Quantization:** Stick with `search_strategy: ascending` when mixing model families, verify teacher licensing before commercial distillation, never send unredacted PII to external APIs, and avoid aggressive sub-4-bit quants (`Q3_K_M`, `Q2_K`) for JSON/arithmetic tasks under 4B.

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
