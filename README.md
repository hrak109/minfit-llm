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

> **Experimental Setup:** All headline numbers below come from our clean, locked-test, greedy (`temperature=0.0`) evaluation suite using **`gemma4:31b`** as the teacher, **`qwen3.8:27b`** as an independent cross-family judge (zero shared family with teacher or students), and student models spanning `1.2B–4.5B` effective parameters (`Llama-3.2 1B`, `Qwen-2.5 1.5B`, `Gemma-4 E2B` `[2.3B eff. / 5.15B total]`, `Gemma-4 E4B` `[4.5B eff. / 8.0B total]`). **Zero runtime lookup:** deployed students run pure learned weights. `minfit-llm` itself is model-agnostic.

---

## Headline Results at a Glance

| Finding | Result *(Locked Unseen Test, Greedy `temp=0.0`)* |
| :--- | :--- |
| **Matches `31B` Open-Book Teacher** | Closed-book `Gemma-4 E4B` `Q8_0` hits **`86.0%`** vs. `31B-OpenBook` **`86.5%`** (`Δ = -0.5%`, exact **`p = 1.0`**) using **`-66.9%` prompt tokens** (`444 → 147 tok`) and zero runtime DB. |
| **Beats `31B` Closed-Book Teacher** | `E4B-Q8_0` beats `31B-ClosedBook` (`75.5%`) by **`+10.5 pts`** (**`p = 0.0031`**) and achieves **`13×` higher In-KB numeric recall** (`54.2%` vs. `4.2%`). |
| **Public Tool Calling (`glaive-v2`, 12 tools)** | `0.92 GB` closed-book `Qwen-2.5 1.5B` hits **`85.1%–86.2%`** (`73 tok`, **`-92.0%`** input tokens) — matching 18× larger 0-shot `Teacher-27B` (`83.0%`, `934 tok`, `1,656 ms` P95) and same-size `Base-Qwen1.5B-OB` (`83.0%`). |
| **Quantization-Selective Forgetting** | Compressing identical distilled `E4B` weights `Q8_0 → Q4_K_M` (`-33%` size, `1.46×` faster) preserves **`98.6%` of behavioral quality** (`89.4% → 88.1%`) while cutting memorized In-KB numeric recall **in half** (`54.2% → 25.0%`). |
| **Gemma-4 PLE 3-Bit Paradox** | `Q4_0` (`4.83 GB`) → `Q3_K_M` (`4.85 GB`) saves **zero disk/VRAM** (PLE/head tensors stay high-precision) yet drops **`-34.0 pts`** (`78.0% → 44.0%`, **`p < 1e-6`**) with runner instability. |
| **Consumer Edge GPU (`GTX 1060 6 GB`)** | `E4B Q4_K_M` runs at **`100%` GPU offload** (`2.96 GB` active VRAM, **`27.6 tok/s`**), **`2.34×` faster mean TTFT** (`2.90×` P95) via compact prompts. `31B` teacher OOMs on `6 GB`. |

---

## Track 1 — Reproducible Open-Source Benchmarks *(1-Command Repro, Zero LLM Judge)*

Public, Apache-2.0, **100% deterministic** benchmarks anyone can reproduce:

- **Function Calling ([`examples/tool_calling_benchmark/`](examples/tool_calling_benchmark/)):** `glaiveai/glaive-function-calling-v2` with canonical single-schema filtering, synonym tool-name deduplication, greedy-leader cluster-first balanced quotas (**12 mutually exclusive tools**, `467` train / `47` val / **`94` locked test**, `0` leakage), and catalog-enforced Inquisitor validation.
- **Math Reasoning ([`examples/gsm8k_benchmark/`](examples/gsm8k_benchmark/)):** `openai/gsm8k` 3-way split (`train` / `val=200` / `test=250`) with exact numeric grading (`#### <num>`).

| Model (`glaive-v2`, Locked Test `N=94`, `L4 24 GB`, Greedy) | Regime | Avg Input Tok | Exact Match % (95% CI) | Speed / P95 |
| :--- | :--- | :---: | :---: | :---: |
| **`Teacher-27B`** (`qwen3.8:27b`, 0-shot) | Open-Book All-12 | `934.3` | `82.98%` `[74.47–90.43%]` | `44.9 tok/s` / `1,656 ms` |
| **`Base-Qwen1.5B`** (0-shot) | Open-Book All-12 | `917.3` | `82.98%` `[75.53–90.43%]` | `178.0 tok/s` / `207 ms` |
| **`Base-Qwen1.5B`** (0-shot, gold schema*) | Oracle 1-Tool* | `230.8` | `89.36%` `[82.98–95.74%]` | `179.4 tok/s` / `183 ms` |
| **`Base-Qwen1.5B`** (0-shot) | Closed-Book | `73.3` | `5.32%` `[1.06–10.64%]` | `180.9 tok/s` / `195 ms` |
| **`Base-Llama1B`** (0-shot) | Open-Book / Oracle* / CB | `926.5` / `241.0` / `83.5` | `0.00%` / `43.62%` / `7.45%` | `155–161 tok/s` |
| **`minfit Qwen-2.5 1.5B` (`with_ref`, `0.92 GB`)** | **Closed-Book (0 lookup)** | **`73.3 (-92.0%)`** | **`85.11%`** `[77.66–91.49%]` | `128.1 tok/s` / `242 ms` |
| **`minfit Qwen-2.5 1.5B` (`no_inquisitor`, `0.92 GB`)** | **Closed-Book (0 lookup)** | **`73.3 (-92.0%)`** | **`86.17%`** `[78.72–92.55%]` | `128.3 tok/s` / `231 ms` |
| **`minfit Qwen-2.5 1.5B` (`without_ref`, `0.92 GB`)** | Closed-Book (ungrounded) | `73.3 (-92.0%)` | `82.98%` `[75.53–90.43%]` | `127.4 tok/s` / `242 ms` |

*\*Oracle 1-Tool is handed the single gold tool schema per query (upper-bound reference). `with_ref` vs. `Base-Qwen1.5B-ClosedBook`: **`+79.79 pts` (`+75/-0`, `p = 1.29e-17`)**; vs. `Teacher-27B-OpenBook`: **`+2.13 pts` (`p = 0.7266`)**.*

```bash
python examples/tool_calling_benchmark/prepare_tool_calling.py --out-dir data/tool_calling --top-k 12
minfit run examples/tool_calling_benchmark/experiment_with_ref.yaml --resume
```

![Track 1 Public glaive-v2 Benchmark and Val vs Locked-Test Overfitting Audit](docs/figures/fig2_inquisitor_ablation.png)

---

## Track 2 — Proprietary Production Benchmark *(Masked Bilingual 10-Role Edge Assistant)*

> **Privacy & Scope:** Evaluates a proprietary in-production bilingual assistant dataset with sensitive user strings and product details masked: **10 distinct roles** (7 single-line JSON + 3 prose/language-tutor roles), **English + Korean**, **7 tones**, single-turn + clean multi-turn + adversarial history-poisoning turns.
> **Clean Split & Judge Separation:** `2,533` train / `60` val / **`200` locked unseen test** (`10 EN + 10 KO` per role, **`exact=0, fuzzy=0` stripped-timestamp overlap**). `gemma4:31b` teacher → `gemma4-e2b`/`e4b` students → model-blind **`qwen3.8:27b`** judge (`--no-reference-answer`, zero teacher-circularity). Refinement capped at **2 DPO+Inquisitor loops** (`patience=1`).

### Headline Comparison *(Unseen Locked Test `N=200`, Blind `qwen3.8:27b`, Pure Learned Weights)*

| Model *(Eff. / Total Params)* | Size | Prompt Tok | Gate-1 % | **Gate-2 % (95% CI)** | EN / KO | In-KB (`n=24`) | Out-of-KB (`n=16`) | Behavioral (`n=160`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`31B` Teacher — Open-Book** | `~19 GB` | `444` | `93.0%` | **`86.50%`** `[81.5–91.0%]` | `85%` / `88%` | **`91.7%`** | `100.0%` | `84.4%` |
| **`31B` Teacher — Closed-Book** | `~19 GB` | `426` | `93.5%` | **`75.50%`** `[69.0–81.0%]` | `76%` / `75%` | `4.2%` | `100.0%` | `83.8%` |
| **`Base-E4B` — Open-Book** | `4.97 GB` | `440` | `84.5%` | `62.50%` `[56.0–69.0%]` | `62%` / `63%` | `62.5%` | `87.5%` | `60.0%` |
| **`Base-E4B` — Closed-Book** | `4.97 GB` | `422` | `87.5%` | `58.00%` `[51.0–65.0%]` | `57%` / `59%` | `4.2%` | `81.3%` | `63.8%` |
| **`Base-E2B` — Closed-Book / Open-Book** | `3.19 GB` | `422 / 440` | `58.5% / 54.5%` | `35.5% / 33.5%` | `39/32%` | `0.0% / 12.5%` | `37.5% / 31.3%` | `40.6% / 36.9%` |
| **`Distilled E2B` `Q4_K_M` (`L0` / `L2`)** | `3.19 GB` | **`147 (-66.9%)`** | `96.0% / 96.5%` | **`74.00%`** / `69.00%` | `76/72%` | `33.3% / 29.2%` | `81.3% / 87.5%` | `79.4% / 73.1%` |
| **`Distilled E4B` `Q4_K_M` (`L0` / `L2`)** | `4.97 GB` | **`147 (-66.9%)`** | **`98.5%`** / `96.5%` | **`81.50%`** / `79.50%` | `83/80%` | `29.2% / 25.0%` | `93.8% / 87.5%` | **`88.1%`** / `86.9%` |
| **`Distilled E4B` `Q8_0` (`L2`)** | **`7.46 GB`** | **`147 (-66.9%)`** | **`98.5%`** | **`86.00%`** `[81.0–90.5%]` | **`90%` / `82%`** | **`54.2%`** | **`100.0%`** | **`89.4%`** |

![Pure Learned-Weights Distillation vs 2x2 Open/Closed Baselines on Track 2](docs/figures/fig1_pareto_frontier.png)

### Stage 5B: Quantization-Selective Forgetting & The Gemma-4 PLE 3-Bit Paradox

Quantizing the **exact same distilled `E4B` weights** reveals that low-bit quantization erases **dense parametric facts long before behavioral/formatting skills**, and that `Q3_K_M` offers **zero size savings** over `Q4_0` on Gemma-4's PLE architecture:

| Quantization | Size (vs. `Q8_0`) | Speed (`L4`) | Gate-1 | **Gate-2 (95% CI)** | Behavioral (`n=160`) | `cal_tracker` (`n=20`) | In-KB Numeric (`n=24`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Q8_0`** | `7.456 GB` (`—`) | `42.4 tok/s` | `98.5%` | **`86.00%`** `[81.0–90.5%]` | **`89.4%`** | **`90.0%`** | **`54.2%`** |
| **`Q4_K_M`** *(default)* | `4.965 GB` (`-33.4%`) | **`62.0 tok/s` (`1.46×`)** | `96.5%` | **`80.50%`** `[75.0–86.0%]` | **`88.1%`** (`-1.3`) | `55.0%` (`-35.0`) | **`25.0%`** (`-29.2`) |
| **`Q4_0`** | `4.830 GB` (`-35.2%`) | `66.5 tok/s` | `96.0%` | `78.00%` `[72.0–84.0%]` | `85.0%` | `50.0%` | `20.8%` |
| **`Q3_K_M`**\* | `4.854 GB` (`-34.9%`) | `70.6 tok/s` | `79.0%` | **`44.00%`** `[37.0–51.0%]` | `48.8%` | `5.0%` | `4.2%` |

*\*`Q3_K_M` also hit 1 Ollama runner HTTP-500 crash during the 200-row sweep.*

![4-Quantization Pareto Frontier and Quantization-Selective Forgetting](docs/figures/fig3_quant_cliff_and_router.png)

### Consumer Edge GPU (`GTX 1060 6 GB`) & All-10-Role Breakdown

On a 6 GB consumer GPU (where the `31B` teacher OOMs), compact prompts cut input tokens by **`70.3%`** (`478.2 → 142.1`), delivering **`2.34×` faster mean TTFT** (`2.90×` P95: `936.7 → 323.0 ms`) at **`100%` GPU offload** (`2.96 GB` active VRAM via `/api/ps`, `27.6 tok/s` decode P50). Across all 10 roles individually, `E4B-Q8_0` scores **`85–100%` on 8 of 10 roles** (including `100%` `assistant`, `95%` `secrets`/`notes`, `90%` `romantic`/`travel`/`cal_tracker`).

![Consumer Edge GPU Profiling on GTX 1060 6 GB and 10-Role Accuracy Heatmap](docs/figures/fig4_edge_gtx1060.png)

**→ Complete tables (all 10 roles, EN/KO matrix, all 7 tones, exact McNemar + Holm-Bonferroni, deterministic judge-arithmetic audit, and historical v1 self-audit appendix): [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**

---

## Methodological Rigor

Every clean run above enforces five safeguards verified by automated unit tests (`pytest -q`):

1. **Zero-Overlap 3-Way Locked Splits:** `LeakageGuard` strips leading timestamps, ISO dates, and request IDs before exact + Jaccard matching; near-duplicate variants stay grouped in the same split; `val` drives Inquisitor probes, rollback, and selection; **`test` is evaluated once**.
2. **Explicit `packing=False` SFT:** Eliminates silent final-turn loss masking across packed conversations.
3. **Strict Cross-Family Zero-Circularity Judging:** Track 2 uses `gemma4:31b` teacher → `gemma4` students → model-blind `qwen3.8:27b` judge (`--no-reference-answer`). A deterministic arithmetic audit of judge failure logs documents conservative false-negatives transparently **without modifying raw judge scores**.
4. **Greedy Determinism:** `eval_temperature: 0.0` + fixed `seed` across every baseline, student, and quantization sweep.
5. **Capped Budget & Rollback Hygiene:** Max 2 Inquisitor-Generator DPO loops (`patience=1`), isolated training/export subprocesses, automatic Ollama VRAM eviction, `best_adapter` rollback, and SHA-256 preemption-safe `--resume`.

---

## How It Works

```mermaid
flowchart LR
    D["Dataset + Opt. Ref DB<br/>(CSV / JSON / JSONL / PDF)"] --> L["Grouped 3-Way Split<br/>(train / val / locked test)"]
    L --> S["Student Ladder<br/>(0.5B -> 72B)"]
    S --> T["Loop 0: QLoRA SFT (packing=False)<br/>Loop 1..2: Inquisitor + DPO on val"]
    T --> G["GGUF Export<br/>(Q8_0 / Q4_K_M + Modelfile)"]
    G --> V["Two-Gate Eval on val<br/>(Gate 1 + Zero-Circ. Gate 2)"]
    V -->|"SLA Met"| F["Single-Shot Eval on<br/>Locked test + Report"]
    V -->|"Escalate / Plateau"| S
```

- **Pure Learned-Weights Distillation:** Verified reference tables (`reference_knowledge_path`) are injected **only** into the teacher, Inquisitor, and judge during training/verification. Deployed students run pure learned weights with zero runtime lookup.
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
