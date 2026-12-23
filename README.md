<div align="center">

# MinFit-LLM

**Distill grounded teacher knowledge into the smallest, fastest open-weight LLM that clears your SLA.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB.svg)](pyproject.toml)
[![CI](https://github.com/hrak109/minfit-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/hrak109/minfit-llm/actions/workflows/ci.yml)
[![CLI](https://img.shields.io/badge/CLI-minfit-2ea44f.svg)](#quickstart)

</div>

---

Give `minfit-llm` a dataset, optional verified reference tables, and hard SLA targets (`min_accuracy_pct`, `min_tokens_per_sec`, `max_params_b`). It automatically searches your candidate model ladder (`0.5B–72B`), runs **4-bit QLoRA SFT (`packing=False`) + configurable Inquisitor-Generator SFT-anchored DPO refinement loops** (with strict rollback keeping the best checkpoint whenever a loop ties or regresses), exports quantized **GGUF + Ollama `Modelfile`** artifacts, and verifies the final winner **once** on a locked, leakage-audited test split.

*(Inspired by Wong et al.'s [Generative Synthesis](https://arxiv.org/abs/1809.05904) framework — iterative generator–inquisitor synthesis under operational constraints.)*

> **Experimental Setup:** All headline numbers come from our locked-test, greedy (`temperature=0.0`) suite using **`gemma4:31b`** as the teacher, **`qwen3.8:27b`** as an independent cross-family judge (paired with a configurable Python numeric verifier, set to `±20%` via `validation.numeric_tolerance_pct`), and students spanning `1.2B–4.5B` effective parameters (`Llama-3.2 1B`, `Qwen-2.5 1.5B`, `Gemma-4 E2B` `[2.3B eff. / 5.15B total]`, `Gemma-4 E4B` `[4.5B eff. / 8.0B total]`). **Closed-book** means pure learned weights with no runtime lookup or reference DB. `minfit-llm` itself is model-agnostic.

---

## Headline Results at a Glance

| Finding | Result *(Locked Unseen Test, Greedy `temp=0.0`)* |
| :--- | :--- |
| **Within 3.5 pts of `31B (Open-Book)`** | Closed-book `Gemma-4 E4B-L0 Q8_0` (`7.46 GiB`) hits **`88.5%`** vs. `31B (Open-Book)` **`92.0%`** (`Δ = -3.5%`, 95% CI `[-8.5%, +1.5%]`, no statistically significant gap, **`p = 0.210`**) using **`-64.7%` prompt tokens** (`419 → 148 tok`). |
| **Exceeds `31B (Closed-Book)` Teacher** | `E4B-L0 Q8_0` hits **`88.5%`** vs. `31B (Closed-Book)` **`85.5%`** (`Δ = +3.0%`, `p = 0.377`) with **`2.8×` higher `In-KB` numeric recall** (`70.8%` vs. `25.0%`); `E2B` (`3.19 GiB`, `2.3B eff.`) beats `Base-E4B (Open-Book)` by **`+13.5 pts`** (`p = 0.0032`). |
| **Domain-Calibrated `imatrix` Recovery** | At **identical `4.97 GiB` disk size** (`4.966` vs. `4.965 GiB`), calibrating `Q4_K_M` with 48 nutrition/workout chunks (`llama-imatrix`) recovers **`+7.0 pts`** over naive `Q4_K_M` (**`77.5% → 84.5%`**, exact McNemar **`p = 0.0094`**, `119.3 tok/s`) — statistically indistinguishable from `31B (Closed-Book)` (`p = 0.868`) and `Q8_0` (`p = 0.383`). |
| **Public Tool Calling (`glaive-v2`, 12 tools)** | `0.92 GiB` closed-book `Qwen-2.5 1.5B` hits **`85.1%–86.2%`** (`73 tok`, **`-92.0%`** input tokens) — matching 18× larger `Teacher-27B (Open-Book)` (`83.0%`, `934 tok`, `1,656 ms` P95) and same-size `Base-Qwen1.5B (Open-Book)` (`83.0%`). |
| **Clean SFT (`L0`) vs. DPO (`L1/L2`)** | On dense, clean SFT data (`v2.4`), `L0` already reached the model ceiling (`Q8_0`: **`88.5%`** vs. `L2` `87.0%`, `p = 0.375`), so strict rollback retains `L0` whenever DPO ties or regresses. On sparser/noisier data (our 25-tool pilot), Inquisitor-DPO lifted `L0 → L1` by **`+10.2 pts`** (`48.2% → 58.4%`, `p < 1e-6`). |
| **Gemma-4 PLE 3-Bit Cliff** | `Q4_0` (`4.83 GiB`, `82.5%`) → `Q3_K_M` (`4.52 GiB`, `49.0%`) saves **only `-6.4%` (`0.31 GiB`)** (vs. theoretical `25%` 4→3-bit drop, due to unquantized PLE/head tensors) yet collapses **`-33.5 pts`** (**`p < 1e-6`**; `-38.0 pts` vs. `Q8_0`) with `4.2%` `In-KB` recall, `0.0%` multilingual, and a runner crash. |
| **Consumer Edge GPU (`GTX 1060 6 GB`)** | `E4B Q4_K_M` (`4.97 GiB` file; PLE tables in host RAM, **`2.96 GB` active layers at `100%` GPU offload**) hits **`27.6 tok/s`** and **`2.34×` faster mean TTFT** (`2.90×` P95) via compact prompts. `31B` teacher OOMs on `6 GB`. |

---

## Track 1 — Reproducible Open-Source Benchmarks *(1-Command Repro, Zero LLM Judge)*

Public, Apache-2.0, **100% deterministic** benchmarks anyone can reproduce:

- **Function Calling ([`examples/tool_calling_benchmark/`](examples/tool_calling_benchmark/)):** `glaiveai/glaive-function-calling-v2` with canonical single-schema filtering, synonym tool-name deduplication, greedy-leader cluster-first balanced quotas (**12 mutually exclusive tools**, `467` train / `47` val / **`94` locked test**, `0` leakage), and catalog-enforced Inquisitor validation.
- **Math Reasoning ([`examples/gsm8k_benchmark/`](examples/gsm8k_benchmark/)):** `openai/gsm8k` 3-way split (`train` / `val=200` / `test=250`) with exact numeric grading (`#### <num>`). *(Untuned baselines verified at `40.0%` `Llama-3.2 1B` / `39.2%` `Qwen-2.5 1.5B`; full distillation script included.)*

| Model (`glaive-v2`, Locked Test `N=94`, `L4 24 GB`, Greedy) | Regime | Avg Input Tok | Exact Match % (95% CI) | Speed / P95 |
| :--- | :--- | :---: | :---: | :---: |
| **`Teacher-27B`** (`qwen3.8:27b`) | Open-Book | `934.3` | `82.98%` `[74.47–90.43%]` | `44.9 tok/s` / `1,656 ms` |
| **`Base-Qwen1.5B`** | Open-Book | `917.3` | `82.98%` `[75.53–90.43%]` | `178.0 tok/s` / `207 ms` |
| **`Base-Qwen1.5B`** | Closed-Book | `73.3` | `5.32%` `[1.06–10.64%]` | `180.9 tok/s` / `195 ms` |
| **`Base-Llama1B`** | Open-Book / Closed-Book | `926.5 / 83.5` | `0.00% / 7.45%` | `155–161 tok/s` |
| **`Distilled Qwen-1.5B` (`with_ref`, `0.92 GiB`)** | **Closed-Book** | **`73.3 (-92.0%)`** | **`85.11%`** `[77.66–91.49%]` | `128.1 tok/s` / `242 ms` |
| **`Distilled Qwen-1.5B` (`no_inquisitor`, `0.92 GiB`)** | **Closed-Book** | **`73.3 (-92.0%)`** | **`86.17%`** `[78.72–92.55%]` | `128.3 tok/s` / `231 ms` |
| **`Distilled Qwen-1.5B` (`without_ref`, `0.92 GiB`)** | Closed-Book | `73.3 (-92.0%)` | `82.98%` `[75.53–90.43%]` | `127.4 tok/s` / `242 ms` |

*Upper-bound Oracle reference (handed only the single gold tool schema per query): `Base-Qwen1.5B` = `89.36%` (`230.8 tok`, `183 ms` P95), `Base-Llama1B` = `43.62%` (`241.0 tok`, `1,043 ms` P95). `with_ref` vs. `Base-Qwen1.5B (Closed-Book)`: **`+79.79 pts` (`+75/-0`, `p = 1.29e-17`)**; vs. `Teacher-27B (Open-Book)`: **`+2.13 pts` (`p = 0.7266`)**.*

```bash
python examples/tool_calling_benchmark/prepare_tool_calling.py --out-dir data/tool_calling --top-k 12
minfit run examples/tool_calling_benchmark/experiment_with_ref.yaml --resume
```

![Track 1 Public glaive-v2 Benchmark and Val vs Locked-Test Overfitting Audit](docs/figures/fig2_inquisitor_ablation.png)

---

## Track 2 — Proprietary Production Benchmark *(Masked Bilingual 10-Role Edge Assistant)*

> **Privacy & Scope:** Evaluates a proprietary in-production bilingual assistant dataset with sensitive user strings and product details masked: **10 distinct roles** (7 single-line JSON + 3 prose/language-tutor roles), **English + Korean**, **7 tones**, single-turn + clean multi-turn + adversarial history-poisoning turns.
> **Clean Split & Judge Separation (`v2.4`):** `3,231` train / `120` val (`6 EN + 6 KO` per role) / **`200` locked unseen test** (`10 EN + 10 KO` per role, **`exact=0, fuzzy=0` stripped-timestamp overlap**). `gemma4:31b` teacher → `gemma4-e2b`/`e4b` students → model-blind **`qwen3.8:27b`** judge (`--no-reference-answer`, zero teacher-circularity) + deterministic Python `±20%` `In-KB` verifier (`97.0%–99.0%` inter-run agreement, **`κ = 0.908–0.972`**). All baseline, student, and quant runs executed on a single **`A100 40 GB`** (`temp=0.0`).

### Headline Comparison *(Unseen Locked Test `N=200`, Blind `qwen3.8:27b`, Closed-Book Students)*

| Model *(Eff. / Total Params)* | Size (`GiB`) | Prompt Tok | Gate-1 % | **Gate-2 % (95% CI)** | EN / KO | In-KB (`n=24`) | Out-of-KB (`n=16`) | Behavioral (`n=160`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`31B` Teacher — Open-Book** | `~19 GiB` | `419` | `98.0%` | **`92.00%`** `[88.0–95.5%]` | `93%` / `91%` | **`83.3%`** | `100.0%` | `92.5%` |
| **`31B` Teacher — Closed-Book** | `~19 GiB` | `401` | `99.5%` | **`85.50%`** `[80.0–90.0%]` | `88%` / `83%` | `25.0%` | `100.0%` | `93.1%` |
| **`Base-E4B` — Open-Book** | `6.13 GiB` | `415` | `83.5%` | `64.00%` `[57.5–71.0%]` | `62%` / `66%` | `75.0%` | `81.3%` | `60.6%` |
| **`Base-E4B` — Closed-Book** | `6.13 GiB` | `397` | `83.5%` | `56.00%` `[49.0–63.0%]` | `52%` / `60%` | `12.5%` | `87.5%` | `59.4%` |
| **`Base-E2B` — Open-Book / Closed-Book** | `Q4_K_M` | `415 / 397` | `71.5% / 70.5%` | `49.5% / 45.0%` | `46/39%` | `41.7% / 0.0%` | `50.0% / 50.0%` | `50.6% / 51.3%` |
| **`Distilled E2B` `Q4_K_M` (`L0`)** | `3.19 GiB` | **`148 (-64.7%)`** | `97.5%` | **`77.50%`** `[71.0–83.5%]` | `79%` / `76%` | `62.5%` | `87.5%` | `78.8%` |
| **`Distilled E4B` `Q4_K_M` (`L0` / `L2`)** | `4.97 GiB` | **`148 (-64.7%)`** | **`99.0%`** / `99.0%` | **`81.00%`** / `77.50%` | `83/77%` | `54.2% / 41.7%` | `100% / 100%` | `83.1% / 80.6%` |
| **`Distilled E4B` `imatrix-Q4_K_M` (`L2`)** | **`4.97 GiB`** | **`148 (-64.7%)`** | **`99.0%`** | **`84.50%`** `[79.5–89.5%]` | **`84%` / `85%`** | `58.3%` | **`100.0%`** | `86.9%` |
| **`Distilled E4B` `Q5_K_M` (`L2`)** | `5.36 GiB` | **`148 (-64.7%)`** | `98.5%` | **`85.50%`** `[80.0–90.0%]` | `85%` / `86%` | `66.7%` | **`100.0%`** | `86.9%` |
| **`Distilled E4B` `Q8_0` (`L2`)** | `7.45 GiB` | **`148 (-64.7%)`** | `99.0%` | **`87.00%`** `[82.0–91.5%]` | `87%` / `87%` | `66.7%` | `93.8%` | `89.4%` |
| **`Distilled E4B` `Q8_0` (`L0`)** | **`7.46 GiB`** | **`148 (-64.7%)`** | **`99.5%`** | **`88.50%`** `[83.5–92.5%]` | **`88%` / `89%`** | **`70.8%`** | `93.8%` | **`90.6%`** |

*Base Ollama weights include multimodal encoders; distilled exports are text-only GGUF.*

![Pure Learned-Weights Distillation vs 2x2 Open/Closed Baselines on Track 2](docs/figures/fig1_pareto_frontier.png)

### Stage 5: 6-Quantization + `imatrix` Sweep & Selective Forgetting (`A100 40 GB`)

Quantizing the **exact same distilled `E4B L2` weights** confirms low-bit quantization erases **dense parametric facts long before behavioral/formatting skills**, that **48-chunk domain `llama-imatrix` recovers `+7.0 pts` (`p = 0.0094`) at identical `4.97 GiB` disk size**, and that `Q3_K_M` collapses on Gemma-4's PLE architecture:

| Quantization | Size (`GiB`, vs. `Q8_0`) | Speed (`A100`) | Gate-1 | **Gate-2 (95% CI)** | Behavioral (`n=160`) | `cal_tracker` (`n=20`) | In-KB Numeric (`n=24`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E4B-L0 Q8_0`** *(SFT ceiling)* | `7.456 GiB` (`—`) | `105.1 tok/s` | **`99.5%`** | **`88.50%`** `[83.5–92.5%]` | **`90.6%`** | **`90.0%`** | **`70.8%`** |
| **`Q8_0` (`L2`)** | `7.454 GiB` (`—`) | `104.5 tok/s` | `99.0%` | **`87.00%`** `[82.0–91.5%]` | `89.4%` | `90.0%` | `66.7%` |
| **`Q5_K_M` (`L2`)** | `5.359 GiB` (`-28.1%`) | `115.5 tok/s` | `98.5%` | **`85.50%`** `[80.0–90.0%]` | `86.9%` | `90.0%` | `66.7%` |
| **`imatrix-Q4_K_M` (`L2`)** | **`4.966 GiB` (`-33.4%`)** | **`119.3 tok/s`** | **`99.0%`** | **`84.50%`** `[79.5–89.5%]` | **`86.9%`** | **`85.0%`** | **`58.3%`** |
| **`Q4_0` (`L2`)** | `4.830 GiB` (`-35.2%`) | `128.8 tok/s` | `99.0%` | `82.50%` `[77.0–87.5%]` | `81.9%` | `85.0%` | `75.0%` |
| **`Q4_K_M` (`L2`, naive)** | `4.965 GiB` (`-33.4%`) | `120.6 tok/s` | `99.0%` | `77.50%` `[71.5–83.0%]` | `80.6%` | `70.0%` | `41.7%` |
| **`Q3_K_M` (`L2`)**\* | `4.521 GiB` (`-39.4%`) | `124.2 tok/s` | `82.5%` | **`49.00%`** `[42.0–56.0%]` | `55.6%` | `5.0%` | `4.2%` |

*\*`Q3_K_M` also hit 1 Ollama runner error during the 200-row sweep. All disk sizes are normalized to binary `GiB` (`bytes / 1024³`). All 6 `L2` quants derive from the exact same `L2` weights — `imatrix-Q4_K_M` (`4.966 GiB`) and naive `Q4_K_M` (`4.965 GiB`) match to within `1 MB`.*

![6-Quantization + imatrix Pareto Frontier and Selective Forgetting](docs/figures/fig3_quant_cliff_and_router.png)

### Consumer Edge GPU (`GTX 1060 6 GB`) & All-10-Role Breakdown

On a 6 GB consumer GPU (where the `31B` teacher OOMs), compact prompts cut input tokens by **`70.3%`** (`478.2 → 142.1`), delivering **`2.34×` faster mean TTFT** (`2.90×` P95: `936.7 → 323.0 ms`). Gemma-4's `4.965 GiB` text-only `Q4_K_M` file keeps Per-Layer Embedding (PLE) tables in host RAM while running **`100%` of active transformer layers (`2.96 GB` `/api/ps`, `4,969 MiB` peak `nvidia-smi`)** on GPU at **`27.6 tok/s`** decode P50 *(profiled on an identical-architecture `4.965 GiB` `E4B Q4_K_M` checkpoint)*. Across all 10 `v2.4` roles individually, `E4B-L0 Q8_0` scores **`90–100%` on 7 of 10 roles** (`100%` `assistant`/`notes`, `95%` `romantic`/`secrets`/`travel`/`christian`, `90%` `cal_tracker`).

![Consumer Edge GPU Profiling on GTX 1060 6 GB and v2.4 10-Role Accuracy Heatmap](docs/figures/fig4_edge_gtx1060.png)

**→ Complete tables (all 10 roles, EN/KO matrix, all 7 tones, exact McNemar + Holm-Bonferroni, deterministic verifier vs. LLM-judge audit, and historical v1 self-audit appendix): [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**

---

## Methodological Rigor

Every clean run above enforces five safeguards verified by automated unit tests (`pytest -q`):

1. **Zero-Overlap 3-Way Locked Splits:** `LeakageGuard` strips leading timestamps, ISO dates, and request IDs before exact + Jaccard matching; near-duplicate variants stay grouped in the same split; `val` drives Inquisitor probes, rollback, and selection; **`test` is evaluated once**.
2. **Explicit `packing=False` SFT & TRL 5.x RPO/SFT Anchor:** Eliminates silent final-turn loss masking across packed conversations and uses `loss_type=["sigmoid", "sft"]` + `loss_weights=[1.0, rpo_alpha]` so SFT regularization is never dropped under Unsloth/TRL 5.x.
3. **Strict Cross-Family Zero-Circularity Judging:** Track 2 uses `gemma4:31b` teacher → `gemma4` students → model-blind `qwen3.8:27b` judge (`--no-reference-answer`) plus the generic `TaskSpec.verify_numeric_facts()` Python arithmetic hook. Raw judge verdicts remain unmodified, with any judge overrides transparently audited in `docs/BENCHMARKS.md`.
4. **Greedy Determinism:** `eval_temperature: 0.0` + fixed `seed` across every baseline, student, and quantization sweep, with timed single-user inference isolated at `workers=1` (parallelism restricted to stateless `judge_workers`).
5. **Capped Budget & Rollback Hygiene:** Max 2 Inquisitor-Generator DPO loops (`patience=1`), isolated training/export subprocesses, automatic Ollama VRAM eviction, `best_adapter` rollback, and SHA-256 preemption-safe `--resume`.

---

## How It Works

```mermaid
flowchart LR
    D["Dataset + Opt. Ref DB<br/>(CSV / JSON / JSONL / PDF)"] --> L["Grouped 3-Way Split<br/>(train / val / locked test)"]
    L --> S["Student Ladder<br/>(0.5B -> 72B)"]
    S --> T["Loop 0: QLoRA SFT (packing=False)<br/>Loop 1..2: Inquisitor + DPO on val"]
    T --> G["GGUF Export<br/>(Q8_0 / imatrix-Q4_K_M + Modelfile)"]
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
