<div align="center">

# MinFit-LLM

**Distill grounded teacher knowledge into the smallest, fastest open-weight LLM that clears your SLA.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB.svg)](pyproject.toml)
[![CI](https://github.com/hrak109/minfit-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/hrak109/minfit-llm/actions/workflows/ci.yml)
[![CLI](https://img.shields.io/badge/CLI-minfit-2ea44f.svg)](#quickstart)

</div>

---

Give `minfit-llm` a dataset, optional verified reference tables, and hard SLA targets (`min_accuracy_pct`, `min_tokens_per_sec`, `max_params_b`). It automatically searches your candidate model ladder (`0.5B–72B`), runs **4-bit QLoRA SFT + Inquisitor DPO** with rollback protection, exports quantized **GGUF + Ollama `Modelfile`** artifacts, and verifies every checkpoint on a leakage-audited held-out split.

*(Inspired by Wong et al.'s [Generative Synthesis](https://arxiv.org/abs/1809.05904) framework — iterative generator–inquisitor synthesis under operational constraints.)*

## Key Empirical Findings

Every headline claim below is verified under a **blind cross-family judge (`Qwen-3.8 27B`)**, **judge-free deterministic checks**, or a **public Apache-2.0 benchmark**:

- **Self-judge blindness & the Parametric Memorization Boundary (`N=225`):** Under a blind cross-family judge (`Qwen-3.8 27B`), `gemma4:31b` self-grading had inflated Zero-RAG `Gemma-4 E4B` (`90.2%` vs. `63.1%`, `κ = 0.245`). Role slicing reveals *why*: Zero-RAG `2.3B–4.5B` students **match the `31B` teacher on behavioral, persona, and schema tasks (`93.8%–96.9%` vs. `95.8%`, `N=96`; base `4.5B` = `59.4%`)**, yet collapse on dense numeric lookup tables (`27.2%–31.1%` vs. `91.3%`, `N=103`).
- **Hybrid Context Distillation (`0 ms` local lookup) closes the gap at `4.5B` (`EN N=112`):** Decoupling dense numeric tables from model weights into a deterministic local dict lookup drives `Gemma-4 E4B` (`4.97 GB`, `61.5 tok/s`) from **`20.5%` Base → `75.0%` SFT → `83.0%` L1 (`p = 0.035`) → `89.3%` L2 (`+14.3 pts` DPO+Inq lift, `p = 0.0004`, `99.1%` Gate-1)**. Judge-free USDA table fidelity jumps **6× in exact match (`6.5% → 38.7%`, `N=31`)**, cutting median calorie error from `11.6%` (Base) / `6.7%` (Zero-RAG) to **`3.7%`**.
- **Inquisitor + Adaptive DPO works across 3 independent runs:**
  - *Controlled `2.3B` ablation (`EN N=112`):* Shared SFT `66.1%` → Arm B DPO+Inquisitor **`76.8%` (`+10.7 pts`, `p = 0.0118`)** vs. Arm A plain mined DPO `70.5%` (`+4.5 pts`, `p = 0.332`, n.s.).
  - *Hybrid `4.5B` (`EN N=112`):* SFT `75.0%` → **`89.3%` (`+14.3 pts`, `p = 0.0004`)**.
  - *Public Apache-2.0 [`glaive-function-calling-v2`](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2) (`qwen2.5-1.5b`, `N=500`, 100% deterministic JSON, `-80.5%` system tokens `184.7 → 36.0`):* Base `2.4%` → SFT `48.2%` → **`58.4%` (`+10.2 pts`, `p < 1e-6`)**; grounding the Inquisitor with `tool_catalog.json` boosts hard-pair yield (`79.5%` vs. `46.2%`) and prevents Loop 2 collapse (`57.2%` vs. `52.2%`, `p = 0.0044`).
- **4-Quantization Cliff (`Q8_0` / `Q4_K_M` / `Q4_0` / `Q3_K_M`, `EN N=112`):** `Q4_K_M` cuts size **`-33.4%`** (`7.46 → 4.97 GB`) and speeds decode **`1.46×`** (`42.3 → 61.8 tok/s`) with minimal Gate-2 loss (`88.4% → 86.6%`). Dropping to uniform **`Q4_0`** silently loses **`-8.9 pts` Gate-2** despite healthy `96.4%` Gate-1; **`Q3_K_M`** collapses **`-46.4 pts`** (`40.2%`) and **worsens P95 latency** (`6.4 s → 8.4 s`).
- **Consumer Edge & Router Simplicity:** `Q4_K_M` `Gemma-4 E4B` runs `100%` offloaded on a **6 GB GTX 1060** (`2.96 GB` active VRAM, `28.3 tok/s`, **`2.35×` mean / `2.90×` P95 TTFT speedup**, cross-family Gate-2 `64.0%` vs. L40S `63.1%`, `p = 0.774`). Under cross-family labels, a **`0.5 MB` Meta+TF-IDF LR router (`0.93 ms` P95, AUC `0.628`) beats `129.5 MB` INT8 DistilBERT (`11.31 ms` P95, AUC `0.587`)** — and `0 MB` Pure Gate-1 fallback remains Pareto-optimal for high-accuracy students.

![Blind Cross-Family Judge and Parametric Memorization Boundary](docs/figures/fig1_pareto_frontier.png)

![Controlled Inquisitor Ablation and Public glaive-v2 Benchmark](docs/figures/fig2_inquisitor_ablation.png)

![4-Quantization Pareto Cliff and Metadata Router Ablation](docs/figures/fig3_quant_cliff_and_router.png)

**→ Complete tables, exact McNemar & paired bootstrap CIs, judge-free fidelity, GTX 1060 profiling (`fig4`), and threats to validity: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**

---

## How It Works

```mermaid
flowchart LR
    D["Dataset + Opt. Ref DB<br/>(CSV / JSON / JSONL / PDF)"] --> L["Leakage Audit<br/>(0% Exact & Fuzzy)"]
    L --> S["Student Ladder<br/>(0.5B -> 72B)"]
    S --> T["Loop 0: QLoRA SFT<br/>Loop 1..N: Inquisitor + DPO"]
    T --> G["GGUF Export<br/>(Q4_K_M + Modelfile)"]
    G --> V["Two-Gate Eval<br/>(Gate 1 + Opt. Gate 2)"]
    V -->|"SLA Met"| R["LEADERBOARD.md + REPORT.md<br/>+ Opt. ONNX INT8 Router"]
    V -->|"Escalate / Plateau"| S
```

- **Two Distillation Modes:**
  - *Zero-RAG Distillation:* Verified tables (`reference_knowledge_path`) are injected *only* into the teacher, Inquisitor, and judge — ideal for behavioral, persona, and schema compliance with minimal tokens.
  - *Hybrid Context Distillation:* Pair compact student prompts with a `0 ms` deterministic local lookup for dense numeric tables, eliminating memorization errors while keeping input tokens ~65–75% smaller than full teacher prompts.
- **Adaptive DPO & GPU Hygiene:** Isolated training/export subprocesses, automatic Ollama eviction, **final-turn-only loss masking**, adaptive `dpo_min_steps` scheduling with TRL-version-safe RPO/NLL regularization, **`best_adapter` rollback** on regression, optional `eval_zero_shot_base` (Loop `-1`), and SHA-256 preemption-safe `--resume`.
- **Two-Gate Verification & Reporting:** Deterministic Gate-1 checks (JSON schema, repetition, garbled text, echo, length bounds, or custom Python `TaskSpec`) paired with an optional Gate-2 judge, emitting Bootstrap 95% CIs, exact McNemar `p`-values, paired bootstrap Δ CIs, and failure logs.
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

*Teacher inference supports Ollama, vLLM, or any OpenAI-compatible API; student fine-tuning automatically maps tags to trainable HuggingFace repos via `models/registry.py`.*
</details>

---

## Quickstart

**Try the 2-second zero-GPU demo** (exercises the real sizing loop, leakage audit, custom `TaskSpec`, Inquisitor DPO, and report generator):

```bash
python examples/receipt_extractor/run_demo.py
minfit inspect runs/demo-receipt-extractor --status all
```

Launch the **9-step SSH-friendly Terminal Console** (remembers choices, auto-detects VRAM, badges best-fit models):

```bash
minfit ui
```

Or run the direct CLI:

```bash
minfit setup-ollama --pull gemma4:31b          # (Optional, Linux/HPC) rootless Ollama + pull
export HF_TOKEN="hf_..."                          # (Optional) for gated base models
minfit init --out experiment.yaml              # interactive config builder
minfit doctor experiment.yaml                  # preflight config, GPU & endpoint health check
minfit run experiment.yaml --resume            # adaptive sizing loop (safe to preempt/resume)
minfit inspect runs/<name> --status fail       # browse pass/fail eval outputs
```

**Public benchmarks included:** [`examples/tool_calling_benchmark/`](examples/tool_calling_benchmark/) (Apache-2.0 `glaive-function-calling-v2`, 100% deterministic) and [`examples/gsm8k_benchmark/`](examples/gsm8k_benchmark/).

---

## Configuration & Extensibility

<details>
<summary><b>Dataset formats & teacher-only reference DB (<code>experiment.yaml</code>)</b></summary>

Supports `direct_dataset` (OpenAI chat `.jsonl` or `autogen-datasets` folder) and `prompt_answer_pairs` (`.jsonl`, `.json`, `.csv`).

```yaml
data:
  mode: direct_dataset
  train_path: outputs/my-dataset                  # file or autogen-datasets folder
  reference_knowledge_path: data/lookup.json      # injected into teacher, Inquisitor & judge
  reference_knowledge_note: "Anchor numeric values to the verified table."
  eval_split_ratio: 0.15
```
</details>

<details>
<summary><b>Two-Gate checks & custom Python <code>TaskSpec</code> plugin</b></summary>

Default Gate-1 guards (all toggleable): `check_repetition`, `check_special_tokens`, `check_garbled`, `check_prompt_echo`, `check_balanced_fences`, `auto_json`, `max_length_ratio: 6.0`, plus optional `require_json`, `json_required_keys`, `required_patterns`, `forbidden_patterns`, and `semantic_judge: true`.

For domain math/SQL/code checks, subclass `TaskSpec` (see [examples/receipt_extractor/custom_validator.py](examples/receipt_extractor/custom_validator.py)) and wire `task_plugin: path/to/my_task.py:MyTask`.
</details>

<details>
<summary><b>Slurm HPC batch generation & Colab tmpdir safety</b></summary>

```bash
export OLLAMA_MODELS="/path/to/scratch/ollama_models"
export HF_HOME="/path/to/scratch/hf_cache"
export MINFIT_GGUF_TMPDIR="/tmp/minfit_gguf"   # avoids FUSE crashes when writing to Google Drive
minfit slurm-gen experiment.yaml --gpu 1 --gpu-constraint "l40s|a100|h100" --time-limit 06:00:00
sbatch run_slurm.sbatch
```
</details>

<details>
<summary><b>Optional ONNX INT8 complexity router & report artifacts</b></summary>

Set `router.enabled: true` (`encoder: distilbert-base-multilingual-cased`, `max_length: 64`, `max_probes: 600`) to export `router_int8.onnx` + temperature-scaled `calibration.json` for hybrid edge+cloud serving.

Every run writes under `runs/<name>/`: `LEADERBOARD.md`, `REPORT.md` (with `0.0%` leakage certificate), `run_summary.json`, `eval_outputs.jsonl`, and `models/<key>/loop_<k>/gguf/` (`*.gguf` + `Modelfile`).
</details>

---

## Known Limitations & Roadmap

1. **Judge prompt alignment across protocols:** The standalone blind cross-family judge (`Exp 1`) used a stricter system prompt than the in-loop judge (`validators.py`, used in `Exp 3` and `Hybrid 4.5B`). Each protocol is reported strictly in its own controlled table in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md), alongside judge-free deterministic checks (`USDA exact match` and `glaive-v2`). Unifying both judge prompts and running greedy `temp=0.0` eval are top roadmap items.
2. **Zero-schema tool-calling ceiling:** On public `glaive-v2`, compact zero-schema `qwen2.5-1.5b` reaches `58.4%` vs. `88.4%` prompted with full schemas (`203.6` tok) — independently confirming the Parametric Memorization Boundary. Adding a lightweight top-k schema retriever is next.
3. **Sample size & single-seed variance:** Head-to-head Arm B vs. Arm A at Loop 2 (`+6.25 pts`, `N=112`) is `p = 0.1185`; Loop 2 eval (`89.29%`) vs. fresh `Q4_K_M` sweep (`86.61%`) reflects ~3 rows of `temp=0.1` sampling variance. Multi-seed `N=300+` replications are planned.
4. **RPO/NLL regularization on newer TRL:** Colab runs logged TRL deprecating `rpo_alpha` in favor of `loss_type=["sigmoid", "sft"]` + `loss_weights` (now fixed in `qlora.py`, so future runs get real RPO regularization on top of adaptive `dpo_min_steps`).
5. **Roadmap:** Unified judge prompt + `temp=0.0` eval, Hybrid top-3 schema retrieval on `glaive-v2`, `TTFT`/`VRAM` SLA gates, and Apple Silicon `MLX` export.

---

**Reference:** A. Wong, M. J. Shafiee, B. Chwyl, F. Li, *"Fermi Nets: Generative Synthesis of Deep Neural Networks"* (2018), [arXiv:1809.05904](https://arxiv.org/abs/1809.05904).  
**License:** [Apache License 2.0](LICENSE)
