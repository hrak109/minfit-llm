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

> **Experimental Setup:** For demonstration and experiments below, we used **`gemma4:31b`** as the teacher model, **`qwen3.8:27b`** as an independent cross-family judge, and candidate student models from `1.2B–4.5B` (`Llama-3.2 1B`, `Qwen-2.5 1.5B`, `Gemma-4 E2B`, `Gemma-4 E4B`). `minfit-llm` itself is fully model-agnostic.

---

## Results at a Glance

All distilled student models below run on **65–80% fewer input tokens** than the full-prompt baselines.

| Experiment | Distilled Student *(Compact Prompt)* | Fair Full-Prompt Baseline | Result |
| :--- | :--- | :--- | :--- |
| **Behavioral & Schema Tasks** *(`N=96`, blind `Qwen-3.8 27B`)* | `Gemma-4 E2B` (`2.3B`): **`96.9%`**<br>`Gemma-4 E4B` (`4.5B`): **`93.8%`** | Base `4.5B`: `59.4%`<br>Teacher `31B`: `95.8%` | Matches `31B` teacher at **71% fewer input tokens** |
| **Hybrid Local Lookup** *(`EN N=112`, `0 ms` dict)* | `Gemma-4 E4B` (`4.5B`): **`89.3%`**<br>*(`99.1%` Gate-1, `61.5 tok/s`, `4.97 GB`)* | Base `4.5B`: `60.7%`<br>Teacher `31B`: `92.9%` | **`+28.6 pts`** vs. full-prompt base (`~65%` fewer tokens); **6×** exact table match |
| **Inquisitor + Adaptive DPO** *(`2.3B` & `4.5B`, `EN N=112`)* | `2.3B`: `66.1%` → **`76.8%`**<br>`4.5B` Hybrid: `75.0%` → **`89.3%`** | Plain mined DPO (`2.3B`): `70.5%` *(n.s.)* | **`+10.7 pts`** (`p=0.012`) & **`+14.3 pts`** (`p=0.0004`) over SFT |
| **Public Tool Calling** *([`glaive-v2`](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2), `N=500`, deterministic)* | `Qwen-2.5 1.5B`: `48.2%` → **`58.4%`**<br>*(`0.92 GB`, `131 tok/s`, **`-80.5%` sys tokens**)* | Full-schema `Llama-3.2 1B`: `27.6%`<br>Full-schema `Qwen-2.5 1.5B`: `88.4%` | **`+10.2 pts`** DPO+Inq lift (`p<1e-6`); catalog ref prevents L2 collapse |
| **Edge GPU Fit** *(6 GB `GTX 1060`)* | `Gemma-4 E4B` `Q4_K_M`: **`28.3 tok/s`**<br>*(`2.96 GB` VRAM, `100%` GPU offload)* | Teacher `31B` (`~20 GB`): **OOM** | **`2.90×` lower P95 TTFT** from compact prompts; matches L40S quality |

---

## Key Findings

1. **Distill behavior into learned weights; keep dense numeric tables in a `0 ms` lookup.** Small `2.3B–4.5B` students learn persona, tone, and JSON structure easily (`93.8%–96.9%`), but cannot memorize large lookup tables in weights alone (`27%–31%`). A lightweight deterministic lookup closes that gap (`89.3%`, median calorie error **`3.7%`** vs. `11.6%` full-prompt base).
2. **Inquisitor + Adaptive DPO consistently beats SFT alone.** Across our controlled `2.3B` ablation, Hybrid `4.5B`, and public `glaive-function-calling-v2`, adversarial probing plus adaptive step scheduling adds **`+10 to +14 pts`** over SFT, while plain mined DPO plateaus without statistical significance.
3. **`Q4_K_M` is the clear 4-bit quantization sweet spot.** It shrinks `Q8_0` by **33%** (`7.46 → 4.97 GB`) and speeds decode **1.46×** (`42.3 → 61.8 tok/s`) with minimal quality loss (`88.4% → 86.6%`). Uniform `Q4_0` silently loses **`-8.9 pts`** on semantic checks despite healthy Gate-1 scores, and `Q3_K_M` collapses to `40.2%` with worse P95 latency.
4. **Simple routing and consumer GPUs go surprisingly far.** Under blind cross-family labels, a **`0.5 MB` Meta+TF-IDF logistic regression router (`0.93 ms` P95)** beats a **`129.5 MB` INT8 DistilBERT router (`11.31 ms` P95)** across every metric — and for high-accuracy students, **`0 MB` deterministic Gate-1 fallback** (`<0.2 ms`) stays Pareto-optimal.

![Blind Cross-Family Judge and Learned-Weights Memorization Boundary](docs/figures/fig1_pareto_frontier.png)

![Controlled Inquisitor Ablation and Public glaive-v2 Benchmark](docs/figures/fig2_inquisitor_ablation.png)

![4-Quantization Pareto Cliff and Metadata Router Ablation](docs/figures/fig3_quant_cliff_and_router.png)

**→ Full tables, exact McNemar & paired bootstrap CIs, self-judge audit, GTX 1060 profiling (`fig4`), and threats to validity: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**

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
  - *Learned-Weights Distillation:* Verified tables (`reference_knowledge_path`) are injected into the teacher, Inquisitor, and judge during training/eval — ideal for behavioral, persona, and schema tasks with minimal student tokens.
  - *Hybrid Local-Lookup Distillation:* Pair compact student prompts with a `0 ms` deterministic local lookup for dense numeric tables or tool signatures, eliminating memorization errors while keeping input prompts far shorter than full teacher prompts.
- **Adaptive DPO & GPU Hygiene:** Isolated training/export subprocesses, automatic Ollama eviction, **final-turn-only loss masking**, adaptive `dpo_min_steps` scheduling with TRL-version-safe RPO/NLL regularization, **`best_adapter` rollback** on regression, and SHA-256 preemption-safe `--resume`.
- **Unified Two-Gate Verification:** Deterministic Gate-1 checks (JSON schema, repetition, garbled text, echo, length bounds, or custom Python `TaskSpec`) paired with a unified, model-blind Gate-2 judge (`eval_temperature: 0.0` greedy default), emitting Bootstrap 95% CIs, exact McNemar `p`-values, and failure logs.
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

**Public benchmarks included:** [`examples/tool_calling_benchmark/`](examples/tool_calling_benchmark/) (Apache-2.0 `glaive-function-calling-v2` — compact and hybrid top-3 retriever configs) and [`examples/gsm8k_benchmark/`](examples/gsm8k_benchmark/).

---

## Configuration & Extensibility

<details>
<summary><b>Dataset formats & reference lookup tables (<code>experiment.yaml</code>)</b></summary>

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

Default Gate-1 guards (all toggleable): `check_repetition`, `check_special_tokens`, `check_garbled`, `check_prompt_echo`, `check_balanced_fences`, `auto_json`, `max_length_ratio: 6.0`, plus optional `require_json`, `json_required_keys`, `required_patterns`, `forbidden_patterns`, `semantic_judge: true`, and `eval_temperature: 0.0`.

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

1. **Completed in source (ready for next GPU benchmark):** Unified model-blind Gate-2 judge prompt (`validators.py`), greedy deterministic `eval_temperature: 0.0`, TRL-version-safe RPO/NLL regularization (`qlora.py`), cold-start-resilient `preflight_check` (`orchestrator.py`), and a `0 ms` **top-3 schema retriever** for `glaive-function-calling-v2` (`experiment_hybrid_top3.yaml`).
2. **Sample size & single-seed runs:** Head-to-head Arm B vs. Arm A at Loop 2 (`+6.25 pts`, `N=112`) is `p = 0.1185`; multi-seed `N=300+` replications are planned.
3. **Next up:** Benchmarking `experiment_hybrid_top3.yaml`, `TTFT`/`VRAM` SLA gates, and Apple Silicon `MLX` export.

---

**Reference:** A. Wong, M. J. Shafiee, B. Chwyl, F. Li, *"Fermi Nets: Generative Synthesis of Deep Neural Networks"* (2018), [arXiv:1809.05904](https://arxiv.org/abs/1809.05904).  
**License:** [Apache License 2.0](LICENSE)
