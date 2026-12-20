<div align="center">

# MinFit-LLM

**Distill grounded teacher knowledge into the smallest, fastest open-weight LLM that clears your SLA.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB.svg)](pyproject.toml)
[![CI](https://github.com/hrak109/minfit-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/hrak109/minfit-llm/actions/workflows/ci.yml)
[![CLI](https://img.shields.io/badge/CLI-minfit-2ea44f.svg)](#quickstart)

</div>

---

Give `minfit-llm` a dataset, optional verified reference tables (injected **only** into the teacher & judge), and hard SLA targets (`min_accuracy_pct`, `min_tokens_per_sec`, `max_params_b`). It automatically searches your candidate model ladder (`0.5B–72B`), runs **4-bit QLoRA SFT + Inquisitor DPO** with rollback protection, exports quantized **GGUF + Ollama `Modelfile`** artifacts, and verifies everything on a leakage-audited held-out split.

*(Inspired by Wong et al.'s [Generative Synthesis](https://arxiv.org/abs/1809.05904) framework — iterative generator–inquisitor synthesis under operational constraints.)*

## Key Results at a Glance

- **Matches/exceeds `31B` grounded teacher on Gate-2 with `71.0%` fewer input tokens:** Compact distilled `Gemma-4 E4B` (`4.5B eff.`) achieves **`90.22%` on Gate-2** (semantic fact-checking against verified reference knowledge + persona/instruction compliance), matching/exceeding the grounded **`31B` teacher (`88.89%*`, McNemar `p = 0.766`)** while matching it on easier **Gate-1 formatting/physics (`96.44%` vs. `97.33%`)** — cutting prompt length from **`533.4` → `154.9` tokens** with **zero runtime RAG**.
- **Distillation outperforms heavy prompting on the same `4.5B` base model:** Even when un-finetuned base `Gemma-4 E4B` is given the full teacher prompt + reference DB (`515.0` tokens), our compact-prompt distilled student reaches **`96.44%` vs. `84.44%` on Gate-1** (`+12.0` pts, McNemar `p = 2.53e-05`, `N=225`; base Gate-2 `TBD`).
- **Fits `100%` on a 6 GB consumer GPU (`GTX 1060`):** `4.97 GB` `Q4_K_M` (`2.96 GB` active VRAM, `28.3 tok/s`, **`99.11%` Gate-1 agreement** vs. datacenter L40S); prompt compression alone delivers **`2.35×` mean / `2.90×` P95 TTFT speedup** (`241 ms` vs. `567 ms`), alongside `1.80×` higher L40S throughput (`64.0` vs. `35.6 tok/s`) from downsizing `31B → 4.5B`.
- **Zero-cost Gate-1 fallback hits `93.78%` hybrid accuracy at `96.4%` local offload:** Escalating only deterministic Gate-1 failures (`0 MB`, `<0.2 ms`) beats both standalone models (`+3.56` pts vs. distilled `E4B`, `+4.89` pts vs. `31B`) and a `129.5 MB` pre-inference DistilBERT router (`92.44%` Realistic `31B` E2E).

## Empirical Highlights

Evaluated on a leakage-audited **`225`-prompt** bilingual benchmark (`1,266` train / `225` frozen eval, `0.0%` exact & fuzzy overlap, `Q4_K_M`, SLA: `>= 90.0%`, `>= 30.0 tok/s`). Gate-2 checks semantic factuality and persona/rule compliance conditional on passing Gate-1, so it equals the strict end-to-end Pass Rate:

| Model | Params *(eff. / tot.)* | Avg Input Tok | Gate-1 % | Gate-2 % (95% CI) | Speed | P95 | Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Gemma-4 31B`** *(Grounded Teacher)* | 31B | 533.4 | `97.33%` | `88.89%*` `[84.9–92.9%]` | `35.6 tok/s` | `11.99 s` | `~20 GB` |
| **`Gemma-4 E4B`** *(Base, Prompted)* | 4.5B / 7.5B | 515.0 | `84.44%` | `TBD` *(≤84.44%)* | `20.7 tok/s`† | `22.74 s`† | `6.13 GB` |
| **`Gemma-4 E4B`** *(Distilled Student)* | **4.5B / 7.5B** | **154.9 (-71%)** | **`96.44%`** | **`90.22%`** `[86.2–94.2%]` | **`64.0 tok/s`** | **`6.76 s`** | **`4.97 GB`** |
| **`Gemma-4 E2B`** *(Distilled Student)* | 2.3B / 5.1B | 154.9 (-71%) | `92.00%` | `84.44%` `[79.6–88.9%]` | `87.7 tok/s` | `4.78 s` | `3.19 GB` |
| **`Llama-3.2 1B`** *(Distilled Student)* | 1.2B | 154.9 (-71%) | `69.78%` | `42.67%` `[36.4–48.9%]` | `242.1 tok/s` | `1.86 s` | `0.75 GB` |

*(*`31B` Gate-2 included verbose teacher-prompt rules not enforced symmetrically on students — see [Limitations](#known-limitations--roadmap). †Measured on GTX 1060 6 GB. Base `E4B` Gate-2 is `TBD` pending grading; compact-prompt zero-shot runs are omitted as unfair comparisons.)*

![Fair Pareto Frontier and Gate-1 vs. Gate-2 Semantic Gap](docs/figures/fig1_pareto_frontier.png)

![Consumer Edge GPU Profiling on GTX 1060 6 GB](docs/figures/fig4_edge_gtx1060.png)

**→ Full statistical tests, DPO rollback trajectory, failure taxonomy, out-of-sample ONNX router vs. heuristic audit, and quantization study: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**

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

- **Zero-RAG Context Distillation:** Verified domain files (`reference_knowledge_path`) are injected *only* into the teacher, Inquisitor, and judge — students internalize accuracy with zero runtime retrieval latency.
- **Reliability & GPU Hygiene:** Training, DPO, and GGUF merging run in isolated subprocesses with automatic Ollama eviction, **final-turn-only loss masking**, **`best_adapter` rollback** on DPO regression, and SHA-256 preemption-safe `--resume`.
- **Two-Gate Verification & Reporting:** Deterministic Gate-1 checks (JSON schema, repetition, garbled text, echo, length bounds, or custom Python `TaskSpec`) paired with an optional Gate-2 judge, exporting Bootstrap 95% CIs, McNemar's `p`-values, and qualitative failure logs.
- **Clean Repo Split:** Create or augment synthetic datasets in companion repo [`autogen-datasets`](https://github.com/hrak109/autogen-datasets); `minfit-llm` auto-detects its output folders (`dataset_manifest.json`).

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
| **Consumer GPU (8–16 GB)** | Cloud API or 7B–14B local teacher; right-size **0.5B–4B** students (`minfit run`). |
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

---

## Configuration & Extensibility

<details>
<summary><b>Dataset formats & teacher-only reference DB (<code>experiment.yaml</code>)</b></summary>

Supports `direct_dataset` (OpenAI chat `.jsonl` or `autogen-datasets` folder) and `prompt_answer_pairs` (`.jsonl`, `.json`, `.csv`).

```yaml
data:
  mode: direct_dataset
  train_path: outputs/my-dataset                  # file or autogen-datasets folder
  reference_knowledge_path: data/lookup.json      # injected ONLY into teacher & judge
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
<summary><b>Slurm HPC batch generation (<code>minfit slurm-gen</code>)</b></summary>

```bash
export OLLAMA_MODELS="/path/to/scratch/ollama_models"
export HF_HOME="/path/to/scratch/hf_cache"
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

1. **Judge prompt asymmetry:** `Gemma-4 31B` (Full+Ref) was penalized on verbose teacher-prompt rules not equally enforced on compact students; a unified, prompt-agnostic rubric is needed for strict apples-to-apples ranking ([details](docs/BENCHMARKS.md#8-methodological-audit--threats-to-validity)).
2. **Self-judge bias:** `gemma4:31b` acted as both teacher and Gate-2 judge; cross-family judging is on the roadmap.
3. **Router & Inquisitor diagnostics *(fixed in source)*:** Metadata-free routing in the archived run collapsed to language gating (within-lang AUC `0.574` EN / `0.571` KO), and `5/10` (`E4B`) Inquisitor probes mismatched prompt language vs. system header. Both are now **fixed in code with regression tests** (system-header/turn conditioning + `pos_weight` balancing + hard language/keyword affinity); re-benchmarking awaits the next GPU run.
4. **DPO statistical power:** The final `E4B` DPO gain (`+1.33%`) is directional (`p = 0.549` on `N=225`).
5. **Roadmap:** Re-grade saved outputs with a unified cross-family judge, add public benchmarks (BFCL/Spider/GSM8K) + 4-way ablations, add TTFT/VRAM SLA targets, and add Apple Silicon `MLX` support.

---

**Reference:** A. Wong, M. J. Shafiee, B. Chwyl, F. Li, *"Fermi Nets: Generative Synthesis of Deep Neural Networks"* (2018), [arXiv:1809.05904](https://arxiv.org/abs/1809.05904).  
**License:** [Apache License 2.0](LICENSE)
