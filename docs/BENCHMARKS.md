# Empirical Benchmarks & Methodological Audit

Complete evaluation results, exact statistical tests, ablations, quantization cliff analysis, edge hardware profiling, and threats to validity for **MinFit-LLM** (`minfit-llm`, back to [README](../README.md)).

> [!NOTE]
> **Experimental Setup:** For demonstration and experiments below, we used **`gemma4:31b`** as the teacher model, **`qwen3.8:27b`** as the independent cross-family judge, and candidate student models spanning `1.2B–4.5B` (`Llama-3.2 1B`, `Qwen-2.5 1.5B`, `Gemma-4 E2B`, `Gemma-4 E4B`). `minfit-llm` itself is model-agnostic.

> [!IMPORTANT]
> **Fair Comparisons & Protocol Isolation:** Untuned base models are evaluated **strictly with their full prompts / full tool schemas** (compact prompts omit instructions designed for fine-tuned models), while distilled students run on **65–80% fewer input tokens**. Each experiment is reported in its own controlled section alongside judge-free deterministic checks.

---

## 1. Blind Cross-Family Unified Judge (`Qwen-3.8 27B`, `N=225` & `EN N=112`)

Re-graded all `7` saved checkpoints on the frozen **`225`-prompt** bilingual benchmark (`1,266` train / `225` eval, `0.0%` exact & fuzzy Jaccard overlap, SHA-256 `cc7517fa3b045001`) using an independent model-blind, prompt-agnostic judge (`qwen3.8:27b`) receiving the exact same compact Role/Tone/Lang/Schema specification, conversation history, and grounded USDA/MFDS/MET reference context for every model.

### 1.1 Headline Results & Self-Judge Blindness Audit (`N=225`)

| Model | N | Gate-1 % | Gate-2 % (95% CI) | Agree vs. Orig `gemma4:31b` Judge (`κ`) |
| :--- | :---: | :---: | :---: | :---: |
| **`Gemma-4 31B`** *(Teacher, Full Prompt, 533 tok)* | 225 | `97.33%` | **`92.89%`** `[89.33–96.00%]` | `91.6%` (`κ = 0.493`) |
| **`Gemma-4 E4B`** *(Base, Full Prompt, 515 tok)* | 225 | `84.44%` | **`55.56%`** `[48.89–61.78%]` | N/A *(prev. ungraded)* |
| **`Gemma-4 E4B`** *(Distilled Weights-Only L1, L40S, 155 tok)* | 225 | `96.44%` | **`63.11%`** `[56.44–69.33%]` | **`70.2%` (`κ = 0.245`)** |
| **`Gemma-4 E4B`** *(Distilled Weights-Only L0, L40S, 155 tok)* | 225 | `96.00%` | **`62.67%`** `[56.44–68.89%]` | `71.1%` (`κ = 0.280`) |
| **`Gemma-4 E4B`** *(Distilled Weights-Only L1, GTX 1060, 155 tok)* | 225 | `97.33%` | **`64.00%`** `[57.78–69.78%]` | N/A *(prev. ungraded)* |
| **`Gemma-4 E2B`** *(Distilled Weights-Only L2, L40S, 155 tok)* | 225 | `92.00%` | **`63.11%`** `[56.44–69.33%]` | `74.2%` (`κ = 0.371`) |
| **`Llama-3.2 1B`** *(Distilled Weights-Only L0, L40S, 155 tok)* | 225 | `69.78%` | **`31.11%`** `[24.89–37.34%]` | `83.1%` (`κ = 0.642`) |

**Key finding — Self-Judge Blindness:** Original `gemma4:31b` self-judging inflated weights-only `E4B-L1` from **`63.11%` → `90.22%`** (`κ = 0.245`), missing numeric and factual hallucinations against the reference table.

| Exact Two-Sided McNemar (`N=225`, `qwen3.8:27b`) | Scores | Paired Δ (95% Bootstrap CI) | Improved / Regressed | Exact `p`-value |
| :--- | :---: | :---: | :---: | :---: |
| `E4B-L1` vs. `31B-Full` | `63.11%` vs. `92.89%` | `-29.78%` `[-36.89, -22.67]` | `+10 / -77` | `5.918e-14` |
| `E4B-L1` vs. `Base-E4B-Full` | `63.11%` vs. `55.56%` | `+7.56%` `[-0.44, +16.00]` | `+53 / -36` | `0.0893` |
| `E4B-L1` vs. `E2B-L2` | `63.11%` vs. `63.11%` | `+0.00%` `[-4.89, +4.89]` | `+16 / -16` | `1.000` |
| `E4B-L1` vs. `E4B-L0` | `63.11%` vs. `62.67%` | `+0.44%` `[-2.22, +3.11]` | `+6 / -5` | `1.000` |
| `E4B-L1` vs. `L1B-L0` | `63.11%` vs. `31.11%` | `+32.00%` `[+25.33, +38.67]` | `+77 / -5` | `1.205e-17` |
| `E4B-L1` vs. `E4B-GTX1060` | `63.11%` vs. `64.00%` | `-0.89%` `[-4.00, +2.22]` | `+5 / -7` | `0.7744` |
| `Base-E4B-Full` vs. `31B-Full` | `55.56%` vs. `92.89%` | `-37.33%` `[-44.44, -30.22]` | `+6 / -90` | `2.503e-20` |

### 1.2 English-Only Subset (`N=112`) & Language/Turn Slices

| Model | English (`N=112`) | Korean (`N=113`) | Single-Turn (`N=199`) | Multi-Turn / Poisoned (`N=26`) |
| :--- | :---: | :---: | :---: | :---: |
| **`31B-Full`** *(533 tok)* | `92.86%` *(G1 `96.43%`)* | `92.92%` | `92.96%` | `92.31%` |
| **`Base-E4B-Full`** *(515 tok)* | `60.71%` *(G1 `85.71%`)* | `50.44%` | `57.79%` | `38.46%` |
| **`E4B-L1` (L40S)** *(155 tok)* | `68.75%` *(G1 `98.21%`)* | `57.52%` | `64.32%` | `53.85%` |
| **`E4B-GTX1060`** *(155 tok)* | `70.54%` *(G1 `99.11%`)* | `57.52%` | `66.33%` | `46.15%` |
| **`E2B-L2`** *(155 tok)* | `65.18%` *(G1 `94.64%`)* | `61.06%` | `64.32%` | `53.85%` |
| **`L1B-L0`** *(155 tok)* | `48.21%` *(G1 `80.36%`)* | `14.16%` | `31.66%` | `26.92%` |

### 1.3 The Learned-Weights Memorization Boundary (`N=225`, `qwen3.8:27b`)

Splitting blind cross-family scores by task type pinpoints *exactly* what compact learned weights capture vs. what cannot fit reliably in `2B–4B` parameters:

| Task Group | N | `31B-Full` | `Base-E4B-Full` | `E4B-L1` *(Weights-Only)* | `E2B-L2` *(Weights-Only)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **5 Behavioral / Schema / Persona Roles** | 96 | `95.8%` | `59.4%` | **`93.8%`** | **`96.9%`** |
| **Verbatim Scripture Quotes** | 23 | `100.0%` | `95.7%` | `78.3%` | `87.0%` |
| **2 Dense Numeric Lookup Roles** | 103 | **`91.3%`** | `42.7%` | **`31.1%`** | **`27.2%`** |
| **Travel *(underpowered)*** | 3 | `0.0%` | `66.7%` | `66.7%` | `33.3%` |

![Blind Cross-Family Judge and Learned-Weights Memorization Boundary](figures/fig1_pareto_frontier.png)

---

## 2. Controlled Inquisitor Ablation & Hybrid Context Distillation (`EN N=112`)

Both experiments below ran on the English-only production subset (`N=112`, identical prompts) using `qwen3.8:27b` as the in-loop teacher/Inquisitor/judge, adaptive `dpo_min_steps=16`, `dpo_lr=1.5e-5`, and fixed language/keyword-affinity Inquisitor conditioning. *(Note: the installed TRL ignored `rpo_alpha`; these gains reflect adaptive step scheduling + Inquisitor probing alone.)*

### 2.1 Controlled Inquisitor + Adaptive DPO Ablation (`Gemma-4 E2B`, `2.3B`, `EN N=112`)

Both arms branched from the **exact same Loop 0 SFT adapter (`66.07%`)** — isolating `inquisitor_enabled: true` vs. `false`:

| Arm & Loop | Pass Rate (95% CI) | Gate-1 % | Speed | DPO Pairs (Inq Yield) | Δ vs. Shared SFT (`+imp / -reg`, McNemar `p`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Shared `Loop 0 (SFT)` | `66.07%` `[57.14–74.11%]` | `88.39%` | `111.8 tok/s` | — | baseline |
| Arm A `Loop 1 (Mined DPO)` | `67.86%` `[58.04–75.89%]` | `91.07%` | `112.1 tok/s` | `89` (`0`) | `+1.79%` `[-4.46, +8.04]` (`+8/-6`, `p=0.7905`) |
| Arm A `Loop 2 (Mined DPO)` | `70.54%` `[60.71–78.57%]` | `90.18%` | `110.4 tok/s` | `69` (`0`) | `+4.46%` `[-2.68, +11.61]` (`+11/-6`, `p=0.3323`) |
| **Arm B `Loop 1 (DPO+Inq)`** | **`73.21%`** `[65.18–81.25%]` | `91.96%` | `110.8 tok/s` | `89` (`3/5`) | **`+7.14%` `[+1.79, +13.39]` (`+10/-2`, `p=0.0386`)** |
| **Arm B `Loop 2 (DPO+Inq)`** | **`76.79%`** `[67.86–84.82%]` | **`95.54%`** | `112.1 tok/s` | `73` (`2/5`) | **`+10.71%` `[+2.68, +18.75]` (`+16/-4`, `p=0.0118`)** |

- **Head-to-head Arm B L2 vs. Arm A L2 (paired `N=112`):** Gate-2 `+6.25%` `[0.00, +13.39]` (`+11/-4`, `p=0.1185`); Gate-1 `+5.36%` `[0.00, +10.71]` (`+8/-2`, `p=0.1094`). Consistent directional advantage across both loops and both gates.

### 2.2 Hybrid Auto-Sizing Run (`0 ms` Local Lookup, `EN N=112`)

Injecting only matched entries from a `0 ms` local dict lookup (avg `+136.6` chars ≈ `+34` tokens across all `112` rows; triggered on `43/112` lookup rows) keeps total input prompts ~**65% smaller** than the `533.4`-token teacher prompt. Auto-sizing ran `Gemma-4 E2B` first (`64.29%` SFT → `early_escalate_too_far` vs. `92.0%` target) and promoted to **`Gemma-4 E4B`** (`4.97 GB`, `61.5 tok/s`):

| Model & Loop *(Compact Prompt)* | Pass Rate (95% CI) | Gate-1 % | Speed | P95 | DPO Pairs (Inq) | Δ vs. Prev (`+imp / -reg`, McNemar `p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Ref: `Base-E4B-Full` (515 tok, Sec. 1.2)* | *`60.71%`* | *`85.71%`* | — | — | — | *fair full-prompt base* |
| *Ref: `31B-Full` Teacher (533 tok, Sec. 1.2)* | *`92.86%`* | *`96.43%`* | *`35.6 tok/s`* | *`11.99 s`* | — | *full-prompt teacher* |
| `gemma4-e2b` `L0 (SFT)` | `64.29%` `[55.36–73.21%]` | `94.64%` | `110.7 tok/s` | `3.40 s` | — | `early_escalate_too_far` |
| `gemma4-e4b` `L0 (SFT)` | `75.00%` `[66.96–83.04%]` | `98.21%` | `62.3 tok/s` | `6.45 s` | — | `+14.3 pts` vs. full-prompt base |
| `gemma4-e4b` `L1 (DPO+Inq)` | `83.04%` `[75.89–89.29%]` | **`99.11%`** | `61.9 tok/s` | `6.90 s` | `54` (`13/14`) | **`+8.04%` (`+12/-3`, `p=0.0352`)** |
| **`gemma4-e4b` `L2 (DPO+Inq)`** | **`89.29%`** `[83.04–94.64%]` | **`99.11%`** | `61.5 tok/s` | `6.67 s` | `46` (`5/8`) | `+6.25%` (`+12/-5`, `p=0.1435`) |

- **Total DPO+Inquisitor lift (`L0 → L2`):** **`+14.29%` `[+7.14, +22.32]`** (`+18/-2`, exact McNemar **`p = 0.0004`**).
- **Remaining `12/112` failures on Hybrid `4.5B` L2:** `1` Gate-1 forbidden confirmation phrase (`"added"`), `3` workout duration/rep scaling errors, `2` roast-tone misses, `2` hype/casual misses, `1` compound food mismatch, `1` email domain field, `1` notes emotion hallucination, `1` travel cafe name. Multi-turn/poisoned EN slice hit **`90.0%` (`9/10`)**.

### 2.3 Judge-Free Deterministic Numeric Fidelity (`EN` Lookup, `N=31`)

Pure Python comparison against ground-truth reference nutrition values (zero LLM judge involved):

| Model | Parsed | Exact Table Match | Within `±10%` | Within `±15%` | Median Calorie Error |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Gemma-4 31B`** *(Teacher, Full Prompt)* | `31/31` | **`83.9%`** (`26/31`) | `96.8%` (`30/31`) | `96.8%` (`30/31`) | `0.0%` |
| **`Base Gemma-4 E4B`** *(Full Prompt)* | `31/31` | `32.3%` (`10/31`) | `41.9%` (`13/31`) | `61.3%` (`19/31`) | `11.6%` |
| **`Weights-Only E4B-L1`** | `31/31` | `6.5%` (`2/31`) | `64.5%` (`20/31`) | `77.4%` (`24/31`) | `6.7%` |
| **`Weights-Only E2B-L2`** | `31/31` | `3.2%` (`1/31`) | `54.8%` (`17/31`) | `61.3%` (`19/31`) | `8.0%` |
| **`Hybrid E4B-L2`** *(`0 ms` lookup)* | `31/31` | **`38.7%` (`12/31`, `6×` vs. Weights-Only)** | **`67.7%` (`21/31`)** | **`87.1%` (`27/31`)** | **`3.7%`** |

![Controlled Inquisitor Ablation and Public glaive-v2 Benchmark](figures/fig2_inquisitor_ablation.png)

---

## 3. Public Apache-2.0 Benchmark: `glaive-function-calling-v2` (`N=500`, Deterministic)

Reproducible via [`examples/tool_calling_benchmark/`](../examples/tool_calling_benchmark/) (`top-k = 25` tools, `1,200` train / `500` frozen eval, **100% deterministic JSON tool-call exact match**, zero LLM judge). Compact prompts cut average system tokens **`-80.5%`** (`184.7 → 36.0` tokens).

- **Fair full-schema prompted baselines (no fine-tuning):** `llama3.2:1b` = **`27.6%`** `[23.8–31.6%]` (`214.1` avg prompt tok); `qwen2.5:1.5b` = **`88.4%`** `[85.4–91.0%]` (`203.6` avg prompt tok).
- **`llama3.2-1b` (`1.2B`) compact run:** Pruned during preflight cold-start spike right after unloading `qwen3.8:27b` *(fixed in `orchestrator.py`)*.

| `qwen2.5-1.5b` (`0.918 GB`, `~131 tok/s`, `219 ms` P95, `36` sys tok) | Loop (Type) | Exact Match % (95% CI) | DPO Pairs (Inq Yield) | Δ vs. Prev (`+imp / -reg`, McNemar `p`) |
| :--- | :--- | :---: | :---: | :---: |
| **Shared** | `L0 (SFT)` | `48.20%` `[43.80–52.60%]` | — | baseline (compact SFT) |
| **`with_ref`** *(`tool_catalog.json`)* | **`L1 (DPO+Inq)`** | **`58.40%`** `[54.00–62.60%]` | `193` (`14/19`) | **`+10.20%` (`+74/-23`, `p<1e-6`)** |
| **`with_ref`** *(`tool_catalog.json`)* | **`L2 (DPO+Inq)`** | **`57.20%`** `[52.80–61.40%]` | `175` (`17/20`) | `-1.20%` (`+32/-38`, `p=0.5501`) |
| **`without_ref`** *(no catalog)* | `L1 (DPO+Inq)` | `59.00%` `[54.80–63.20%]` | `199` (`18/19`) | `+10.80%` (`+76/-22`, `p<1e-6`) |
| **`without_ref`** *(no catalog)* | `L2 (DPO+Inq)` | `52.20%` `[47.80–56.60%]` | `178` (`0/20`) | **`-6.80%` (`+30/-64`, `p=0.0007`)** |

- **Reference-grounded Inquisitor effect:** Total Inquisitor hard-pair yield jumped from **`46.2%` (`18/39`) → `79.5%` (`31/39`)**, preventing Loop 2 collapse (`with_ref L2` **`+5.00%` `[+1.8, +8.2]`** vs. `without_ref L2`, `+48/-23`, exact McNemar **`p = 0.0044`**).
- **Independent confirmation of the Learned-Weights Memorization Boundary:** Packing 25 unseen tool schemas into `1.5B` weights with zero schema context tops out at `58.4%` vs. `88.4%` full-schema prompting — motivating the new **`0 ms` top-3 schema retriever** (`experiment_hybrid_top3.yaml`).

---

## 4. 4-Quantization Cliff (`Hybrid Gemma-4 E4B L2`, `EN N=112`, `qwen3.8:27b`)

Quantized the identical `gemma4-e4b` Loop 2 adapter into 4 GGUF formats and evaluated each on `EN N=112`:

| Quantization | Size (vs. `Q8_0`) | Gate-1 % | Gate-2 % (95% CI) | Speed | P95 Latency | Regime |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Q8_0`** | `7.456 GB` (`—`) | `98.21%` | **`88.39%`** `[82.14–93.75%]` | `42.3 tok/s` | `8.57 s` | 8-bit quality reference |
| **`Q4_K_M`** *(default)* | `4.965 GB` (`-33.4%`) | **`99.11%`** | **`86.61%`** `[79.46–92.86%]` | **`61.8 tok/s` (`1.46×`)** | `6.77 s` | **Clear Pareto knee** |
| **`Q4_0`** | `4.830 GB` (`-35.2%`) | `96.43%` | **`77.68%`** `[69.64–84.82%]` | `66.2 tok/s` | `6.40 s` | **Silent `-8.9 pts` Gate-2 drop** |
| **`Q3_K_M`** | `4.521 GB` (`-39.4%`) | **`59.82%`** | **`40.18%`** `[31.25–49.11%]` | `70.4 tok/s` | **`8.44 s`** | **3-bit cliff + worse P95!** |

- **`Q4_0` proves why Gate-1 alone is dangerous:** Dropping mixed-precision K-quants saves just **`135 MB` (`2.7%`)**, leaves Gate-1 looking fine (`96.43%`), yet silently drops **`-8.93 pts`** on semantic Gate-2.
- **`Q3_K_M` fails on both axes:** Saves another `309 MB` while collapsing Gate-2 by **`-46.43 pts`** (`86.61% → 40.18%`) and slowing P95 latency from `6.40 s → 8.44 s` due to rambling/malformed outputs.

---

## 5. Metadata + DPO-Augmented Router Ablation (`N=225`)

Trained on **`610` probes** (`600` base + `10` leakage-free DPO hard negatives, `68` total negatives) with system-header/turn metadata conditioning, evaluated out-of-sample against **both** original `gemma4:31b` labels and blind cross-family `qwen3.8:27b` labels:

| Router Model (CPU P50 / P95) | Size | X-Fam ROC-AUC | X-Fam EN / KO | X-Fam G2-Resid | Orig ROC-AUC | Orig EN / KO | Orig G2-Resid |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Archived DistilBERT *(no metadata)* | `129.5 MB` | — | — | — | `0.7085` | `0.5741 / 0.5708` | — |
| **Meta+TF-IDF LR** (`0.88 / 0.93 ms`) | **`~0.5 MB`** | **`0.6282`** | **`0.5217 / 0.6699`** | **`0.6122`** | `0.6908` | **`0.5741`** `/ 0.6023` | `0.6510` |
| **DistilBERT INT8** (`8.87 / 11.31 ms`) | `129.5 MB` | `0.5870` | `0.4831 / 0.6282` | `0.5647` | **`0.7212`** | `0.4931 /` **`0.6374`** | **`0.6851`** |

| 5-Way Hybrid Routing (`N=225`, Cross-Family `qwen3.8:27b` labels) | Offload % | Local Prec. % | Oracle E2E % | Real `31B` E2E % |
| :--- | :---: | :---: | :---: | :---: |
| Standalone `E4B-L1` *(no routing)* | `100.00%` | `63.11%` | `63.11%` | `63.11%` |
| Pure Gate-1 Deterministic Fallback (`0 MB`, `<0.2 ms`) | `96.44%` | `65.44%` | `66.67%` | `66.67%` |
| 1-Line EN/KO Heuristic + Gate-1 (`0 MB`, `<0.2 ms`) | `48.89%` | `70.00%` | `85.33%` | `81.78%` |
| DistilBERT INT8 (`τ*=0.93`) + Gate-1 (`129.5 MB`, `11.3 ms`) | `37.33%` | `69.05%` | `88.44%` | `82.67%` |
| **Meta+TF-IDF LR (`τ*=0.92`) + Gate-1 (`0.5 MB`, `0.9 ms`)** | `32.44%` | **`75.34%`** | **`92.00%`** | **`86.22%`** |

*(Under original `v2.1` labels where `E4B-L1` passed `90.22%`, `0 MB` Pure Gate-1 Fallback dominated at `93.78%` Real `31B` E2E with `96.44%` offload, and `98.21%` on EN-only.)*

![4-Quantization Pareto Cliff and Metadata Router Ablation](figures/fig3_quant_cliff_and_router.png)

---

## 6. Consumer Edge GPU Profiling (GTX 1060 6 GB)

Profiled exported `Q4_K_M` **`Gemma-4 E4B`** (`4.97 GB` text-only GGUF) on **`NVIDIA GeForce GTX 1060 6 GB`** via Ollama (`num_ctx=2048`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, `25` stratified prompts; `31B` teacher OOMs on `6 GB` VRAM):

- **Memory & Offload:** **`100.0%` GPU offload** (`2.96 GB` active via `/api/ps`; peak `nvidia-smi` **`4,958 / 6,144 MiB`** incl. desktop display).

| Prompt Regime (`N=25`, GTX 1060) | Avg Tokens | Prefill P50 / P95 | TTFT P50 / P95 (Mean) | Decode P50 | E2E P50 / P95 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Compact Student Prompt** | **`148.3 (-68.9%)`** | **`200.8 / 303.8 ms`** | **`230.7 / 318.4 ms`** (`241.3 ms`) | **`28.3 tok/s`** | **`3.25 / 15.69 s`** |
| **Full Teacher Prompt** | `476.7` | `475.8 / 895.4 ms` | `496.9 / 924.8 ms` (`567.2 ms`) | `28.1 tok/s` | `4.22 / 17.33 s` |

- **Cross-Hardware Reproducibility (`N=225`):**
  - **Gate-1:** GTX 1060 **`97.33%`** vs. L40S **`96.44%`** — **`223/225` (`99.11%`) exact agreement** (McNemar `p = 0.500`).
  - **Blind Cross-Family Gate-2 (`qwen3.8:27b`):** GTX 1060 **`64.00%`** vs. L40S **`63.11%`** (Δ `+0.89%`, `p = 0.774`); EN-only **`70.54%`** vs. **`68.75%`** (`p = 0.688`).

![Consumer Edge GPU Profiling on GTX 1060 6 GB](figures/fig4_edge_gtx1060.png)

---

## 7. Methodological Audit & Threats to Validity

1. **Judge Prompt Unification *(Fixed in Source)*:** In the archived runs above, standalone `Exp 1` (`cross_family_judge.py`) used a slightly stricter system prompt than in-loop `validators.py`, so each section is isolated and backed by judge-free metrics (`USDA exact match` and `glaive-v2`). Both now share one unified prompt via `minfit_llm.eval.validators.build_gate2_messages`.
2. **Decoding Temperature Variance *(Fixed in Source)*:** Archived runs used `temperature=0.1` (`generate_reply`), explaining the ~3-row difference between `Hybrid E4B` Loop 2 (`89.29%`) and the standalone `Q4_K_M` sweep (`86.61%`). `ValidationConfig.eval_temperature` now defaults to `0.0` (greedy).
3. **TRL `rpo_alpha` Deprecation *(Fixed in Source)*:** Newer TRL ignored `rpo_alpha`; `qlora.py` now automatically maps it to `loss_type=["sigmoid", "sft"]` + `loss_weights=[1.0, rpo_alpha]`.
4. **Preflight Cold-Start Pruning *(Fixed in Source)*:** `llama3.2-1b` in `Exp 4` tripped `preflight_p95_6524.1ms` due to cold-loading after `qwen3.8:27b`. `orchestrator.py` now retries warmup, caps probe `max_tokens=256`, and drops sample `0` when `>= 4` probes run.
5. **Sample Size & Single-Seed Runs:** Head-to-head `Exp 3` Arm B vs. Arm A at Loop 2 (`+6.25%`, `N=112`) is `p = 0.1185`; `travel` has only `N=2` EN (`N=3` bilingual). Multi-seed replications (`N=300+`) remain on the roadmap.
6. **Licensing & Safety:** Verify teacher model terms before commercial distillation, never transmit unredacted PII to external endpoints, and avoid sub-4-bit quants (`Q3_K_M`, `Q2_K`) under `4.5B`.
