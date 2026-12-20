# Empirical Benchmarks & Methodological Audit

Full evaluation results, statistical tests, failure-mode taxonomy, router diagnostics, edge hardware profiling, and threats to validity for **MinFit-LLM** (`minfit-llm`, back to [README](../README.md)).

- **Benchmark:** `225`-prompt bilingual held-out set (`English N=112`, `Korean N=113`; `single-turn N=199`, `multi-turn/poisoned N=26`) covering grounded calorie/macro estimation, workout MET estimation, strict JSON schema adherence, and 7-tone multi-role persona following.
- **Provenance:** `1,266` train / `225` frozen eval (`1,491` deduplicated rows, `0.0%` exact & fuzzy Jaccard overlap, SHA-256 `cc7517fa3b045001`), `Q4_K_M` GGUF, primary eval on NVIDIA L40S, SLA targets `>= 90.0%` accuracy and `>= 30.0 tok/s`.

---

## 1. Fair Headline Comparison & Exact McNemar Tests (`N=225`)

| Model | Params *(eff. / total)* | Quant (Size) | Avg Input Tokens | Pass Rate (95% CI) | Gate-1 Schema % | Gate-2 Semantic % | Throughput | P95 Latency | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Gemma-4 31B`** *(Grounded Teacher)* | 31B | `Q4_K_M` (~20 GB) | 533.4 | **88.89%\*** `[84.89–92.89%]` | **97.33%** | **88.89%\*** | **35.6 tok/s** | 11.99 s | Full teacher prompt + Reference DB |
| **`Gemma-4 E4B`** *(Base, Prompted)* | 4.5B / 7.5B | `Q4_K_M` (6.13 GB) | 515.0 | **TBD** *(≤84.44%)* | **84.44%** `[79.54–88.89%]` | **TBD** | `20.7 tok/s`† | `22.74 s`† | Un-finetuned `gemma4:e4b` w/ full prompt + Ref DB (`81.42%` JSON G1) |
| **`Gemma-4 E4B`** *(Distilled Student)* | 4.5B / 7.5B | `Q4_K_M` (4.97 GB) | **154.9 (-71.0%)** | **90.22%** `[86.22–94.22%]` | **96.44%** | **90.22%** | **64.0 tok/s** | **6.76 s** | **`SLA_MET`** (compact prompt, zero runtime RAG) |
| **`Gemma-4 E2B`** *(Distilled Student)* | 2.3B / 5.1B | `Q4_K_M` (3.19 GB) | **154.9 (-71.0%)** | **84.44%** `[79.56–88.89%]` | **92.00%** | **84.44%** | **87.7 tok/s** | **4.78 s** | Compact prompt, zero runtime RAG |
| **`Llama-3.2 1B`** *(Distilled Student)* | 1.2B | `Q4_K_M` (0.75 GB) | **154.9 (-71.0%)** | **42.67%** `[36.44–48.89%]` | **69.78%** | **42.67%** | **242.1 tok/s** | **1.86 s** | Compact prompt (`early_escalate_too_far`) |

> [!NOTE]
> - **Fair comparisons only:** Un-finetuned compact-prompt runs (`31B`: `31.56%`; base `E4B`: `21.78%` Gate-1) are excluded because the compact prompt omits full schemas and reference tables designed exclusively for distilled checkpoints.
> - *\*Judge prompt-conditioning caveat:* `Gemma-4 31B` (Full+Ref) was graded against verbose teacher-prompt rules; see [Section 8](#8-methodological-audit--threats-to-validity).
> - *†Measured on consumer **NVIDIA GeForce GTX 1060 6 GB** (`ollama`, `num_ctx=2048`, `q8_0` KV cache); base `gemma4:e4b` GGUF (`6.13 GB`) includes multimodal projectors.*

| Paired Comparison (Exact Two-Sided McNemar, `N=225`) | Scores | Improved / Regressed | Exact `p`-value | Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| `E4B` (L1, compact) vs. `Base E4B` (Full+Ref, **Gate-1**) | `96.44%` vs. `84.44%` | **+34 / -7** | `2.53e-05` | Significant (`+12.00` pts, `~70%` fewer tokens) |
| `E4B` (L1) vs. `Llama-3.2 1B` (L0) | `90.22%` vs. `42.67%` | **+109 / -2** | `4.79e-30` | Significant (`+47.56` pts) |
| `E4B` (L1) vs. `E2B` (L2) | `90.22%` vs. `84.44%` | **+21 / -8** | `0.0241` | Significant (`+5.78` pts) |
| `E4B` (L1) vs. `Grounded 31B`\* | `90.22%` vs. `88.89%` | **+24 / -21** | `0.766` | Statistical near-parity (caveated by judge asymmetry) |
| `E4B` (L1) vs. `E4B` (L0) | `90.22%` vs. `88.89%` | **+7 / -4** | `0.549` | Directional (`+1.33` pts, not significant on `N=225`) |
| `E2B` (L2) vs. `Grounded 31B`\* | `84.44%` vs. `88.89%` | **+20 / -30** | `0.203` | Non-significant (`-4.44` pts) |

![Fair Pareto Frontier and Gate-1 vs. Gate-2 Semantic Gap](figures/fig1_pareto_frontier.png)

---

## 2. Adaptive Sizing Trajectory & Automatic DPO Rollback

| Model | Loop (Type) | Pass Rate (95% CI) | Gate-1 % | Speed | Δ vs Best (McNemar `p`) | Decision |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `llama3.2-1b` | 0 (SFT) | 42.67% `[36.44–48.89%]` | 69.78% | 242.1 tok/s | — | `early_escalate_too_far` |
| `gemma4-e2b` | 0 (SFT) | 83.56% `[78.67–88.01%]` | 91.11% | 88.4 tok/s | — | `continue` |
| `gemma4-e2b` | 1 (DPO+Inq: 80p / 8inq) | 80.89% `[75.56–85.78%]` | 90.22% | 89.5 tok/s | -2.67% (`p=0.1796`) | `marginal_continue` *(rolled back)* |
| `gemma4-e2b` | 2 (DPO+Inq: 74p / 9inq) | 84.44% `[79.56–88.89%]` | 92.00% | 87.7 tok/s | +0.88% (`p=0.7905`) | `marginal_stop` |
| `gemma4-e4b` | 0 (SFT) | 88.89% `[84.44–93.33%]` | 96.00% | 67.6 tok/s | — | `continue` |
| **`gemma4-e4b`** | **1 (DPO+Inq: 51p / 10inq)** | **90.22% `[86.22–94.22%]`** | **96.44%** | **64.0 tok/s** | **+1.33% (`p=0.5488`)** | **`SLA_MET`** |

- **Early escalation saves GPU hours:** `llama3.2-1b` landed `> 25` pts below target at Loop 0 and immediately promoted without wasting DPO cycles.
- **`best_adapter` rollback recovers from DPO regression:** `gemma4-e2b` Loop 1 dipped `-2.67%`; Loop 2 automatically branched off Loop 0's `best_adapter` (rotated mining window) and recovered to **`84.44%`** (`+14 / -6` vs. Loop 1, `p=0.1153`).
- **Slice lifts on `gemma4-e4b` (L0 → L1):** Hardest persona tone `68.8% → 78.1%` (`+9.3` pts), long-form guidance `78.3% → 87.0%` (`+8.7` pts), credential queries `78.6% → 85.7%` (`+7.1` pts).

---

## 3. Cross-Lingual & Multi-Turn Breakdown (`N=225`)

| Slice | N | Grounded `31B`\* | `Gemma-4 E4B` *(Distilled)* | `Gemma-4 E2B` *(Distilled)* | `Llama-3.2 1B` *(Distilled)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **English** | 112 | 89.29% | **96.43%** *(+7.14 vs 31B)* | 90.18% | 63.39% |
| **Korean** | 113 | **88.50%** | 84.07% | 78.76% | 22.12% |
| **Single-Turn** | 199 | 90.45% | **90.95%** | 83.92% | 43.72% |
| **Multi-Turn / Poisoned** | 26 | 76.92% | **84.62%** | **88.46%** | 34.62% |

- All `26` multi-turn rows contain adversarial poisoned history turns; **final-turn-only loss masking** keeps distilled models **`+7.7` to `+11.5` pts above grounded `31B`**.
- `Llama-3.2 1B` exhibits a sharp **cross-lingual capacity cliff** (`63.39%` EN vs. `22.12%` KO) that closes rapidly at `2.3B` (`78.76%`) and `4.5B` (`84.07%`).

---

## 4. Failure-Mode Taxonomy Across Fair Models (`N=225`)

Mutually exclusive primary bucket per failed row across deterministic **Gate-1** checks and semantic **Gate-2** checks:

| Model (Loop) | Pass | Fail | Gate-1 Syntax | Gate-1 Schema / Physics | Gate-2 Tone / Persona | Gate-2 Factual / Numeric | Gate-2 Rule / Completeness | Gate-2 Other |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Llama-3.2 1B`** *(Loop 0 SFT)* | 96 | 129 | 25 | 43 | 23 | 25 | 6 | 7 |
| **`Gemma-4 E2B`** *(Loop 0 SFT)* | 188 | 37 | 1 | 19 | 5 | 9 | 2 | 1 |
| **`Gemma-4 E2B`** *(Loop 1 DPO+Inq)* | 182 | 43 | 1 | 21 | 6 | 11 | 2 | 2 |
| **`Gemma-4 E2B`** *(Loop 2 DPO+Inq)* | 190 | 35 | **0** | 18 | 4 | 10 | 2 | 1 |
| **`Gemma-4 E4B`** *(Loop 0 SFT)* | 200 | 25 | 2 | 7 | 5 | 6 | 5 | 0 |
| **`Gemma-4 E4B`** *(Loop 1 DPO+Inq)* | **203** | **22** | **1** | **7** | **4** | **6** | **4** | **0** |
| **`Gemma-4 31B`\*** *(Grounded Full+Ref)* | 200 | 25 | 5 | 1 | 3 | 3 | 13 | 0 |

![Failure-Mode Collapse Across Fair Models and Per-Slice Accuracy Breakdown](figures/fig2_failure_taxonomy.png)

---

## 5. 5-Way Routing Architecture Ablation (Out-of-Sample, `N=225`)

Comparing post-generation **deterministic Gate-1 fallback** (`0 MB`), a **1-line language heuristic**, a **lightweight Metadata+TF-IDF router** (`~0.5 MB`, `alpha=1.0`, `class_weight="balanced"`, Platt-calibrated on val split), and the **DistilBERT INT8 ONNX router** (`129.5 MB`, `max_length=64`, `0` overlap with `600` training probes):

- **DistilBERT INT8 (`T*=1.1`, validation `600` probes / `121` val rows):** `ECE 0.0374 → 0.0290`, Brier `0.0818`, server CPU `5.33 ms` P95. Held-out (`N=225`): `ROC-AUC = 0.7085`, within-EN **`0.5741`**, within-KO **`0.5708`**, `ECE 0.0132 → 0.0099`, desktop CPU (`i5-8500T`, 4 thr, 200 runs): **`10.49 ms` P50 / `14.59 ms` P95** (tokenize+ONNX).
- **Metadata+TF-IDF LogReg (`479` train / `121` val, `val τ*=0.94`):** Held-out `ROC-AUC = 0.6879`, within-EN **`0.5764`**, within-KO **`0.5702`**, desktop CPU **`2.35 ms` P50 / `2.92 ms` P95** (`5×` faster and `~260×` smaller than DistilBERT).

| Architecture (`N=225`, held-out) | Net Local Offload % | Local Prec. % | Oracle Cloud E2E % | Realistic `31B` E2E % | Model Size | CPU P95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Standalone `E4B-L1` *(no routing)* | 100.00% | 90.22% | 90.22% | 90.22% | 0 MB | 0 ms |
| **Pure Gate-1 Deterministic Fallback** | **96.44%** | **93.55%** | 93.78% | **93.78%** | **0 MB** | **`<0.2 ms`** |
| **1-Line EN/KO Heuristic + Gate-1** | 48.89% | **98.18%** | **99.11%** | **93.33%** | **0 MB** | **`<0.2 ms`** |
| Meta+TF-IDF LogReg (`τ=0.90`) + Gate-1 | 52.00% | 97.44% | 98.67% | 92.44% | ~0.5 MB | **2.92 ms** |
| Meta+TF-IDF LogReg (`τ*=0.94`) + Gate-1 | 29.33% | 96.97% | **99.11%** | 90.67% | ~0.5 MB | **2.92 ms** |
| DistilBERT INT8 (`τ=0.90`, pre-only) | 52.00% | 95.73% | 97.78% | 92.44% | 129.5 MB | 14.59 ms |
| DistilBERT INT8 (`τ*=0.96`, pre-only) | 29.33% | 96.97% | **99.11%** | 90.67% | 129.5 MB | 14.59 ms |

**Key systems takeaway:** Once a distilled student clears `~90%` accuracy, **zero-cost post-generation Gate-1 verification outperforms a `129.5 MB` pre-inference neural router** in realistic hybrid accuracy (`93.78%` at `96.44%` local offload, `0` false escalations). Furthermore, because `router_input` lacked role/tone/history metadata, the DistilBERT encoder collapsed to language gating (`58.93%` EN / `0.00%` KO offloaded at `τ*=0.96`).

![5-Way Routing Ablation and Language-Gating Diagnostic](figures/fig3_router_pareto.png)

---

## 6. Consumer Edge GPU Profiling (GTX 1060 6 GB)

Profiled the exported `Q4_K_M` **`Gemma-4 E4B`** (`4.97 GB` text-only GGUF, `4.5B eff. / 7.5B total`) on **`NVIDIA GeForce GTX 1060 6 GB`** via Ollama (`num_ctx=2048`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`) across `25` stratified bilingual prompts — isolating prompt-length prefill/TTFT cost on the exact same fine-tuned weights (the `31B` teacher at `~20 GB` OOMs on `6 GB` VRAM):

- **GPU Offload & Memory:** **`100.0%` GPU offload** (`2.957 GB` active allocation via `/api/ps`; peak total `nvidia-smi` **`4,958 / 6,144 MiB`** including desktop display).

| Prompt Regime (`N=25`, GTX 1060) | Avg Prompt Tokens | Prefill P50 / P95 | TTFT P50 / P95 (Mean) | Decode `tok/s` P50 (P95) | E2E P50 / P95 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Compact Student Prompt** | **148.3 (-68.9%)** | **200.8 / 303.8 ms** | **230.7 / 318.4 ms** (`241.3 ms`) | **28.34** (`29.09`) | **3.25 / 15.69 s** |
| **Full Teacher + Ref DB** | 476.7 | 475.8 / 895.4 ms | 496.9 / 924.8 ms (`567.2 ms`) | 28.09 (`28.66`) | 4.22 / 17.33 s |

- **Cross-Hardware Reproducibility (`N=225`, Gate-1):** Full eval on GTX 1060 6 GB (`q8_0` KV, `num_ctx=2048`) yields **`97.33%` `[95.11–99.11%]`** (`219/225`, `26.0 tok/s`, P95 `16.44 s`) vs. datacenter L40S **`96.44%`** (`217/225`) — **`223/225` (`99.11%`) exact per-prompt Gate-1 agreement** (`2` GTX-only / `0` L40S-only, McNemar `p = 0.50`).

![Consumer Edge GPU Profiling on GTX 1060 6 GB](figures/fig4_edge_gtx1060.png)

---

## 7. Archived Quantization Sensitivity Study (`Q4_K_M` vs. `Q4_0` vs. `Q3_K_M`)

Measured on an **earlier archived 253-prompt checkpoint** (`Gemma-4 E2B`, `2.3B eff.`, *prior to reference-DB grounding fixes*) — included solely to compare bit-width sensitivity on identical weights, not absolute accuracy vs. the current 225-prompt run (where `E4B` reaches `88.52%` on numeric estimation):

| Quantization | Weights | Overall % (`Δ vs Q4_K_M`) | Multi-Turn % | Poisoned-History % | Numeric Estimation % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Q4_K_M`** *(default)* | 3.27 GB | **83.79%** (`0.00`) | **84.38%** | **81.25%** | **34.09%** |
| **`Q4_0`** | 3.20 GB | 82.61% (`-1.18 pts`) | 71.88% | **81.25%** | **34.09%** |
| **`Q3_K_M`** | 3.05 GB | **64.82%** (`-18.97 pts`) | 71.88% | **50.00%** | **15.91%** |

Sub-4-bit `Q3_K_M` saves only `0.22 GB` vs. `Q4_K_M` while collapsing poisoned-history robustness (`-31.25` pts) and numeric accuracy (`-18.18` pts), motivating `minfit-llm`'s `Q4_K_M` default.

---

## 8. Methodological Audit & Threats to Validity

1. **Judge Prompt-Conditioning Asymmetry:** Auditing all `25` `Gemma-4 31B` (Full+Ref) failures showed the judge penalized `31B` against verbose teacher-prompt rules (`STRICT CONFIRMATION RULE`, `Call user verbatim`, bilingual quote requirement) not enforced symmetrically on compact-prompt `E4B-L1` replies (identical patterns passed on `E4B-L1` rows `#037`, `#073`, `#203`, `#063`, `#202`). Frame `E4B-L1` as strong *near-parity* until re-graded under one unified, prompt-agnostic rubric.
2. **Self-Judge Bias:** `gemma4:31b` acted as both teacher and Gate-2 judge; re-grading saved outputs with an independent cross-family judge removes family-preference bias.
3. **Router Collapses to Language Gating Without Metadata *(Fixed in Source)*:** Within-language `ROC-AUC` on the v2.1 checkpoint was `0.5741` (EN) / `0.5708` (KO). `format_router_input()` and `train_and_export_router()` now include system-header/turn metadata and class-imbalance `pos_weight` (pending next GPU retrain).
4. **Inquisitor Conditioning Bug *(Fixed in Source)* & DPO Statistical Power:** In the v2.1 logs, `5/10` (`E4B-L1`), `6/8` (`E2B-L1`), and `6/9` (`E2B-L2`) generated Inquisitor probes paired a Korean prompt with an English system header. `_pick_system_prompt()` now enforces hard language-script affinity plus keyword/domain-root scoring (verified by unit tests; pending next GPU retrain). Note that `E4B L0 → L1` (`+1.33%`) is directional (`p = 0.549` on `N=225`), and `travel` has only `N=3`.
5. **Single-Domain Scope & Unmeasured Base `E4B` Gate-2:** Base `Gemma-4 E4B` (Full+Ref) Gate-1 (`84.44%`) strictly upper-bounds Two-Gate below distilled `90.22%`, but Gate-2 grading of base `E4B`, an isolated `inquisitor_enabled: false` ablation, and public benchmarks remain on the roadmap.
6. **Creative Ceiling & Safety:** Small quantized models (`0.5B–3B`) hit a ceiling on nuanced humor/open-ended prose. Stick with `search_strategy: ascending` across mixed model families, verify teacher licensing before commercial distillation, never send unredacted PII to external APIs, and avoid sub-4-bit quants (`Q3_K_M`, `Q2_K`) under 4B.
