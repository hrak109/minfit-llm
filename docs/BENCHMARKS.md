# Empirical Benchmarks & Methodological Audit

Complete evaluation results organized into **two clearly separated tracks** — (A) **Reproducible Open-Source Benchmarks** and (B) **Proprietary Production Benchmark (Masked Bilingual 10-Role Edge Assistant)** — alongside exact statistical tests, quantization cliff analysis, edge GPU profiling, and forensic audit disclosures ([back to README](../README.md)).

> [!NOTE]
> **Experimental Setup:** Demonstration runs used **`gemma4:31b`** as the teacher model, **`qwen3.8:27b`** as the independent cross-family judge, and student models spanning `1.2B–4.5B` effective parameters (`Llama-3.2 1B`, `Qwen-2.5 1.5B`, `Gemma-4 E2B` `[2.3B eff. / 5.15B total]`, `Gemma-4 E4B` `[4.5B eff. / 8.0B total]`). `minfit-llm` itself is model-agnostic.

> [!WARNING]
> **Forensic Self-Audit Disclosure (Archived v1 Pilot Runs):** Before finalizing a paper report, we audited every archived run on disk and uncovered the following issues — **all now fixed in `main`**, with clean 6-stage locked-test re-runs queued next:
> 1. **Hidden Timestamp-Masked Overlap (Part B Pilot):** Leading `[YYYY-MM-DD HH:MM:SS]` timestamps caused legacy `LeakageGuard` to print `0.0%` overlap on the private bilingual pilot split. Stripping timestamps reveals **`222 / 225` (`98.7%`)** eval prompts appeared verbatim (different tone/timestamp) in `sft_train.jsonl`, and **`98 / 225` (`43.6%`)** shared the exact same target JSON.
> 2. **Non-i.i.d. Duplicated Eval Prompts (Part B Pilot):** Legacy `225`-row eval set contained only **`144` unique stripped prompts** (`71` unique in `EN N=112`), narrowing row-level CIs and `p`-values.
> 3. **Unsloth Default `packing=True` SFT Data Loss:** In archived `Exp 3`, `v2.2 Hybrid`, and `Exp 4`, Unsloth packed ~5.6 conversations per row, after which `mask_to_final_response_only` zeroed loss on the first ~4–5 conversations (~82% of SFT rows). Fixed via explicit **`"packing": False`** in `qlora.py`.
> 4. **Missing 3-Way Split & Adaptive Test Feedback:** Legacy runs fed `eval_rows` failure logs into the Inquisitor and performed checkpoint rollback on `eval_rows`. Fixed via strict **3-way grouped `train / val / locked test`** splitting in `dataset_builder.py` and `orchestrator.py`.
> 5. **`glaive-v2` Logging & Quality Issues (Part A Pilot):** Archived `Exp 4` trained on **`591` post-guard rows** (not `1,200`), and a `--resume` bug logged `inquisitor_pairs=0` on `without_ref L2` (actual on-disk count: **`19/20`**). Collapse was driven by **`18/19` off-catalog hallucinated tool names** when ungrounded. Raw `glaive-v2` also had 40× tool skew and synonym collisions (`search_recipe` vs. `search_recipes`) — both fixed in `prepare_tool_calling.py`.
> 6. **Sampling Jitter & Mixed GPUs:** Archived runs used `temperature=0.1` (~3-row jitter). Fixed to greedy `eval_temperature: 0.0` + deterministic `seed`. Every table below explicitly tags its GPU.

---

## Part A — Reproducible Open-Source Benchmarks *(Apache-2.0, Deterministic, Zero LLM Judge)*

### A.1 Function Calling (`glaiveai/glaive-function-calling-v2`)

Our audit of raw `glaive-v2` uncovered **40× class skew** (`calculate_discount=119` vs. `convert_temperature=3`), **24/25 tools with mutated schemas**, **ambiguous synonym collisions** (`search_recipes`/`search_recipe`, `get_news_headlines`/`get_news`), and **50.8% fuzzy template overlap** (`Jaccard >= 0.80`).

**Fixed Canonical Repro Pipeline (`prepare_tool_calling.py`):**
- Deduplicates via `normalize_text`, enforces 1 canonical schema per tool, removes synonym tool collisions (`_are_synonym_tools`, including `-ed` and `-ie/-ies/-y` stems such as `calculate_discount`/`calculate_discounted_price` and `search_movie`/`search_movies`), clusters near-duplicate templates (`Jaccard >= 0.80`) **before** splitting so every tool stays balanced (`top_k=12`, `720` train / `120` val / `240` locked test, `0` overlap), and enforces catalog membership & required args even when `sample.answer is None`.
- Refinement capped at **max 2 Inquisitor-Generator DPO loops** (`max_loops_per_model: 3`, `patience: 1`).

```bash
python examples/tool_calling_benchmark/prepare_tool_calling.py --out-dir data/tool_calling --top-k 12
minfit run examples/tool_calling_benchmark/experiment_with_ref.yaml --resume
```

*(Unified Track 1 ↔ Track 2 Reporting Structure: Clean Stage 1–2 re-runs evaluate **Open-Book All-12 Tools** for `qwen3.8:27b` Teacher, `qwen2.5:1.5b`, and `llama3.2:1b`, plus **Oracle 1-Tool** (with explicit JSON contract) and **Closed-Book** baselines, against **Closed-Book pure weights-only** students with zero runtime lookup.)*

**Audited Pilot Run (`top-k=25`, `591` post-guard train / `500` eval, `0/500` overlap, `L4 24 GB`, `-80.5%` sys tokens `184.7 → 36.0`):**
- **Oracle 1-Tool Full-Schema baselines (no fine-tuning, `L4`, given the exact 1 tool schema per row):** `llama3.2:1b` = **`27.6%`** `[23.8–31.6%]` (`214.1` avg prompt tok); `qwen2.5:1.5b` = **`88.4%`** `[85.4–91.0%]` (`203.6` avg prompt tok).

| `qwen2.5-1.5b` (`0.918 GB`, `~131 tok/s`, `219 ms` P95, `L4`) | Loop (Type) | Exact Match % (95% CI) | DPO Pairs (Inq On-Disk) | Δ vs. Prev (`+imp / -reg`, McNemar `p`) |
| :--- | :--- | :---: | :---: | :---: |
| **Shared** | `L0 (SFT)` | `48.20%` `[43.80–52.60%]` | — | baseline (compact SFT, `packing=True` bug) |
| **`with_ref`** *(`tool_catalog.json`)* | **`L1 (DPO+Inq)`** | **`58.40%`** `[54.00–62.60%]` | `193` (`14/19`) | **`+10.20%` (`+74/-23`, `p<1e-6`)** |
| **`with_ref`** *(`tool_catalog.json`)* | **`L2 (DPO+Inq)`** | **`57.20%`** `[52.80–61.40%]` | `175` (`17/20`) | `-1.20%` (`+32/-38`, `p=0.5501`) |
| **`without_ref`** *(no catalog)* | `L1 (DPO+Inq)` | `59.00%` `[54.80–63.20%]` | `199` (`18/19`) | `+10.80%` (`+76/-22`, `p<1e-6`) |
| **`without_ref`** *(no catalog)* | `L2 (DPO+Inq)` | `52.20%` `[47.80–56.60%]` | `178` (**`19/20`**)* | **`-6.80%` (`+30/-64`, `p=0.0007`)** |

*\*Correction:* Earlier report logged `0/20` on `without_ref L2` due to a `--resume` accounting bug (fixed). Actual on-disk count was `19/20` (`37/39 = 94.9%`). Collapse was caused by **`18/19` (`94.7%`) off-catalog hallucinated tool names** in ungrounded Loop 1 probes vs. `9/19` (`47.4%`) with catalog ref.

### A.2 Math Reasoning (`openai/gsm8k`)

Reproducible 3-way split (`train` / `val=200` / `test=250`, deterministic `#### <num>` exact match, `max_loops_per_model: 3`, `patience: 1`):

```bash
python examples/gsm8k_benchmark/prepare_gsm8k.py --out-dir data/gsm8k --train-size 1000 --val-size 200 --eval-size 250
minfit run examples/gsm8k_benchmark/experiment.yaml --resume
```

---

## Part B — Proprietary Production Benchmark *(Masked Bilingual 10-Role Edge Assistant)*

> **Dataset Description & Masking:** Real-world in-production bilingual assistant dataset with sensitive user strings, emails/tokens, and product branding masked.
> - **10 Roles:** 7 single-line JSON event roles (`assistant`, `cal_tracker`, `notes`, `romantic`, `secrets`, `travel`, `workout`) + 3 non-JSON roles (`casual`, `christian`, `multilingual` 2-section language tutor).
> - **2 Languages:** `English` + `Korean` (`multilingual` coaches EN→JA/ES/FR/KO and KO→EN/JA/ES).
> - **7 Tones:** `concise`, `casual`, `formal`, `supportive`, `loving`, `hype`, `roast`.
> - **Turn Regimes:** Single-turn, clean multi-turn, and adversarial prose-only history-poisoning turns.
> - **Next Clean Split (Stages 3–5):** Unseen balanced `val=60` (`3 EN + 3 KO` per role) & locked `test=200` (`10 EN + 10 KO` per role, `24` In-KB / `16` Out-of-KB / `160` Behavioral / `32` multi-turn / `17` poisoned), **`exact=0, fuzzy=0` stripped-timestamp overlap**, zero `Ref:` in student prompts, `answer=None`, `--no-reference-answer` blind `qwen3.8:27b` judge.

### B.1 Archived Pilot Headline & Self-Judge Blindness Audit (`N=225`, `L40S 48 GB`)

| Model *(Eff. / Total Params, GPU)* | N | Gate-1 % | Gate-2 % (95% CI) | Agree vs. Orig `gemma4:31b` Judge (`κ`) |
| :--- | :---: | :---: | :---: | :---: |
| **`Gemma-4 31B`** *(Teacher, Open-Book Full, 533 tok, L40S)* | 225 | `97.33%` | **`92.89%`** `[89.33–96.00%]` | `91.6%` (`κ = 0.493`) |
| **`Gemma-4 E4B`** *(4.5B / 8.0B, Base Open-Book Full, 515 tok, L40S)* | 225 | `84.44%` | **`55.56%`** `[48.89–61.78%]` | N/A *(prev. ungraded)* |
| **`Gemma-4 E4B`** *(4.5B / 8.0B, Weights-Only L1, 155 tok, L40S)* | 225 | `96.44%` | **`63.11%`** `[56.44–69.33%]` | **`70.2%` (`κ = 0.245`)** |
| **`Gemma-4 E4B`** *(4.5B / 8.0B, Weights-Only L0, 155 tok, L40S)* | 225 | `96.00%` | **`62.67%`** `[56.44–68.89%]` | `71.1%` (`κ = 0.280`) |
| **`Gemma-4 E4B`** *(4.5B / 8.0B, Weights-Only L1, 155 tok, GTX 1060)* | 225 | `97.33%` | **`64.00%`** `[57.78–69.78%]` | N/A *(prev. ungraded)* |
| **`Gemma-4 E2B`** *(2.3B / 5.15B, Weights-Only L2, 155 tok, L40S)* | 225 | `92.00%` | **`63.11%`** `[56.44–69.33%]` | `74.2%` (`κ = 0.371`) |
| **`Llama-3.2 1B`** *(1.2B, Weights-Only L0, 155 tok, L40S)* | 225 | `69.78%` | **`31.11%`** `[24.89–37.34%]` | `83.1%` (`κ = 0.642`) |

### B.2 Per-Role Breakdown *(All 10 Roles Separately, Blind `qwen3.8:27b`, Pilot `N=225`)*

| Role | N | `31B-Full` | `Base-E4B-Full` | `E4B-L1` *(4.5B/8.0B)* | `E2B-L2` *(2.3B/5.15B)* | Failure Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`assistant`** | `24` | `91.7%` | `54.2%` | **`95.8%`** | **`100.0%`** | Strong schema & relative dates |
| **`cal_tracker`** | `61` | **`95.1%`** | `44.3%` | `34.4%` | `19.7%` | Dense macro/calorie memorization gap |
| **`casual`** | `19` | `100.0%` | `89.5%` | **`100.0%`** | **`100.0%`** | Solved on-device |
| **`christian`** | `23` | `100.0%` | `95.7%` | `78.3%` | `87.0%` | Verbatim scripture typos (esp. KO) |
| **`multilingual`** | *queued* | *Stage 3* | *Stage 3* | *Stage 5* | *Stage 4* | 2-section tutor (`N=20` in clean test) |
| **`notes`** | `16` | `93.8%` | `68.8%` | **`93.8%`** | **`100.0%`** | Solved on-device |
| **`romantic`** | `23` | `100.0%` | `47.8%` | **`91.3%`** | **`100.0%`** | Solved on-device |
| **`secrets`** | `14` | `92.9%` | `35.7%` | **`85.7%`** | `78.6%` | Strong masked-token handling |
| **`travel`** | `3` | `0.0%` | `66.7%` | `66.7%` | `33.3%` | Underpowered (`N=3`; `N=20` next) |
| **`workout`** | `42` | **`85.7%`** | `40.5%` | `26.2%` | `38.1%` | MET/duration scaling gap |

### B.3 Per-Language & Per-Tone Breakdown *(Blind `qwen3.8:27b`, Pilot `N=225`)*

| Slice | `31B-Full` | `Base-E4B-Full` | `E4B-L1` | `E2B-L2` |
| :--- | :---: | :---: | :---: | :---: |
| **English** (`N=112`) | `92.9%` | `60.7%` | `68.8%` | `65.2%` |
| **Korean** (`N=113`) | `92.9%` | `50.4%` | `57.5%` | `61.1%` |
| **Tone: `supportive`** (`N=40`) | `100.0%` | `65.0%` | `70.0%` | `70.0%` |
| **Tone: `loving`** (`N=31`) | `87.1%` | `58.1%` | `74.2%` | `64.5%` |
| **Tone: `formal`** (`N=28`) | `92.9%` | `50.0%` | `64.3%` | `67.9%` |
| **Tone: `hype`** (`N=37`) | `94.6%` | `51.4%` | `62.2%` | `67.6%` |
| **Tone: `concise`** (`N=28`) | `89.3%` | `42.9%` | `60.7%` | `50.0%` |
| **Tone: `roast`** (`N=32`) | `87.5%` | `59.4%` | `56.3%` | `62.5%` |
| **Tone: `casual`** (`N=29`) | `96.6%` | `58.6%` | `51.7%` | `55.2%` |

![Blind Cross-Family Judge and Learned-Weights Memorization Boundary](figures/fig1_pareto_frontier.png)
*(Archived v1 Pilot Figure — will be regenerated after Stages 1–5B)*

### B.4 Controlled Inquisitor Ablation & Archived Local-Lookup Pilot (`EN N=112`, `L4 24 GB`, Pilot)

*(Caveat: Unsloth default `packing=True` discarded ~82% of Loop 0 SFT rows; re-run queued with `packing=False` and max 2 DPO/Inq loops.)*

| Experiment & Arm | Pass Rate (95% CI) | Gate-1 % | Speed | DPO Pairs (Inq) | Δ vs. Loop 0 (`+imp / -reg`, McNemar `p`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`E2B` Shared `L0 (SFT)`** | `66.07%` `[57.14–74.11%]` | `88.39%` | `111.8 tok/s` | — | baseline |
| **`E2B` Arm A `L2 (Mined DPO)`** | `70.54%` `[60.71–78.57%]` | `90.18%` | `110.4 tok/s` | `69` (`0`) | `+4.46%` (`+11/-6`, `p=0.3323`) |
| **`E2B` Arm B `L2 (DPO+Inq)`** | **`76.79%`** `[67.86–84.82%]` | **`95.54%`** | `112.1 tok/s` | `73` (`2/5`) | **`+10.71%` (`+16/-4`, `p=0.0118`)** |
| **`E4B` Hybrid `L0 (SFT)`** | `75.00%` `[66.96–83.04%]` | `98.21%` | `62.3 tok/s` | — | baseline |
| **`E4B` Hybrid `L2 (DPO+Inq)`** | **`89.29%`** `[83.04–94.64%]` | **`99.11%`** | `61.5 tok/s` | `46` (`5/8`) | **`+14.29%` (`+18/-2`, `p=0.0004`)** |

![Controlled Inquisitor Ablation and Public glaive-v2 Benchmark](figures/fig2_inquisitor_ablation.png)
*(Archived v1 Pilot Figure — will be regenerated after Stages 1–5B)*

### B.5 4-Quantization Cliff (`Hybrid E4B L2`, `EN N=112`, `L4 24 GB`, `qwen3.8:27b`)

| Quantization | Size (vs. `Q8_0`) | Gate-1 % | Gate-2 % (95% CI) | Speed | P95 Latency | Regime |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Q8_0`** | `7.456 GB` (`—`) | `98.21%` | **`88.39%`** `[82.14–93.75%]` | `42.3 tok/s` | `8.57 s` | 8-bit reference |
| **`Q4_K_M`** *(default)* | `4.965 GB` (`-33.4%`) | **`99.11%`** | **`86.61%`** `[79.46–92.86%]` | **`61.8 tok/s` (`1.46×`)** | `6.77 s` | **Pareto knee** |
| **`Q4_0`** | `4.830 GB` (`-35.2%`) | `96.43%` | **`77.68%`** `[69.64–84.82%]` | `66.2 tok/s` | `6.40 s` | **Silent `-8.9 pts` Gate-2 drop** |
| **`Q3_K_M`** | `4.521 GB` (`-39.4%`) | **`59.82%`** | **`40.18%`** `[31.25–49.11%]` | `70.4 tok/s` | **`8.44 s`** | **3-bit cliff + worse P95!** |

### B.6 Router Audit Disclosure (`Exp 2`, Archived Pilot)

> [!CAUTION]
> Archived `Exp 2` probed **`train_rows[:600]`** (in-sample), shared **`213/225` (`94.7%`)** stripped prompts with `eval_set.jsonl`, split `180/223` repeated prompts across its calibration fold, trained on biased `gemma4:31b` labels (`κ = 0.245`), and truncated prompts at `max_length: 64`. Even so, EN within-language AUC stayed near chance (`0.483–0.522`), and temperature scaling worsened DistilBERT ECE (`0.1375 → 0.1423`). Fixed in `main` (`val`-out-of-sample probing, grouped calibration split, `max_length: 128`, non-oracle `cloud_quality_pct`).

![4-Quantization Pareto Cliff and Metadata Router Ablation](figures/fig3_quant_cliff_and_router.png)
*(Archived v1 Pilot Figure — will be regenerated after Stages 1–5B)*

### B.7 Consumer Edge GPU Profiling (`GTX 1060 6 GB`)

Exported `Q4_K_M` **`Gemma-4 E4B`** (`4.97 GB` text-only GGUF, `100.0%` GPU offload, `2.96 GB` active VRAM via `/api/ps`; `31B` teacher OOMs on `6 GB`):

| Prompt Regime (`N=25`, GTX 1060) | Avg Tokens | Prefill P50 / P95 | TTFT P50 / P95 (Mean) | Decode P50 | E2E P50 / P95 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Compact Student Prompt** | **`148.3 (-68.9%)`** | **`200.8 / 303.8 ms`** | **`230.7 / 318.4 ms`** (`241.3 ms`) | **`28.3 tok/s`** | **`3.25 / 15.69 s`** |
| **Full Teacher Prompt** | `476.7` | `475.8 / 895.4 ms` | `496.9 / 924.8 ms` (`567.2 ms`) | `28.1 tok/s` | `4.22 / 17.33 s` |

![Consumer Edge GPU Profiling on GTX 1060 6 GB](figures/fig4_edge_gtx1060.png)
*(Archived v1 Pilot Figure — will be regenerated after Stages 1–5B)*

---

## C. Staged Credit-Saving Re-Run Protocol *(Stop & Verify After Each Stage)*

| Stage | Track & Scope | Max Loops | Est. Time (`L4`) | Gate Check |
| :--- | :--- | :---: | :---: | :--- |
| **Stage 0** | Setup, preflight tests (`packing=False`, 3-way split), Ollama + `qwen3.8:27b` | — | ~4 min | `STAGE 0 GATE: PASS` |
| **Stage 1** | **Track 1 (`glaive-v2`):** 12 cluster-split balanced canonical tools (`train=720 / val=120 / test=240`) + **Open-Book** (All-12 & Oracle 1-Tool) & **Closed-Book** Baselines (`llama3.2:1b`, `qwen2.5:1.5b`, `qwen3.8:27b` Teacher) | — | ~10–12 min | `0%` overlap, all 12 tools >= 15 train, 7 baselines |
| **Stage 2** | **Track 1 (`glaive-v2`):** **Closed-Book** pure weights-only `qwen2.5-1.5b` (`with_ref`, `no_inquisitor` plain DPO control, `without_ref`) + locked `L0 SFT` & Open-Book McNemar table | **2 DPO+Inq** (`patience=1`) | ~18–25 min | Locked `test (N=240)` mirror table |
| **Stage 3** | **Track 2 (10-Role EN+KO):** `multilingual` SFT seed (`gemma4:31b` teacher, `upsample=2`) + 3-model `2×2` baselines (`Base-E2B`, `Base-E4B`, `31B`, `--num-ctx 4096`) + blind `qwen3.8:27b` judge | — | ~30–35 min | Role × Lang × Tone baseline table |
| **Stage 4** | **Track 2 (10-Role EN+KO):** Student A (`gemma4-e2b`, `2.3B/5.15B`, `gemma4:31b` teacher / `qwen3.8:27b` judge) + locked `L0` vs. best | **2 DPO+Inq** (`patience=1`) | ~20–25 min | Locked `test (N=200)` vs. Stage 3 |
| **Stage 5** | **Track 2 (10-Role EN+KO):** Student B (`gemma4-e4b`, `4.5B/8.0B`) + locked `L0` vs. best + Final Judge + Human Audit CSV | **2 DPO+Inq** (`patience=1`) | ~25–35 min | Final Role × Lang × Tone + `human_audit_sheet.csv` |
| **Stage 5B** | **Quantization Cliff:** Greedy (`temp=0.0`) 4-quant sweep (`Q8_0 / Q4_K_M / Q4_0 / Q3_K_M`) on locked `N=200` + blind judge + Download Zip | — | ~12–18 min | 4-quant table + `minfit_paper_suite_results.zip` |
