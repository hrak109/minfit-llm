# Empirical Benchmarks & Methodological Audit

Complete locked-test evaluation results organized into **two clearly separated tracks** — (A) **Reproducible Open-Source Benchmarks** and (B) **Proprietary Production Benchmark (Masked Bilingual 10-Role Edge Assistant, `v2.4`)** — alongside exact statistical tests, 6-quantization + `imatrix` sweep, consumer edge GPU profiling, deterministic verifier vs. LLM-judge audit, and a collapsed historical v1 self-audit appendix ([back to README](../README.md)).

> [!NOTE]
> **Experimental Setup:** All headline numbers below come from our clean, greedy (`temperature=0.0`), 3-way locked-test suite with **`gemma4:31b`** as the teacher, **`qwen3.8:27b`** as the independent cross-family judge (`--no-reference-answer`, paired with the deterministic Python `±20%` `In-KB` verifier), and student models spanning `1.2B–4.5B` effective parameters (`Llama-3.2 1B`, `Qwen-2.5 1.5B`, `Gemma-4 E2B` `[2.3B eff. / 5.15B total]`, `Gemma-4 E4B` `[4.5B eff. / 8.0B total]`). **Zero runtime lookup:** deployed students run pure learned weights. `minfit-llm` itself is model-agnostic.

---

## Part A — Reproducible Open-Source Benchmarks *(Apache-2.0, Deterministic, Zero LLM Judge)*

### A.1 Function Calling (`glaiveai/glaive-function-calling-v2`)

Auditing raw `glaive-v2` revealed 40× class skew, mutated schemas across 24/25 tools, synonym tool collisions (`search_movie`/`search_movies`, `calculate_discount`/`calculate_discounted_price`), and 50.8% fuzzy template overlap. Our canonical pipeline (`prepare_tool_calling.py`) enforces single canonical schemas, synonym deduplication, greedy-leader template clustering **before** splitting, and balanced quotas across **12 mutually exclusive tools**: **`467` train / `47` val / `94` locked test** (`59` leakage-dropped train rows, `0` val/test overlap; system prompt reduced **`-82.2%`**, `202.8 → 36.0` tokens).

```bash
python examples/tool_calling_benchmark/prepare_tool_calling.py --out-dir data/tool_calling --top-k 12
minfit run examples/tool_calling_benchmark/experiment_with_ref.yaml --resume
```

#### Locked-Test Baselines & Pure Closed-Book Distillation (`N=94`, `L4 24 GB`, Greedy `temp=0.0`)

| Model | Regime *(Runtime Schema)* | Avg Prompt Tok | Exact Match % (95% CI) | Speed | P95 Latency |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Teacher-27B`** (`qwen3.8:27b`, 0-shot) | Open-Book All-12 | `934.3` | `82.98%` `[74.47–90.43%]` | `44.9 tok/s` | `1,655.7 ms` |
| **`Base-Qwen1.5B`** (0-shot) | Open-Book All-12 | `917.3` | `82.98%` `[75.53–90.43%]` | `178.0 tok/s` | `206.6 ms` |
| **`Base-Qwen1.5B`** (0-shot, gold tool*) | Oracle 1-Tool* | `230.8` | `89.36%` `[82.98–95.74%]` | `179.4 tok/s` | `183.2 ms` |
| **`Base-Qwen1.5B`** (0-shot) | Closed-Book | `73.3` | `5.32%` `[1.06–10.64%]` | `180.9 tok/s` | `195.3 ms` |
| **`Base-Llama1B`** (0-shot) | Open-Book All-12 | `926.5` | `0.00%` `[0.00–0.00%]` | `154.5 tok/s` | `1,069.6 ms` |
| **`Base-Llama1B`** (0-shot, gold tool*) | Oracle 1-Tool* | `241.0` | `43.62%` `[34.04–53.19%]` | `158.7 tok/s` | `1,043.1 ms` |
| **`Base-Llama1B`** (0-shot) | Closed-Book | `83.5` | `7.45%` `[2.13–13.83%]` | `161.0 tok/s` | `1,028.2 ms` |
| **`minfit Qwen-2.5 1.5B` (`with_ref`, `0.918 GB`)** | **Closed-Book (0 lookup)** | **`73.3 (-92.0%)`** | **`85.11%`** `[77.66–91.49%]` | `128.1 tok/s` | `241.8 ms` |
| **`minfit Qwen-2.5 1.5B` (`no_inquisitor`, `0.918 GB`)** | **Closed-Book (0 lookup)** | **`73.3 (-92.0%)`** | **`86.17%`** `[78.72–92.55%]` | `128.3 tok/s` | `231.4 ms` |
| **`minfit Qwen-2.5 1.5B` (`without_ref`, `0.918 GB`)** | Closed-Book (ungrounded) | `73.3 (-92.0%)` | `82.98%` `[75.53–90.43%]` | `127.4 tok/s` | `242.2 ms` |

*\*Oracle 1-Tool hands the model the single gold tool schema per query (upper-bound reference). All three distilled arms share the identical Loop 0 SFT adapter; `with_ref` and `no_inquisitor` hit `marginal_stop` at `val = 91.49%` and selected Loop 0 (`1`-row Q4 export jitter explains `85.11%` vs. `86.17%`), while ungrounded `without_ref` rose on `val` (`91.49% → 93.62%`) and selected Loop 1 — regressing **`-3.19 pts`** on locked `test` (`86.17% → 82.98%`).*

#### Exact Two-Sided McNemar Tests (`glaive-v2` Locked Test `N=94`)

| Comparison | Paired Δ (95% Bootstrap CI) | `+imp / -reg` | Exact `p`-value |
| :--- | :---: | :---: | :---: |
| `with_ref` (`85.11%`) vs. `Base-Qwen1.5B-ClosedBook` (`5.32%`) | **`+79.79%`** `[+71.28, +87.23]` | `+75 / -0` | **`1.288e-17`** |
| `with_ref` (`85.11%`) vs. `Teacher-27B-OpenBook-All12` (`82.98%`) | `+2.13%` `[-3.19, +8.51]` | `+5 / -3` | `0.7266` |
| `with_ref` (`85.11%`) vs. `Base-Qwen1.5B-OpenBook-All12` (`82.98%`) | `+2.13%` `[-6.38, +9.60]` | `+8 / -6` | `0.7905` |
| `with_ref` (`85.11%`) vs. `Base-Qwen1.5B-Oracle-1Tool` (`89.36%`) | `-4.26%` `[-10.64, +2.13]` | `+3 / -7` | `0.3438` |
| `no_inquisitor` (`86.17%`) vs. `with_ref` (`85.11%`) | `+1.06%` `[+0.00, +3.19]` | `+1 / -0` | `1.0` |
| `with_ref` (`85.11%`) vs. `without_ref` (`82.98%`) | `+2.13%` `[-3.19, +7.45]` | `+4 / -2` | `0.6875` |

![Track 1 Public glaive-v2 Benchmark and Val vs Locked-Test Overfitting Audit](figures/fig2_inquisitor_ablation.png)

### A.2 Math Reasoning (`openai/gsm8k`)

Reproducible 3-way split (`train=1000` / `val=200` / `test=250`, exact `#### <num>` match, `max_loops_per_model: 3`, `patience: 1`). Verified 0-shot baselines (`A100 40 GB`, greedy `temp=0.0`, `N=250`): `Llama-3.2 1B` = **`40.0%`** (`100/250`), `Qwen-2.5 1.5B` = **`39.2%`** (`98/250`).

```bash
python examples/gsm8k_benchmark/prepare_gsm8k.py --out-dir data/gsm8k --train-size 1000 --val-size 200 --eval-size 250
minfit run examples/gsm8k_benchmark/experiment.yaml --resume
```

---

## Part B — Proprietary Production Benchmark *(Masked Bilingual 10-Role Edge Assistant, `v2.4`)*

> **Dataset & Strict Separation:** Real-world in-production bilingual assistant dataset with sensitive user strings, entities, and product branding masked:
> - **10 Roles:** 7 single-line JSON roles (`assistant`, `cal_tracker`, `notes`, `romantic`, `secrets`, `travel`, `workout`) + 3 non-JSON roles (`casual`, `christian`, `multilingual` 2-section language tutor).
> - **2 Languages:** `English` (`N=100`) + `Korean` (`N=100`). **7 Tones:** `casual`, `concise`, `formal`, `hype`, `loving`, `roast`, `supportive`.
> - **Turn Regimes:** `168` single-turn + `15` clean multi-turn + `17` adversarial prose-only poisoned-history turns.
> - **Split & Leakage Audit (`v2.4`):** `3,231` train (`2,209` teacher rows [incl. `294` multilingual] + `1,022` deterministic reference drills — `1,634 EN / 1,597 KO`) / `120` val (`6 EN + 6 KO` per role) / **`200` locked unseen test** (`10 EN + 10 KO` per role; `24` In-KB numeric / `16` Out-of-KB numeric / `160` behavioral). Stripped-timestamp overlap: **`exact=0, fuzzy=0`** across all 4 split pairs (`val↔test`, `train↔val`, `train↔test`, `extra_dpo↔val+test`).
> - **Cross-Family Zero-Circularity Judging:** `gemma4:31b` teacher → `gemma4-e2b`/`e4b` students → model-blind **`qwen3.8:27b`** judge (`--no-reference-answer`) + deterministic Python `±20%` `In-KB` verifier (`verify_numeric_facts()`). Inter-run agreement between blind `qwen3.8:27b` and in-loop judge on `v2.4` students: **`97.0%–99.0%` (`κ = 0.908–0.972`)**.
> - **Single-Hardware Execution:** All 6 baselines, both distilled students, and the full 6-quant + `imatrix` sweep ran on a single **`A100 40 GB`** (`temp=0.0`, timed eval `workers=1`, stateless `judge_workers=4`).

### B.1 Unified Headline Results (`N=200` Locked Test, `A100 40 GB`, Greedy `temp=0.0`)

| Model *(Eff. / Total Params)* | Size (`GiB`) | Prompt Tok | Gate-1 % | **Gate-2 % (95% CI)** | EN (`n=100`) | KO (`n=100`) | Clean MT (`n=15`) | Poisoned (`n=17`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`31B-OpenBook`** *(Teacher + ref DB)* | `~19 GiB` | `419.0` | `98.00%` | **`92.00%`** `[88.00–95.50%]` | `93.0%` | `91.0%` | `100.0%` | **`94.1%`** |
| **`31B-ClosedBook`** *(Teacher, no DB)* | `~19 GiB` | `400.8` | `99.50%` | **`85.50%`** `[80.00–90.00%]` | `88.0%` | `83.0%` | `100.0%` | `76.5%` |
| **`Base-E4B-OpenBook`** *(4.5B / 8.0B, mult.)* | `6.13 GiB` | `415.0` | `83.50%` | `64.00%` `[57.50–71.00%]` | `62.0%` | `66.0%` | `80.0%` | `47.1%` |
| **`Base-E4B-ClosedBook`** *(4.5B / 8.0B, mult.)* | `6.13 GiB` | `396.8` | `83.50%` | `56.00%` `[49.00–63.00%]` | `52.0%` | `60.0%` | `80.0%` | `35.3%` |
| **`Base-E2B-OpenBook`** *(2.3B / 5.15B, mult.)* | `Q4_K_M` | `415.0` | `71.50%` | `49.50%` `[43.00–56.50%]` | `46.0%` | `53.0%` | `53.3%` | `17.6%` |
| **`Base-E2B-ClosedBook`** *(2.3B / 5.15B, mult.)* | `Q4_K_M` | `396.8` | `70.50%` | `45.00%` `[38.00–51.51%]` | `39.0%` | `51.0%` | `46.7%` | `17.6%` |
| **`v2.4-E2B` `Q4_K_M` (`L0` SFT)** | `3.19 GiB` | **`147.7`** | `97.50%` | **`77.50%`** `[71.00–83.50%]` | `79.0%` | `76.0%` | `93.3%` | `70.6%` |
| **`v2.4-E4B` `Q4_K_M` (`L0` SFT)** | `4.97 GiB` | **`147.7`** | **`99.00%`** | **`81.00%`** `[75.50–86.00%]` | `83.0%` | `79.0%` | `86.7%` | `76.5%` |
| **`v2.4-E4B` `Q4_K_M` (`L2` naive)** | `4.97 GiB` | **`147.7`** | `99.00%` | `77.50%` `[71.50–83.00%]` | `77.0%` | `78.0%` | **`100.0%`** | `82.3%` |
| **`v2.4-E4B` `imatrix-Q4_K_M` (`L2`)** | **`4.97 GiB`** | **`147.7`** | **`99.00%`** | **`84.50%`** `[79.50–89.50%]` | **`84.0%`** | **`85.0%`** | **`100.0%`** | `82.3%` |
| **`v2.4-E4B` `Q5_K_M` (`L2`)** | `5.36 GiB` | **`147.7`** | `98.50%` | **`85.50%`** `[80.00–90.00%]` | `85.0%` | `86.0%` | `93.3%` | `82.3%` |
| **`v2.4-E4B` `Q8_0` (`L2`)** | `7.45 GiB` | **`147.7`** | `99.00%` | **`87.00%`** `[82.00–91.50%]` | `87.0%` | `87.0%` | **`100.0%`** | **`88.2%`** |
| **`v2.4-E4B` `Q8_0` (`L0` SFT)** | **`7.46 GiB`** | **`147.7`** | **`99.50%`** | **`88.50%`** `[83.50–92.50%]` | **`88.0%`** | **`89.0%`** | **`100.0%`** | **`88.2%`** |

*Baseline speeds (`A100 40 GB`): `31B-OB` `78.5 tok/s` (`4,803 ms` P95), `31B-CB` `78.3 tok/s` (`4,794 ms` P95), `Base-E4B-OB` `185.2 tok/s` (`1,682 ms` P95), `Base-E2B-OB` `208.0 tok/s` (`1,583 ms` P95). Validation-to-test trajectories (`val N=120`): `E2B` kept Loop 0 SFT (`76.7% → 75.0%`, `marginal_stop` at `L1`); `E4B` rose `77.5% → 80.0% → 80.0%` on `val` (`63p/3inq`, `65p/6inq`, `marginal_stop`) while drifting `81.0% → 77.5%` at naive `Q4_K_M` on locked `test` (`p = 0.167`). DPO improved Multi-Turn/Poisoned-History robustness (`81.3% → 90.6%` at `Q4_K_M`, `93.8%` at `Q8_0`) and `christian` (`60% → 80%`) at a slight trade-off on memorized single-turn numeric recall.*

### B.2 Key Exact Two-Sided McNemar Tests (`N=200` Locked Test)

| Comparison | Paired Δ (95% Bootstrap CI) | `+imp / -reg` | Exact `p`-value |
| :--- | :---: | :---: | :---: |
| **`E4B-L0 Q8_0`** (`88.5%`) vs. **`31B-OpenBook`** (`92.0%`) | `-3.50%` `[-8.50, +1.50]` | `+8 / -15` | `0.2100` *(no sig. gap)* |
| **`E4B-L0 Q8_0`** (`88.5%`) vs. **`31B-ClosedBook`** (`85.5%`) | `+3.00%` `[-2.50, +9.00]` | `+19 / -13` | `0.3771` |
| **`E4B-L0 Q8_0`** (`88.5%`) vs. `Base-E4B-OpenBook` (`64.0%`) | **`+24.50%`** `[+16.50, +32.50]` | `+65 / -16` | **`3.641e-08`** |
| **`E4B-L0 Q8_0`** (`88.5%`) vs. `Base-E4B-ClosedBook` (`56.0%`) | **`+32.50%`** `[+24.50, +40.50]` | `+76 / -11` | **`4.211e-13`** |
| **`E4B-Q8_0` (L2)** (`87.0%`) vs. `31B-OpenBook` (`92.0%`) | `-5.00%` `[-10.00, +0.00]` | `+7 / -17` | `0.0639` |
| **`E4B-imatrix-Q4_K_M`** (`84.5%`) vs. **`E4B-Q4_K_M` (naive)** (`77.5%`) | **`+7.00%`** `[+2.50, +12.00]` | `+20 / -6` | **`0.00936`** *(21-pair Holm `0.112`)* |
| **`E4B-imatrix-Q4_K_M`** (`84.5%`) vs. `31B-ClosedBook` (`85.5%`) | `-1.00%` `[-7.00, +5.00]` | `+17 / -19` | `0.8679` *(no sig. gap)* |
| **`E4B-imatrix-Q4_K_M`** (`84.5%`) vs. `Base-E4B-OpenBook` (`64.0%`) | **`+20.50%`** `[+12.49, +29.00]` | `+64 / -23` | **`1.265e-05`** |
| **`E4B-imatrix-Q4_K_M`** (`84.5%`) vs. `31B-OpenBook` (`92.0%`) | `-7.50%` `[-13.00, -1.50]` | `+10 / -25` | `0.0167` |
| **`E4B-Q5_K_M`** (`85.5%`) vs. `31B-ClosedBook` (`85.5%`) | `+0.00%` `[-5.50, +5.50]` | `+16 / -16` | `1.0` |
| **`E2B-L0 Q4_K_M`** (`77.5%`) vs. `Base-E4B-OpenBook` (`64.0%`) | **`+13.50%`** `[+4.50, +22.50]` | `+53 / -26` | **`0.00318`** *(Holm `0.035`)* |
| **`E2B-L0 Q4_K_M`** (`77.5%`) vs. `Base-E2B-OpenBook` (`49.5%`) | **`+28.00%`** `[+19.00, +37.00]` | `+77 / -21` | **`<1e-6`** |
| `31B-ClosedBook` (`85.5%`) vs. `31B-OpenBook` (`92.0%`) | **`-6.50%`** `[-10.50, -2.50]` | `+2 / -15` | **`0.00235`** *(Holm `0.028`)* |
| `E4B-L0 Q8_0` (`88.5%`) vs. `E4B-Q4_K_M` (`77.5%`) | **`+11.00%`** `[+6.00, +16.00]` | `+26 / -4` | **`5.948e-05`** *(Holm `0.00089`)* |
| `E4B-Q4_0` (`82.5%`) vs. `E4B-Q3_K_M` (`49.0%`) | **`+33.50%`** `[+26.00, +41.00]` | `+74 / -7` | **`3.167e-15`** |

### B.3 Knowledge-Base Coverage Breakdown (`In-KB` vs. `Out-of-KB` vs. `Behavioral`)

| Model | In-KB Numeric (`n=24`) | Out-of-KB Numeric (`n=16`) | Non-Numeric Behavioral (`n=160`) |
| :--- | :---: | :---: | :---: |
| **`31B-OpenBook`** *(runtime DB)* | **`83.33%`** | `100.00%` | `92.50%` |
| **`31B-ClosedBook`** *(no DB)* | `25.00%` | `100.00%` | **`93.12%`** |
| **`Base-E4B-OpenBook`** | `75.00%` | `81.25%` | `60.62%` |
| **`Base-E4B-ClosedBook`** | `12.50%` | `87.50%` | `59.38%` |
| **`v2.4-E2B-Locked` (`Q4_K_M`)** | `62.50%` *(2.5× 31B-CB)* | `87.50%` | `78.75%` |
| **`v2.4-E4B-L0-Locked` (`Q4_K_M`)** | `54.17%` | `100.00%` | `83.12%` |
| **`E4B-L0 Q8_0`** | **`70.83%`** *(2.8× 31B-CB)* | `93.75%` | **`90.62%`** |
| **`E4B-Q8_0` (`L2`)** | `66.67%` | `93.75%` | `89.38%` |
| **`E4B-Q5_K_M` (`L2`)** | `66.67%` | `100.00%` | `86.88%` |
| **`E4B-imatrix-Q4_K_M` (`L2`)** | `58.33%` | **`100.00%`** | `86.88%` |
| **`E4B-Q4_0` (`L2`)** | **`75.00%`** | `100.00%` | `81.88%` |
| **`E4B-Q4_K_M` (`L2`, naive)** | `41.67%` | `100.00%` | `80.62%` |
| **`E4B-Q3_K_M` (`L2`)** | `4.17%` | `50.00%` | `55.62%` |

![Pure Learned-Weights Distillation vs 2x2 Open/Closed Baselines on Track 2](figures/fig1_pareto_frontier.png)

### B.4 All-10-Role Breakdown (`n=20` per role, `10 EN / 10 KO`, Locked Test `N=200`)

| Role *(EN / KO)* | `31B-CB` | `31B-OB` | `Base-E4B-OB` | `E2B Q4_K_M` | `E4B Q4_K_M` | **`E4B imatrix-Q4`** | **`E4B-L0 Q8_0`** | `E4B Q3_K_M` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`assistant`** | `90%` (`90/90`) | `90%` (`90/90`) | `70%` (`70/70`) | `95%` (`100/90`) | **`100%`** (`100/100`) | **`100%`** (`100/100`) | **`100%`** (`100/100`) | `70%` (`60/80`) |
| **`cal_tracker`** | `55%` (`60/50`) | **`100%`** (`100/100`) | `85%` (`100/70`) | `80%` (`90/70`) | `70%` (`60/80`) | `85%` (`90/80`) | **`90%`** (`90/90`) | `5%` (`10/0`) |
| **`casual`** | `95%` (`100/90`) | `95%` (`100/90`) | `70%` (`60/80`) | `65%` (`60/70`) | `65%` (`70/60`) | `70%` (`70/70`) | `75%` (`70/80`) | `70%` (`70/70`) |
| **`christian`** | `80%` (`100/60`) | `80%` (`100/60`) | `95%` (`100/90`) | `60%` (`60/60`) | `80%` (`90/70`) | `75%` (`60/90`) | **`95%`** (`100/90`) | `35%` (`40/30`) |
| **`multilingual`** | **`90%`** (`90/90`) | `85%` (`90/80`) | `65%` (`60/70`) | `50%` (`40/60`) | `55%` (`50/60`) | `60%` (`50/70`) | `70%` (`70/70`) | `0%` (`0/0`) |
| **`notes`** | **`100%`** (`100/100`) | **`100%`** (`100/100`) | `50%` (`20/80`) | `95%` (`90/100`) | **`100%`** (`100/100`) | **`100%`** (`100/100`) | **`100%`** (`100/100`) | `90%` (`90/90`) |
| **`romantic`** | `90%` (`90/90`) | `90%` (`90/90`) | `25%` (`10/40`) | `85%` (`100/70`) | `90%` (`90/90`) | **`100%`** (`100/100`) | `95%` (`100/90`) | `85%` (`80/90`) |
| **`secrets`** | **`100%`** (`100/100`) | **`100%`** (`100/100`) | `50%` (`70/30`) | **`100%`** (`100/100`) | `65%` (`60/70`) | **`95%`** (`100/90`) | **`95%`** (`100/90`) | `55%` (`70/40`) |
| **`travel`** | **`100%`** (`100/100`) | **`100%`** (`100/100`) | `60%` (`50/70`) | `80%` (`80/80`) | `90%` (`90/90`) | **`95%`** (`100/90`) | **`95%`** (`90/100`) | `40%` (`50/30`) |
| **`workout`** | `55%` (`50/60`) | `80%` (`60/100`) | `70%` (`80/60`) | `65%` (`70/60`) | `60%` (`60/60`) | `65%` (`70/60`) | `70%` (`60/80`) | `40%` (`40/40`) |

### B.5 Per-Tone Breakdown (`N=200`, Blind `qwen3.8:27b`)

| Tone (`n`) | `31B-CB` | `31B-OB` | `Base-E4B-OB` | `E4B Q4_K_M` | **`E4B imatrix-Q4`** | `E4B-Q8_0` | **`E4B-L0 Q8_0`** | `E4B Q3_K_M` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`casual`** (`45`) | `86.7%` | `91.1%` | `71.1%` | `64.4%` | `71.1%` | `80.0%` | `80.0%` | `31.1%` |
| **`concise`** (`26`) | `84.6%` | `92.3%` | `53.9%` | `88.5%` | `96.2%` | `96.2%` | **`100.0%`** | `57.7%` |
| **`formal`** (`25`) | `80.0%` | `92.0%` | `64.0%` | `72.0%` | **`84.0%`** | **`84.0%`** | **`84.0%`** | `56.0%` |
| **`hype`** (`27`) | `88.9%` | `92.6%` | `63.0%` | `77.8%` | `85.2%` | `88.9%` | `88.9%` | `48.1%` |
| **`loving`** (`26`) | `92.3%` | `96.2%` | `53.9%` | `84.6%` | `88.5%` | `92.3%` | `92.3%` | `50.0%` |
| **`roast`** (`26`) | `80.8%` | `92.3%` | `61.5%` | `88.5%` | `88.5%` | `84.6%` | `84.6%` | `53.9%` |
| **`supportive`** (`25`) | `84.0%` | `88.0%` | `76.0%` | `76.0%` | `88.0%` | `88.0%` | **`96.0%`** | `60.0%` |

### B.6 Stage 5: 6-Quantization + `imatrix` Sweep (`N=200`, `A100 40 GB`)

| Quantization | Weight Size (`GiB`, vs. `Q8_0`) | Speed (`A100`) | P50 / P95 Latency | Gate-1 % | **Gate-2 % (95% CI)** | Runner Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E4B-L0 Q8_0`** *(SFT ceiling)* | `7.456 GiB` (`—`) | `105.1 tok/s` | `993.5 / 2,575.3 ms` | **`99.50%`** | **`88.50%`** `[83.50–92.50%]` | `0` |
| **`Q8_0` (`L2`)** | `7.454 GiB` (`—`) | `104.5 tok/s` | `1,017.6 / 2,606.5 ms` | `99.00%` | **`87.00%`** `[82.00–91.50%]` | `0` |
| **`Q5_K_M` (`L2`)** | `5.359 GiB` (`-28.1%`) | `115.5 tok/s` | `911.6 / 2,434.0 ms` | `98.50%` | **`85.50%`** `[80.00–90.00%]` | `0` |
| **`imatrix-Q4_K_M` (`L2`)** | **`4.966 GiB` (`-33.4%`)** | **`119.3 tok/s`** | `865.4 / 2,474.1 ms` | **`99.00%`** | **`84.50%`** `[79.50–89.50%]` | `0` |
| **`Q4_0` (`L2`)** | `4.830 GiB` (`-35.2%`) | `128.8 tok/s` | `833.2 / 2,186.1 ms` | `99.00%` | `82.50%` `[77.00–87.50%]` | `0` |
| **`Q4_K_M` (`L2`, naive)** | `4.965 GiB` (`-33.4%`) | `120.6 tok/s` | `910.2 / 2,553.6 ms` | `99.00%` | `77.50%` `[71.50–83.00%]` | `0` |
| **`Q3_K_M` (`L2`)** | `4.521 GiB` (`-39.4%`) | `124.2 tok/s` | `879.2 / 2,728.3 ms` | `82.50%` | **`49.00%`** `[42.00–56.00%]` | `1` |

*Key findings:*
1. **Domain-calibrated `imatrix-Q4_K_M`** (48 nutrition/workout chunks calibrated on `Q8_0` activations, applied to `L2` so all 6 Stage 5 quants share identical weights) recovers **`+7.00 pts`** over naive `Q4_K_M` at **identical `4.97 GiB` disk size** (`4.966` vs. `4.965 GiB`, exact McNemar `p = 0.00936`, 21-pair Holm `p_adj = 0.112`, `+20/-6`), restoring `In-KB` recall (`41.7% → 58.3%`), `cal_tracker` (`70% → 85%`), and `secrets` (`65% → 95%`).
2. **Gemma-4 PLE 3-bit cliff:** `Q3_K_M` (`4.521 GiB`) saves **only `-6.4%` (`0.31 GiB`)** vs. `Q4_0` (`4.830 GiB`) — far below the theoretical `25%` 4→3-bit drop because PLE/head tensors remain unquantized — yet drops **`-33.5 pts` vs. `Q4_0` (`p = 3.17e-15`)** and **`-38.0 pts` vs. `Q8_0` (`p < 1e-6`)**, collapsing `In-KB` to `4.2%`, `cal_tracker` to `5.0%`, and `multilingual` to `0.0%` with 1 runner error.
3. **Unit normalization & small-`n` `In-KB` variance:** All sizes above are normalized to binary `GiB` (`bytes / 1024³`; the original Stage 5 runner script mixed `GiB` for Unsloth exports with decimal `GB` for `llama-quantize`, fixed in the notebook for future runs). On the small `In-KB` slice (`n=24`, `±4.2 pts` per row), `Q4_0` (`18/24 = 75.0%`), `L0 Q8_0` (`17/24 = 70.8%`), and `Q8_0` (`16/24 = 66.7%`) differ by just 1–2 rows, whereas the overall `N=200` ranking is strictly monotonic (`88.5% > 87.0% > 85.5% > 84.5% > 82.5% > 77.5% > 49.0%`). Text-only distilled `E4B Q4_K_M` (`4.97 GiB`) is **`-19%` smaller** on disk than the official multimodal Ollama `gemma4:e4b` base (`6.13 GiB`).

![6-Quantization + imatrix Pareto Frontier and Selective Forgetting](figures/fig3_quant_cliff_and_router.png)

### B.7 Consumer Edge GPU Profiling (`GTX 1060 6 GB`)

Profiled a `4.965 GiB` `Gemma-4 E4B` `Q4_K_M` text-only GGUF checkpoint (from an earlier `v2.1` run sharing the identical `4.965 GiB` Gemma-4 E4B `Q4_K_M` architecture; `31B` teacher OOMs on `6 GB`) on `N=25` stratified prompts from the unseen 10-role test set (`num_ctx=2048`). Because Gemma-4's runtime places `~2.3 GB` of Per-Layer Embedding (PLE) lookup tables in host RAM, **`100.0%` of active transformer layers (`2.957 GB` via `/api/ps`, `4,969 MiB` peak `nvidia-smi`)** offload cleanly onto the 6 GB GPU:

| Prompt Regime (`N=25`, GTX 1060 6 GB) | Avg Tokens | Prefill P50 / P95 | TTFT P50 / P95 (Mean) | Decode P50 | E2E P50 / P95 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Compact Student Prompt** | **`142.1 (-70.3%)`** | **`207.6 / 289.9 ms`** | **`252.0 / 323.0 ms`** (`250.6 ms`) | **`27.6 tok/s`** | **`4.37 / 13.47 s`** |
| **Full Teacher + Ref Prompt** | `478.2` | `489.9 / 908.1 ms` | `509.5 / 936.7 ms` (`587.4 ms`) | `27.0 tok/s` | `5.19 / 11.03 s` |

![Consumer Edge GPU Profiling on GTX 1060 6 GB and v2.4 10-Role Accuracy Heatmap](figures/fig4_edge_gtx1060.png)

### B.8 Deterministic Verifier vs. LLM-Judge Audit & Human Audit Protocol

All reported Gate-2 scores above use raw, **unmodified** `qwen3.8:27b` verdicts. In `v2.4`, **100% of `In-KB` numeric rows (`py_unchecked = 0` across all 10 models)** passed through the deterministic Python `±20%` verifier before the LLM judge. Still, on `1–5` rows per model where Python **passed** the math and injected `[DETERMINISTIC PYTHON ARITHMETIC VERIFIED]`, `qwen3.8:27b` overrode the instruction — catching real non-arithmetic issues (e.g., `2 min` vs. `1.5 min` plank duration) alongside occasional false-negative math hallucinations (e.g., `"769 vs 766 exceeds ±20%"`):

| Model | Det. `In-KB` Fails | LLM `In-KB` Fails *(after Python pass)* | `py_unchecked` |
| :--- | :---: | :---: | :---: |
| **`31B-OpenBook`** | `0` | `1` | `0` |
| **`31B-ClosedBook`** | `15` | `3` | `0` |
| **`v2.4-E2B-Locked`** | `5` | `2` | `0` |
| **`v2.4-E4B-L0-Locked`** | `9` | `1` | `0` |
| **`E4B-L0 Q8_0`** | `4` | `3` | `0` |
| **`E4B-Q8_0` (`L2`)** | `3` | `4` | `0` |
| **`E4B-Q5_K_M` (`L2`)** | `5` | `3` | `0` |
| **`E4B-imatrix-Q4_K_M` (`L2`)** | `6` | `4` | `0` |
| **`E4B-Q4_K_M` (`L2`, naive)** | `8` | `5` | `0` |
| **`E4B-Q4_0` (`L2`)** | `5` | `0` | `0` |

*(Judge parse noise disclosure: exactly `1/200` (`0.5%`) row — `row_idx=33`, Korean `workout` — returned `judge_json_decode_error` / `judge_unparseable_output` on `v2.4-E4B-L0-Locked`, `v2.4-E4B-Locked`, and `E4B-Q4_K_M`; all other 13 evaluated runs including `E4B-L0 Q8_0`, `Q8_0`, `Q5_K_M`, `imatrix-Q4_K_M`, `Q4_0`, and all baselines had `0/200` judge parse errors. A 40-row model-blind `v2.4` human audit sheet `human_audit_sheet.csv` is archived alongside a deterministic scorer for human-vs-judge agreement and Cohen's κ calibration; **no synthetic/LLM labels are substituted** for human ratings — status: `0/40` human-scored.)*

### B.9 Limitations & Open Notes

- **Quantization noise can mask DPO checkpoint ranking:** On `v2.4`, naive `Q4_K_M` degraded `E4B` by `-11.0 pts` vs. `L0 Q8_0` — larger than the `SFT → DPO` delta itself. Evaluating loop selection at `Q8_0` or `imatrix-Q4_K_M` avoids premature loop discard.
- **Single-seed training & finite eval sample size:** Fine-tuning used a single fixed seed (`seed=42`) on a single GPU; Track 1 (`N=94`) and Track 2 (`N=200`) report exact McNemar tests and 2,000-resample bootstrap 95% CIs to reflect finite-sample uncertainty.
- **Vision projector dropped in text-only GGUF:** All Gemma-4 GGUF exports cover text-only inference (`vision_projector_dropped_text_only_gguf`).
- **Proprietary Track 2 reproducibility:** Track 2 data cannot be published for privacy; Track 1 (`glaive-v2` + `gsm8k`) provides full 1-command open-source reproducibility.

---

<details>
<summary><b>Appendix — Archived v1 & v2.3 Forensic Self-Audit (Historical, Superseded by v2.4)</b></summary>

Before running the final `v2.4` suite, forensic audits of our earlier runs uncovered seven methodological and prompt issues — **all fixed in `main` and verified in `v2.4`**:
1. **Timestamp-masked overlap (v1 pilot):** Leading `[YYYY-MM-DD HH:MM:SS]` timestamps caused legacy `LeakageGuard` to report `0.0%` overlap when `222/225` (`98.7%`) stripped prompts overlapped train. Fixed with timestamp-stripping `LeakageGuard` (`exact=0, fuzzy=0` in `v2.3`/`v2.4`).
2. **Duplicated eval prompts (v1 pilot):** Legacy `225`-row eval set had `144` unique prompts. Fixed via grouped canonical clustering (`200` unique prompts).
3. **Unsloth default `packing=True`:** Masked ~82% of packed SFT rows under final-turn loss masking. Fixed via explicit `"packing": False`.
4. **TRL 5.x silently dropped `rpo_alpha` (v2.3):** Under Unsloth/TRL 5.x, `rpo_alpha` was ignored unless passed as `loss_type=["sigmoid", "sft"]` + `loss_weights=[1.0, rpo_alpha]`. Fixed in `qlora.py`.
5. **Single-quoted JSON & Korean prompt leak in English templates (v2.3):** Fixed in `v2.4`, lifting `31B-OpenBook` `86.5% → 92.0%` (`travel`: `40% → 100%`, `christian EN`: `40% → 100%`) and `31B-ClosedBook` `75.5% → 85.5%`.
6. **Sampling jitter & self-judge blindness (`κ = 0.245`, v1 pilot):** Replaced with greedy `eval_temperature: 0.0`, strict cross-family blind `qwen3.8:27b` judging, and deterministic Python `verify_numeric_facts()`.
7. **Router probe leakage (v1 `Exp 2`):** Legacy router probed `train_rows[:600]` in-sample (`213/225` overlap with eval); all router figures remain retired in favor of the clean Stage 5 6-quantization + `imatrix` sweep.
</details>
