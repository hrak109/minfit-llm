# Empirical Benchmarks & Methodological Audit

Complete locked-test evaluation results organized into **two clearly separated tracks** — (A) **Reproducible Open-Source Benchmarks** and (B) **Proprietary Production Benchmark (Masked Bilingual 10-Role Edge Assistant)** — alongside exact statistical tests, quantization-selective forgetting analysis, consumer edge GPU profiling, deterministic judge-arithmetic audit, and a collapsed historical v1 self-audit appendix ([back to README](../README.md)).

> [!NOTE]
> **Experimental Setup:** All headline numbers below come from our clean, greedy (`temperature=0.0`), 3-way locked-test suite (`Stages 0 → 5B`) with **`gemma4:31b`** as the teacher, **`qwen3.8:27b`** as the independent cross-family judge, and student models spanning `1.2B–4.5B` effective parameters (`Llama-3.2 1B`, `Qwen-2.5 1.5B`, `Gemma-4 E2B` `[2.3B eff. / 5.15B total]`, `Gemma-4 E4B` `[4.5B eff. / 8.0B total]`). **Zero runtime lookup:** deployed students run pure learned weights. `minfit-llm` itself is model-agnostic.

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

Reproducible 3-way split (`train` / `val=200` / `test=250`, exact `#### <num>` match, `max_loops_per_model: 3`, `patience: 1`):

```bash
python examples/gsm8k_benchmark/prepare_gsm8k.py --out-dir data/gsm8k --train-size 1000 --val-size 200 --eval-size 250
minfit run examples/gsm8k_benchmark/experiment.yaml --resume
```

---

## Part B — Proprietary Production Benchmark *(Masked Bilingual 10-Role Edge Assistant)*

> **Dataset & Strict Separation:** Real-world in-production bilingual assistant dataset with sensitive user strings, entities, and product branding masked:
> - **10 Roles:** 7 single-line JSON roles (`assistant`, `cal_tracker`, `notes`, `romantic`, `secrets`, `travel`, `workout`) + 3 non-JSON roles (`casual`, `christian`, `multilingual` 2-section language tutor).
> - **2 Languages:** `English` (`N=100`) + `Korean` (`N=100`). **7 Tones:** `casual`, `concise`, `formal`, `hype`, `loving`, `roast`, `supportive`.
> - **Turn Regimes:** `168` single-turn + `15` clean multi-turn + `17` adversarial prose-only poisoned-history turns.
> - **Split & Leakage Audit:** `2,533` train / `60` val / **`200` locked unseen test** (`10 EN + 10 KO` per role; `24` In-KB numeric / `16` Out-of-KB numeric / `160` behavioral). Stripped-timestamp overlap: **`exact=0, fuzzy=0`**.
> - **Cross-Family Zero-Circularity Judging:** `gemma4:31b` teacher → `gemma4-e2b`/`e4b` students → model-blind **`qwen3.8:27b`** judge (`--no-reference-answer`). Agreement between `qwen3.8:27b` and in-loop judge on `v2.3` students: **`96.5%–98.5%` (`κ = 0.906–0.965`)**.

### B.1 Unified Headline Results (`N=200` Locked Test, `L4 24 GB`, Greedy `temp=0.0`)

| Model *(Eff. / Total Params)* | Size | Prompt Tok | Gate-1 % | **Gate-2 % (95% CI)** | EN (`n=100`) | KO (`n=100`) | Clean MT (`n=15`) | Poisoned (`n=17`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`31B-OpenBook`** *(Teacher + ref DB)* | `~19 GB` | `444.4` | `93.00%` | **`86.50%`** `[81.50–91.00%]` | `85.0%` | `88.0%` | `93.3%` | **`82.3%`** |
| **`31B-ClosedBook`** *(Teacher, no DB)* | `~19 GB` | `426.1` | `93.50%` | **`75.50%`** `[69.00–81.01%]` | `76.0%` | `75.0%` | `93.3%` | `64.7%` |
| **`Base-E4B-OpenBook`** *(4.5B / 8.0B)* | `4.97 GB` | `440.4` | `84.50%` | `62.50%` `[56.00–69.00%]` | `62.0%` | `63.0%` | `73.3%` | `47.1%` |
| **`Base-E4B-ClosedBook`** *(4.5B / 8.0B)* | `4.97 GB` | `422.1` | `87.50%` | `58.00%` `[50.99–65.00%]` | `57.0%` | `59.0%` | — | — |
| **`Base-E2B-ClosedBook`** *(2.3B / 5.15B)* | `3.19 GB` | `422.1` | `58.50%` | `35.50%` `[29.00–42.01%]` | `39.0%` | `32.0%` | — | — |
| **`Base-E2B-OpenBook`** *(2.3B / 5.15B)* | `3.19 GB` | `440.4` | `54.50%` | `33.50%` `[27.00–40.00%]` | `37.0%` | `30.0%` | — | — |
| **`v2.3-E2B` `Q4_K_M` (`L0` SFT)** | `3.19 GB` | **`147.3`** | `96.00%` | **`74.00%`** `[67.50–80.50%]` | `76.0%` | `72.0%` | **`100.0%`** | `58.8%` |
| **`v2.3-E2B` `Q4_K_M` (`L2` val-sel)** | `3.19 GB` | **`147.3`** | `96.50%` | `69.00%` `[62.50–75.50%]` | `72.0%` | `66.0%` | — | — |
| **`v2.3-E4B` `Q4_K_M` (`L0` SFT)** | `4.97 GB` | **`147.3`** | **`98.50%`** | **`81.50%`** `[76.00–87.00%]` | `83.0%` | `80.0%` | **`100.0%`** | `76.5%` |
| **`v2.3-E4B` `Q4_K_M` (`L2` val-sel)** | `4.97 GB` | **`147.3`** | `96.50%` | `79.50%` `[73.50–85.00%]` | `77.0%` | `82.0%` | **`100.0%`** | `70.6%` |
| **`v2.3-E4B` `Q8_0` (`L2` val-sel)** | **`7.46 GB`** | **`147.3`** | **`98.50%`** | **`86.00%`** `[81.00–90.50%]` | **`90.0%`** | `82.0%` | **`100.0%`** | `76.5%` |

*Validation-to-test trajectories (`val N=60`): `E2B` rose `70.0% → 73.3% → 76.7%` on `val` (`158p/5inq`, `168p/7inq`) while drifting `74.0% → 69.0%` on locked `test` (`p = 0.099`); `E4B` rose `73.3% → 80.0% → 80.0%` (`78p/3inq`, `75p/7inq`, `marginal_stop`) while holding nearly flat (`81.5% → 79.5%`, `p = 0.388`).*

### B.2 Key Exact Two-Sided McNemar Tests (`N=200` Locked Test)

| Comparison | Paired Δ (95% Bootstrap CI) | `+imp / -reg` | Exact `p`-value |
| :--- | :---: | :---: | :---: |
| **`E4B-Q8_0`** (`86.0%`) vs. **`31B-OpenBook`** (`86.5%`) | **`-0.50%`** `[-7.00, +6.00]` | `+22 / -23` | **`1.0`** *(statistical tie)* |
| **`E4B-Q8_0`** (`86.0%`) vs. **`31B-ClosedBook`** (`75.5%`) | **`+10.50%`** `[+4.00, +17.00]` | `+34 / -13` | **`0.003088`** |
| **`E4B-Q8_0`** (`86.0%`) vs. `Base-E4B-OpenBook` (`62.5%`) | **`+23.50%`** `[+16.00, +31.01]` | `+62 / -15` | **`1.587e-07`** |
| **`E4B-Q8_0`** (`86.0%`) vs. `Base-E4B-ClosedBook` (`58.0%`) | **`+28.00%`** `[+21.00, +35.50]` | `+63 / -7` | **`4.906e-11`** |
| **`E4B-L0 Q4_K_M`** (`81.5%`) vs. `31B-OpenBook` (`86.5%`) | `-5.00%` `[-11.50, +2.00]` | `+20 / -30` | `0.2026` |
| **`E4B-L0 Q4_K_M`** (`81.5%`) vs. `31B-ClosedBook` (`75.5%`) | `+6.00%` `[+0.00, +12.50]` | `+27 / -15` | `0.08843` |
| **`E4B-L0 Q4_K_M`** (`81.5%`) vs. `Base-E4B-OpenBook` (`62.5%`) | **`+19.00%`** `[+11.00, +27.00]` | `+58 / -20` | **`2.797e-05`** |
| **`E2B-L0 Q4_K_M`** (`74.0%`) vs. `31B-ClosedBook` (`75.5%`) | `-1.50%` `[-8.50, +5.00]` | `+22 / -25` | `0.7709` |
| **`E2B-L0 Q4_K_M`** (`74.0%`) vs. `Base-E2B-ClosedBook` (`35.5%`) | **`+38.50%`** `[+30.50, +46.00]` | `+87 / -10` | **`1.194e-14`** |
| `31B-ClosedBook` (`75.5%`) vs. `31B-OpenBook` (`86.5%`) | **`-11.00%`** `[-15.50, -7.00]` | `+0 / -22` | **`<1e-6`** *(Holm `1.24e-5`)* |
| `E4B-Q8_0` (`86.0%`) vs. `E4B-Q4_K_M` (`80.5%`) | `+5.50%` `[+1.00, +10.50]` | `+18 / -7` | `0.04329` *(Holm `0.087`)* |
| `E4B-Q8_0` (`86.0%`) vs. `E4B-Q4_0` (`78.0%`) | **`+8.00%`** `[+2.50, +13.00]` | `+24 / -8` | **`0.007`** *(Holm `0.021`)* |
| `E4B-Q4_K_M` (`80.5%`) vs. `E4B-Q3_K_M` (`44.0%`) | **`+36.50%`** `[+29.00, +43.50]` | `+77 / -4` | **`1.244e-15`** |
| `E4B-Q4_0` (`78.0%`) vs. `E4B-Q3_K_M` (`44.0%`) | **`+34.00%`** `[+27.00, +41.00]` | `+72 / -4` | **`1.525e-14`** |

### B.3 Knowledge-Base Coverage Breakdown (`In-KB` vs. `Out-of-KB` vs. `Behavioral`)

| Model | In-KB Numeric (`n=24`) | Out-of-KB Numeric (`n=16`) | Non-Numeric Behavioral (`n=160`) |
| :--- | :---: | :---: | :---: |
| **`31B-OpenBook`** *(runtime DB)* | **`91.67%`** | `100.00%` | `84.38%` |
| **`31B-ClosedBook`** *(no DB)* | `4.17%` *(1/24)* | `100.00%` | `83.75%` |
| **`Base-E4B-OpenBook`** | `62.50%` | `87.50%` | `60.00%` |
| **`Base-E4B-ClosedBook`** | `4.17%` | `81.25%` | `63.75%` |
| **`v2.3-E2B-L0-Locked` (`Q4_K_M`)** | `33.33%` | `81.25%` | `79.38%` |
| **`v2.3-E4B-L0-Locked` (`Q4_K_M`)** | `29.17%` | `93.75%` | `88.12%` |
| **`E4B-Q8_0` (`L2`)** | **`54.17%`** *(13× 31B-CB!)* | **`100.00%`** | **`89.38%`** *(+5.0 vs 31B-OB)* |
| **`E4B-Q4_K_M` (`L2`)** | `25.00%` | `87.50%` | `88.12%` |
| **`E4B-Q4_0` (`L2`)** | `20.83%` | `93.75%` | `85.00%` |
| **`E4B-Q3_K_M` (`L2`)** | `4.17%` | `56.25%` | `48.75%` |

![Pure Learned-Weights Distillation vs 2x2 Open/Closed Baselines on Track 2](figures/fig1_pareto_frontier.png)

### B.4 All-10-Role Breakdown (`n=20` per role, `10 EN / 10 KO`, Locked Test `N=200`)

| Role *(EN / KO)* | `31B-CB` | `31B-OB` | `Base-E4B-OB` | `E2B-L0` | `E4B-L0 Q4_K_M` | **`E4B-Q4_K_M`** | **`E4B-Q8_0`** | `E4B-Q3_K_M` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`assistant`** | `95%` (`90/100`) | `95%` (`90/100`) | `55%` (`50/60`) | `100%` (`100/100`) | **`100%`** (`100/100`) | **`100%`** (`100/100`) | **`100%`** (`100/100`) | `55%` (`50/60`) |
| **`cal_tracker`** | `45%` (`50/40`) | `100%` (`100/100`) | `75%` (`70/80`) | `65%` (`70/60`) | `60%` (`50/70`) | `55%` (`50/60`) | **`90%`** (`90/90`) | `5%` (`0/10`) |
| **`casual`** | `85%` (`90/80`) | `85%` (`90/80`) | `75%` (`70/80`) | `75%` (`70/80`) | `75%` (`70/80`) | `80%` (`70/90`) | **`85%`** (`80/90`) | `55%` (`50/60`) |
| **`christian`** | `65%` (`40/90`) | `70%` (`40/100`) | `55%` (`50/60`) | `50%` (`50/50`) | **`85%`** (`90/80`) | `80%` (`80/80`) | **`85%`** (`100/70`) | `20%` (`20/20`) |
| **`multilingual`** | `100%` (`100/100`) | `100%` (`100/100`) | `75%` (`90/60`) | `60%` (`70/50`) | `75%` (`80/70`) | **`80%`** (`60/100`) | `75%` (`90/60`) | `5%` (`0/10`) |
| **`notes`** | `95%` (`100/90`) | `95%` (`100/90`) | `75%` (`80/70`) | `90%` (`90/90`) | **`100%`** (`100/100`) | **`95%`** (`90/100`) | **`95%`** (`90/100`) | `95%` (`100/90`) |
| **`romantic`** | `95%` (`100/90`) | `95%` (`100/90`) | `25%` (`20/30`) | `85%` (`100/70`) | **`90%`** (`100/80`) | **`90%`** (`100/80`) | **`90%`** (`100/80`) | `70%` (`70/70`) |
| **`secrets`** | `95%` (`90/100`) | `95%` (`90/100`) | `35%` (`30/40`) | `95%` (`90/100`) | **`100%`** (`100/100`) | **`100%`** (`100/100`) | **`95%`** (`100/90`) | `70%` (`80/60`) |
| **`travel`** | `40%` (`60/20`) | `40%` (`60/20`) | `85%` (`80/90`) | `80%` (`90/70`) | `80%` (`80/80`) | `80%` (`80/80`) | **`90%`** (`90/90`) | `20%` (`20/20`) |
| **`workout`** | `40%` (`40/40`) | `90%` (`80/100`) | `70%` (`80/60`) | `40%` (`30/50`) | `50%` (`60/40`) | `45%` (`50/40`) | **`55%`** (`60/50`) | `45%` (`50/40`) |

### B.5 Per-Tone Breakdown (`N=200`, Blind `qwen3.8:27b`)

| Tone (`n`) | `31B-CB` | `31B-OB` | `Base-E4B-OB` | `E4B-L0 Q4_K_M` | `E4B-Q4_K_M` | **`E4B-Q8_0`** | `E4B-Q4_0` | `E4B-Q3_K_M` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`casual`** (`45`) | `82.2%` | `88.9%` | `71.1%` | `80.0%` | `82.2%` | `80.0%` | `71.1%` | `26.7%` |
| **`concise`** (`26`) | `65.4%` | `80.8%` | `61.5%` | `84.6%` | `88.5%` | **`92.3%`** | `84.6%` | `57.7%` |
| **`formal`** (`25`) | `80.0%` | `92.0%` | `60.0%` | `76.0%` | `72.0%` | `76.0%` | `68.0%` | `40.0%` |
| **`hype`** (`27`) | `74.1%` | `81.5%` | `55.6%` | **`88.9%`** | `85.2%` | **`88.9%`** | `81.5%` | `51.9%` |
| **`loving`** (`26`) | `80.8%` | `92.3%` | `46.1%` | `76.9%` | `80.8%` | **`92.3%`** | `88.5%` | `50.0%` |
| **`roast`** (`26`) | `69.2%` | `80.8%` | `61.5%` | `84.6%` | `73.1%` | **`88.5%`** | `76.9%` | `53.9%` |
| **`supportive`** (`25`) | `72.0%` | `88.0%` | `76.0%` | `80.0%` | `80.0%` | **`88.0%`** | `80.0%` | `40.0%` |

### B.6 Stage 5B: 4-Quantization Sweep & Selective Forgetting (`N=200`, `L4 24 GB`)

| Quantization | Weight Size (vs. `Q8_0`) | Speed (`L4`) | P50 / P95 Latency | Gate-1 % | **Gate-2 % (95% CI)** | Runner Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Q8_0`** | `7.456 GB` (`—`) | `42.4 tok/s` | `2,449.6 / 6,527.6 ms` | `98.50%` | **`86.00%`** `[81.00–90.50%]` | `0` |
| **`Q4_K_M`** *(default)* | `4.965 GB` (`-33.4%`) | `62.0 tok/s` | `1,774.2 / 5,320.3 ms` | `96.50%` | **`80.50%`** `[75.00–86.00%]` | `0` |
| **`Q4_0`** | `4.830 GB` (`-35.2%`) | `66.5 tok/s` | `1,616.4 / 4,499.3 ms` | `96.00%` | `78.00%` `[72.00–84.00%]` | `0` |
| **`Q3_K_M`** | `4.854 GB` (`-34.9%`) | `70.6 tok/s` | `1,548.0 / 5,883.3 ms` | `79.00%` | **`44.00%`** `[37.00–51.00%]` | `1` |

*Key finding:* Because Gemma-4 keeps Per-Layer Embedding (PLE) and head tensors high-precision, `Q3_K_M` (`4.854 GB`) saves **0 MB** over `Q4_0` (`4.830 GB`) yet triggers a **`-34.0 pt` collapse (`p = 1.53e-14`)**. Comparing `Q8_0 → Q4_K_M`, behavioral tasks barely move (`89.4% → 88.1%`, `-1.3 pts`) while memorized In-KB numeric recall drops **`-29.2 pts`** (`54.2% → 25.0%`, `cal_tracker 90.0% → 55.0%`).

![4-Quantization Pareto Frontier and Quantization-Selective Forgetting](figures/fig3_quant_cliff_and_router.png)

### B.7 Consumer Edge GPU Profiling (`GTX 1060 6 GB`)

Profiled our `4.965 GB` `Gemma-4 E4B` `Q4_K_M` text-only GGUF checkpoint (`100.0%` GPU offload, **`2.957 GB` active VRAM** via `/api/ps`, `4,969 MiB` peak `nvidia-smi`; `31B` teacher OOMs on `6 GB`) on `N=25` stratified prompts from the unseen 10-role `v2.3` test set (`num_ctx=2048`):

| Prompt Regime (`N=25`, GTX 1060 6 GB) | Avg Tokens | Prefill P50 / P95 | TTFT P50 / P95 (Mean) | Decode P50 | E2E P50 / P95 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Compact Student Prompt** | **`142.1 (-70.3%)`** | **`207.6 / 289.9 ms`** | **`252.0 / 323.0 ms`** (`250.6 ms`) | **`27.6 tok/s`** | **`4.37 / 13.47 s`** |
| **Full Teacher + Ref Prompt** | `478.2` | `489.9 / 908.1 ms` | `509.5 / 936.7 ms` (`587.4 ms`) | `27.0 tok/s` | `5.19 / 11.03 s` |

![Consumer Edge GPU Profiling on GTX 1060 6 GB and 10-Role Accuracy Heatmap](figures/fig4_edge_gtx1060.png)

### B.8 Deterministic Judge-Arithmetic Audit & Blinded Human Audit Protocol

All reported Gate-2 scores above use raw, **unmodified** `qwen3.8:27b` verdicts. A pure deterministic regex audit of `judge_reason` strings flagging calorie/macro deviations reveals systematic judge conservativeness on numeric claims (quoting pairs mathematically **inside `±20%` tolerance** yet still failing the row):

| Model | Total Fails (`G1 / G2`) | Numeric-Quoted G2 Fails | **ALL Quoted Pairs Inside `±20%`** | Example Quoted Pair (Error %) |
| :--- | :---: | :---: | :---: | :--- |
| **`31B-OpenBook`** | `27` (`14 / 13`) | `0` | `0` | — |
| **`31B-ClosedBook`** | `49` (`13 / 36`) | `13` | **`4`** | `210 vs 214`, `315 vs 322`, `420 vs 450` (max `6.7%`) |
| **`v2.3-E2B-L0-Locked`** | `52` (`8 / 44`) | `10` | **`6`** | `147 vs 137`, `206 vs 186`, `272 vs 245` (max `11.0%`) |
| **`v2.3-E2B-Locked`** | `62` (`7 / 55`) | `9` | **`4`** | `306 vs 331`, `459 vs 478`, `612 vs 625` (max `7.6%`) |
| **`v2.3-E4B-L0-Locked`** | `37` (`3 / 34`) | `6` | **`3`** | `470 vs 441`, `630 vs 588`, `790 vs 735` (max `7.5%`) |
| **`v2.3-E4B-Locked`** | `41` (`7 / 34`) | `7` | **`3`** | `200 vs 214`, `350 vs 322`, `500 vs 450` (max `11.1%`) |
| **`E4B-Q8_0`** | `28` (`3 / 25`) | `4` | **`1`** | `470 vs 441`, `620 vs 588`, `770 vs 735` (judge wrote *"actually within 20%"*!) |
| **`E4B-Q4_K_M`** | `39` (`7 / 32`) | `6` | **`3`** | `500 vs 600`, `650 vs 766` (max `16.7%`) |
| **`E4B-Q4_0`** | `44` (`8 / 36`) | `7` | **`1`** | `306 vs 322`, `418 vs 450` (max `7.1%`) |

*(A 40-row model-blind human audit sheet `human_audit_sheet.csv` is archived alongside a deterministic scorer for optional human-vs-judge agreement and Cohen's κ reporting; **no synthetic/LLM labels are substituted** for human ratings — status: `0/40` human-scored.)*

### B.9 Limitations & Open Notes

- **Small-val DPO selection sensitivity:** `val N=60` (`6` rows/role) produced positive DPO gains on `val` (`+2.1` to `+6.7 pts`) that slightly drifted on locked `test` (`-2.0` to `-5.0 pts`). Larger held-out validation splits and KL-regularized checkpoints remain worthwhile future work.
- **Vision projector dropped in text-only GGUF:** All Gemma-4 GGUF exports emit `vision_projector_dropped_text_only_gguf`; benchmarks cover text-only inference.
- **Proprietary Track 2 reproducibility:** Track 2 data cannot be published for privacy; Track 1 (`glaive-v2` + `gsm8k`) provides full 1-command open-source reproducibility.

---

<details>
<summary><b>Appendix — Archived v1 Pilot Forensic Self-Audit (Historical, Superseded by Stages 0–5B)</b></summary>

Before running our clean `Stages 0 → 5B` suite, we audited our earlier v1 pilot runs and uncovered five methodological flaws — **all fixed in `main` and resolved in the clean results above**:
1. **Timestamp-masked overlap (v1 private pilot):** Leading `[YYYY-MM-DD HH:MM:SS]` timestamps caused legacy `LeakageGuard` to report `0.0%` overlap when `222/225` (`98.7%`) stripped prompts overlapped train. Fixed with timestamp-stripping `LeakageGuard` (`exact=0, fuzzy=0` in `v2.3`).
2. **Duplicated eval prompts (v1 pilot):** Legacy `225`-row eval set had `144` unique prompts. Fixed via grouped canonical clustering (`200` unique prompts in `v2.3`).
3. **Unsloth default `packing=True`:** Masked ~82% of packed SFT rows under final-turn loss masking. Fixed via explicit `"packing": False`.
4. **Missing 3-way split & `--resume` Inquisitor logging bug:** Legacy runs evaluated rollback on `eval_rows` and logged `0/20` instead of `19/20` on ungrounded `glaive-v2` Loop 2 (`18/19` hallucinated off-catalog tool names). Fixed via grouped `train / val / locked test` splits and catalog-enforced Inquisitor validation.
5. **Sampling jitter & self-judge blindness (`κ = 0.245`):** Earlier `temperature=0.1` jitter and `gemma4:31b` self-judging (which inflated `E4B-L1` from `63.1% → 90.2%`) were replaced with greedy `eval_temperature: 0.0` and strict cross-family blind `qwen3.8:27b` judging.
6. **Router probe leakage (v1 `Exp 2`):** Legacy router probed `train_rows[:600]` in-sample (`213/225` overlap with eval); even then, EN within-language AUC remained near chance (`0.483–0.522`). All router figures were retired from `fig3` in favor of the clean Stage 5B 4-quantization sweep.
</details>
