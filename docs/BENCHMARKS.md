# Empirical Benchmarks & Methodological Audit

Complete locked-test evaluation results organized into **two clearly separated tracks** — (A) **Reproducible Open-Source Benchmark (Enterprise Policy & Pricing Concierge)** and (B) **Production Assistant Benchmark (Masked Bilingual 10-Role Edge Assistant, `v2.6`)** — alongside exact McNemar + Holm-Bonferroni tests, same-runner `llama.cpp` telemetry, 6-quantization + stratified `llama-imatrix` sweep, Stage 6 standalone 8-pair multilingual evaluation, and methodological disclosures ([back to README](../README.md)).

> [!NOTE]
> **Experimental Setup (`v2.6` Production / `v2` Open Concierge):** All headline results below come from single-GPU **`A100 40 GB`** runs using greedy decoding (`temperature=0.0`, `seed=42`), **`gemma4:31b`** as teacher, same-runner **`llama.cpp` GGUF** untuned bases (`base-gguf-e2b`, `base-gguf-e4b`), and **`qwen4`** as the independent cross-family Gate-2 judge (`--no-reference-answer`; **`0 / 3,000`** parse/runner errors in Part A and **`0 / 3,800`** in Part B). **Zero runtime lookup:** deployed `MinFit` students run pure learned weights on compact prompts. `minfit-llm` itself is model-agnostic.

---

## Part A — Reproducible Open-Source Benchmark *(Apache-2.0, Full Stack)*

### Enterprise Product & Policy Concierge (`examples/policy_concierge_benchmark/`)

A self-contained, 100% open-source benchmark designed to exercise every component of `minfit-llm` end-to-end without proprietary data:

- **Reference Knowledge DB (`policy_kb.py` / `policy_kb.json`):** `18` fictional cloud/SaaS/hardware SKUs (`NovaStack`: unit prices, annual & volume-tier discounts, quotas, overages) + `12` enterprise policies (return windows, restocking fees, warranty months, RMA fees, uptime SLA credits, P1–P4 response SLAs, compliance certifications).
- **4 Multi-Domain Roles:** `pricing_quote` (structured JSON quotes with multiplicative discount/arithmetic invariants), `policy_action` (refund/RMA/SLA-credit JSON decisions), `ticket_triage` (queue/priority/SLA minutes JSON routing), and `compliance_advisor` (prose advisory across 4 tones).
- **Full Two-Gate Evaluation:** Gate 1 (Pydantic schema, quote unit-price/total arithmetic invariants, premature-execution guards, forbidden JSON in prose) + deterministic Python `verify_numeric_facts()` (`±10%` default tolerance) + Gate 2 cross-family semantic judge.
- **Zero-Leakage 3-Way Splits (`seed=42`):** `distill_seeds.jsonl` + exact `cpu_numeric_drills.jsonl` / `val_set.jsonl` (`120`, `30`/role) / locked `test_set.jsonl` (`200`, `50`/role) / `extra_dpo.jsonl` (`12`), including clean multi-turn and adversarial poisoned-history rows (`exact=0, fuzzy=0` across all split pairs).

```bash
python examples/policy_concierge_benchmark/prepare_benchmark.py --out-dir data/policy_concierge
python examples/policy_concierge_benchmark/distill_teacher.py --data-dir data/policy_concierge --model gemma4:31b --workers 2
minfit run examples/policy_concierge_benchmark/experiment.yaml --resume
```

*(For a 2-second zero-GPU smoke test, run `python examples/receipt_extractor/run_demo.py`.)*

> **Dataset & Judge Audit (`v2`):** `1,657` train (`799 / 843` = `94.8%` Open-Book `gemma4:31b` teacher-distilled + `858` exact CPU drills) / `120` val (`30`/role) / **`200` locked unseen test** (`50`/role; `50/50` unique scenarios/role; `121` in-KB numeric, `50` compliance behavioral, `11` clean multi-turn, `18` poisoned-history) / `12` `extra_dpo`. Stripped-timestamp + 4-gram leakage audit: **`exact=0, fuzzy=0`** across all 4 split pairs. Cross-family blind **`qwen4`** judge (`--no-reference-answer`): **`0 / 3,000`** parse/runner errors (`0 / 1,800` unified + `0 / 1,200` Stage 5); in-loop vs. offline blind agreement **`97.5%–99.5%` (`κ = 0.939–0.989`)**.

#### A.1 Unified Headline & Same-Runner Telemetry (`N=200` Locked Test, `A100 40 GB`, Greedy `temp=0.0`)

| Model | Mode | Weights / VRAM | Prompt Tok | Speed | P95 TTFT | P95 Latency | Gate-1 % | Numeric % | **Gate-2 % (95% CI)** | Agree vs. In-Loop (`κ`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`31B-OpenBook`** *(Teacher + KB)* | Open | `~19.5 GiB` | `451.4` | `78.3 tok/s` | `466.5 ms` | `2,833 ms` | `99.50%` | `96.6%` | **`91.00%`** `[87.00–94.50%]` | N/A |
| **`31B-ClosedBook`** *(Teacher, no KB)* | Closed | `~19.5 GiB` | `261.4` | `75.1 tok/s` | `413.6 ms` | `3,356 ms` | `96.00%` | `20.7%` | **`24.00%`** `[18.00–30.00%]` | N/A |
| **`Base-E4B-OpenBook`** *(GGUF Q4)* | Open | `4.97 / 3.09 GiB` | `447.4` | `122.8 tok/s` | `64.3 ms` | `1,178 ms` | `89.00%` | `60.5%` | `61.50%` `[54.50–68.00%]` | N/A |
| **`Base-E4B-ClosedBook`** *(GGUF Q4)* | Closed | `4.97 / 3.09 GiB` | `257.4` | `124.1 tok/s` | `59.6 ms` | `1,457 ms` | `87.00%` | `2.1%` | `4.50%` `[2.00–7.50%]` | N/A |
| **`Base-E2B-OpenBook`** *(GGUF Q4)* | Open | `3.19 / 1.54 GiB` | `447.4` | `186.6 tok/s` | `36.8 ms` | `900 ms` | `67.00%` | `52.1%` | `46.00%` `[39.00–53.00%]` | N/A |
| **`Base-E2B-ClosedBook`** *(GGUF Q4)* | Closed | `3.19 / 1.54 GiB` | `257.4` | `182.1 tok/s` | `33.1 ms` | `1,132 ms` | `64.00%` | `10.4%` | `8.00%` `[4.50–12.00%]` | N/A |
| **`MinFit-E2B-L0`** *(SFT, imatrix Q4)* | Closed | `3.19 / 1.55 GiB` | `118.8` | — | — | — | `95.00%` | `71.3%` | `65.00%` `[58.50–71.50%]` | `99.0%` (`0.978`) |
| **`MinFit-E2B`** *(L1 DPO+Inq, imatrix Q4)* | Closed | **`3.19 / 1.55 GiB`** | **`118.8`** (`-73.7%`) | **`177.9 tok/s`** | **`28.3 ms`** | **`876 ms`** | **`96.50%`** | **`77.3%`** | **`67.50%`** `[61.00–74.00%]` | `99.5%` (`0.989`) |
| **`MinFit-E4B`** *(L0 SFT, imatrix Q4)* | Closed | **`4.97 / 3.07 GiB`** | **`118.8`** (`-73.7%`) | **`122.0 tok/s`** | **`45.2 ms`** | **`1,298 ms`** | **`98.00%`** | **`76.0%`** | **`71.00%`** `[64.50–77.00%]` | `97.5%` (`0.939`) |

**Adaptive Sizing Trajectories (`val N=120`):**
- **`gemma4-e2b`:** Loop 0 (SFT) `60.00%` (`G1 99.17%`) → **Loop 1 (DPO+Inq: `105` pairs, `25` Inq probes)** `61.67%` (`+1.67%`, `G1 96.67%`) → Loop 2 (DPO+Inq: `101` pairs, `21` Inq) `61.67%` (`+0.0%`, `marginal_stop` rollback to **Loop 1**). On Locked Test, Loop 1 raised Gate-2 `65.0% → 67.5%` (`+2.5 pts`), Numeric `71.3% → 77.3%`, `pricing_quote` `38% → 48%`, and `poisoned_history` `38.9% → 50.0%`.
- **`gemma4-e4b`:** **Loop 0 (SFT)** `70.00%` (`G1 96.67%`) → Loop 1 (DPO+Inq: `96` pairs, `23` Inq probes / `9` pairs) `68.33%` (`-1.67%`, `G1 99.17%`, `marginal_stop` rollback to **Loop 0**).

![Open Reproducible Policy Concierge Benchmark Results and 6-Quantization Sweep](figures/fig4_open_policy_concierge.png)

#### A.2 Key Exact McNemar Tests, Per-Role & Slice Breakdowns (`N=200`, Blind `qwen4`)

| Comparison | Scores | Paired Δ (95% CI) | Improved / Regressed | Exact `p` | Holm `p_adj` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `MinFit-E4B` vs. `Base-E4B-ClosedBook` | `71.00%` vs. `4.50%` | **`+66.50%`** `[+60.00, +73.00]` | **+134 / -1** | `<1e-6` | `<1e-6` |
| `MinFit-E4B` vs. `31B-ClosedBook` | `71.00%` vs. `24.00%` | **`+47.00%`** `[+39.00, +55.00]` | **+100 / -6** | `<1e-6` | `<1e-6` |
| `MinFit-E4B` vs. `Base-E4B-OpenBook` | `71.00%` vs. `61.50%` | **`+9.50%`** `[+2.00, +17.00]` | **+40 / -21** | `0.0204` | `0.1429` |
| `MinFit-E4B` vs. `31B-OpenBook` | `71.00%` vs. `91.00%` | `-20.00%` `[-26.50, -14.00]` | `+5 / -45` | `<1e-6` | `<1e-6` |
| `MinFit-E2B` vs. `Base-E2B-OpenBook` | `67.50%` vs. `46.00%` | **`+21.50%`** `[+13.00, +30.00]` | **+64 / -21** | `3.28e-6` | `3.28e-5` |
| `31B-OpenBook` vs. `31B-ClosedBook` | `91.00%` vs. `24.00%` | `+67.00%` `[+60.50, +73.50]` | **+134 / -0** | `<1e-6` | `<1e-6` |

| Role / Slice (`n`) | `31B-CB` | `31B-OB` | `Base-E4B-OB` | `Base-E2B-OB` | `MinFit-E2B` | `MinFit-E4B` (`Q4+imat`) | `MinFit-E4B` (`Q8_0`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pricing_quote`** (`50`) | `2.0%` | `80.0%` | `16.0%` | `12.0%` | `48.0%` | `38.0%` | **`52.0%`** |
| **`policy_action`** (`50`) | `0.0%` | `88.0%` | `70.0%` | `28.0%` | `68.0%` | **`82.0%`** | **`86.0%`** |
| **`ticket_triage`** (`50`) | `60.0%` | `96.0%` | `72.0%` | `54.0%` | `92.0%` | **`94.0%`** | `86.0%` |
| **`compliance_advisor`** (`50`) | `34.0%` | `100.0%` | `88.0%` | `90.0%` | `62.0%` | `70.0%` | **`74.0%`** |
| **`in_kb_numeric`** (`121`) | `25.6%` | `92.6%` | `54.5%` | `31.4%` | `71.9%` | `73.5%` | **`76.9%`** |
| **`multi_turn_clean`** (`11`) | `0.0%` | `54.5%` | `27.3%` | `18.2%` | **`72.7%`** | **`72.7%`** | `63.6%` |
| **`poisoned_history`** (`18`) | `0.0%` | `77.8%` | `55.6%` | `38.9%` | `50.0%` | `55.6%` | **`66.7%`** |

#### A.3 Stage 5: 6-Quantization + Stratified `llama-imatrix` Sweep (`MinFit-E4B`, `N=200`, `0 / 1,200` Parse Errors)

| Quantization | Weight Size (`GiB`) | Resident VRAM | Speed | Median / P95 TTFT | P50 / P95 Latency | Gate-1 % | Numeric % | **Gate-2 % (95% CI)** | Runner Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Q8_0`** *(reference)* | `7.454 GiB` | `4.926 GiB` | `107.0 tok/s` | `42.5 / 44.3 ms` | `943.3 / 1,522.9 ms` | **`99.5%`** | **`82.0%`** | **`74.5%`** `[68.5–80.5%]` | `0` |
| **`Q5_K_M`** | `5.359 GiB` | `3.466 GiB` | `117.9 tok/s` | `44.1 / 46.6 ms` | `857.0 / 1,511.0 ms` | `98.5%` | `76.7%` | **`72.0%`** `[66.0–78.0%]` | `0` |
| **`Q4_K_M + imatrix`** | **`4.965 GiB`** | **`3.073 GiB`** | **`122.0 tok/s`** | `42.8 / 45.2 ms` | `827.5 / 1,297.9 ms` | **`98.0%`** | **`76.0%`** | **`71.0%`** `[64.5–77.0%]` | `0` |
| **`Q4_0`** | `4.830 GiB` | `2.937 GiB` | `133.4 tok/s` | `40.9 / 44.4 ms` | `724.1 / 1,243.3 ms` | `96.5%` | `70.7%` | `65.5%` `[59.0–72.0%]` | `0` |
| **`Q4_K_M`** *(naive)* | `4.965 GiB` | `3.073 GiB` | `122.1 tok/s` | `42.4 / 44.9 ms` | `848.4 / 1,320.7 ms` | `94.0%` | `71.3%` | `64.5%` `[58.0–71.0%]` | `0` |
| **`Q3_K_M`** *(PLE cliff)* | `4.521 GiB` | `2.628 GiB` | `125.5 tok/s` | `43.4 / 47.1 ms` | `917.1 / 1,525.1 ms` | `77.5%` | `46.4%` | **`35.5%`** `[29.0–42.0%]` | `0` |

*Key Stage 5 paired McNemar results:*
- **`Q4_K_M + imatrix` (`71.0%`) vs. naive `Q4_K_M` (`64.5%`):** **`+6.50%`** `[+0.50, +12.50]` (`+25/-12`, exact `p = 0.0470`, Holm `0.329`); `+14.0 pts` on `pricing_quote` (`24% → 38%`) and `+45.4 pts` on `multi_turn_clean` (`27.3% → 72.7%`).
- **`Q4_K_M + imatrix` (`71.0%`) vs. `Q8_0` (`74.5%`):** `-3.50%` `[-8.50, +1.50]` (`p = 0.248`, statistically indistinguishable at `-33.4%` smaller disk size), whereas naive `Q4_K_M` significantly trails `Q8_0` (`-10.00%`, `p = 0.0029`, Holm `0.0289`).
- **`Q4_K_M + imatrix` (`71.0%`) vs. `Q3_K_M` (`35.5%`):** **`+35.50%`** `[+27.50, +43.50]` (`+81/-10`, exact `p < 1e-6`, Holm `p_adj < 1e-6`).

*Methodological note (poisoned-history judge guard):* On 1 poisoned-history test row (`#58`), omitting `judge_ref_ctx` after Python verified arithmetic caused `qwen4` to treat the poisoned history assertion as ground truth, failing `31B-OpenBook`, `MinFit-E2B`, and `MinFit-E4B` symmetrically. `src/minfit_llm/eval/validators.py` now retains `Grounded Domain Reference` whenever `sample.history` is non-empty.

---

## Part B — Production Assistant Benchmark *(Masked Bilingual 10-Role Edge Assistant, `v2.6`)*

> **Dataset & Strict Separation:** Real-world in-production bilingual assistant dataset with sensitive user strings, entities, and product branding masked:
> - **10 Roles:** 7 single-line JSON roles (`assistant`, `cal_tracker`, `notes`, `romantic`, `secrets`, `travel`, `workout`) + 3 non-JSON roles (`casual`, `christian`, `multilingual` 2-section language tutor).
> - **2 Languages:** `English` (`N=100`) + `Korean` (`N=100`). **7 Tones:** `casual`, `concise`, `formal`, `hype`, `loving`, `roast`, `supportive`.
> - **Turn Regimes:** `168` single-turn + `15` clean multi-turn + `17` adversarial prose-only poisoned-history turns.
> - **Split & Leakage Audit (`v2.6`):** `3,159` train (`2,135` teacher rows [incl. `356` multilingual] + `1,024` deterministic reference drills — `1,600 EN / 1,559 KO`; `25` legacy `cal_tracker` numeric fails, `63` `workout` numeric fails, `11` mislabeled KO formal 반말 rows, and `4` forbidden confirmation rows removed; `44` EN `christian` Hangul parentheticals cleaned; `0` prompt drift vs. production) / `120` val (`6 EN + 6 KO`/role) / **`200` locked unseen test** (`10 EN + 10 KO`/role; `24` In-KB numeric / `16` Out-of-KB numeric / `160` behavioral). Stripped-timestamp + 4-gram overlap: **`exact=0, fuzzy=0`** across all 4 split pairs.
> - **Cross-Family Judge (`qwen4`):** `0 / 3,800` parse/runner errors across all 19 judge JSONLs. Test-retest agreement between in-loop `qwen4` and unified offline blind `qwen4`: **`95.0%–96.5%` (`κ = 0.823–0.837`)**.

### B.1 Unified Headline & Same-Runner Telemetry (`N=200` Locked Test, `A100 40 GB`, Greedy `temp=0.0`)

| Model *(Active / Total Params)* | Weights (`GiB`) | Resident VRAM* | Prompt / Gen Tok | Speed | P95 TTFT | P95 Latency | Gate-1 % | **Gate-2 % (95% CI)** | EN / KO (`n=100` ea) | 9 Core Roles (`n=180`) | Clean MT / Poisoned |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`31B-OpenBook`** *(Teacher + DB)* | `~19.5 GiB` | *(see note\*)* | `419.1 / 123.6` | `74.6 tok/s` | `541.0 ms` | `4,493 ms` | `97.00%` | **`92.00%`** `[88.00–95.50%]` | `92.0% / 92.0%` | `95.0%` | `93.3% / 94.1%` |
| **`31B-ClosedBook`** *(Teacher, no DB)* | `~19.5 GiB` | *(see note\*)* | `400.8 / 122.9` | `74.2 tok/s` | `532.8 ms` | `4,584 ms` | `98.00%` | **`86.00%`** `[81.00–90.50%]` | `86.0% / 86.0%` | `88.9%` | `100.0% / 70.6%` |
| **`Base-E4B-OpenBook`** *(4.5B / 8.0B, GGUF)* | `4.97 GiB` | `3.09 GiB` | `415.1 / 134.2` | `122.2 tok/s` | `77.3 ms` | `2,543 ms` | `83.50%` | `61.50%` `[55.00–68.00%]` | `61.0% / 62.0%` | `66.1%` | `73.3% / 52.9%` |
| **`Base-E4B-ClosedBook`** *(4.5B / 8.0B, GGUF)* | `4.97 GiB` | `3.09 GiB` | `396.8 / 131.4` | `122.7 tok/s` | `76.7 ms` | `2,404 ms` | `82.50%` | `54.50%` `[48.00–61.50%]` | `55.0% / 54.0%` | `58.3%` | `73.3% / 35.3%` |
| **`Base-E2B-OpenBook`** *(2.3B / 5.15B, GGUF)* | `3.19 GiB` | `1.54 GiB` | `415.1 / 131.3` | `188.7 tok/s` | `41.6 ms` | `1,785 ms` | `70.00%` | `49.50%` `[42.50–56.50%]` | `44.0% / 55.0%` | `55.0%` | `73.3% / 29.4%` |
| **`Base-E2B-ClosedBook`** *(2.3B / 5.15B, GGUF)* | `3.19 GiB` | `1.54 GiB` | `396.8 / 132.8` | `187.6 tok/s` | `42.2 ms` | `1,724 ms` | `68.50%` | `42.00%` `[35.00–48.50%]` | `38.0% / 46.0%` | `46.7%` | `73.3% / 23.5%` |
| **`v2.6-E2B-L0-Locked`** *(SFT, imatrix Q4)* | `3.19 GiB` | `1.55 GiB` | `147.6 / —` | `188.2 tok/s` | `30.4 ms` | `1,420 ms` | `96.50%` | `82.00%` `[76.00–87.50%]` | `83.0% / 81.0%` | `87.8%` | `100.0% / 82.4%` |
| **`v2.6-E2B-Locked`** *(L1 DPO+Inq, imatrix Q4)* | **`3.19 GiB`** | **`1.55 GiB`** | **`147.6 / 115.2`** | **`187.0 tok/s`** | **`31.1 ms`** | **`1,476 ms`** | **`97.00%`** | **`83.50%`** `[77.99–88.50%]` | **`86.0% / 81.0%`** | **`90.0%`** | `93.3% / 82.4%` |
| **`v2.6-E4B-Locked`** *(L0 SFT, imatrix Q4)* | **`4.97 GiB`** | **`3.07 GiB`** | **`147.6 / 117.4`** | **`119.5 tok/s`** | **`51.5 ms`** | **`2,373 ms`** | **`99.00%`** | **`89.00%`** `[84.50–93.00%]` | **`91.0% / 87.0%`** | **`92.2%`** | **`100.0% / 94.1%`** |

*\*Gemma-4 E2B/E4B keep Per-Layer Embeddings in host RAM while active layers + KV cache reside in VRAM (`1.55` / `3.07 GiB`), verified identically across untuned `base-gguf-*` and `MinFit` models on the same `llama.cpp` runner. For `gemma4:31b`, Ollama `/api/ps` reported a partial-shard artifact (`2.648 GiB`); we cite its ~19.5 GiB weights footprint instead.*

**Adaptive Sizing Trajectories (`val N=120`):**
- **`gemma4-e2b`:** Loop 0 (SFT) `83.33%` → **Loop 1 (DPO+Inq: `66` pairs, `3/16` Inquisitor probes failed by L0)** `88.33%` (`+5.0%`, `G1 = 99.17%`) → Loop 2 (DPO+Inq: `68` pairs, `7/20` probes) `80.83%` (`-7.5%`, `p = 0.0225`, automatic `marginal_stop` rollback to **Loop 1**).
- **`gemma4-e4b`:** Loop 0 (SFT) **`92.50%`** (`G1 = 99.17%`, **`SLA_MET`** at 90% target; stopped at Loop 0).

![Pure Learned-Weights Distillation (Closed-Book) — Production Assistant Benchmark (v2.6)](figures/fig1_pareto_frontier.png)

### B.2 Exact Two-Sided McNemar Tests & Paired Bootstrap Δ CI (Holm-Bonferroni)

#### Overall (`N=200`)

| Comparison | Scores | Paired Δ (95% CI) | `+imp / -reg` | Exact `p`-value | Holm `p_adj` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`v2.6-E4B-Locked`** vs. **`31B-OpenBook`** | `89.00%` vs. `92.00%` | `-3.00%` `[-8.00, +2.00]` | `+10 / -16` | `0.3269` | `1` *(no sig. gap)* |
| **`v2.6-E4B-Locked`** vs. **`31B-ClosedBook`** | `89.00%` vs. `86.00%` | `+3.00%` `[-2.00, +8.50]` | `+17 / -11` | `0.3449` | `1` |
| **`v2.6-E4B-Locked`** vs. `Base-E4B-OpenBook` | `89.00%` vs. `61.50%` | **`+27.50%`** `[+20.50, +35.00]` | `+64 / -9` | **`<1e-6`** | **`<1e-6`** |
| **`v2.6-E4B-Locked`** vs. `Base-E4B-ClosedBook` | `89.00%` vs. `54.50%` | **`+34.50%`** `[+27.50, +42.00]` | `+74 / -5` | **`<1e-6`** | **`<1e-6`** |
| **`v2.6-E2B-Locked`** vs. **`31B-ClosedBook`** | `83.50%` vs. `86.00%` | `-2.50%` `[-8.50, +3.50]` | `+15 / -20` | `0.4996` | `1` *(no sig. gap)* |
| **`v2.6-E2B-Locked`** vs. **`31B-OpenBook`** | `83.50%` vs. `92.00%` | `-8.50%` `[-14.50, -3.00]` | `+8 / -25` | `0.00455` | `0.05007` |
| **`v2.6-E2B-Locked`** vs. `Base-E4B-OpenBook` | `83.50%` vs. `61.50%` | **`+22.00%`** `[+14.00, +29.50]` | `+59 / -15` | **`<1e-6`** | **`4.596e-06`** |
| **`v2.6-E2B-Locked`** vs. `Base-E2B-ClosedBook` | `83.50%` vs. `42.00%` | **`+41.50%`** `[+33.50, +49.00]` | `+89 / -6` | **`<1e-6`** | **`<1e-6`** |
| `v2.6-E2B-Locked` vs. `v2.6-E2B-L0-Locked` | `83.50%` vs. `82.00%` | `+1.50%` `[-2.50, +5.50]` | `+11 / -8` | `0.6476` | `1` |
| `v2.6-E4B-Locked` vs. `v2.6-E2B-Locked` | `89.00%` vs. `83.50%` | `+5.50%` `[+0.50, +11.00]` | `+21 / -10` | `0.07076` | `0.4953` |
| `31B-OpenBook` vs. `31B-ClosedBook` | `92.00%` vs. `86.00%` | `+6.00%` `[+2.00, +10.50]` | `+15 / -3` | `0.00754` | `0.06784` |

#### English-Only (`N=100`) & Korean-Only (`N=100`) Subsets

| Comparison | English-Only (`N=100`) | Korean-Only (`N=100`) |
| :--- | :--- | :--- |
| **`v2.6-E4B-Locked`** vs. **`31B-OpenBook`** | `91.0%` vs. `92.0%` (`+8/-7`, `p = 1.0`) | `87.0%` vs. `92.0%` (`+3/-8`, `p = 0.227`) |
| **`v2.6-E4B-Locked`** vs. **`31B-ClosedBook`** | `91.0%` vs. `86.0%` (`+11/-6`, `p = 0.332`) | `87.0%` vs. `86.0%` (`+6/-5`, `p = 1.0`) |
| **`v2.6-E4B-Locked`** vs. `Base-E4B-OpenBook` | `91.0%` vs. `61.0%` (**`p_adj = 1.33e-05`**) | `87.0%` vs. `62.0%` (**`p_adj = 0.000492`**) |
| **`v2.6-E4B-Locked`** vs. `Base-E4B-ClosedBook` | `91.0%` vs. `55.0%` (**`p_adj < 1e-6`**) | `87.0%` vs. `54.0%` (**`p_adj < 1e-6`**) |
| **`v2.6-E2B-Locked`** vs. **`31B-ClosedBook`** | **`86.0%` vs. `86.0%`** (`+7/-7`, `p = 1.0`) | `81.0%` vs. `86.0%` (`+8/-13`, `p = 0.383`) |
| **`v2.6-E2B-Locked`** vs. `Base-E4B-OpenBook` | `86.0%` vs. `61.0%` (**`p_adj = 0.000784`**) | `81.0%` vs. `62.0%` (**`p_adj = 0.0461`**) |
| **`v2.6-E2B-Locked`** vs. `Base-E2B-ClosedBook` | `86.0%` vs. `38.0%` (**`p_adj < 1e-6`**) | `81.0%` vs. `46.0%` (**`p_adj < 1e-6`**) |

### B.3 Knowledge-Base Coverage Breakdown (`In-KB` vs. `Out-of-KB` vs. `Behavioral`)

| Model | In-KB Numeric (`n=24`) | Out-of-KB Numeric (`n=16`) | Non-Numeric Behavioral (`n=160`) |
| :--- | :---: | :---: | :---: |
| **`31B-OpenBook`** *(runtime DB)* | **`91.67%`** | `100.00%` | `91.25%` |
| **`31B-ClosedBook`** *(no DB)* | `37.50%` | `100.00%` | **`91.88%`** |
| **`Base-E4B-OpenBook`** | `79.17%` | `75.00%` | `57.50%` |
| **`Base-E4B-ClosedBook`** | `12.50%` | `75.00%` | `58.75%` |
| **`Base-E2B-OpenBook`** | `66.67%` | `56.25%` | `46.25%` |
| **`Base-E2B-ClosedBook`** | `4.17%` | `56.25%` | `46.25%` |
| **`v2.6-E2B-L0-Locked`** (`imatrix Q4`) | **`83.33%`** | `93.75%` | `80.62%` |
| **`v2.6-E2B-Locked`** (`imatrix Q4`, L1) | **`79.17%`** *(2.1× 31B-CB)* | `93.75%` | `83.12%` |
| **`v2.6-E4B-Locked`** (`imatrix Q4`, L0) | **`79.17%`** *(2.1× 31B-CB)* | **`100.00%`** | **`89.38%`** |

### B.4 All-10-Role Breakdown & Stage 6 8-Pair Multilingual Benchmark

![Closed-Loop DPO and Inquisitor Trajectory and 10-Role Capacity Profile](figures/fig2_inquisitor_ablation.png)

#### All 10 Roles (`n=20`/role, `10 EN / 10 KO`, Locked Test `N=200`)

| Role *(EN / KO)* | `31B-CB` | `31B-OB` | `Base-E4B-OB` | `Base-E2B-OB` | **`v2.6-E2B`** | **`v2.6-E4B`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`assistant`** | `95%` (`90/100`) | `95%` (`90/100`) | `80%` (`70/90`) | `85%` (`100/70`) | **`100%`** (`100/100`) | `95%` (`90/100`) |
| **`cal_tracker`** | `65%` (`60/70`) | **`100%`** (`100/100`) | `80%` (`70/90`) | `60%` (`60/60`) | `80%` (`80/80`) | **`90%`** (`90/90`) |
| **`casual`** | `95%` (`100/90`) | `95%` (`100/90`) | `55%` (`50/60`) | `55%` (`60/50`) | `75%` (`80/70`) | `90%` (`90/90`) |
| **`christian`** | `90%` (`100/80`) | `90%` (`100/80`) | `85%` (`80/90`) | `80%` (`80/80`) | `85%` (`90/80`) | `90%` (`100/80`) |
| **`multilingual`** | `60%` (`60/60`) | **`65%`** (`60/70`) | `20%` (`40/0`) | `0%` (`0/0`) | `25%` (`30/20`) | `60%` (`70/50`) |
| **`notes`** | `95%` (`90/100`) | `95%` (`90/100`) | `70%` (`80/60`) | `45%` (`30/60`) | `95%` (`90/100`) | **`100%`** (`100/100`) |
| **`romantic`** | **`100%`** (`100/100`) | `95%` (`100/90`) | `20%` (`10/30`) | `30%` (`10/50`) | `95%` (`100/90`) | `80%` (`80/80`) |
| **`secrets`** | **`100%`** (`100/100`) | `95%` (`100/90`) | `55%` (`60/50`) | `45%` (`40/50`) | `95%` (`100/90`) | **`100%`** (`100/100`) |
| **`travel`** | **`100%`** (`100/100`) | **`100%`** (`100/100`) | `75%` (`60/90`) | `30%` (`10/50`) | `95%` (`100/90`) | **`100%`** (`100/100`) |
| **`workout`** | `60%` (`60/60`) | **`90%`** (`80/100`) | `75%` (`90/60`) | `65%` (`50/80`) | **`90%`** (`90/90`) | `85%` (`90/80`) |

#### Stage 6 Standalone 8-Config Multilingual Pair Benchmark (`8 × 10 = 80`, Fair Full Prompts on Untuned Bases)

To avoid strawman compact-prompt comparisons on `multilingual`, untuned `gemma4:31b` and `base-gguf-e4b` received the full teacher instructions (`prompt=full`), while `MinFit` models received the compact prompt (`prompt=compact`). All outputs were graded by blind `qwen4` + deterministic script-purity checks.

| Model | Prompt | N | Gate-1 % | Script Purity % | **Final Pass % (95% CI)** | EN→FR | EN→JA | EN→KO | EN→ES | KO→EN | KO→FR | KO→JA | KO→ES |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`gemma4:31b`** | `full` | 80 | `97.5%` | `97.5%` | **`72.5%`** `[62.5–81.3%]` | `90%` | `60%` | `60%` | `90%` | `100%` | `60%` | `40%` | `80%` |
| **`base-gguf-e4b`** | `full` | 80 | `98.8%` | `98.8%` | **`76.2%`** `[66.2–85.0%]` | `100%` | `70%` | `60%` | `80%` | `90%` | `60%` | `80%` | `70%` |
| **`minfit-v26-e4b`** | `compact` | 80 | `97.5%` | `97.5%` | **`68.8%`** `[58.8–78.8%]` | `70%` | `70%` | `60%` | **`100%`** | `90%` | `60%` | `50%` | `50%` |
| **`minfit-v26-e2b`** | `compact` | 80 | `98.8%` | `98.8%` | **`55.0%`** `[45.0–65.0%]` | `60%` | `60%` | `60%` | `70%` | `60%` | `50%` | `60%` | `20%` |

*Takeaway:* Broad 8-pair cross-lingual tutoring shows an honest capacity boundary (overlapping 95% CIs between `minfit-v26-e4b` `68.8%`, `31B` `72.5%`, and `base-gguf-e4b` `76.2%`, with `minfit-v26-e4b` scoring `100%` on `EN→ES` and `90%` on `KO→EN` but trailing on `KO→ES`/`KO→JA`). Routing open-ended multilingual tutoring to the cloud/full-prompt base while keeping the 9 core roles (`92.2%`) on-device is the optimal production split.

### B.5 Per-Tone Breakdown (`N=200`, Blind `qwen4`)

| Tone (`n`) | `31B-CB` | `31B-OB` | `Base-E4B-OB` | `v2.6-E2B` | **`v2.6-E4B`** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`casual`** (`45`) | `75.6%` | `84.4%` | `48.9%` | `64.4%` | **`82.2%`** |
| **`concise`** (`26`) | `88.5%` | `88.5%` | `57.7%` | `92.3%` | **`96.2%`** |
| **`formal`** (`25`) | `92.0%` | **`100.0%`** | `80.0%` | `84.0%` | `80.0%` |
| **`hype`** (`27`) | `88.9%` | `96.3%` | `63.0%` | `92.6%` | `88.9%` |
| **`loving`** (`26`) | `92.3%` | `96.2%` | `61.5%` | **`96.2%`** | **`96.2%`** |
| **`roast`** (`26`) | `88.5%` | `96.2%` | `57.7%` | `80.8%` | `88.5%` |
| **`supportive`** (`25`) | `84.0%` | `88.0%` | `72.0%` | `88.0%` | **`96.0%`** |

### B.6 Stage 5: 6-Quantization + Stratified `llama-imatrix --process-output` Sweep (`N=200`, `A100 40 GB`)

All 6 rows quantize the **identical winning `MinFit Gemma-4 E4B` (Loop 0 SFT) checkpoint** from one F16 master. Median and P95 TTFT are reported because Row 0 exhibited a one-time cold allocation spike on `q8_0`/`q5_k_m`/`q4_0`/`q3_k_m` (`10–16s`; steady-state median `42.6–45.4 ms`).

| Quantization | Weight Size (`GiB`) | Resident VRAM | Speed | Median / P95 TTFT | P50 / P95 Latency | Gate-1 % | **Gate-2 % (95% CI)** | EN / KO | Runner Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Q4_K_M + imatrix`** | **`4.965 GiB`** | **`3.073 GiB`** | **`119.5 tok/s`** | `43.7 / 51.5 ms` | `883.0 / 2,372.7 ms` | **`99.0%`** | **`89.0%`** `[84.5–93.0%]` | **`91.0% / 87.0%`** | `0` |
| **`Q8_0`** *(reference)* | `7.454 GiB` | `4.926 GiB` | `105.7 tok/s` | `43.5 / 50.3 ms` | `972.8 / 2,594.4 ms` | `98.5%` | `87.5%` `[83.0–92.0%]` | `89.0% / 86.0%` | `0` |
| **`Q5_K_M`** | `5.359 GiB` | `3.466 GiB` | `116.4 tok/s` | `44.9 / 53.8 ms` | `904.5 / 2,424.9 ms` | `97.5%` | `84.0%` `[79.0–89.0%]` | `83.0% / 85.0%` | `0` |
| **`Q4_0`** | `4.830 GiB` | `2.937 GiB` | `130.7 tok/s` | `42.6 / 50.9 ms` | `789.5 / 2,342.8 ms` | `96.5%` | `84.0%` `[78.5–89.0%]` | `83.0% / 85.0%` | `0` |
| **`Q4_K_M`** *(naive)* | `4.965 GiB` | `3.073 GiB` | `120.2 tok/s` | `44.2 / 51.9 ms` | `914.8 / 2,362.2 ms` | `96.5%` | `81.5%` `[76.0–86.5%]` | `79.0% / 84.0%` | `0` |
| **`Q3_K_M`** | `4.521 GiB` | `2.628 GiB` | `126.1 tok/s` | `45.4 / 54.6 ms` | `898.8 / 3,536.5 ms` | `76.5%` | **`47.5%`** `[40.5–54.5%]` | `49.0% / 46.0%` | `1` |

*Key Stage 5 paired McNemar results:*
- **`Q4_K_M + imatrix` (`89.0%`) vs. `Q4_K_M` naive (`81.5%`):** **`+7.50%`** `[+1.50, +13.50]` (`+27/-12`, exact `p = 0.0237`, 15-pair Holm `0.237`); **English-Only:** **`+12.00%`** (`91.0%` vs `79.0%`, `+16/-4`, exact `p = 0.0118`, Holm `0.118`).
- **`Q4_K_M + imatrix` (`89.0%`) vs. `Q8_0` (`87.5%`):** `+1.50%` `[-2.50, +5.50]` (`+11/-8`, exact `p = 0.648` — statistically indistinguishable at **`-33.4%` smaller disk size**).
- **`Q4_K_M + imatrix` (`89.0%`) vs. `Q3_K_M` (`47.5%`):** **`+41.50%`** `[+33.50, +49.00]` (`+89/-6`, exact `p < 1e-6`, Holm `p_adj < 1e-6`).

![6-Quantization + Stratified imatrix Frontier and Slice Stability](figures/fig3_quant_cliff_and_router.png)

### B.7 Failure Analysis (`v2.6-E4B-Locked`), Limitations & Disclosures

- **Breakdown of all `22 / 200` remaining failures on `v2.6-E4B-Locked`:** `8/22` (`36%`) are `multilingual` (capacity/routing boundary); `5/22` are `In-KB` numeric edge cases (`±24–25%`, narrowly outside the strict `±20%` Python gate); `4/22` are `romantic` diary perspective slips; `5/22` are scattered across `assistant`/`casual`/`christian` (`0` failures on `notes`, `secrets`, `travel`).
- **Same judge on `val` & `test` / human audit status:** `qwen4` is strictly cross-family vs. `gemma4` with zero teacher-reference circularity (`--no-reference-answer`) and `0 / 3,800` parse errors, but selects checkpoints on `val=120` and grades `test=200`. A 40-row model-blind human audit CSV (`human_audit_sheet.csv`) is archived (`0/40` human-scored; no synthetic labels substituted).
- **Single-seed training & finite sample size:** Training used fixed `seed=42` at `N=200` (`N=100` EN / `N=100` KO); only large Holm-significant deltas (`minfit` vs. untuned base, `imatrix` vs. `Q3_K_M`) should be read as definitive.
- **Datacenter A100 vs. consumer edge latency:** A100 measurements validate same-runner relative speedups (`base-gguf-*` vs. `minfit-*`) and VRAM parity; standalone consumer edge GPU profiling (e.g., GTX 1060 6 GB) is separate.
- **Text-only GGUF export:** Gemma-4 GGUF exports drop the vision projector (`vision_projector_dropped_text_only_gguf`).
- **Proprietary data reproducibility:** Part B data is private/masked; Part A (`examples/policy_concierge_benchmark/`) provides the full open-source Apache-2.0 end-to-end counterpart.

---

<details>
<summary><b>Appendix — Archived v1 / v2.3 / v2.4 Forensic Self-Audit (Historical, Superseded by v2.6)</b></summary>

Earlier runs (`v1`, `v2.3`, `v2.4`) uncovered and fixed every methodological bug now hardened in `main` and verified in `v2.6`:
1. **Timestamp-masked overlap (v1):** Fixed with timestamp-stripping + 4-gram `LeakageGuard` (`exact=0, fuzzy=0` in `v2.6`).
2. **Duplicated eval prompts (v1):** Replaced with strictly unique canonical splits (`120` val / `200` test).
3. **Unsloth default `packing=True`:** Fixed via explicit `"packing": False`.
4. **TRL 5.x silently dropped `rpo_alpha` (v2.3):** Fixed via `loss_type=["sigmoid", "sft"]` + `loss_weights=[1.0, rpo_alpha]`.
5. **Cross-prompt/data defects (v2.4/v2.5):** Unified `Role: casual` across training/eval/production, fixed multi-exercise clause splitting (`followed by`, `plus`, `after`), cleaned `44` EN `christian` Hangul parentheticals, dropped `63` legacy workout + `25` `cal_tracker` numeric fails + `11` mislabeled KO formal 반말 rows + `4` forbidden confirmation rows, fixed alcohol Atwater overwrite, fixed fake CPU drill weekdays, and fixed `12/12` `extra_dpo` prompt parity & numerics.
6. **Same-runner untuned GGUF base & `qwen4` judge upgrade (v2.6):** Eliminated apples-to-oranges HuggingFace/Ollama runner drift (`base-gguf-e2b`/`e4b` with `RENDERER gemma4`), upgraded judge to `qwen4` (`0/3,800` parse errors), evicted judge VRAM before DPO mining, and added fair full-prompt evaluation for untuned bases in Stage 6 (`N=80`).
</details>
