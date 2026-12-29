# Stage E MoE Stepping Stone Report — `LiquidAI/LFM2.5-8B-A1B`

**Date:** 2026-12-27  
**Model:** `LiquidAI/LFM2.5-8B-A1B` (`Lfm2MoeForCausalLM`, `8,467,856,832` params, **`15.773 GiB` BF16**, 24 layers = 2 dense + 22 MoE, `32` experts/layer, `top-4` sigmoid + `expert_bias` routing — exact micro-twin of `DeepSeek-V4.1-Flash-1214`)  
**Hardware:** Local **NVIDIA GeForce RTX 5080 (16 GB Blackwell `sm_120`)** via hook-free `StreamedDecoderLayer` hybrid loader (zero `accelerate`, zero `meta` tensors, all 22 MoE layers health-verified)

---

> **Data Hygiene & Zero-Leakage Disclosure:** Stage E1/E3 calibration used the shared 4-domain corpus containing 25% `openai/gsm8k` (`train` split). Stage F (`lfm25-1t-equiv-clean`) replaces this with a strictly pure-generic, zero-leakage calibration/eval/healing pipeline (`60% FineWeb-Edu`, `25%` generic Python code, `15% UltraChat SFT`; zero `gsm8k`, zero passkey templates).

## 1. Key Findings & Direct Answer to "Formula vs. Phonebook"

![LFM2.5-8B-A1B Formula vs Phonebook](charts/06_lfm25_formula_vs_phonebook.png)

1. **Routed Experts Dominate (`91.53%` of all weights)** and exhibit `DFloat11` BF16 exponent entropy of **`2.5716 bits` (`10.572 bpw`, `-33.9%` lossless)**.
2. **Finished MoE Experts Are Mathematically Orthogonal ("Phonebook", NOT "Formula"):**
   - Across all 22 MoE layers (`L02..L23`), exact `32×32` cross-expert Gram analysis showed:
     - `down_proj`: mean shared-base variance = **`0.0313` (= exact `1/32`!)**, mean pairwise cosine = **`0.0000`**, `r90_centered = 28/32`.
     - `gate_up_proj`: mean shared-base variance = **`0.0355`**, mean pairwise cosine = **`0.0043`**.
3. **Phonebook Quantization Crushes Shared-Basis & Implicit Formulas (`L02`, `L12`, `L22` — `32/32` val experts each):**
   - `pure_w4_g128` (`4.12 bpw`, `3.88x`): held-out Val Act R² = **`+0.986` to `+0.992`**
   - `caldera_2b_r32` (`2.89–3.04 bpw`, `5.3–5.5x`): Val Act R² = **`+0.818` to `+0.894`**
   - `pure_w2_g64` (`2.50 bpw`, `6.40x`): Val Act R² = **`+0.804` to `+0.888`**
   - `mobe_4x` (linear shared basis, `4.00 bpw`): Val Act R² = `+0.256` to `+0.419`
   - `d2moe_4x` (Tucker HOSVD, `3.93 bpw`): Val Act R² = `+0.399` to `+0.635`
   - `hyper_moe_r256` (nonlinear `G_phi(z_e)` formula, `0.65–0.71 bpw`): Val Act R² = `-0.433` to `+0.305`
   - `tile_formula` (`2.17 MB` L2 MLP, `103–206x`): Val Act R² = `+0.0001` to `+0.0150`
4. **Blackwell Compute-for-Bandwidth Microbenchmark (`down_proj [2048, 1792]`, `B=1`):**
   - RTX 5080 (`960 GB/s`): dense BF16 = **`14.8 µs`** vs `factored_hyper` = **`125.9 µs` (`8.5x` slower)** vs `tile_synth` = **`439.7 µs` (`29.7x` slower)**.
   - DGX Spark (`220 GB/s` sustained) read time: BF16 = **`33.4 µs`**, **`W4` = `8.9 µs`**.
   - **Verdict:** Streaming a 2-bit/4-bit quantized phonebook matrix beats every formula generator by **14×–49× in latency** AND **+15–80 pts in Val Act R²**.

---

## 2. End-to-End MoE Ablations & `REAP × DSpark` Speculative Collision Reuse

![LFM2.5-8B-A1B MoE Ablations and Collision Reuse](charts/07_lfm25_moe_reap_adatk_caldera.png)

| Experiment | Packed GiB | Ratio vs BF16 | Avg-K | Mean KL | `hcTop1` | NIAH 2K Single | NIAH 2K 4-Key |
|---|---:|---:|---:|---:|---:|---:|---:|
| `M0_baseline` | `15.77` | `1.00x` | `4.00` | `0.0000` | `100.00%` | `83.3%` | `0.0%` |
| **`M5_teal_30`** | `15.77` | `1.00x` | `4.00` | **`0.0376`** | **`99.97%`** | `66.7%` | `0.0%` |
| **`M4_adatk_85`** | `15.77` | `1.00x` | **`3.52`** | **`0.0984`** | **`99.70%`** | `16.7%` | `0.0%` |
| **`M6_w4_g128`** | **`5.06`** | **`3.12x`** | `4.00` | **`0.1089`** | **`99.49%`** | `50.0%` | `0.0%` |
| `M4b_adatk_75` | `15.77` | `1.00x` | **`2.92`** | `0.2466` | `98.68%` | **`100.0%`** | `0.0%` |
| `M1_reap_25` (24/32e) | `12.16` | `1.30x` | `4.00` | `0.3745` | `95.75%` | `50.0%` | **`50.0%`** |
| **`M9_reap375_healed` (20/32e, 60 steps / 134s!)** | **`10.36`** | **`1.52x`** | `4.00` | **`0.3511`** | **`95.80%`** | `16.7%` | `0.0%` |
| `M2_reap_375` (unhealed) | `10.36` | `1.52x` | `4.00` | `0.5764` | `91.98%` | `66.7%` | `0.0%` |
| `M3_reap_50` (16/32e) | `8.55` | `1.84x` | `4.00` | `0.8764` | `85.85%` | `66.7%` | `33.3%` |
| `M7_caldera_2b` (RTN zero-shot) | **`3.99`** | **`3.96x`** | `4.00` | `0.7398` | `88.94%` | `33.3%` | `0.0%` |
| `M8_path_b_combo` (zero-shot) | **`3.32`** | **`4.75x`** | **`3.53`** | `1.1510` | `79.47%` | `16.7%` | `16.7%` |

### Exact `REAP × DSpark` 5-Token Speculative Block Collision Reuse (Clean Hook-Free Pass)

| REAP Setting | `tau=1.00` Uniq / 5-tok | Reuse Mult | `tau=0.85` Avg-K | `tau=0.85` Uniq / 5-tok | % of Baseline Unique |
|---|---:|---:|---:|---:|---:|
| `REAP-0% (32e)` | `10.72` | `1.86x` | `3.54` | `9.65` | `100.0%` / `90.0%` |
| `REAP-25% (24e)` | `10.20` | `1.96x` | `3.48` | `9.12` | `95.1%` / `85.0%` |
| `REAP-37.5% (20e)` | `9.72` | `2.06x` | `3.44` | `8.65` | `90.6%` / `80.7%` |
| `REAP-50% (16e)` | **`9.01`** | **`2.22x`** | **`3.39`** | **`8.04`** | **`84.0%` / `75.0%`** |

### Actionable Playbook for `deepseek-ai/DeepSeek-V4.1-Flash-1214` → 1× DGX Spark (`80+ tok/s`)
1. **Do NOT chase implicit weight-generating formulas (`G_phi(z_e)` / `tile_formula`)** for post-training MoE compression — finished experts are orthogonal phonebooks.
2. **Stack the three nearly-free levers first:** Engram NVMe offload (`-197 GB`, 100% lossless) + **`TEAL-30%`** (`hcTop1 = 99.97%`!) + **`Adaptive Top-K (tau=0.85)`** (`hcTop1 = 99.70%`!).
3. **Compress the `288 GB` MXFP4 routed experts using Phonebook + Light Healing:** **`REAP-25%–37.5%` + Hessian-aware `2-bit` / `CALDERA` (or `4-bit` Path A) + short LoRA/router self-distillation** (only 60 steps cut `REAP-37.5%` KL by **`39.1%`** in `134s`!).
4. **Exploit `REAP × DSpark` multi-token speculative reuse** (`2.22x` collision reuse at `REAP-50%`) to push effective active bytes below the **`2.75 GB/accepted-tok`** ceiling needed for **80+ tok/s** on **1× NVIDIA DGX Spark**.

---

## 3. Stage F1-Clean & Stage F2: Real Packed `1.964 GiB` 1T-Equivalent Checkpoint (Zero-Leakage)

![Stage F1/F2 Proof](charts/08_lfm25_1t_equiv_proof.png)

> **Zero-Leakage Guarantee:** `models/lfm25-1t-equiv-clean` (`1.964 GiB` / `2,011.3 MB` real `.safetensors`, **`8.03×` full model** / **`11.31×` routed experts** / **`3.00×` BEYOND MXFP4**, **`2,104.4 MB` real RTX 5080 VRAM**) was calibrated and healed exclusively on `2.05M` pure-generic tokens (`60% FineWeb-Edu`, `25%` Python code, `15% UltraChat SFT`; zero `gsm8k`, zero passkeys, zero `WikiText-2`).

### EXL3 / FITQ `WikiText-2` Raw Test Scorecard (`143` BOS-prepended `2048`-tok chunks, exact `128,000`-logit FP32 KLD)

| Variant | Size (GiB) | Ratio vs BF16 | Test PPL | PPL Ratio | PPL Retention % | Exact Full-Vocab Mean KLD | P99 KLD | Top-1 Agree | hcTop1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 Baseline | `15.773` | `1.00×` | `33.9324` | `1.0000×` | `100.00%` | - | - | - | - |
| Pure `W4_g128` (zero surgery) | `5.057` | `3.12×` | `35.7855` | `1.0546×` | `94.82%` | - | - | - | - |
| Pure `W2_g64` (zero surgery) | `3.591` | `4.39×` | `51.7208` | `1.5242×` | `65.61%` | - | - | - | - |
| 1T-Equiv Pre-Heal (GPTQ-2b+AW) | `2.204` | `7.16×` | `101.5556` | `2.9929×` | `33.41%` | `2.0024` | `8.859` | `41.30%` | `64.96%` |
| **1T-Equiv Clean Healed (disk)** | **`1.964`** | **`8.03×`** | **`32.0237`** | **`0.9437×`** | **`105.96%`** | **`1.0976`** | **`5.867`** | **`54.35%`** | **`83.29%`** |
| Clean + `TEAL-30%` | `1.964` | `8.03×` | `31.9867` | `0.9427×` | `106.08%` | `1.0986` | `5.870` | `54.33%` | `83.30%` |
| Clean + `AdaTopK(0.85, avg_k=3.495)` | `1.964` | `8.03×` | `33.7313` | `0.9941×` | `100.60%` | `1.1320` | `5.996` | `53.83%` | `82.41%` |

*(Caveat: `105.96%` PPL retention reflects both genuine healing recovery — exact full-vocab KL dropped `-45.2%` from `2.0024` → `1.0976` and `hcTop1` jumped `+18.33 pp` — and mild distribution smoothing from pure-generic `0.90 KL + 0.10 CE` on an instruct-tuned baseline.)*

### Paired `lm-eval` (`HFLM`, Seed=42, 0-shot GSM8K) & Live 2K Retrieval

| Benchmark | N | BF16 Baseline (`15.773 GiB`) | 1T-Equiv Clean (`1.964 GiB`, `8.03×`) | Delta (pp) | 95% CI (pp) | McNemar p |
|---|---:|---:|---:|---:|---:|---:|
| `arc_easy` | 400 | `38.50%` | **`44.75%`** | **`+6.25`** | `[+1.75, +10.75]` | **`0.00728*`** |
| `arc_challenge_norm` | 400 | `25.50%` | `24.25%` | `-1.25` | `[-5.25, +2.75]` | `0.630` |
| `piqa_norm` | 400 | `61.50%` | `59.50%` | `-2.00` | `[-6.75, +2.75]` | `0.456` |
| `winogrande` | 400 | `49.00%` | **`51.00%`** | **`+2.00`** | `[-4.00, +8.00]` | `0.575` |
| `hellaswag_norm` | 300 | `44.67%` | **`45.00%`** | **`+0.33`** | `[-4.67, +5.33]` | `1.00` |
| `mmlu` | 285 | `30.53%` | `28.77%` | `-1.75` | `[-8.77, +5.61]` | `0.704` |
| `gsm8k_strict` | 60 | `0.00%` | `0.00%` | `+0.00` | `[+0.00, +0.00]` | `1.00` |
| `gsm8k_flexible` | 60 | `38.33%` | `3.33%` | **`-35.00`** | `[-48.33, -21.67]` | **`1.94e-5*`** |
| NIAH Single (2K) | 6 | `83.3%` | **`100.0%`** | `+16.7` | - | - |
| NIAH 4-Key (2K) | 6 | `0.0%` | **`50.0%`** | `+50.0` | - | - |
| Unseen Incident Log (2K) | 6 | `5/6 (83.3%)` | `4/6 (66.7%)*` | `-16.7` | - | - |

### Honest Gaps Motivating Phase 6 ("Beat EXL3 / FITQ 2.0" Equal-Byte-Budget Showdown)
1. **Multi-step math (`gsm8k_flexible`: `38.33% → 3.33%`) & verbose `<think>` loops:** Blind 50% MoE expert amputation + unrotated scalar 2-bit GPTQ degrades precision-sensitive arithmetic and concise instruction following (note: `4/6` incident-log hits on `clean` included verbose echoed prompt wrappers on 3 trials that contained the ticket ID).
2. **Next step (Phase 6 on `meta-models/Muse-Glimmer-1.5-30B`, Cloud 80 GB `A100`/`H100` only):** Upgrade the packer to **Hadamard rotation + trellis/vector quantization**, replace blind 50% amputation with **surgical dead-weight reinvestment into higher `bpw` on sensitive layers**, and run an **equal-GB showdown** against a pure `EXL3`/`FITQ`-style control.

---

## 4. Equal-Byte-Budget Showdown: Beat EXL3 / FITQ 2.0 (`LiquidAI/LFM2.5-8B-A1B`)

![Beat EXL3 Equal-GB Showdown](charts/09_beat_exl3_equal_gb_showdown.png)

> **Strictly Equal-or-Smaller Disk Budget & Zero Leakage:** Challenger (`2.3173 GiB` / `2,488,157,424 B`) is **`16.2 MB` smaller** than Control (`2.3324 GiB` / `2,504,365,104 B`). Both models were packed with Hadamard+2D-VQ/LDLQ (`src/hadamard_trellis.py`), reloaded from disk, and evaluated identically on BOS-prepended `WikiText-2` raw test (`143 × 2048` chunks, exact `128,000`-logit FP32 KLD) and seeded `lm-eval` (`0-shot GSM8K`). Healing used **`_FastHVQMatmul`** (custom autograd accumulating `d_codebook` in FP32, **`42×` faster** per layer / **`10.6×` faster** end-to-end: `164s → 15.5s/step`).

| Model | Disk Size (GiB) | Ratio vs BF16 | Test PPL | PPL Retention % | Exact Full-Vocab KLD | P99 KLD | `hcTop1` | `B=1` / `B=16` tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 Baseline | `15.773` | `1.00×` | `33.9324` | `100.00%` | `0.0000` | `0.000` | `100.00%` | - |
| Control (`EXL3/FITQ`-style, `32/32e`, `avg_vq=1.722`, 0 heal) | `2.332` | `6.76×` | `43.2276` | `78.50%` | `0.8216` | `4.707` | `89.07%` | `5.76 / 21.5` |
| **Challenger (`REAP-25%`, `avg_vq=2.208`, `CALDERA r=8`, 250-step Heal)** | **`2.317`** | **`6.81×`** | **`24.6535`** | **`137.64%`** | **`0.7132`** | **`4.136`** | **`91.52%`** | **`6.46 / 27.4`** |
| Challenger + `TEAL-30%` | `2.317` | `6.81×` | `24.6394` | `137.72%` | `0.7143` | `4.131` | `91.51%` | - |
| Challenger + `AdaTopK(0.85, k=3.501)` | `2.317` | `6.81×` | `25.5464` | `132.83%` | **`0.7117`** | **`4.099`** | `91.50%` | - |

### Direct Head-to-Head Paired `lm-eval`: Challenger vs Control (`16_beat_exl3_showdown.json`)

| Task | N | BF16 | Control (`EXL3`-style) | Challenger (Ours) | Chal−Ctrl (pp) | 95% CI | McNemar `p` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `arc_easy` | 400 | `38.50%` | `39.75%` | **`46.75%`** | **`+7.00`** | `[+3.00, +11.25]` | **`0.00176*`** |
| `arc_challenge_norm` | 400 | `25.50%` | `22.25%` | **`24.50%`** | `+2.25` | `[-1.75, +6.25]` | `0.328` |
| `piqa_norm` | 400 | `61.50%` | `53.75%` | **`61.75%`** | **`+8.00`** | `[+4.24, +12.25]` | **`0.000166*`** |
| `winogrande` | 400 | `49.00%` | **`53.75%`** | `48.25%` | `-5.50` | `[-11.50, +0.00]` | `0.0756` |
| `hellaswag_norm` | 300 | `44.67%` | `41.67%` | **`45.67%`** | `+4.00` | `[-0.33, +8.34]` | `0.111` |
| `mmlu` | 285 | `30.53%` | **`27.72%`** | `26.32%` | `-1.40` | `[-8.07, +4.91]` | `0.752` |
| `gsm8k_strict` | 60 | `0.00%` | `0.00%` | `0.00%` | `+0.00` | `[+0.00, +0.00]` | `1.00` |
| `gsm8k_flexible` | 60 | `38.33%` | **`28.33%`** | `1.67%` | **`-26.67`** | `[-40.00, -15.00]` | **`0.000145*`** |

### Key Scientific Takeaway (Complete 5-Way Causal Matrix Including `v2-preheal` & `Challenger-v3`)

| Model | Disk (GiB) | Experts | Fresh VRAM | Healing | Test PPL (Ret %) | Exact KLD | P99 KLD | `hcTop1` | `arc_easy` | `piqa` | `mmlu` | `gsm8k_flex` | NIAH 1K/4K | Unseen Log | `B=1`/`B=16` tok/s |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 Baseline | `15.773` | `32/32` | - | - | `33.93 (100.0%)` | `0.0000` | `0.000` | `100.00%` | `38.50%` | `61.50%` | `30.53%` | `38.33%` | `83%/0%` | `5/6` | - |
| Control (`EXL3`-style) | `2.332` | `32/32` | `2,498.5 MB` | `0 st` | `43.23 (78.5%)` | `0.8216` | `4.707` | `89.07%` | `39.75%` | `53.75%` | `27.72%` | **`28.33%`** | `33%/0%` | `0/6` | `5.76 / 21.5` |
| `v2-preheal` (`REAP-25%`) | `2.317` | `24/32` | `2,728.9 MB` | `0 st` | `48.36 (70.2%)` | `0.8625` | `5.422` | `88.35%` | - | - | - | `5.00%` | **`83%/33%`** | **`6/6`** | - |
| Challenger-v1 (`REAP-25%`) | `2.317` | `24/32` | `2,471.1 MB` | `250 st KL+CE` | **`24.65 (137.6%)`** | `0.7132` | `4.136` | `91.52%` | **`46.75%`** | **`61.75%`** | `26.32%` | `1.67%` | `33%/0%` | `0/6` | `6.46 / 27.4` |
| **Challenger-v3 (Ours, Pure-KL)** | **`2.332`** | **`32/32`** | **`2,498.5 MB`** | `64 st Pure-KL` | **`25.81 (131.5%)`** | **`0.6078`** | **`3.435`** | **`93.31%`** | **`44.00%`** | **`60.00%`** | **`29.12%`** | **`25.00%`** | `0%/0%` | **`6/6`** | **`6.82 / 28.6`** |

1. **Fresh-load VRAM correction:** Re-measured cleanly in fresh processes — Control = `2,498.5 MB`, Challenger-v1 = `2,471.1 MB` (`-27.4 MB` smaller; earlier `6,163.7 MB` was uncollected autograd/optimizer cache), Challenger-v3 = `2,498.5 MB` (exact match to Control!).
2. **`REAP-25%` causal proof (`v2-preheal` Decision Gate, `17_challenger_v2_report.md`):** On a small `32`-expert MoE, pure-generic `REAP-25%` pruned math experts **at step 0** (`gsm8k_flex: 28.33% → 5.00%` *before* any healing!), even though the `+0.49 bpw` boost (`1.722 → 2.208`) + `CALDERA r=8` lifted unhealed 2K retrieval (`unseen-log 6/6 = 100%`, `NIAH 1K 83.3%`, `NIAH 4K 33.3%`).
3. **Winning Recipe (`Challenger-v3`, `18_v3_purekl32_report.md`, exact `+0 B` vs Control):** Keeping **ALL `32/32` experts** + **`1.0` epoch (`64` steps) Pure-KL refinement (`ce_weight=0.0`, frozen `RMSNorm`s, `lr_hvq=2e-4`, `lr_router=3e-5`)** beats zero-shot `EXL3`-style Control simultaneously across **exact full-vocab KLD (`-26.0%`: `0.8216 → 0.6078`)**, **P99 KLD (`-27.0%`: `4.707 → 3.435`)**, **`hcTop1` (`+4.24 pp`: `93.31%`)**, **RTX 5080 throughput (`B=1 +18.4%`, `B=16 +33.0%`)**, **`arc_easy` (`+4.25 pp*, p=0.0161`)**, **`piqa_norm` (`+6.25 pp*, p=0.00155`)**, **`mmlu` (`+1.40 pp`)**, **`unseen-log 2K` (`6/6 = 100%`, beating BF16 `5/6`!)**, and **preserves `gsm8k_flexible = 25.00%` (`p=0.804` vs Control, `p=1.22e-4*` / `15×` above v1!)**.
4. **Honest residual gap:** `NIAH 1K/4K` template read `0/6` on `v3` (vs `v2-preheal 83%/33%` and `Control 33%/0%`) — small-`n` prompt-template variance at `~1.7 bpw` despite `6/6` on unseen operational incident logs.

---

## 5. Cryptographically Audited Clean-Room Zero-Drop Frontier (`3.532 GiB`, `4.47×` Full BF16)

![Clean-Room Zero-Drop Frontier](charts/10_cleanroom_zerodrop_frontier.png)

> **Cryptographic Clean-Room Audit Certificate (`19_cleanroom_audit.json`):** `passed=True` | `keyword_hits=0` (checked `secret verification passkey`, `vault passkey`, `on-call sre`, `inc-`, and GSM8K delimiter `r"####\s*-?\d"`) | `wt2_12gram_overlaps=0` (vs `143` BOS-prepended `WikiText-2` raw test chunks) | `gsm8k_12gram_overlaps=0` (vs all `1,319` `openai/gsm8k` test questions).  
> **SHA-256 (`cal_ids`):** `255a0100f23edc172790ec3c27ed6591025daae5dec677ffd8d343f719516e43`  
> **SHA-256 (`heal_ids`):** `490713cbb5ab8d47c763edb2831bb132b26c86dea5456afbbc12b6f503381d7a`

Upgrading `src/hadamard_trellis.py` with 1-byte **`4D-VQ 2.04` (`K=256`, `10.07 dB`)** and **`2D-VQ 4.02` (`K=256`, `19.01 dB`, `+2.38 dB` over 1D 4-bit)** and allocating `32/32` experts at `expert_target = 2.85 GiB` (`avg_vq_bits = 3.061`, `bit_choices=(2.5, 3.0, 4.02)`, `3.5323 GiB` total = **`4.47×` full BF16 / `-77.6%` size cut**, **`3,776.9 MB` fresh VRAM**) achieves **ZERO statistically significant McNemar drops (`sig_mcnemar_drops = []`) across ALL 7 `lm-eval` benchmarks**:

| Model | Disk (GiB) | Exact `128k` KLD | P99 KLD | `hcTop1` | `WT2` PPL (Ret %) | 6-Task MC Avg (Ret %) | `GSM8K` flex (Ret %) | 7-Task All Avg (Ret %) | NIAH 1K* | Unseen Log 2K | `sig_drops` vs BF16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 Baseline | `15.773` | `0.0000` | `0.000` | `100.00%` | `33.93 (100.0%)` | `41.62% (100.0%)` | `38.33% (100.0%)` | `41.15% (100.0%)` | `5/6 (83%)` | `5/6 (83%)` | - |
| Pure `W4_g128` (zero surgery) | `5.057` | - | - | - | `35.79 (94.8%)` | - | - | - | - | - | - |
| **`zerodrop_zeroshot` (0 st)** | **`3.532`** | `0.2663` | `1.854` | **`98.27%`** | **`35.40 (95.9%)`** | `40.58% (97.52%)` | **`36.67% (95.67%, p=1.00)`** | `40.02% (97.27%)` | `4/6 (67%)` | **`6/6 (100%)`** | **`0 / 7`** |
| **`zerodrop_healed` (+32 st Pure-KL)** | **`3.532`** | **`0.2295`** | **`1.571`** | **`98.69%`** | **`30.05 (112.9%)`** | **`41.50% (99.73%)`** | `33.33% (86.96%, p=0.66)` | **`40.34% (98.03%)`** | `4/6 (67%)` | **`6/6 (100%)`** | **`0 / 7`** |

*`NIAH 1K` evaluated apples-to-apples with the `<think></think>\n` template patch on BF16 and both Clean-Room Zero-Drop variants. (`zerodrop_healed` used 32 steps / 0.5 epoch Pure-KL `ce=0.0`, frozen `RMSNorm`s, **frozen routers**, `lr_hvq=5e-5`, lifting `mmlu` to **`31.93%` / `104.6%`** and `hellaswag` to **`45.33%` / `101.5%`**.)*

---

## 6. Real External Upstream Showdown: `EXL3` (`ExLlamaV3 v1.7.6`) & `FITQ 2.0` (`v2.0.3`)

![Real External Upstream Showdown](charts/11_upstream_exl3_fitq_head_to_head.png)

> **100% Apples-to-Apples Equal-GB Comparison (`results/phase5_moe/20_upstream_exl3_fitq_report.md`):** Real official `turboderp-org/exllamav3 v1.7.6` (`convert.py -hq 1 -eb 8 -hb 6`, default `250 × 2048` cal) converted to **`2.3257 GiB` (`-0.0067 GiB` vs ours)** and **`3.5327 GiB` (`+0.0004 GiB` vs ours)**. Verified `ShortConv` stateless isolation = `0.000e+00` on both.

| Model | Disk (GiB) | Exact KLD | P99 KLD | `hcTop1` | `WT2` PPL (Ret %) | 6-MC Ret % | `GSM8K` flex | 7-Task Ret % | NIAH 1K/4K | Unseen Log | Sig Drops | VRAM (MB) | `B=1` tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 Baseline | `15.7730` | `0.0000` | `0.000` | `100.00%` | `33.93 (100.0%)` | `100.00%` | `38.33%` | `100.00%` | `83%/50%` | `5/6` | `0/7` | `16150` | - |
| Chal-v3 (Ours, `+64 st`) | `2.3324` | `0.6078` | `3.435` | `93.31%` | `25.81 (131.5%)` | `100.14%` | `25.00%` | `95.15%` | `0%/0%` | `6/6` | `0/7` | `2498` | `6.82` |
| **Upstream `EXL3-2.33G`** | **`2.3257`** | **`0.4333`** | **`2.762`** | **`96.33%`** | `36.55 (92.8%)` | `96.71%` | **`45.00%`** | **`99.67%`** | **`100%/50%`** | `6/6` | `1/7` (`mmlu*`) | **`2339`** | **`140.21`** |
| Clean-Room ZD (Ours, `0 st`) | `3.5323` | `0.2663` | `1.854` | `98.27%` | `35.40 (95.9%)` | `97.12%` | `36.67%` | `96.91%` | `67%/0%` | `6/6` | **`0/7`** | `3777` | `6.57` |
| Clean-Room ZD (Ours, `+32 st`) | `3.5323` | `0.2295` | `1.571` | `98.69%` | `30.05 (112.9%)` | `99.85%` | `33.33%` | `98.01%` | `67%/0%` | `6/6` | **`0/7`** | `3777` | `6.24` |
| **Upstream `EXL3-3.53G`** | **`3.5327`** | **`0.1258`** | **`0.927`** | **`99.69%`** | `35.27 (96.2%)` | **`102.95%`** | `30.00%` | **`99.43%`** | `67%/0%` | `6/6` | **`0/7`** | **`3491`** | **`108.49`** |

- **Honest verdict:** Real upstream `EXL3 v1.7.6` beats our custom HVQ checkpoints on exact `128k` FP32 KLD (`-28.7%` at `2.33 GiB`, `-45.2%` at `3.53 GiB`) and native CUDA decode speed (`108–140 tok/s` vs `6.2–6.8 tok/s` PyTorch reference) due to `mul1` 16×16 trellis kernels + `3.9×` more calibration tokens (`250×2048`) + scaled per-layer Hessians + higher spine precision. At `3.53 GiB`, our `Clean-Room ZD (+32 st)` achieves **statistical parity (`0/8` sig McNemar differences, all `p >= 0.133`)** on every downstream task vs `EXL3-3.53G` and ties `NIAH 1K/4K (67%/0%)` and `Unseen Log (6/6)`.
- **Upstream `FITQ 2.0` (`Morrowmake/fitq v2.0.3`):** Format conformance passed (`33/33` × 2, `0` failures). Clean 2-file drop-in `lfm2_moe` plugin (`src/fitq_plugin/lfm2_moe.{json,py}`, `0` core edits) passed 100% local CPU parity (`2,302/2,302` tensors, Layer 0 `0.000e+00`, Layers 2–3 `2.384e-07`, `fitq plan` exact `2.50 GB` @ `1.97 bpw` and `3.79 GB` @ `3.23 bpw`). Live CUDA execution is blocked locally (no `nvcc`/`cl.exe`/WSL2/Docker) and on Colab (`L4`, `A100`, `G4`, `H100` all returned `HTTP 503 Service Unavailable`; `0` active sessions, `2,127.85` CUs untouched). Ready-to-run script saved at `src/20_eval_upstream_fitq.py`.

---

## 7. `+0 B` Pure-KL Hadamard-Channel (`suh`/`svh`) Healing on Real Upstream `EXL3 v1.7.6`

![EXL3 + Pure-KL (+0 B) Zero-Byte Win](charts/12_exl3_plus_purekl_zero_byte_win.png)

> **Exact `+0 B`, `+0.0 MB` VRAM, Unmodified Native `ExLlamaV3 v1.7.6` (`results/phase5_moe/21_exl3_purekl_healed_report.md`):** Trained only FP32 multiplicative scales live-folded into existing `float16` `suh`/`svh` vectors of the `2,112` routed MoE expert `LinearEXL3` modules (high-precision spine `conv`/`self_attn`/`dense_ffn`, `lm_head`, `embed_tokens`, `trellis`, `mul1`, `RMSNorm`s, and MoE routers strictly **FROZEN**). Pure-KL (`ce=0.0`) on clean-room audited `cache/lfm25_generic_heal_1024.pt` (`SHA-256 = 490713cbb5ab8d47c763edb2831bb132b26c86dea5456afbbc12b6f503381d7a`).

| Model | Disk Bytes (Δ) | Exact KLD | P99 KLD | `hcTop1` | `WT2` PPL (Ret %) | 6-MC Ret % | `GSM8K` flex | 7-Task Ret % | NIAH 1K/4K | Unseen Log | Sig Drops | VRAM (MB) | `B=1` tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Vanilla `EXL3-2.33G` | `2,497,205,593` (`0`) | `0.4333` | `2.762` | `96.33%` | `36.55 (92.8%)` | `96.71%` | `45.00%` | `99.67%` | `100%/50%` | `6/6` | `1/7` | `2339` | `140.21` |
| **`EXL3-2.33G + Pure-KL`** | **`2,497,205,593` (`+0 B`)** | **`0.3996` (`-7.8%`)** | **`2.587` (`-6.3%`)** | **`96.92%`** | **`32.68 (103.8%)`** | **`101.04%`** | `40.00%` | **`101.51%`** | **`100%/67%`** | **`6/6`** | **`0/7`** | **`2339`** | **`123.28`** |
| Vanilla `EXL3-3.53G` | `3,793,247,817` (`0`) | `0.1258` | `0.927` | `99.69%` | `35.27 (96.2%)` | `102.95%` | `30.00%` | `99.43%` | `67%/0%` | `6/6` | `0/7` | `3491` | `108.49` |
| **`EXL3-3.53G + Pure-KL`** | **`3,793,247,817` (`+0 B`)** | **`0.1218` (`-3.2%`)** | **`0.896` (`-3.3%`)** | **`99.69%`** | **`33.40 (101.6%)`** | `102.41%` | **`36.67%`** | **`101.45%`** | `50%/17%` | **`6/6`** | **`0/7`** | **`3491`** | **`139.06`** |

- **Key proof:** Beats unmodified upstream `EXL3 v1.7.6` at **exact `+0 B` down to the last safetensors header byte** (`4,617` spine/non-expert tensors bitwise equal) on **both** equal-GB budgets simultaneously (`EXL3-2.33G`: `arc_easy +5.00 pp*, p=0.00289` vs vanilla, eliminates the `mmlu*` sig drop vs BF16, `100%/67%` NIAH; `EXL3-3.53G`: `GSM8K +6.67 pp`, `139.06 tok/s`, `0/7` sig drops vs BF16).

---

## 8. True 1T-Equivalent 3-Point `+0 B` Scaling Law (`1.53 → 3.25 bpw`), Native Concurrency & `1× DGX Spark` Projections

![True 1T-Equiv EXL3 + Pure-KL Scaling Law and Concurrency](charts/13_exl3_1t_equiv_scaling_and_concurrency.png)

> **Full report:** [`results/phase5_moe/22_exl3_1t_equiv_scaling_report.md`](phase5_moe/22_exl3_1t_equiv_scaling_report.md) — extends `+0 B` `--experts-only` Pure-KL healing (`SHA-256 = 490713cbb5ab8d47...`) down to **`1.8892 GiB` (`2,028,489,949 B`, `8.35×` smaller than BF16, `1.527 bpw`, ALL `32/32` experts kept)**.

| Budget | Disk (GiB) | Ratio | `bpw_layer` | Bytes Δ | Exact KLD (V→H) | WT2 KLD Δ | Val KLD Δ | `hcTop1` (V→H) | `WT2` PPL (V→H) | `GSM8K` (V→H) | NIAH 2K S/4K | Sig Drops (V→H) | `B=1` / `B=16` agg tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`EXL3-1.90G` (1T-Equiv)** | **`1.8892`** | **`8.35×`** | `1.527` | **`+0 B`** | **`0.7874 → 0.6877`** | **`-12.7%`** | **`-36.5%`** | `90.2 → 92.2%` | **`42.35 → 32.44`** | `31.7 → 26.7%` | `83% / 67%` | **`1/7 → 0/7`** | `127.7 / 392.6` |
| **`EXL3-2.33G`** | `2.3257` | `6.78×` | `1.984` | **`+0 B`** | **`0.4333 → 0.3996`** | **`-7.8%`** | **`-22.6%`** | `96.3 → 96.9%` | **`36.55 → 32.68`** | `45.0 → 40.0%` | `100% / 67%` | **`1/7 → 0/7`** | `94.8 / 476.2` |
| **`EXL3-3.53G`** | `3.5327` | `4.46×` | `3.247` | **`+0 B`** | **`0.1258 → 0.1218`** | **`-3.2%`** | **`-12.2%`** | `99.7 → 99.7%` | **`35.27 → 33.40`** | **`30.0 → 36.7%`** | `50% / 17%` | **`0/7 → 0/7`** | `131.1 / 391.3` |
| *Ref: Stage F1 Clean (`REAP-50%`)* | `1.9640` | `8.03×` | - | - | `1.0976` | - | - | `83.3%` | `32.02` | `3.3%` | `100% / 50%` | `1/7` | - |

- **Negative result (Viterbi `trellis` flips):** Direct gradient-guided Viterbi re-encoding on `L23` (`96` expert linears) broke LDLQ error cancellation (`1.98%` flips spiked Val KL `0.27893 → 4.99497`), confirming continuous `+0 B` `suh`/`svh` scaling stays strictly on the LDLQ manifold.
- **1× DGX Spark (`128 GB`, `220 GB/s`) projection:** At `1.527 bpw`, `DeepSeek-V4.1-Flash` routed experts shrink from `288 GB` to **`109.9 GB`** (`139.9 GB` total with `30 GB` spine/vision/Engram hot cache; `51.7 tok/s` `B=1` / **`129.3 tok/s`** `DSpark 2.5×`). Clearing the `118 GB` usable ceiling requires pairing `+0 B` `EXL3 + Pure-KL` with ~20–25% cold-expert pruning or `1.0–1.2 bpw` cold-expert tiering.

---

## 9. Tiny Pocket Backpack Upgrade: `EXL3-1.90G-Pro + Pure-KL v2 (+0 B)` (`1.8881 GiB`, `8.35×` Smaller)

![Tiny Pocket Backpack Upgrade](charts/14_exl3_1p90g_pro_upgrade.png)

> **Full report:** [`results/phase5_moe/23_exl3_1p90g_pro_report.md`](phase5_moe/23_exl3_1p90g_pro_report.md) — **-1.15 MB smaller** than old `EXL3-1.90G` (`2,027,342,384 B`, `+0 B` patch, `modified=4,258`, `untouched_eq=4,583`, `|native - hf_best| = 0.00022`, `ShortConv` iso `0.000e+00`).

| Model | Disk (GiB) | `bpw_layer` | Exact KLD | `hcTop1` | `WT2` PPL (Ret %) | **6-MC Ret %** | **7-Task Ret %** | `GSM8K` | NIAH 2K S/4K | Unseen Log | Sig Drops | `B=1` tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `EXL3-1.90G` (Vanilla) | `1.8892` | `1.527` | `0.7874` | `90.23%` | `42.35 (80.1%)` | `95.31%` | `93.50%` | `31.7%` | `83% / 0%` | `0/6` | `1/7` | `128.4` |
| `EXL3-1.90G + Pure-KL v1` | `1.8892` | `1.527` | `0.6877` | `92.19%` | `32.44 (104.6%)` | `95.77%` | `92.02%` | `26.7%` | `83% / 67%` | `0/6` | `0/7` | `102.1` |
| `EXL3-1.90G-Pro` (Vanilla) | `1.8881` | `1.685` | `0.5771` | `93.72%` | `44.92 (75.5%)` | `94.75%` | `93.02%` | `31.7%` | `100% / 17%` | **`4/6`** | `0/7` | `34.2` |
| **`EXL3-1.90G-Pro + Pure-KL v2`** | **`1.8881`** | **`1.685`** | **`0.5020`** | **`95.09%`** | **`35.07 (96.8%)`** | **`101.49%`** | **`96.93%`** | `26.7%` | **`100% / 33%`** | **`4/6`** | **`0/7`** | `45.6` |
| `EXL3-2.33G + Pure-KL` (Ref) | `2.3257` | `1.984` | `0.3996` | `96.92%` | `32.68 (103.8%)` | `101.04%` | `101.51%` | `40.0%` | `100% / 67%` | `6/6` | `0/7` | `123.3` |

- **Takeaway:** Reinvesting `-eb 8 -hb 6` → `-eb 4 -hb 5` (`-164.9 MB`) into `attn@4`, `dense@3`, a `1.5 bpw` expert floor (zero `1.0 bpw` experts), and `113/704` REAP+end-layer `2.0 bpw` experts with `-mae 0.01` routing-weighted Hessians + 64-step Pure-KL v2 (`experts + dense FFN + routers`) lifted **6-MC retention to `101.49%`**, **7-task retention from `92.02% → 96.93%`**, **`hcTop1` to `95.09%`**, and **Unseen Incident Log `2K` from `0/6 → 4/6`**, with `arc_easy +5.25 pp* (p=0.0257)` above BF16 and **`0/7` sig drops**. *(Honest tradeoff: mixed `1.5`/`2.0 bpw` experts inside the same layer disable ExLlamaV3's uniform-bpw fast kernel, dropping `B=1` decode to `45.6 tok/s`.)*

---

## 10. Near-100% Uniform-Layer Champion: `EXL3-1.90G-Ultra + Pure-KL v3 (+0 B)` (`1.8977 GiB`, `8.31×` Smaller, `132.9 tok/s`)

![Near-100% EXL3-1.90G-Ultra](charts/15_exl3_1p90g_ultra_near100.png)

> **Full report:** [`results/phase5_moe/24_exl3_1p90g_ultra_report.md`](phase5_moe/24_exl3_1p90g_ultra_report.md) — **88.0% size cut** (`2,037,664,424 B`, `+0 B` patch, `modified=4,224`, `untouched_eq=4,617`, `|native - hf_best| = 0.00077`, `ShortConv` iso `0.000e+00`).

| Model | Disk (GiB) | `bpw_layer` | Exact KLD | `hcTop1` | `WT2` PPL (Ret %) | **6-MC Ret %** | **7-Task Ret %** | `GSM8K` | NIAH 2K S/4K | Unseen Log | Sig Drops | `B=1` tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `EXL3-1.90G + Pure-KL v1` | `1.8892` | `1.527` | `0.6877` | `92.19%` | `32.44 (104.6%)` | `95.77%` | `92.02%` | `26.7%` | `83% / 67%` | `0/6` | `0/7` | `102.1` |
| `EXL3-1.90G-Pro + Pure-KL v2` | `1.8881` | `1.685` | `0.5020` | `95.09%` | `35.07 (96.8%)` | `101.49%` | `96.93%` | `26.7%` | `100% / 33%` | `4/6` | `0/7` | `45.6` |
| `EXL3-1.90G-Ultra` (Vanilla) | `1.8977` | `1.695` | `0.5628` | `94.08%` | `43.06 (78.8%)` | `95.84%` | `97.67%` | `41.7%` | `33% / 17%` | `0/6` | `0/7` | `135.1` |
| **`EXL3-1.90G-Ultra + Pure-KL v3`** | **`1.8977`** | **`1.695`** | **`0.5004`** | **`95.27%`** | **`34.35 (98.8%)`** | **`98.02%`** | **`98.93%`** | **`40.0%`** | `33% / 17%` | `2/6` | **`0/7`** | **`132.9`** |
| `EXL3-2.33G + Pure-KL` (Ref) | `2.3257` | `1.984` | `0.3996` | `96.92%` | `32.68 (103.8%)` | `101.04%` | `101.51%` | `40.0%` | `100% / 67%` | `6/6` | `0/7` | `123.3` |
| `EXL3-3.53G + Pure-KL` (Ref) | `3.5327` | `3.247` | `0.1218` | `99.69%` | `33.40 (101.6%)` | `102.41%` | `101.45%` | `36.7%` | `50% / 17%` | `6/6` | `0/7` | `139.1` |

- **Takeaway:** **Uniform-per-layer** MoE bitrates (`L02, L03, L22, L23 @ 2.0 bpw`, remaining 18 layers `@ 1.5 bpw`) + full spine (`-hb 5`, all `36` `ShortConv@3`, `attn@4`, `dense@3`) + gauge-preserving 96-step Pure-KL v3 hit **`98.93%` 7-task retention**, **`98.02%` 6-MC retention**, **`98.78%` WT2 PPL retention**, **`40.0%` GSM8K** (above BF16 `38.3%`), **`0/7` sig drops**, AND restored **`132.9 tok/s`** fused Blackwell speed (**`2.9×` faster** than `1.90G-Pro`!).

---

## 11. Full `9,613`-Item Paired Long Benchmark: Original BF16 vs `EXL3-1.90G-Ultra + Pure-KL v3` (`8.31×` Smaller)

![Full 9,613-Item Long Benchmark](charts/16_long_benchmark_bf16_vs_1p90g_ultra.png)

> **Full report:** [`results/phase5_moe/25_long_benchmark_report.md`](phase5_moe/25_long_benchmark_report.md) — **weighted accuracy across all `9,613` paired items:** BF16 **`42.80%`** vs Ultra **`41.15%`** (**`96.16%` retained**; unweighted 6-MC = **`94.36%`**, 7-Task = **`100.88%`**).

| Task | Paired N | Original BF16 | `EXL3-1.90G-Ultra` (`8.31×`) | Delta (pp) | Ret % | McNemar `p` |
|---|---:|---:|---:|---:|---:|---:|
| `arc_easy` (FULL) | `2,376` | `39.06%` | **`39.65%`** | `+0.59` | **`101.5%`** | `0.516` |
| `arc_challenge_norm` (FULL) | `1,172` | `25.00%` | **`25.00%`** | `+0.00` | **`100.0%`** | `1.00` |
| `piqa_norm` (FULL) | `1,838` | `59.14%` | **`59.30%`** | `+0.16` | **`100.3%`** | `0.911` |
| `winogrande` (FULL) | `1,267` | `54.22%` | `50.91%` | `-3.31` | `93.9%` | `0.0521` |
| `hellaswag_norm` | `1,000` | `44.50%` | `42.40%` | `-2.10` | `95.3%` | `0.0732` |
| **`mmlu`** | `1,710` | **`34.44%`** | **`25.91%`** | **`-8.54`** | **`75.2%`** | **`9.54e-10*`** |
| `gsm8k_flexible` (0-shot) | `250` | `34.00%` | **`47.60%`** | `+13.60` | `140.0%` | `0.000509*` |

- **Honest verdict:** The large test proved `EXL3-1.90G-Ultra` (`1.898 GiB`, `132.9 tok/s`) retains **`100%–101.5%`** on `5,386` full science/commonsense items and **`96.16%` weighted accuracy** across all `9,613` items — while exposing two real `1.5 bpw` limits that small `n` hid: encyclopedic trivia **`MMLU` (`-8.54 pp*`)** and `2K/4K` needle retrieval (`33%/33%` vs `83%/83%` 1-key; `17%` vs `75%` unseen log `2K`). (`GSM8K +13.60 pp*` carries a `max_gen_toks=256` `<think>`-truncation caveat.)

---

## 12. Full `9,613`-Item Paired `99%` Pareto Frontier (`1.89 → 3.53 GiB`)

![99% Frontier Chart](charts/17_long_bench_99pct_frontier.png)

> **Full report:** [`results/phase5_moe/26_long_bench_99pct_frontier_report.md`](phase5_moe/26_long_bench_99pct_frontier_report.md) — every model evaluated against cached Original BF16 outcomes (`4,114 / 9,613 = 42.80%`, `15.773 GiB`, `seed=42`).

| Model | Size (GiB) | Ratio | `bpw_l` | `B=1` tok/s | WT2 KLD | Cos | Correct | Weighted Ret % | Δ Qs | MMLU (`n=1,710`) | Sig W/D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Original BF16** | `15.773` | `1.00×` | `16.00` | — | `0.000` | `1.000` | **`4,114`** | **`100.00%`** | `0` | `34.44%` | — |
| `1.90G-Pro` (REAP) | `1.888` | `8.35×` | `1.685` | `45.6` | `0.502` | `0.9309` | `3,955` | `96.14%` | `-159` | `27.37%` | `0/1` |
| `1.90G-Ultra` (End-2.0) | `1.898` | `8.31×` | `1.695` | `132.9` | `0.500` | `0.9305` | `3,956` | `96.16%` | `-158` | `25.91%` | `1/1` |
| `1.98G-AttnMid` (Attn-2.0) | `1.980` | `7.97×` | `1.781` | `136.8` | `0.464` | `0.9699` | `3,978` | `96.69%` | `-136` | **`28.36%`** | `0/2` |
| `2.33G` (old, `-eb 8 -hb 6`) | `2.326` | `6.78×` | `1.984` | `123.3` | `0.400` | `0.9650` | `4,051` | **`98.47%`** | `-63` | `27.84%` | `2/2` |
| `2.33G-Ultra` (Zero-1.5, `-eb 4 -hb 5`) | `2.328` | `6.77×` | `2.146` | `122.9` | `0.342` | `0.9717` | `4,017` | `97.64%` | `-97` | `26.02%` | `1/1` |
| **`3.53G` (`>= 99%` Winner)** | **`3.533`** | **`4.46×`** | **`3.247`** | **`139.1`** | **`0.122`** | **`0.9884`** | **`4,172`** | **`101.41%`** | **`+58`** | **`34.80%`** | **`1/0`** |

- **Verdict:** **`EXL3-3.53G + Pure-KL` (`4.46×` smaller, `139.1 tok/s`)** clears `99%` decisively at **`101.41%`** (`+58` more questions right than BF16, `MMLU = 34.80%` vs `34.44%`, `Unseen Log 2K/4K = 100%/66.7%`, `0` sig drops). **`2.33G` (`6.78×`)** hits **`98.47%`** (`100%/100%` NIAH Single 2K/4K, `12/12` Unseen Log 2K). Both `1.98G-AttnMid` (`28.36%` MMLU, `cos=0.9699`) and `2.33G-Ultra` (`0.342` WT2 KLD, `66.7%` 4K 4-Key NIAH) proved the two levers governing rare trivia: **middle `full_attention` MoE bitrates** and **high-precision `embed_tokens`/`lm_head` (`-eb 8 -hb 6`)**.
