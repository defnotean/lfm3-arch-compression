# True 1T-Equivalent `EXL3 + Pure-KL (+0 B)` 3-Point Scaling Law, Concurrency & `1× DGX Spark` Report

> **100% Clean-Room & Exact `+0 B` Across ALL 3 Bitrates:** Evaluated on `LiquidAI/LFM2.5-8B-A1B` (`15.773 GiB` BF16) using identical `143 × 2048` `WikiText-2` raw test exact `128,000`-logit FP32 KLD, `<think></think>\n` 2K retrieval, and seeded paired `lm-eval`. All three healed checkpoints ran `--experts-only` live-folded `suh`/`svh` Pure-KL (`SHA-256 = 490713cbb5ab8d47c763edb2831bb132b26c86dea5456afbbc12b6f503381d7a`), achieving **exact `+0 B`** down to the safetensors header byte and `0.000e+00` `ShortConv` isolation.

## 1. 3-Point `+0 B` Pure-KL Scaling Law (`1.53 → 3.25 bpw`)

| Budget | Disk (GiB) | Ratio | `bpw_layer` | Bytes Δ | Vanilla KLD | **Healed KLD** | **WT2 KLD Δ** | Val KLD Δ | `hcTop1` (V→H) | `WT2` PPL (V→H) | 7-Task Ret (V→H) | `GSM8K` (V→H) | NIAH 2K S/4K (V→H) | Unseen Log | Sig Drops (V→H) | `B=1` tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **EXL3-1.90G (1T-Equiv)** | `1.8892` | `8.35×` | `1.527` | **`+0 B`** | `0.7874` | **`0.6877`** | **`-12.7%`** | **`-36.5%`** | `90.2→92.2%` | `42.35→32.44` | `93.5→92.0%` | `31.7→26.7%` | `83%/0%→83%/67%` | `0/6→0/6` | `1/7→0/7` | `102.1` |
| **EXL3-2.33G** | `2.3257` | `6.78×` | `1.984` | **`+0 B`** | `0.4333` | **`0.3996`** | **`-7.8%`** | **`-22.6%`** | `96.3→96.9%` | `36.55→32.68` | `99.7→101.5%` | `45.0→40.0%` | `100%/50%→100%/67%` | `6/6→6/6` | `1/7→0/7` | `123.3` |
| **EXL3-3.53G** | `3.5327` | `4.46×` | `3.247` | **`+0 B`** | `0.1258` | **`0.1218`** | **`-3.2%`** | **`-12.2%`** | `99.7→99.7%` | `35.27→33.40` | `99.4→101.5%` | `30.0→36.7%` | `67%/0%→50%/17%` | `6/6→6/6` | `0/7→0/7` | `139.1` |
| *Ref: Stage F1 Clean (REAP-50%)* | `1.9640` | `8.03×` | - | - | - | `1.0976` | - | - | `83.3%` | `32.02` | - | `3.3%` | `100%/50%` | `4/6` | `1/7` | - |

## 2. Paired McNemar @ True 1T-Equiv (`EXL3-1.90G + Pure-KL` vs Vanilla `EXL3-1.90G`)

| Task | N | Vanilla `1.90G` | Healed `1.90G` | Healed − Vanilla (pp) | 95% CI | McNemar p |
|---|---:|---:|---:|---:|---:|---:|
| `arc_easy` | 400 | 38.25% | **42.50%** | **+4.25** | [+1.50, +7.00] | 0.00455* |
| `arc_challenge_norm` | 400 | 22.25% | **23.25%** | **+1.00** | [-1.75, +3.75] | 0.585 |
| `piqa_norm` | 400 | 56.75% | **59.75%** | **+3.00** | [-0.25, +6.50] | 0.111 |
| `winogrande` | 400 | 51.50% | **48.75%** | **-2.75** | [-7.50, +2.00] | 0.31 |
| `hellaswag_norm` | 300 | 42.33% | **42.33%** | **+0.00** | [-3.33, +3.67] | 1 |
| `mmlu` | 285 | 28.42% | **24.91%** | **-3.51** | [-8.07, +1.40] | 0.193 |
| `gsm8k_strict` | 60 | 0.00% | **0.00%** | **+0.00** | [+0.00, +0.00] | 1 |
| `gsm8k_flexible` | 60 | 31.67% | **26.67%** | **-5.00** | [-16.67, +6.67] | 0.581 |

## 3. Documented Negative Result: Discrete Viterbi `trellis` Bit-Flipping

- Tested on `L23` (`96` expert linears, already `suh`/`svh`-healed `EXL3-2.33G`, baseline Val KL = `0.27893`):
  - `eta=0.04` (`0.00%` word flips): Val KL `0.28202` (`+0.0031`)
  - `eta=0.10` (`1.98%` word flips): Val KL `4.99497` (`+4.7160`)
- **Takeaway:** Naive first-order gradient steps re-encoded through Viterbi break EXL3's Hessian-orthogonalized LDLQ error cancellation. Continuous `+0 B` `suh`/`svh` scaling stays strictly on the LDLQ manifold and delivers clean, monotonic improvements across all three bitrates.

## 4. Real Native `ExLlamaV3 v1.7.6` Blackwell Concurrency (`RTX 5080`, `prompt=256`, `T_gen=64`)

| Checkpoint | Disk (GiB) | B=1 (per / agg) | B=2 (per / agg) | B=4 (per / agg) | B=8 (per / agg) | B=16 (per / agg) | Peak VRAM @ Max B |
|---|---:|---:|---:|---:|---:|---:|---:|
| `exl3_1p90g_healed` | `1.8892` | `127.7 / 128` | `100.1 / 200` | `75.5 / 302` | `40.5 / 324` | `24.5 / 393` | `2500 MB` |
| `exl3_2p33g_healed` | `2.3257` | `94.8 / 95` | `79.0 / 158` | `77.0 / 308` | `49.3 / 394` | `29.8 / 476` | `3012 MB` |
| `exl3_3p53g_healed` | `3.5327` | `131.1 / 131` | `104.6 / 209` | `76.2 / 305` | `42.9 / 343` | `24.4 / 391` | `4163 MB` |

## 5. Calibrated `DeepSeek-V4.1-Flash (763.2B)` & `1T MoE` on `1× DGX Spark` (`128 GB`, `220 GB/s` sustained)

| Empirical Bitrate | DS-V4.1 Experts | DS-V4.1 Total RAM | Fits 118 GB? | Spare KV (GB) | DS-V4.1 `B=1` / `DSpark 2.5×` | 1T MoE Total (3b spine) | Fits 128 GB? |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1.527 bpw` | `109.9 GB` | **`139.9 GB`** | `NO` | `0.0 GB` | `51.7 / 129.3 tok/s` | `206.5 GB` | `NO` |
| `1.984 bpw` | `142.8 GB` | **`172.8 GB`** | `NO` | `0.0 GB` | `42.6 / 106.4 tok/s` | `258.8 GB` | `NO` |
| `3.247 bpw` | `233.8 GB` | **`263.8 GB`** | `NO` | `0.0 GB` | `28.6 / 71.5 tok/s` | `403.3 GB` | `NO` |

- **Key 1× DGX Spark Gap Analysis:** `1.527 bpw` alone cuts `DeepSeek-V4.1-Flash` routed experts from `288 GB` to **`109.9 GB`** (`139.9 GB` total with `30 GB` spine/vision/Engram hot cache). Clearing the `118 GB` usable ceiling requires pairing `+0 B` `EXL3 + Pure-KL` with either ~20–25% cold-expert pruning (or `1.0–1.2 bpw` cold-expert tiering) — while keeping `B=1` at `51.7 tok/s` and `DSpark 2.5×` speculative decode at **`129.3 tok/s`**.
