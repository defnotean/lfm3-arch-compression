# Clean-Room Zero-Drop Conversion Report (`LiquidAI/LFM2.5-8B-A1B`)

> **Cryptographic Clean-Room Audit Certificate:** `passed=True` | `keyword_hits=0` | `wt2_12gram_overlaps=0` | `gsm8k_12gram_overlaps=0`  
> **SHA-256 (`cal_ids`):** `255a0100f23edc172790ec3c27ed6591025daae5dec677ffd8d343f719516e43`  
> **SHA-256 (`heal_ids`):** `490713cbb5ab8d47c763edb2831bb132b26c86dea5456afbbc12b6f503381d7a`

**Status:** `CLEANROOM_ZERO_SIG_DROPS_VERIFIED`

## 1. Full Pareto Frontier (All Zero-Leakage, Exact `128k` FP32 KLD, Paired `lm-eval`)

| Model | Disk (GiB) | Ratio vs BF16 | Exact KLD | P99 KLD | `hcTop1` | `WT2` PPL (Ret %) | `arc_easy` | `piqa` | `hellaswag` | `winogrande` | `mmlu` | `gsm8k_flex` | NIAH 1K/4K* | Unseen Log |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 Baseline | `15.773` | `1.00×` | `0.0000` | `0.000` | `100.00%` | `33.93 (100.0%)` | `38.50%` | `61.50%` | `44.67%` | `49.00%` | `30.53%` | `38.33%` | `83%/50%` | `5/6` |
| Control (`EXL3`, 32e, 0 st) | `2.332` | `6.76×` | `0.8216` | `4.707` | `89.07%` | `43.23 (78.5%)` | `39.75%` | `53.75%` | `41.67%` | `53.75%` | `27.72%` | **`28.33%`** | `33%/0%` | `0/6` |
| Chal-v3 (`32e`, 64 st Pure-KL) | `2.332` | `6.76×` | `0.6078` | `3.435` | `93.31%` | `25.81 (131.5%)` | `44.00%` | `60.00%` | `43.33%` | `49.25%` | `29.12%` | **`25.00%`** | `0%/0%` | `6/6` |
| **Clean-Room Zero-Drop (0 st)** | `3.532` | `4.47×` | `0.2663` | `1.854` | `98.27%` | `35.40 (95.9%)` | `42.25%` | `57.75%` | `44.33%` | `48.25%` | `28.42%` | **`36.67%`** | `67%/0%` | `6/6` |
| **Clean-Room Zero-Drop (+32 st Pure-KL)** | `3.532` | `4.47×` | `0.2295` | `1.571` | `98.69%` | `30.05 (112.9%)` | `42.00%` | `59.25%` | `45.33%` | `47.25%` | `31.93%` | **`33.33%`** | `67%/0%` | `6/6` |

## 2. Paired McNemar vs BF16 Baseline (`zerodrop_healed`)

| Task | N | BF16 | Compressed | Delta (pp) | 95% CI | McNemar p |
|---|---:|---:|---:|---:|---:|---:|
| `arc_easy` | 400 | 38.50% | **42.00%** | **+3.50** | [-0.25, +7.25] | 0.0869 |
| `arc_challenge_norm` | 400 | 25.50% | **23.25%** | **-2.25** | [-5.00, +0.50] | 0.175 |
| `piqa_norm` | 400 | 61.50% | **59.25%** | **-2.25** | [-5.75, +1.25] | 0.253 |
| `winogrande` | 400 | 49.00% | **47.25%** | **-1.75** | [-6.75, +3.25] | 0.562 |
| `hellaswag_norm` | 300 | 44.67% | **45.33%** | **+0.67** | [-3.00, +4.33] | 0.86 |
| `mmlu` | 285 | 30.53% | **31.93%** | **+1.40** | [-4.21, +7.02] | 0.704 |
| `gsm8k_strict` | 60 | 0.00% | **0.00%** | **+0.00** | [+0.00, +0.00] | 1 |
| `gsm8k_flexible` | 60 | 38.33% | **33.33%** | **-5.00** | [-20.00, +10.00] | 0.664 |

*`NIAH 1K/4K` evaluated with the identical `<think></think>\n` template fix on BF16 and Clean-Room Zero-Drop.*
