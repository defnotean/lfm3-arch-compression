# Equal-Byte-Budget Showdown: Beat EXL3 / FITQ 2.0 (`LiquidAI/LFM2.5-8B-A1B`)

> **Zero-Leakage & Apples-to-Apples Guarantee:** Pure-generic text only (`60% FineWeb-Edu`, `25%` Python code, `15% UltraChat SFT`; zero `WikiText-2`, zero `gsm8k`, zero passkeys). Both checkpoints strictly reloaded from disk and evaluated on identical BOS-prepended `WikiText-2` raw test (`143 × 2048` chunks, exact `128,000`-logit FP32 KLD) and identical seeded `lm-eval` (`0-shot GSM8K`).

## 1. Equal-GB Scorecard

| Model | Disk Size (GiB) | Ratio vs BF16 | Test PPL | PPL Retention % | Exact Full-Vocab KLD | P99 KLD | hcTop1 | NIAH 1K/4K (2K) | Unseen Log (2K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 Baseline | `15.773` | `1.00×` | `33.9324` | `100.00%` | `0.0000` | `0.000` | `100.00%` | `83.3% / 0.0%` | `5/6 (83.3%)` |
| Control (EXL3/FITQ-style, 32/32e) | `2.332` | `6.76×` | `43.2276` | `78.50%` | `0.8216` | `4.707` | `89.07%` | `33.3% / 0.0%` | `0/6 (0.0%)` |
| **Challenger (REAP-25% + HVQ + CALDERA + Heal)** | **`2.317`** | **`6.81×`** | **`24.6535`** | **`137.64%`** | **`0.7132`** | **`4.136`** | **`91.52%`** | **`33.3% / 0.0%`** | **`0/6 (0.0%)`** |
| Challenger + `TEAL-30%` | `2.317` | `6.81×` | `24.6394` | `137.72%` | `0.7143` | `4.131` | `91.51%` | - | - |
| Challenger + `AdaTopK(0.85, k=3.501)` | `2.317` | `6.81×` | `25.5464` | `132.83%` | `0.7117` | `4.099` | `91.50%` | - | - |

## 2. Direct Head-to-Head Paired `lm-eval`: Challenger vs Control (Equal GB)

| Task | N | BF16 | Control (EXL3-style) | Challenger (Ours) | Chal−Ctrl (pp) | 95% CI | McNemar p |
|---|---:|---:|---:|---:|---:|---:|---:|
| `arc_easy` | 400 | 38.50% | 39.75% | **46.75%** | **+7.00** | [+3.00, +11.25] | 0.00176* |
| `arc_challenge_norm` | 400 | 25.50% | 22.25% | **24.50%** | **+2.25** | [-1.75, +6.25] | 0.328 |
| `piqa_norm` | 400 | 61.50% | 53.75% | **61.75%** | **+8.00** | [+4.24, +12.25] | 0.000166* |
| `winogrande` | 400 | 49.00% | 53.75% | **48.25%** | **-5.50** | [-11.50, +0.00] | 0.0756 |
| `hellaswag_norm` | 300 | 44.67% | 41.67% | **45.67%** | **+4.00** | [-0.33, +8.34] | 0.111 |
| `mmlu` | 285 | 30.53% | 27.72% | **26.32%** | **-1.40** | [-8.07, +4.91] | 0.752 |
| `gsm8k_strict` | 60 | 0.00% | 0.00% | **0.00%** | **+0.00** | [+0.00, +0.00] | 1 |
| `gsm8k_flexible` | 60 | 38.33% | 28.33% | **1.67%** | **-26.67** | [-40.00, -15.00] | 0.000145* |
