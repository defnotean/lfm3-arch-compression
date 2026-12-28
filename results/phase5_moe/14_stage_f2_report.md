# Stage F2: EXL3/FITQ `WikiText-2` Test Scorecard & Paired `lm-eval` (`LiquidAI/LFM2.5-8B-A1B`)

> **Zero-Leakage & EXL3/FITQ Standard:** All Stage F1-Clean calibration/healing used pure-generic text ONLY (`60% FineWeb-Edu`, `25%` Python code, `15% UltraChat SFT`; zero `gsm8k`, zero passkeys). Below uses `Salesforce/wikitext` `wikitext-2-raw-v1` **`split="test"`**, non-overlapping **`2048`-token chunks**, exact FP64-accumulated NLL, and **exact full-vocabulary (`128,000`-logit FP32) KLD**.

## 1. EXL3 / FITQ `WikiText-2` Test Scorecard

| Variant | Size (GiB) | Ratio vs BF16 | Test PPL | PPL Ratio | PPL Retention % | Exact Full-Vocab Mean KLD | P99 KLD | Top-1 Agree | hcTop1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 Baseline | 15.773 | 1.00x | 33.9324 | 1.0000x | 100.00% | - | - | - | - |
| Pure W4_g128 (zero surgery) | 5.060 | 3.12x | 35.7855 | 1.0546x | 94.82% | - | - | - | - |
| Pure W2_g64 (zero surgery) | 3.591 | 4.39x | 51.7208 | 1.5242x | 65.61% | - | - | - | - |
| 1T-Equiv Pre-Heal (GPTQ-2b+AW) | 2.204 | 7.16x | 101.5556 | 2.9929x | 33.41% | 2.0024 | 8.859 | 41.30% | 64.96% |
| **1T-Equiv Clean Healed (disk)** | 1.964 | 8.03x | 32.0237 | 0.9437x | 105.96% | 1.0976 | 5.867 | 54.35% | 83.29% |
| 1T-Equiv Clean + TEAL-30% | 1.964 | 8.03x | 31.9867 | 0.9427x | 106.08% | 1.0986 | 5.870 | 54.33% | 83.30% |
| 1T-Equiv Clean + AdaTopK(0.85) | 1.964 | 8.03x | 33.7313 | 0.9941x | 100.60% | 1.1320 | 5.996 | 53.83% | 82.41% |

## 2. Live Retrieval & Fixed Generation (`enable_thinking=False`, `max_new_tokens=256`)

| Benchmark | BF16 Baseline (`15.773 GiB`) | 1T-Equiv Clean (`1.964 GiB`, `8.03x`) |
|---|---:|---:|
| Single-Key NIAH (2K) | 83.3% | 100.0% |
| 4-Key NIAH (2K) | 0.0% | 50.0% |
| Unseen-Format Incident Log (2K) | 5/6 (83.3%) | 4/6 (66.7%) |

## 3. Paired `lm-eval` Scorecard (In-Process `HFLM`, Seed=42, 0-shot GSM8K)

| Task | N | BF16 Baseline | 1T-Equiv Clean (`1.964 GiB`) | Delta (pp) | 95% CI (pp) | McNemar p |
|---|---:|---:|---:|---:|---:|---:|
| `arc_easy` | 400 | 38.50% | 44.75% | +6.25 | [+1.75, +10.75] | 0.00728* |
| `arc_challenge_norm` | 400 | 25.50% | 24.25% | -1.25 | [-5.25, +2.75] | 0.63 |
| `piqa_norm` | 400 | 61.50% | 59.50% | -2.00 | [-6.75, +2.75] | 0.456 |
| `winogrande` | 400 | 49.00% | 51.00% | +2.00 | [-4.00, +8.00] | 0.575 |
| `hellaswag_norm` | 300 | 44.67% | 45.00% | +0.33 | [-4.67, +5.33] | 1 |
| `mmlu` | 285 | 30.53% | 28.77% | -1.75 | [-8.77, +5.61] | 0.704 |
| `gsm8k_strict` | 60 | 0.00% | 0.00% | +0.00 | [+0.00, +0.00] | 1 |
| `gsm8k_flexible` | 60 | 38.33% | 3.33% | -35.00 | [-48.33, -21.67] | 1.94e-05* |
