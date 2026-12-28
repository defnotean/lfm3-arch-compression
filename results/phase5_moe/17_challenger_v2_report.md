# Challenger-v2 Reasoning-Safe Ablation (`LiquidAI/LFM2.5-8B-A1B`, Equal <=2.3324 GiB Budget)

> **Zero-Leakage & Causal Isolation:** Pure-generic text only (`60% FineWeb-Edu`, `25%` Python code, `15% UltraChat SFT`; zero `WikiText-2`, zero `gsm8k`, zero passkeys). All checkpoints strictly reloaded from disk and evaluated identically on BOS-prepended `WikiText-2` raw test (`143 × 2048` chunks, exact `128,000`-logit FP32 KLD) and seeded `lm-eval` (`0-shot GSM8K, N=60, max_gen_toks=256`).

## 1. 4-Way Equal-GB Causal Comparison

| Model | Disk (GiB) | Healing | Test PPL (Ret %) | Exact KLD | hcTop1 | `gsm8k_flex` | `arc_easy` | `piqa` | `hellaswag` | NIAH 1K/4K | Unseen Log |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 Baseline | `15.773` | - | `33.93 (100.0%)` | `0.0000` | `100.00%` | `38.33%` | `38.50%` | `61.50%` | `44.67%` | `83.3%/0.0%` | `5/6` |
| Control (`EXL3`-style, 32/32e) | `2.332` | `0 steps` | `43.23 (78.5%)` | `0.8216` | `89.07%` | **`28.33%`** | `39.75%` | `53.75%` | `41.67%` | `33.3%/0.0%` | `0/6` |
| Challenger-v1 (`REAP-25%`, KL+CE) | `2.317` | `250 st (3.91 ep)` | `24.65 (137.6%)` | `0.7132` | `91.52%` | `1.67%` | `46.75%` | `61.75%` | `45.67%` | `33.3%/0.0%` | `0/6` |
| **v2-preheal (`REAP-25%`, 0 heal)** | `2.317` | `0 steps` | `48.36 (70.2%)` | `0.8625` | `88.35%` | **`5.00%`** | - | - | - | `83.3%/33.3%` | `6/6` |

**Run Status:** `GATE_STOP_REAP25_PRUNED_MATH`
