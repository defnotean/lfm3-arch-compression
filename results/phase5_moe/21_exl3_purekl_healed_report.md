# `+0 B` Pure-KL Hadamard-Channel (`suh`/`svh`) Healing on Real Upstream `EXL3 v1.7.6`

> **100% Clean-Room & Exact `+0 B` Proof:** Trained ONLY FP32 multiplicative scales folded algebraically into the existing `float16` `suh`/`svh` vectors of the `2,112` routed MoE expert `LinearEXL3` modules (high-precision spine `conv`/`self_attn`/`dense_ffn`, `lm_head`, `embed_tokens`, `trellis`, `mul1`, `RMSNorm`s, and MoE routers strictly **FROZEN**). Pure-KL (`ce=0.0`) on audited `cache/lfm25_generic_heal_1024.pt` (`SHA-256 = 490713cbb5ab8d47c763edb2831bb132b26c86dea5456afbbc12b6f503381d7a`, `0` WT2/GSM8K/passkey overlaps). Checkpoint selection used **only** held-out generic `cache/lfm25_generic_teacher_eval.pt`. Reloaded and benchmarked with **unmodified native upstream `ExLlamaV3 v1.7.6`**.

## 1. Exact Byte-Equality & Native Compatibility Verification

| Budget | Vanilla `model.safetensors` | Healed `model.safetensors` | Disk Delta | Best Step | Generic Val KL (HF) | Generic Val KL (Native EXL3) | `ShortConv` Iso | VRAM Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `2.33 GiB` | `2,497,205,593 B` | `2,497,205,593 B` | **`+0 B`** | `24` | `0.3632 → 0.2789` (`-0.0842`) | `0.3646 → 0.2821` (`-0.0825`) | `0.00e+00` | `+0.0 MB` |
| `3.53 GiB` | `3,793,247,817 B` | `3,793,247,817 B` | **`+0 B`** | `32` | `0.1230 → 0.1096` (`-0.0134`) | `0.1254 → 0.1101` (`-0.0154`) | `0.00e+00` | `+0.0 MB` |

## 2. Full Equal-GB Before/After Scorecard (`LiquidAI/LFM2.5-8B-A1B`)

| Model | Budget | Disk (GiB) | Ratio | Exact KLD | P99 KLD | `hcTop1` | `WT2` PPL (Ret %) | 6-MC Ret % | `GSM8K` flex | 7-Task Ret % | NIAH 1K/4K | Unseen Log | Sig Drops | VRAM (MB) | B=1 tok/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 Baseline | `baseline` | `15.7730` | `1.00×` | `0.0000` | `0.000` | `100.00%` | `33.93 (100.0%)` | `100.00%` | `38.33%` | `100.00%` | `83%/50%` | `5/6` | `0/7` | `16150` | - |
| Control (Ours, 0 st) | `2.33G` | `2.3324` | `6.76×` | `0.8216` | `4.707` | `89.07%` | `43.23 (78.5%)` | `95.28%` | `28.33%` | `92.23%` | `33%/0%` | `0/6` | `0/7` | `2764` | `5.76` |
| Chal-v3 (Ours, +64 st) | `2.33G` | `2.3324` | `6.76×` | `0.6078` | `3.435` | `93.31%` | `25.81 (131.5%)` | `100.14%` | `25.00%` | `95.15%` | `0%/0%` | `6/6` | `0/7` | `2498` | `6.82` |
| Vanilla EXL3-2.33G | `2.33G` | `2.3257` | `6.78×` | `0.4333` | `2.762` | `96.33%` | `36.55 (92.8%)` | `96.71%` | `45.00%` | `99.67%` | `100%/50%` | `6/6` | `1/7` | `2339` | `140.21` |
| EXL3-2.33G + Pure-KL (+0 B) | `2.33G` | `2.3257` | `6.78×` | `0.3996` | `2.587` | `96.92%` | `32.68 (103.8%)` | `101.04%` | `40.00%` | `101.51%` | `100%/67%` | `6/6` | `0/7` | `2339` | `123.28` |
| Clean-Room ZD (Ours, 0 st) | `3.53G` | `3.5323` | `4.47×` | `0.2663` | `1.854` | `98.27%` | `35.40 (95.9%)` | `97.12%` | `36.67%` | `96.91%` | `67%/0%` | `6/6` | `0/7` | `3777` | `6.57` |
| Clean-Room ZD (Ours, +32 st) | `3.53G` | `3.5323` | `4.47×` | `0.2295` | `1.571` | `98.69%` | `30.05 (112.9%)` | `99.85%` | `33.33%` | `98.01%` | `67%/0%` | `6/6` | `0/7` | `3777` | `6.24` |
| Vanilla EXL3-3.53G | `3.53G` | `3.5327` | `4.46×` | `0.1258` | `0.927` | `99.69%` | `35.27 (96.2%)` | `102.95%` | `30.00%` | `99.43%` | `67%/0%` | `6/6` | `0/7` | `3491` | `108.49` |
| EXL3-3.53G + Pure-KL (+0 B) | `3.53G` | `3.5327` | `4.46×` | `0.1218` | `0.896` | `99.69%` | `33.40 (101.6%)` | `102.41%` | `36.67%` | `101.45%` | `50%/17%` | `6/6` | `0/7` | `3491` | `139.06` |

## 3. Paired McNemar @ `2.33 GiB`: `EXL3-2.33G + Pure-KL` vs Vanilla `EXL3-2.33G`

| Task | N | Vanilla | Healed | Healed − Vanilla (pp) | 95% CI | McNemar p |
|---|---:|---:|---:|---:|---:|---:|
| `arc_easy` | 400 | 41.25% | **46.25%** | **+5.00** | [+2.00, +8.25] | 0.00289* |
| `arc_challenge_norm` | 400 | 25.00% | **27.25%** | **+2.25** | [-0.25, +4.50] | 0.0931 |
| `piqa_norm` | 400 | 59.25% | **60.25%** | **+1.00** | [-2.00, +4.25] | 0.636 |
| `winogrande` | 400 | 48.75% | **48.50%** | **-0.25** | [-4.25, +3.75] | 1 |
| `hellaswag_norm` | 300 | 45.67% | **46.00%** | **+0.33** | [-2.33, +3.00] | 1 |
| `mmlu` | 285 | 23.51% | **24.21%** | **+0.70** | [-3.51, +4.91] | 0.871 |
| `gsm8k_strict` | 60 | 0.00% | **0.00%** | **+0.00** | [+0.00, +0.00] | 1 |
| `gsm8k_flexible` | 60 | 45.00% | **40.00%** | **-5.00** | [-15.00, +5.00] | 0.508 |

## 4. Paired McNemar @ `3.53 GiB`: `EXL3-3.53G + Pure-KL` vs Vanilla `EXL3-3.53G`

| Task | N | Vanilla | Healed | Healed − Vanilla (pp) | 95% CI | McNemar p |
|---|---:|---:|---:|---:|---:|---:|
| `arc_easy` | 400 | 42.50% | **44.25%** | **+1.75** | [-0.50, +4.25] | 0.21 |
| `arc_challenge_norm` | 400 | 23.75% | **24.50%** | **+0.75** | [-0.75, +2.26] | 0.549 |
| `piqa_norm` | 400 | 60.00% | **62.50%** | **+2.50** | [+0.00, +5.00] | 0.0755 |
| `winogrande` | 400 | 51.75% | **51.25%** | **-0.50** | [-4.25, +3.50] | 0.905 |
| `hellaswag_norm` | 300 | 46.00% | **46.00%** | **+0.00** | [-2.33, +2.33] | 1 |
| `mmlu` | 285 | 32.98% | **28.77%** | **-4.21** | [-8.42, -0.35] | 0.0576 |
| `gsm8k_strict` | 60 | 0.00% | **0.00%** | **+0.00** | [+0.00, +0.00] | 1 |
| `gsm8k_flexible` | 60 | 30.00% | **36.67%** | **+6.67** | [-5.00, +18.33] | 0.388 |

## 5. Exact Summary Deltas vs Vanilla Upstream `EXL3`

- **`2.33 GiB` (`+0 B`):** Exact KLD `0.4333 → 0.3996` (**`-7.8%`**), P99 KLD `2.762 → 2.587` (**`-6.3%`**), `hcTop1` `96.33% → 96.92%` (`+0.59 pp`), `WT2` PPL `36.55 → 32.68`, `B=1` speed `140.21 → 123.28 tok/s`, sig drops vs BF16: `1/7 → 0/7`.
- **`3.53 GiB` (`+0 B`):** Exact KLD `0.1258 → 0.1218` (**`-3.2%`**), P99 KLD `0.927 → 0.896` (**`-3.3%`**), `hcTop1` `99.69% → 99.69%` (`+0.00 pp`), `WT2` PPL `35.27 → 33.40`, `B=1` speed `108.49 → 139.06 tok/s`, sig drops vs BF16: `0/7 → 0/7`.
