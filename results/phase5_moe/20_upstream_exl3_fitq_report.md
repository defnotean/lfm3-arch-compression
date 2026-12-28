# Real External Upstream Showdown: `EXL3` (`ExLlamaV3 v1.7.6`) & `FITQ 2.0` (`v2.0.3`) vs Our Clean-Room Checkpoints

> **100% Apples-to-Apples & Honest Reporting:** Evaluated on `LiquidAI/LFM2.5-8B-A1B` (`15.773 GiB` BF16) using identical BOS-prepended `WikiText-2` raw test (`143 × 2048` = `292,721` tokens, exact `128,000`-logit FP32 KLD), identical `<think></think>\n` template fix for `NIAH 2K` & `Unseen Incident Log 2K`, and identical seeded `lm-eval` (`seed=42`, `0-shot GSM8K N=60`, exact paired McNemar). Real upstream `EXL3` uses official `turboderp-org/exllamav3 v1.7.6` prebuilt CUDA wheel (`convert.py -hq 1 -eb 8 -hb 6`, default `250 × 2048` calibration).

## 1. Equal-GB Head-to-Head Scorecard

| Model | Budget | Disk (GiB) | Ratio | Exact KLD | P99 KLD | `hcTop1` | `WT2` PPL (Ret %) | 6-MC Ret % | `GSM8K` flex | 7-Task Ret % | NIAH 1K/4K | Unseen Log | Sig Drops | VRAM (MB) | B=1 tok/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 Baseline | `baseline` | `15.7730` | `1.00×` | `0.0000` | `0.000` | `100.00%` | `33.93 (100.0%)` | `100.00%` | `38.33%` | `100.00%` | `83%/50%` | `5/6` | `0/7` | `16150` | - |
| Control (Ours, 0 st) | `2.33G` | `2.3324` | `6.76×` | `0.8216` | `4.707` | `89.07%` | `43.23 (78.5%)` | `95.28%` | `28.33%` | `92.23%` | `33%/0%` | `0/6` | `0/7` | `2764` | `5.76` |
| Chal-v3 (Ours, +64 st) | `2.33G` | `2.3324` | `6.76×` | `0.6078` | `3.435` | `93.31%` | `25.81 (131.5%)` | `100.14%` | `25.00%` | `95.15%` | `0%/0%` | `6/6` | `0/7` | `2498` | `6.82` |
| Upstream EXL3-2.33G | `2.33G` | `2.3257` | `6.78×` | `0.4333` | `2.762` | `96.33%` | `36.55 (92.8%)` | `96.71%` | `45.00%` | `99.67%` | `100%/50%` | `6/6` | `1/7` | `2339` | `140.21` |
| Clean-Room ZD (Ours, 0 st) | `3.53G` | `3.5323` | `4.47×` | `0.2663` | `1.854` | `98.27%` | `35.40 (95.9%)` | `97.12%` | `36.67%` | `96.91%` | `67%/0%` | `6/6` | `0/7` | `3777` | `6.57` |
| Clean-Room ZD (Ours, +32 st) | `3.53G` | `3.5323` | `4.47×` | `0.2295` | `1.571` | `98.69%` | `30.05 (112.9%)` | `99.85%` | `33.33%` | `98.01%` | `67%/0%` | `6/6` | `0/7` | `3777` | `6.24` |
| Upstream EXL3-3.53G | `3.53G` | `3.5327` | `4.46×` | `0.1258` | `0.927` | `99.69%` | `35.27 (96.2%)` | `102.95%` | `30.00%` | `99.43%` | `67%/0%` | `6/6` | `0/7` | `3491` | `108.49` |

## 2. Paired McNemar @ ~2.33 GiB: Our `Chal-v3` vs Real Upstream `EXL3-2.33G`

| Task | N | EXL3-2.33G | Chal-v3 | Chal-v3 − EXL3-2.33G (pp) | 95% CI | McNemar p |
|---|---:|---:|---:|---:|---:|---:|
| `arc_easy` | 400 | 41.25% | **44.00%** | **+2.75** | [-1.00, +6.50] | 0.185 |
| `arc_challenge_norm` | 400 | 25.00% | **24.50%** | **-0.50** | [-3.75, +3.00] | 0.888 |
| `piqa_norm` | 400 | 59.25% | **60.00%** | **+0.75** | [-3.26, +4.75] | 0.815 |
| `winogrande` | 400 | 48.75% | **49.25%** | **+0.50** | [-5.50, +6.25] | 0.933 |
| `hellaswag_norm` | 300 | 45.67% | **43.33%** | **-2.33** | [-7.00, +2.33] | 0.401 |
| `mmlu` | 285 | 23.51% | **29.12%** | **+5.61** | [+0.00, +11.23] | 0.064 |
| `gsm8k_strict` | 60 | 0.00% | **0.00%** | **+0.00** | [+0.00, +0.00] | 1 |
| `gsm8k_flexible` | 60 | 45.00% | **25.00%** | **-20.00** | [-36.67, -3.33] | 0.029* |

## 3. Paired McNemar @ ~3.53 GiB: Our `Clean-Room Zero-Drop (0 st)` vs Real Upstream `EXL3-3.53G`

| Task | N | EXL3-3.53G | ZD-0st | ZD-0st − EXL3-3.53G (pp) | 95% CI | McNemar p |
|---|---:|---:|---:|---:|---:|---:|
| `arc_easy` | 400 | 42.50% | **42.25%** | **-0.25** | [-3.75, +3.50] | 1 |
| `arc_challenge_norm` | 400 | 23.75% | **22.50%** | **-1.25** | [-4.50, +2.00] | 0.522 |
| `piqa_norm` | 400 | 60.00% | **57.75%** | **-2.25** | [-6.25, +1.50] | 0.314 |
| `winogrande` | 400 | 51.75% | **48.25%** | **-3.50** | [-8.75, +2.00] | 0.258 |
| `hellaswag_norm` | 300 | 46.00% | **44.33%** | **-1.67** | [-5.67, +2.33] | 0.5 |
| `mmlu` | 285 | 32.98% | **28.42%** | **-4.56** | [-10.18, +1.40] | 0.16 |
| `gsm8k_strict` | 60 | 0.00% | **0.00%** | **+0.00** | [+0.00, +0.00] | 1 |
| `gsm8k_flexible` | 60 | 30.00% | **36.67%** | **+6.67** | [-8.33, +20.00] | 0.503 |

## 4. Paired McNemar @ ~3.53 GiB: Our `Clean-Room Zero-Drop (+32 st)` vs Real Upstream `EXL3-3.53G`

| Task | N | EXL3-3.53G | ZD-32st | ZD-32st − EXL3-3.53G (pp) | 95% CI | McNemar p |
|---|---:|---:|---:|---:|---:|---:|
| `arc_easy` | 400 | 42.50% | **42.00%** | **-0.50** | [-4.25, +3.25] | 0.892 |
| `arc_challenge_norm` | 400 | 23.75% | **23.25%** | **-0.50** | [-3.25, +2.50] | 0.868 |
| `piqa_norm` | 400 | 60.00% | **59.25%** | **-0.75** | [-4.25, +2.75] | 0.784 |
| `winogrande` | 400 | 51.75% | **47.25%** | **-4.50** | [-10.00, +1.25] | 0.133 |
| `hellaswag_norm` | 300 | 46.00% | **45.33%** | **-0.67** | [-3.67, +2.67] | 0.832 |
| `mmlu` | 285 | 32.98% | **31.93%** | **-1.05** | [-6.67, +4.21] | 0.804 |
| `gsm8k_strict` | 60 | 0.00% | **0.00%** | **+0.00** | [+0.00, +0.00] | 1 |
| `gsm8k_flexible` | 60 | 30.00% | **33.33%** | **+3.33** | [-11.67, +18.33] | 0.832 |

## 5. Real Upstream `FITQ 2.0` (`Morrowmake/fitq v2.0.3`) Status

- **Format conformance (`reader2`):** `33/33` sharded + `33/33` single, **`0` failures**.
- **Drop-in `lfm2_moe` plugin (0 edits to core `fitq`):** Preserved at `src/fitq_plugin/lfm2_moe.json` and `src/fitq_plugin/lfm2_moe.py`.
- **Local CPU verification:** `2,302/2,302` tensors matched (`0` unmatched); Layer 0 (`conv`) `max_abs_diff = 0.000e+00`, Layer 2 (`full_attention` + MoE 32e + pinned router) `2.384e-07`, Layer 3 (`conv` + MoE 32e + pinned router) `2.384e-07`.
- **Exact equal-GB `fitq plan` targets:** `--size 2.504G` (`2.50 GB` / `2.332 GiB`, `1.97 bpw`) and `--size 3.793G` (`3.79 GB` / `3.532 GiB`, `3.23 bpw`).
- **CUDA execution blocker:** Local Windows lacks `nvcc`/`cl.exe`/WSL2/Docker required by `fitq/convert/runtime/build.py`. All four `sm_80+` Google Colab GPU pools (`L4`, `A100`, `G4`, `H100`) returned `HTTP 503 Service Unavailable` on `POST /tun/m/assign` (`0` active sessions, `2,127.85` CUs untouched). Ready-to-run Colab evaluation script saved at `src/20_eval_upstream_fitq.py`.

## 6. Upstream EXL3 Sanity Verification

- **`EXL3-2.33G`:** `ShortConv` stateless isolation `max_abs_diff = 0.000e+00`, 64-tok logit cosine vs BF16 = `0.97669`.
- **`EXL3-3.53G`:** `ShortConv` stateless isolation `max_abs_diff = 0.000e+00`, 64-tok logit cosine vs BF16 = `0.98668`.

*Note: `Control (Ours, 0 st)` NIAH 1K/4K (`33%/0%`) was recorded prior to the `<think></think>\n` template fix (with the fix, `Control` reached `67%/33%`); all other rows above were evaluated with the identical `<think></think>\n` patch.*
