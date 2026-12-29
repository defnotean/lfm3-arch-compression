# Tiny Pocket Backpack Upgrade: `EXL3-1.90G-Pro + Pure-KL v2 (+0 B)` (`1.8881 GiB`, `8.35×` Smaller)

> **100% Clean-Room, Exact `+0 B`, `-1.15 MB` Smaller Than Old `EXL3-1.90G`:** Reclaimed `164.9 MB` by shifting `-eb 8 -hb 6` → `-eb 4 -hb 5`, eliminating all `1.0 bpw` experts (`1.5 bpw` floor), promoting **`113/704`** top clean-room REAP + end-layer experts to `2.0 bpw`, raising `self_attn` `3 → 4 bpw` & dense `L00`/`L01` FFN `2 → 3 bpw`, converting with per-expert routing-weighted Hessians (`-mae 0.01 -cr 250`), and applying 64 steps (`1.0` unique epoch, `SHA-256 = 490713cbb5ab8d47c763edb2831bb132b26c86dea5456afbbc12b6f503381d7a`) of `+0 B` Pure-KL v2 (`--experts-only --include-dense-ffn --train-routers`).

## 1. 5-Way Causal Waterfall (`LiquidAI/LFM2.5-8B-A1B`, `15.773 GiB` BF16)

| Model | Disk (GiB) | `bpw_layer` | Exact KLD | P99 KLD | `hcTop1` | `WT2` PPL (Ret %) | **6-MC Ret %** | **7-Task Ret %** | `GSM8K` | NIAH 2K S/4K | Unseen Log | Sig Drops | `B=1` tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **EXL3-1.90G (Vanilla)** | `1.8892` | `1.527` | **`0.7874`** | `4.500` | `90.23%` | `42.35 (80.1%)` | **`95.31%`** | **`93.50%`** | `31.7%` | `83% / 0%` | **`0/6`** | `1/7` | `128.4` |
| **EXL3-1.90G + Pure-KL v1 (+0 B)** | `1.8892` | `1.527` | **`0.6877`** | `4.088` | `92.19%` | `32.44 (104.6%)` | **`95.77%`** | **`92.02%`** | `26.7%` | `83% / 67%` | **`0/6`** | `0/7` | `102.1` |
| **EXL3-1.90G-Pro (Vanilla)** | `1.8881` | `1.685` | **`0.5771`** | `3.675` | `93.72%` | `44.92 (75.5%)` | **`94.75%`** | **`93.02%`** | `31.7%` | `100% / 17%` | **`4/6`** | `0/7` | `34.2` |
| **EXL3-1.90G-Pro + Pure-KL v2 (+0 B)** | `1.8881` | `1.685` | **`0.5020`** | `3.217` | `95.09%` | `35.07 (96.8%)` | **`101.49%`** | **`96.93%`** | `26.7%` | `100% / 33%` | **`4/6`** | `0/7` | `45.6` |
| **EXL3-2.33G + Pure-KL (+0 B, Ref)** | `2.3257` | `1.984` | **`0.3996`** | `2.587` | `96.92%` | `32.68 (103.8%)` | **`101.04%`** | **`101.51%`** | `40.0%` | `100% / 67%` | **`6/6`** | `0/7` | `123.3` |

## 2. Paired McNemar: `EXL3-1.90G-Pro + Pure-KL v2` vs Old `EXL3-1.90G + Pure-KL v1`

| Task | N | Old `1.90G+PKL v1` | New `1.90G-Pro+PKL v2` | Delta (pp) | 95% CI | McNemar p |
|---|---:|---:|---:|---:|---:|---:|
| `arc_easy` | 400 | 42.50% | **43.75%** | **+1.25** | [-2.75, +5.25] | 0.625 |
| `arc_challenge_norm` | 400 | 23.25% | **25.75%** | **+2.50** | [-1.00, +6.00] | 0.203 |
| `piqa_norm` | 400 | 59.75% | **59.50%** | **-0.25** | [-4.25, +3.50] | 1 |
| `winogrande` | 400 | 48.75% | **51.00%** | **+2.25** | [-3.75, +8.75] | 0.536 |
| `hellaswag_norm` | 300 | 42.33% | **44.33%** | **+2.00** | [-2.67, +6.67] | 0.461 |
| `mmlu` | 285 | 24.91% | **28.77%** | **+3.86** | [-2.46, +10.53] | 0.294 |
| `gsm8k_flexible` | 60 | 26.67% | **26.67%** | **+0.00** | [-13.38, +13.33] | 1 |

## 3. Exact `+0 B` & Native Reload Parity Checks

- **Safetensors size:** `2,027,342,384 B` → `2,027,342,384 B` (**`delta = +0 B`**, `modified = 4258`, `untouched bitwise equal = 4583`).
- **Native `ExLlamaV3` Val KL:** `0.44802` → **`0.32231`** (`delta = -0.12570`, **`|native_healed - hf_best| = 0.00022`**).
- **ShortConv stateless isolation:** `0.000e+00`.
- **Honest speed tradeoff:** Mixed `1.5`/`2.0 bpw` experts inside the same MoE layer fall off ExLlamaV3's uniform-bpw fast kernel (`B=1` `45.6 tok/s` vs `102.1 tok/s` on uniform-majority `1.90G`).
- **Significant wins vs BF16 (`p < 0.05`):** `['arc_easy (+5.25 pp, p=0.0257)']` | **Significant drops vs BF16:** `[]`.
