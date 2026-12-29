# Pushing `1.90 GiB` (`8.3×` Smaller) Near `100%`: `EXL3-1.90G-Ultra + Pure-KL v3 (+0 B)`

> **100% Clean-Room, Exact `+0 B`, Fused Uniform-Layer Blackwell Speed:** Combines full-precision spine (`-eb 4 -hb 5`, all `36` `ShortConv@3`, `attn@4`, `dense@3`, `--out_scales auto`), `-mae 0.01` per-expert routing-weighted Hessians, **4 full uniform end-layer MoE layers (`L02, L03, L22, L23 @ 2.0 bpw`, `128` experts; remaining 18 layers `@ 1.5 bpw`)**, and gauge-preserving 96-step (`1.5`-epoch, best step `72`, `SHA-256 = 490713cbb5ab8d47c763edb2831bb132b26c86dea5456afbbc12b6f503381d7a`) `+0 B` `--experts-only` Pure-KL v3.

## 1. Complete `1.90 GiB` Progression vs Higher-Bitrate References (`LiquidAI/LFM2.5-8B-A1B`, `15.773 GiB` BF16)

| Model | Disk (GiB) | `bpw_layer` | Exact KLD | P99 KLD | `hcTop1` | `WT2` PPL (Ret %) | **6-MC Ret %** | **7-Task Ret %** | `GSM8K` | NIAH 2K S/4K | Unseen Log | Sig Drops | `B=1` tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **EXL3-1.90G + Pure-KL v1 (+0 B)** | `1.8892` | `1.527` | **`0.6877`** | `4.088` | `92.19%` | `32.44 (104.6%)` | **`95.77%`** | **`92.02%`** | `26.7%` | `83% / 67%` | **`0/6`** | `0/7` | **`102.1`** |
| **EXL3-1.90G-Pro + Pure-KL v2 (+0 B)** | `1.8881` | `1.685` | **`0.5020`** | `3.217` | `95.09%` | `35.07 (96.8%)` | **`101.49%`** | **`96.93%`** | `26.7%` | `100% / 33%` | **`4/6`** | `0/7` | **`45.6`** |
| **EXL3-1.90G-Ultra (Vanilla)** | `1.8977` | `1.695` | **`0.5628`** | `3.485` | `94.08%` | `43.06 (78.8%)` | **`95.84%`** | **`97.67%`** | `41.7%` | `33% / 17%` | **`0/6`** | `0/7` | **`135.1`** |
| **EXL3-1.90G-Ultra + Pure-KL v3 (+0 B)** | `1.8977` | `1.695` | **`0.5004`** | `3.097` | `95.27%` | `34.35 (98.8%)` | **`98.02%`** | **`98.93%`** | `40.0%` | `33% / 17%` | **`2/6`** | `0/7` | **`132.9`** |
| **EXL3-2.33G + Pure-KL (+0 B, Ref)** | `2.3257` | `1.984` | **`0.3996`** | `2.587` | `96.92%` | `32.68 (103.8%)` | **`101.04%`** | **`101.51%`** | `40.0%` | `100% / 67%` | **`6/6`** | `0/7` | **`123.3`** |
| **EXL3-3.53G + Pure-KL (+0 B, Ref)** | `3.5327` | `3.247` | **`0.1218`** | `0.896` | `99.69%` | `33.40 (101.6%)` | **`102.41%`** | **`101.45%`** | `36.7%` | `50% / 17%` | **`6/6`** | `0/7` | **`139.1`** |

## 2. Clean Ablation: YAQA Fisher `hout_diag` & Uniform-Layer Speed Recovery

| Probe | Disk (GiB) | `bpw_layer` / `head` | `ShortConv` | Vanilla Val KL | `B=1` tok/s | Finding |
|---|---:|---:|---:|---:|---:|---|
| `1.90G-Pro` (REAP mixed 1.5/2.0) | `1.8881` | `1.685 / 5.01` | `3.0 bpw` | **`0.44802`** | `34–46` | Best vanilla KL; mixed-bpw breaks fused kernel |
| `1.90G-Ultra` Probe A (YAQA + uniform `L2,3,4,6,7,8`) | `1.8965` | `1.726 / 4.01` | `in 2.5 / out 3` | `0.46858` | **`134.98`** | **3–4× speed restored!** `-hb 4` + `conv.in@2.5` hurt KL |
| `1.90G-Ultra` Final (auto + uniform `L2,3,22,23`) | `1.8977` | `1.695 / 5.01` | `3.0 bpw` | `0.46122` | **`135.09`** | Restores fused speed + full spine fidelity |

## 3. Exact `+0 B` & Native Reload Parity Checks (`EXL3-1.90G-Ultra + Pure-KL v3`)

- **Safetensors size:** `2,037,664,424 B` → `2,037,664,424 B` (**`delta = +0 B`**, `modified = 4224`, `untouched bitwise equal = 4617`).
- **Native `ExLlamaV3` Val KL:** `0.46122` → **`0.32299`** (`delta = -0.13823`, **`|native_healed - hf_best| = 0.00077`**).
- **ShortConv stateless isolation:** `0.000e+00`.
- **Significant wins vs BF16 (`p < 0.05`):** `[]` | **Significant drops vs BF16:** `[]`.
