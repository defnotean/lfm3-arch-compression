# Stage F1-Clean: Zero-Leakage 1T-Equivalent Packed Compression (`LiquidAI/LFM2.5-8B-A1B`)

> **Zero-Leakage Guarantee:** Calibrated & healed exclusively on generic text (`60% FineWeb-Edu`, `25%` Python code, `15% UltraChat SFT`; **ZERO `gsm8k`, ZERO passkey templates**).

- **Real On-Disk Checkpoint:** `models/lfm25-1t-equiv-clean/model.safetensors` = **`1.964 GiB`** (**`2,011.3 MB`**, **`8.03x`** full-model vs `15.773 GiB` BF16!)
- **Pre-Heal Checkpoint:** `models/lfm25-1t-equiv-preheal/model.safetensors` = **`2.204 GiB`** (BF16 embeddings, zero-shot `KL=1.3283, hcTop1=73.96%`)
- **Routed Experts:** **`1.277 GiB`** = **`11.31x` vs BF16** / **`3.00x` BEYOND MXFP4!**
- **Reloaded RTX 5080 VRAM (post-`pos_emb` fix):** **`2,104.4 MB`** (**`7.68x`** vs `16,152 MB`!) | Eager Python unpack `B=1: 8.84 tok/s` | `B=16: 56.5 tok/s`
- **Bit-Exact Reload Parity (post-`pos_emb` fix):** `KL=0.49966, hcTop1=93.27%` (`Q8` tied embeddings cost **`~0.0000 KL`**!)
- **Reloaded + TEAL-30%:** `KL=0.50132, hcTop1=92.98%`
- **Reloaded + AdaTopK(0.85, `avg_k=3.459`):** `KL=0.52095, hcTop1=92.68%`
- **Reloaded NIAH 2K (zero passkey leakage!):** Single = **`100.0%` (`6/6`)**, 4-Key = **`50.0%` (`3/6`)**
- **Unseen-Format Server Log Retrieval (2K, pre-`enable_thinking=False` fix):** `0/6 (0.0%)` (fixed in Stage F2 with `enable_thinking=False` + `max_new_tokens=256`!)

## Healing Curve (Pure-Generic Text: `GPTQ-2bit g=64 + AW-CALDERA r=24 + Router + Q8 Spine LoRA`)

> Note: Fast healing-loop gate metrics below use `top128_lumped_tail` KL; exact full-vocabulary (`128,000`-logit FP32) `WikiText-2` test PPL & KLD are reported in Stage F2 (`results/phase5_moe/14_stage_f2_report.md`).

| Step | Tokens Seen | Train Loss | Mean KL | P99 KL | hcTop1 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | - | 1.3283 | 7.387 | 73.96% |
| 50 | 409,600 | 0.75839 | 0.5372 | 3.610 | 91.87% |
| 100 | 819,200 | 0.66475 | 0.5133 | 3.487 | 92.64% |
| 150 | 1,228,800 | 0.56864 | 0.5018 | 3.513 | 93.12% |
| 200 | 1,638,400 | 0.43856 | 0.5037 | 3.585 | 92.90% |
| 250 | 2,048,000 | 0.41891 | 0.4997 | 3.462 | 93.27% |
