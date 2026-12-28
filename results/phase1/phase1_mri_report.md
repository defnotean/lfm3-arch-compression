# Phase 1 Diagnostic MRI Report — `LiquidAI/LFM3-1.7B`

- **GPU:** `NVIDIA L4` (22.03 GB VRAM, CUDA `13.2`)
- **Stack:** PyTorch `2.16.0+cu132`, Transformers `5.27.1`, Triton `3.9.0`
- **Total Unique Parameters:** `1,728,801,536` (tied embeddings: `True`)
- **Calibration Corpus:** `128x1024` tokens stratified across prose/math/code/chat

## 1. Parameter & Lossless DFloat11 Exponent-Entropy Breakdown

| Component | Exact Params | % of Total |
|---|---:|---:|
| `embed_tokens` | `262,144,000` | 15.163% |
| `conv` | `218,290,176` | 12.627% |
| `full_attention` | `63,111,168` | 3.651% |
| `sliding_attention` | `52,592,640` | 3.042% |
| `feed_forward` | `1,132,462,080` | 65.506% |
| `norms` | `201,472` | 0.012% |

**DFloat11 Exact Bit-Level Lossless Bound (BF16):** exponent entropy = **`2.6025` bits** → **`10.6025` bits/param** (**`33.73%` bit-exact VRAM reduction**, zero architectural change).

| Group | Params | Exp Entropy (bits) | DF11 bits/param | Lossless Cut |
|---|---:|---:|---:|---:|
| `embed_tokens` | `262,144,000` | 2.6453 | 10.6453 | 33.47% |
| `conv` | `218,290,176` | 2.6007 | 10.6007 | 33.75% |
| `feed_forward` | `1,132,462,080` | 2.5827 | 10.5827 | 33.86% |
| `norms_other` | `201,472` | 2.605 | 10.605 | 33.72% |
| `attention` | `115,703,808` | 2.6715 | 10.6715 | 33.3% |

## 2. Activation-Whitened Single-Matrix SVD Spectrum vs `k_breakeven` (H1, H3)

| Matrix Role | Shape | `k_breakeven` | Avg `erank` | `r95` | `r99` | `r99.9` | Headroom `r99` | Headroom `r99.9` | Raw `r99` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `conv.in_proj_fused` | `[6144, 2048]` | 1536.0 | 1308.2 | 589.3 | 1356.1 | 1901.6 | +0.117 | -0.238 | 1912.0 |
| `conv.in_proj_slice` | `[2048, 2048]` | 1024.0 | 1087.7 | 446.0 | 1006.4 | 1535.8 | +0.017 | -0.500 | 1519.8 |
| `conv.out_proj` | `[2048, 2048]` | 1024.0 | 1025.4 | 263.6 | 813.8 | 1411.1 | +0.205 | -0.378 | 1503.2 |
| `mlp.w1` | `[7680, 2048]` | 1616.8 | 1417.2 | 805.9 | 1522.2 | 1947.0 | +0.059 | -0.204 | 1935.0 |
| `mlp.w3` | `[7680, 2048]` | 1616.8 | 1595.6 | 1230.7 | 1751.9 | 1995.4 | -0.084 | -0.234 | 1946.2 |
| `full_attention.q_proj` | `[2048, 2048]` | 1024.0 | 886.2 | 327.7 | 774.0 | 1330.8 | +0.244 | -0.300 | 1304.0 |
| `full_attention.k_proj` | `[512, 2048]` | 409.6 | 278.3 | 145.2 | 278.5 | 418.2 | +0.320 | -0.021 | 407.8 |
| `full_attention.v_proj` | `[512, 2048]` | 409.6 | 380.1 | 270.2 | 403.3 | 489.8 | +0.015 | -0.196 | 477.7 |
| `full_attention.o_proj` | `[2048, 2048]` | 1024.0 | 829.3 | 275.2 | 698.0 | 1180.5 | +0.318 | -0.153 | 1365.2 |
| `sliding_attention.q_proj` | `[2048, 2048]` | 1024.0 | 940.7 | 381.6 | 874.0 | 1421.0 | +0.146 | -0.388 | 1346.8 |
| `sliding_attention.k_proj` | `[512, 2048]` | 409.6 | 295.5 | 156.8 | 313.8 | 452.6 | +0.234 | -0.105 | 444.6 |
| `sliding_attention.v_proj` | `[512, 2048]` | 409.6 | 396.6 | 304.0 | 415.2 | 491.8 | -0.014 | -0.201 | 476.4 |
| `sliding_attention.o_proj` | `[2048, 2048]` | 1024.0 | 1000.8 | 330.2 | 840.0 | 1397.4 | +0.180 | -0.365 | 1449.2 |
| `lm_head` | `[128000, 2048]` | 2015.7 | 1399.3 | 778.0 | 1587.0 | 1966.0 | +0.213 | +0.025 | None |
| `mlp.w2` | `[2048, 7680]` | 1616.8 | 1545.4 | 896.9 | 1583.9 | 1963.4 | +0.020 | -0.214 | 1945.6 |

## 3. Cross-Layer Shared-Basis & Recursive Residual MRI (H6 — 1T MoE Transfer)

| Group | #Layers | Shape | Adj CosSim | Adj RelDiff | Basis `g=2` ratio@99% | Best `g` ratio@95% | Best `g` ratio@99% |
|---|---:|---|---:|---:|---:|---:|---:|
| `mlp_w1` | 24 | `[7680, 2048]` | 0.0065 | 1.412 | 1.0891 | g=24: 0.9262 | g=24: 0.9899 |
| `mlp_w2` | 24 | `[2048, 7680]` | 0.0001 | 1.413 | 1.0931 | g=24: 0.9326 | g=24: 0.9928 |
| `mlp_w3` | 24 | `[7680, 2048]` | 0.0000 | 1.417 | 1.0916 | g=24: 0.9267 | g=24: 0.9889 |
| `conv_in_proj` | 13 | `[6144, 2048]` | 0.0001 | 1.414 | 1.1168 | g=13: 0.931 | g=13: 1.0016 |
| `conv_out_proj` | 13 | `[2048, 2048]` | 0.0001 | 1.410 | 1.3463 | g=13: 0.9576 | g=13: 1.0491 |
| `full_q_proj` | 6 | `[2048, 2048]` | -0.0002 | 1.420 | 1.2415 | g=4: 0.8936 | g=6: 1.0994 |
| `full_k_proj` | 6 | `[512, 2048]` | 0.0007 | 1.429 | 0.9946 | g=4: 0.7865 | g=4: 0.9691 |
| `full_v_proj` | 6 | `[512, 2048]` | -0.0002 | 1.405 | 1.0891 | g=6: 0.9542 | g=6: 1.0234 |
| `full_o_proj` | 6 | `[2048, 2048]` | 0.0003 | 1.412 | 1.3149 | g=6: 0.9901 | g=6: 1.1222 |
| `swa_q_proj` | 5 | `[2048, 2048]` | -0.0005 | 1.434 | 1.2682 | g=2: 0.9496 | g=5: 1.1303 |
| `swa_k_proj` | 5 | `[512, 2048]` | -0.0006 | 1.401 | 1.0393 | g=2: 0.8712 | g=5: 1.009 |
| `swa_v_proj` | 5 | `[512, 2048]` | -0.0003 | 1.391 | 1.0909 | g=5: 0.9618 | g=5: 1.0315 |
| `swa_o_proj` | 5 | `[2048, 2048]` | -0.0006 | 1.412 | 1.3271 | g=5: 0.9973 | g=5: 1.1449 |

## 4. 24-Layer Redundancy Map (BI, CKA, Exact LOLO-KL)

| Layer | Type | BI | RelΔ | Adj CKA | KL (full) | KL (op) | KL (mlp) | hcTop1 (full) | hcTop1 (op) | hcTop1 (mlp) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 00 | `conv` | 0.5595 | 0.978 | 0.5886 | 4.0509 | 0.9536 | 1.5617 | 0.2823 | 0.8954 | 0.7373 |
| 01 | `conv` | 0.2346 | 0.705 | 0.5438 | 0.9326 | 0.6539 | 0.5010 | 0.9004 | 0.9368 | 0.9546 |
| 02 | `full` | 0.3347 | 0.834 | 0.5254 | 1.7487 | 1.8934 | 0.4927 | 0.6560 | 0.6467 | 0.9475 |
| 03 | `conv` | 0.2359 | 0.715 | 0.7573 | 0.4259 | 0.1123 | 0.3191 | 0.9584 | 0.9888 | 0.9715 |
| 04 | `slid` | 0.2731 | 0.832 | 0.7367 | 0.6340 | 0.6977 | 0.4783 | 0.9095 | 0.8990 | 0.9469 |
| 05 | `conv` | 0.1835 | 0.634 | 0.7857 | 0.3121 | 0.1561 | 0.1720 | 0.9717 | 0.9875 | 0.9876 |
| 06 | `full` | 0.2211 | 0.755 | 0.8624 | 0.4234 | 0.5520 | 0.1502 | 0.9517 | 0.8918 | 0.9890 |
| 07 | `conv` | 0.1617 | 0.595 | 0.8230 | 0.1442 | 0.0656 | 0.1061 | 0.9881 | 0.9964 | 0.9925 |
| 08 | `slid` | 0.1814 | 0.678 | 0.7741 | 0.1622 | 0.2049 | 0.0844 | 0.9812 | 0.9717 | 0.9947 |
| 09 | `conv` | 0.1689 | 0.611 | 0.7292 | 0.1239 | 0.0444 | 0.0872 | 0.9909 | 0.9978 | 0.9953 |
| 10 | `full` | 0.2325 | 0.798 | 0.6799 | 0.2825 | 0.5841 | 0.0860 | 0.9530 | 0.8849 | 0.9942 |
| 11 | `conv` | 0.1727 | 0.599 | 0.7793 | 0.1117 | 0.0355 | 0.0889 | 0.9914 | 0.9988 | 0.9935 |
| 12 | `slid` | 0.2152 | 0.811 | 0.6767 | 0.2216 | 0.1671 | 0.0940 | 0.9727 | 0.9805 | 0.9936 |
| 13 | `conv` | 0.2066 | 0.666 | 0.6353 | 0.1938 | 0.0726 | 0.1456 | 0.9764 | 0.9909 | 0.9899 |
| 14 | `full` | 0.2936 | 0.941 | 0.6993 | 0.6103 | 0.4800 | 0.1779 | 0.8734 | 0.8942 | 0.9814 |
| 15 | `conv` | 0.1604 | 0.577 | 0.9628 | 0.1699 | 0.0385 | 0.1320 | 0.9878 | 0.9984 | 0.9920 |
| 16 | `slid` | 0.1439 | 0.617 | 0.9631 | 0.1442 | 0.0563 | 0.0869 | 0.9865 | 0.9972 | 0.9931 |
| 17 | `conv` | 0.1558 | 0.577 | 0.9672 | 0.1550 | 0.0558 | 0.0934 | 0.9873 | 0.9970 | 0.9938 |
| 18 | `full` | 0.1532 | 0.624 | 0.9626 | 0.1825 | 0.0120 | 0.1438 | 0.9853 | 0.9998 | 0.9891 |
| 19 | `conv` | 0.1363 | 0.576 | 0.9179 | 0.2320 | 0.0503 | 0.1841 | 0.9760 | 0.9983 | 0.9833 |
| 20 | `slid` | 0.1076 | 0.530 | 0.9496 | 0.1442 | 0.0674 | 0.0993 | 0.9767 | 0.9895 | 0.9908 |
| 21 | `conv` | 0.1176 | 0.519 | 0.9312 | 0.1922 | 0.0452 | 0.1071 | 0.9764 | 0.9984 | 0.9905 |
| 22 | `full` | 0.1359 | 0.605 | 0.9339 | 0.5843 | 0.1907 | 0.2820 | 0.9295 | 0.9775 | 0.9799 |
| 23 | `conv` | 0.2594 | 7.335 | 0.8575 | 0.7454 | 0.1151 | 0.5048 | 0.9742 | 0.9916 | 0.9912 |

**Top 6 Lowest-KL Full-Block Bypass Candidates:** `L11 (conv: KL=0.1117)`, `L9 (conv: KL=0.1239)`, `L7 (conv: KL=0.1442)`, `L20 (slid: KL=0.1442)`, `L16 (slid: KL=0.1442)`, `L17 (conv: KL=0.1550)`

**Top 6 Lowest-KL Operator-Only Bypass Candidates:** `L18 (full: KL=0.0120)`, `L11 (conv: KL=0.0355)`, `L15 (conv: KL=0.0385)`, `L9 (conv: KL=0.0444)`, `L21 (conv: KL=0.0452)`, `L19 (conv: KL=0.0503)`

## 5. Attention Head-Gates, 50%-NoPE KV Subspace & Sandwich Norms (H2, H4)

| Layer | Type | Head Gate Means (min..max) | Idle (<0.1) max | KV Group Means |
|---:|---|---|---:|---|
| 02 | `full` | 0.289..0.566 | 0.004 | G0=0.45, G1=0.42, G2=0.44, G3=0.45 |
| 04 | `slid` | 0.335..0.527 | 0.002 | G0=0.50, G1=0.43, G2=0.43, G3=0.38 |
| 06 | `full` | 0.346..0.655 | 0.000 | G0=0.46, G1=0.47, G2=0.49, G3=0.52 |
| 08 | `slid` | 0.377..0.610 | 0.002 | G0=0.46, G1=0.48, G2=0.49, G3=0.51 |
| 10 | `full` | 0.366..0.804 | 0.002 | G0=0.50, G1=0.48, G2=0.57, G3=0.42 |
| 12 | `slid` | 0.394..0.582 | 0.000 | G0=0.47, G1=0.47, G2=0.47, G3=0.50 |
| 14 | `full` | 0.272..0.638 | 0.028 | G0=0.47, G1=0.41, G2=0.42, G3=0.38 |
| 16 | `slid` | 0.259..0.627 | 0.033 | G0=0.32, G1=0.36, G2=0.37, G3=0.42 |
| 18 | `full` | 0.350..0.489 | 0.000 | G0=0.42, G1=0.38, G2=0.45, G3=0.37 |
| 20 | `slid` | 0.202..0.462 | 0.083 | G0=0.28, G1=0.34, G2=0.29, G3=0.28 |
| 22 | `full` | 0.269..0.482 | 0.003 | G0=0.40, G1=0.38, G2=0.34, G3=0.38 |

### Global GQA 50%-NoPE vs 50%-RoPE KV Subspace Effective Rank

| Layer | `k_rope` (256) `erank/r95/r99` | `k_nope` (256) `erank/r95/r99` | `v` (512) `erank/r95/r99` | `[k_nope, v]` (768) `erank/r95/r99` |
|---|---|---|---|---|
| `L2` | 158.87/98/166 | 161.01/97/168 | 414.63/330/446 | 229.04/99/174 |
| `L6` | 158.87/104/154 | 155.26/100/151 | 378.31/273/405 | 228.11/102/160 |
| `L10` | 143.94/89/144 | 148.25/92/145 | 368.44/260/394 | 230.03/95/159 |
| `L14` | 138.97/78/137 | 142.78/84/143 | 426.41/341/447 | 223.79/86/154 |
| `L18` | 53.09/15/65 | 31.91/2/26 | 353.73/203/397 | 155.79/3/51 |
| `L22` | 105.55/53/97 | 99.92/50/93 | 330.74/197/319 | 155.82/51/103 |

**Sandwich Post-Norm Non-Uniformity (H4):** `post_operator_norm` CV=0.314 (max/min=197967.7×); `post_ffn_norm` CV=0.265 (max/min=3419971.0×). Confirms diagonal post-norms break exact SliceGPT orthogonal commutation.

## 6. SwiGLU Channel Saliency & Analytic Width-Cut Simulation (H1)

- **Total truly dead neurons:** `0` / `184,320`
- **Total constant-bias / closed-gate neurons:** `132` / `184,320`
- **Avg Spearman correlation vs Empirical Fisher:** Wanda-sp = **`0.6409`**, FLAP = **`0.6374`**, Taylor-Abs = **`0.6630`**

| Cut % | Uniform `k` | RelErr Unif Wanda | RelErr Unif FLAP (no bias) | RelErr Unif FLAP (+bias) | Het FLAP `k` range | RelErr Het FLAP (+bias) |
|---|---:|---:|---:|---:|---|---:|
| `cut_10pct` | 6912 | 0.0318 | 0.0318 | 0.0315 | 3328..7680 (avg 6912.0) | 0.0269 |
| `cut_20pct` | 6144 | 0.0701 | 0.0702 | 0.0694 | 2688..7296 (avg 6144.0) | 0.0633 |
| `cut_30pct` | 5376 | 0.1129 | 0.1131 | 0.1117 | 2304..6784 (avg 5376.0) | 0.1047 |
| `cut_40pct` | 4608 | 0.1601 | 0.1603 | 0.1583 | 2048..6272 (avg 4608.0) | 0.1510 |

## 7. Locked Baseline Capability Scorecard (Tier 2 + Tier 3 NIAH)

### `lm-eval` Results

| Suite | Task | Primary Metric | Score | StdErr |
|---|---|---|---:|---:|
| `mc_suite` | `arc_easy` | `acc_norm,none` | 0.3864 | 0.009991296778159724 |
| `mc_suite` | `arc_challenge` | `acc_norm,none` | 0.2637 | 0.012875929151296968 |
| `mc_suite` | `piqa` | `acc_norm,none` | 0.5936 | 0.01145968265012375 |
| `mc_suite` | `winogrande` | `acc,none` | 0.5501 | 0.013981711904049721 |
| `hellaswag` | `hellaswag` | `acc_norm,none` | 0.5000 | 0.015819299929208316 |
| `mmlu` | `mmlu_abstract_algebra` | `acc,none` | 0.3000 | 0.10513149660756935 |
| `mmlu` | `mmlu_anatomy` | `acc,none` | 0.4000 | 0.11239029738980327 |
| `mmlu` | `mmlu_astronomy` | `acc,none` | 0.7500 | 0.09933992677987828 |
| `mmlu` | `mmlu_college_biology` | `acc,none` | 0.6500 | 0.1094243309804831 |
| `mmlu` | `mmlu_college_chemistry` | `acc,none` | 0.5000 | 0.11470786693528086 |
| `mmlu` | `mmlu_college_computer_science` | `acc,none` | 0.3500 | 0.1094243309804831 |
| `mmlu` | `mmlu_college_mathematics` | `acc,none` | 0.2500 | 0.09933992677987828 |
| `mmlu` | `mmlu_college_physics` | `acc,none` | 0.4500 | 0.11413288653790232 |
| `mmlu` | `mmlu_computer_security` | `acc,none` | 0.7500 | 0.09933992677987828 |
| `mmlu` | `mmlu_conceptual_physics` | `acc,none` | 0.5000 | 0.11470786693528086 |
| `mmlu` | `mmlu_electrical_engineering` | `acc,none` | 0.4500 | 0.11413288653790232 |
| `mmlu` | `mmlu_elementary_mathematics` | `acc,none` | 0.4500 | 0.11413288653790232 |
| `mmlu` | `mmlu_high_school_biology` | `acc,none` | 0.6500 | 0.1094243309804831 |
| `mmlu` | `mmlu_high_school_chemistry` | `acc,none` | 0.4000 | 0.11239029738980327 |
| `mmlu` | `mmlu_high_school_computer_science` | `acc,none` | 0.7000 | 0.10513149660756936 |
| `mmlu` | `mmlu_high_school_mathematics` | `acc,none` | 0.2500 | 0.09933992677987828 |
| `mmlu` | `mmlu_high_school_physics` | `acc,none` | 0.4500 | 0.11413288653790232 |
| `mmlu` | `mmlu_high_school_statistics` | `acc,none` | 0.5500 | 0.11413288653790232 |
| `mmlu` | `mmlu_machine_learning` | `acc,none` | 0.3500 | 0.1094243309804831 |
| `mmlu` | `mmlu_business_ethics` | `acc,none` | 0.7000 | 0.10513149660756936 |
| `mmlu` | `mmlu_clinical_knowledge` | `acc,none` | 0.6500 | 0.1094243309804831 |
| `mmlu` | `mmlu_college_medicine` | `acc,none` | 0.7000 | 0.10513149660756936 |
| `mmlu` | `mmlu_global_facts` | `acc,none` | 0.4500 | 0.11413288653790232 |
| `mmlu` | `mmlu_human_aging` | `acc,none` | 0.6000 | 0.11239029738980327 |
| `mmlu` | `mmlu_management` | `acc,none` | 0.6500 | 0.1094243309804831 |
| `mmlu` | `mmlu_marketing` | `acc,none` | 0.5500 | 0.11413288653790232 |
| `mmlu` | `mmlu_medical_genetics` | `acc,none` | 0.7500 | 0.09933992677987828 |
| `mmlu` | `mmlu_miscellaneous` | `acc,none` | 0.5500 | 0.11413288653790232 |
| `mmlu` | `mmlu_nutrition` | `acc,none` | 0.6000 | 0.11239029738980327 |
| `mmlu` | `mmlu_professional_accounting` | `acc,none` | 0.3000 | 0.10513149660756935 |
| `mmlu` | `mmlu_professional_medicine` | `acc,none` | 0.4500 | 0.11413288653790232 |
| `mmlu` | `mmlu_virology` | `acc,none` | 0.4500 | 0.11413288653790232 |
| `mmlu` | `mmlu_econometrics` | `acc,none` | 0.5000 | 0.11470786693528086 |
| `mmlu` | `mmlu_high_school_geography` | `acc,none` | 0.7000 | 0.10513149660756936 |
| `mmlu` | `mmlu_high_school_government_and_politics` | `acc,none` | 0.6500 | 0.1094243309804831 |
| `mmlu` | `mmlu_high_school_macroeconomics` | `acc,none` | 0.5500 | 0.11413288653790232 |
| `mmlu` | `mmlu_high_school_microeconomics` | `acc,none` | 0.4000 | 0.11239029738980327 |
| `mmlu` | `mmlu_high_school_psychology` | `acc,none` | 0.6500 | 0.1094243309804831 |
| `mmlu` | `mmlu_human_sexuality` | `acc,none` | 0.7000 | 0.10513149660756936 |
| `mmlu` | `mmlu_professional_psychology` | `acc,none` | 0.4500 | 0.11413288653790232 |
| `mmlu` | `mmlu_public_relations` | `acc,none` | 0.3000 | 0.10513149660756935 |
| `mmlu` | `mmlu_security_studies` | `acc,none` | 0.7000 | 0.10513149660756936 |
| `mmlu` | `mmlu_sociology` | `acc,none` | 0.6500 | 0.1094243309804831 |
| `mmlu` | `mmlu_us_foreign_policy` | `acc,none` | 0.7500 | 0.09933992677987828 |
| `mmlu` | `mmlu_formal_logic` | `acc,none` | 0.4000 | 0.11239029738980327 |
| `mmlu` | `mmlu_high_school_european_history` | `acc,none` | 0.5500 | 0.11413288653790232 |
| `mmlu` | `mmlu_high_school_us_history` | `acc,none` | 0.4500 | 0.11413288653790232 |
| `mmlu` | `mmlu_high_school_world_history` | `acc,none` | 0.7000 | 0.10513149660756936 |
| `mmlu` | `mmlu_international_law` | `acc,none` | 0.7500 | 0.09933992677987828 |
| `mmlu` | `mmlu_jurisprudence` | `acc,none` | 0.5000 | 0.11470786693528086 |
| `mmlu` | `mmlu_logical_fallacies` | `acc,none` | 0.4000 | 0.11239029738980327 |
| `mmlu` | `mmlu_moral_disputes` | `acc,none` | 0.5000 | 0.11470786693528086 |
| `mmlu` | `mmlu_moral_scenarios` | `acc,none` | 0.1000 | 0.06882472016116853 |
| `mmlu` | `mmlu_philosophy` | `acc,none` | 0.5500 | 0.11413288653790232 |
| `mmlu` | `mmlu_prehistory` | `acc,none` | 0.3500 | 0.1094243309804831 |
| `mmlu` | `mmlu_professional_law` | `acc,none` | 0.4000 | 0.11239029738980327 |
| `mmlu` | `mmlu_world_religions` | `acc,none` | 0.7500 | 0.09933992677987828 |
| `mmlu` | `mmlu_stem` | `acc,none` | 0.4816 | 0.025030962019660444 |
| `mmlu` | `mmlu_other` | `acc,none` | 0.5692 | 0.03051514524082797 |
| `mmlu` | `mmlu_social_sciences` | `acc,none` | 0.5833 | 0.031384942566189934 |
| `mmlu` | `mmlu_humanities` | `acc,none` | 0.4923 | 0.029870477170869682 |
| `mmlu` | `mmlu` | `acc,none` | 0.5254 | 0.014426389614374405 |
| `gsm8k_ifeval` | `gsm8k` | `exact_match,strict-match` | 0.0000 | 0.0 |
| `gsm8k_ifeval` | `ifeval` | `prompt_level_strict_acc,none` | 0.0900 | 0.02028688711815402 |

### NIAH Hybrid Recall Matrix (Single-Needle & 4-Key Multi-Needle)

- **Single-Needle overall:** `0.0%` | **4-Key Multi-Needle overall:** `0.0%`

| Context `L` | Single-Needle | 4-Key Multi-Needle |
|---:|---:|---:|
| `1024` | 0.0% | 0.0% |
| `2048` | 0.0% | 0.0% |
| `4096` | 0.0% | 0.0% |
| `8192` | 0.0% | 0.0% |
| `16384` | 0.0% | 0.0% |

## 8. Locked Baseline Speed, VRAM & Concurrency (Eager + Compile)

- **Weights VRAM (BF16):** `3297.4 MB` | **`B_max` by `L`:** `{'512': 64, '2048': 16, '8192': 4}`

| `L` | `B` | TTFT (ms) | Prefill tok/s | Median TPOT (ms) | Per-User tok/s | Agg Decode tok/s | Peak VRAM (MB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1 | 52.5 | 9758 | 38.41 | 26.0 | 26.0 | 3445 |
| 512 | 4 | 171.2 | 11966 | 39.59 | 25.3 | 101.0 | 3859 |
| 512 | 8 | 385.0 | 10639 | 39.63 | 25.2 | 201.8 | 4412 |
| 512 | 16 | 875.5 | 9357 | 40.05 | 25.0 | 399.5 | 5519 |
| 512 | 32 | 1798.0 | 9112 | 39.81 | 25.1 | 803.7 | 7733 |
| 512 | 64 | 3647.3 | 8984 | 39.30 | 25.4 | 1628.6 | 12162 |
| 512 | 128 | **OOM** | - | - | - | - | - |
| 2048 | 1 | 177.4 | 11542 | 38.02 | 26.3 | 26.3 | 3858 |
| 2048 | 4 | 910.2 | 9000 | 39.37 | 25.4 | 101.6 | 5515 |
| 2048 | 8 | 1844.8 | 8881 | 39.75 | 25.1 | 201.2 | 7724 |
| 2048 | 16 | 3732.9 | 8778 | 39.60 | 25.2 | 404.1 | 12144 |
| 2048 | 32 | **OOM** | - | - | - | - | - |
| 8192 | 1 | 1031.6 | 7941 | 38.06 | 26.3 | 26.3 | 5514 |
| 8192 | 4 | 4166.5 | 7865 | 39.23 | 25.5 | 101.9 | 12139 |
| 8192 | 8 | **OOM** | - | - | - | - | - |

### `torch.compile` Decode Note: `RuntimeError: Error: accessing tensor output of CUDAGraphs that has been overwritten by a subsequent run. Stack trace: File "/usr/local/lib/python3.13/dist-packages/transformers/utils/generic.py", line 1081, in wrapper
    output = func(self, *args, **kwargs)
  File "/content/hf_cache/modules/transformers_modules/LiquidAI/LFM3_hyphen_1_dot_7B/f72dfe953f534820b0cbbbff63b003fd2d43ced5/modeling_lfm3.py", line 847, in forward
    outputs: BaseModelOutputWithPast = self.model(
                                       ~~~~~~~~~~^
        input_ids=input_ids,
        ^^^^^^^^^^^^^^^^^^^^
    ...<5 lines>...
        **kwargs,
        ^^^^^^^^^
    )
    ^
  File "/usr/local/lib/python3.13/dist-packages/transformers/utils/generic.py", line 1227, in wrapper
    output = func(self, *args, **kwargs)
  File "/usr/local/lib/python3.13/dist-packages/transformers/utils/output_capturing.py", line 362, in wrapper
    outputs = func(self, *args, **kwargs)
  File "/content/hf_cache/modules/transformers_modules/LiquidAI/LFM3_hyphen_1_dot_7B/f72dfe953f534820b0cbbbff63b003fd2d43ced5/modeling_lfm3.py", line 750, in forward
    hidden_states = decoder_layer(
        hidden_states,
    ...<5 lines>...
        **kwargs,
    )
  File "/usr/local/lib/python3.13/dist-packages/transformers/modeling_layers.py", line 124, in forward_with_checkpointing
    return forward(self, *args, **kwargs)
  File "/content/hf_cache/modules/transformers_modules/LiquidAI/LFM3_hyphen_1_dot_7B/f72dfe953f534820b0cbbbff63b003fd2d43ced5/modeling_lfm3.py", line 474, in forward
    hidden_states, _ = self.self_attn(
                       ~~~~~~~~~~~~~~^
        hidden_states=self.operator_norm(hidden_states),
        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    ...<4 lines>...
        **kwargs,
        ^^^^^^^^^
    )
    ^
  File "/content/hf_cache/modules/transformers_modules/LiquidAI/LFM3_hyphen_1_dot_7B/f72dfe953f534820b0cbbbff63b003fd2d43ced5/modeling_lfm3.py", line 253, in forward
    key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)
                               ~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.13/dist-packages/transformers/cache_utils.py", line 1878, in update
    keys, values = self.layers[layer_idx].update(key_states, value_states, *args, **kwargs)
                   ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.13/dist-packages/transformers/cache_utils.py", line 136, in update
    self.keys = torch.cat([self.keys, key_states], dim=-2)
                ~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^. To prevent overwriting, call torch.compiler.cudagraph_mark_step_begin() before each model invocation. If a tensor is a user-visible output that must remain live across generations, manually clone the tensor outside torch.compile(), or set torch._inductor.config.triton.cudagraph_trees_generation_cloning = 'user_visible' to clone all user-visible tensors that persist across generations.`

### DGX Spark GB10 Projection (273 GB/s, 95 GB Usable)

| Scenario | Weights (GB) | Rem KV (GB) | B=1 Ceiling (tok/s) | Est Max B @ 2K/8K/32K |
|---|---:|---:|---:|---|
| LFM3-1.7B BF16 weights + BF16 KV | 3.22 | 91.78 | 79.0 | 3506 / 951 / 242 |
| LFM3-1.7B NVFP4 (~4.25bpw) + FP8 KV | 0.855 | 94.14 | 297.2 | 7193 / 1951 / 498 |
| Ref: 1T MoE BF16 (doesn't fit) | 1862.645 | 0.0 | 0.1 | 0 / 0 / 0 |
| Ref: 1T MoE NVFP4 (doesn't fit) | 494.765 | 0.0 | 0.5 | 0 / 0 / 0 |
| Target: 1T compressed to 85 GB (active=10GB->27 tok/s) | 79.162 | 15.84 | 3.2 | 1210 / 328 / 83 |
