# Phase 4 Final Verification & Multiplicative Stacking Summary

- **GPU:** `NVIDIA GeForce RTX 5080` (`15.89 GB` VRAM)

## 1. Capability Evaluation (`lm-eval`, identical seeds/limits to Stage A)

| Model | `arc_easy` | `arc_challenge` (norm) | `piqa` (norm) | `winogrande` | `hellaswag` (norm, 500) | `gsm8k` (flex, 80) | `gsm8k` (strict, 80) | `ifeval` (inst_strict, 80) | `ifeval` (prompt_strict, 80) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `champion_30` | - | - | - | - | - | - | - | - | - |
| `conservative_20` | - | - | - | - | - | - | - | - | - |

## 2. NIAH & 100-Prompt Greedy Fidelity

| Model | NIAH Single (1K-8K) | NIAH 4-Key (1K-8K) | NIAH Single (16K) | NIAH 4-Key (16K) | Greedy Exact | Mean FDT/64 | Corrupted |
|---|---:|---:|---:|---:|---:|---:|---:|
| `champion_30` | 100.0% | 100.0% | - | - | 2.0% | 3.08 | 0 |
| `conservative_20` | 100.0% | 100.0% | - | - | 7.0% | 5.08 | 0 |

## 3. Multiplicative Stacking (`DFloat11` + `W4A16`)

| Model | Format | Size (MB) | Ratio vs Base BF16 | Mean KL | hcTop1 | Fast NIAH Single (2K/8K) | Fast NIAH 4-Key (2K/8K) |
|---|---|---:|---:|---:|---:|---:|---:|
| `baseline` | BF16 (exact) | 3297.43 | 1.00x | 0.0 | 1.0 | 1.0/1.0 | 0.6667/0.6667 |
| `baseline` | DFloat11 (lossless) | 2185.06 | 1.509x | bit-exact | bit-exact | bit-exact | bit-exact |
| `baseline` | `w4_g128` (BF16 emb) | 1221.76 | 2.699x | 0.1832 | 98.59% | 100%/100% | 83%/100% |
| `baseline` | `w4_g32` (BF16 emb) | 1287.31 | 2.561x | 0.1062 | 99.29% | 100%/100% | 100%/100% |
| `conservative_20` | BF16 (exact) | 2849.95 | 1.16x | 0.17898 | 0.98839 | -/- | -/- |
| `conservative_20` | DFloat11 (lossless) | 1889.16 | 1.745x | bit-exact | bit-exact | bit-exact | bit-exact |
| `conservative_20` | `w4_g128` (BF16 emb) | 1106.46 | 2.98x | 0.2893 | 97.31% | 100%/100% | 100%/100% |
| `champion_30` | BF16 (exact) | 2621.95 | 1.26x | 0.27053 | 0.97698 | 1.0/1.0 | 1.0/1.0 |
| `champion_30` | DFloat11 (lossless) | 1738.52 | 1.897x | bit-exact | bit-exact | bit-exact | bit-exact |
| `champion_30` | `w4_g128` (BF16 emb) | 1047.68 | 3.147x | 0.3691 | 96.17% | 100%/100% | 100%/100% |
| `champion_30` | `w4_g32` (BF16 emb) | 1097.39 | 3.005x | 0.3307 | 96.84% | 100%/100% | 100%/100% |