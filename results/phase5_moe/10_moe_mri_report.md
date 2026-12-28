# Stage E1: `LiquidAI/LFM2.5-8B-A1B` MoE Diagnostic MRI & `REAP × DSpark` Collision Report

- **Total Params:** `8,467,856,832` (`15.773 GiB` BF16) | **Routed Experts:** `91.535%`
- **DFloat11 Lossless Bound:** all=`10.6032 bpw` (`-33.73%`), experts=`10.5716 bpw` (`-33.93%`)
- **Cross-Expert Linear Structure (22 MoE layers):**
  - `down_proj`: mean shared-base var = **`0.0313`**, mean pairwise cosine = **`0.0000`**
  - `gate_up_proj`: mean shared-base var = **`0.0355`**, mean pairwise cosine = **`0.0043`**
- **Baseline NIAH (2K):** Single = **`83.3%`**, 4-Key = **`0.0%`**

## `REAP × DSpark` 5-Token Speculative Block Expert Collision Reuse

| REAP Setting | `tau=1.00` Uniq/5-tok | Reuse Mult | `tau=0.85` Avg-K | `tau=0.85` Uniq/5-tok | vs Baseline % |
|---|---:|---:|---:|---:|---:|
| `REAP-0% (32e)` | 10.72 | 1.86x | 3.54 | 9.65 | 90.0% |
| `REAP-25% (24e)` | 10.20 | 1.96x | 3.48 | 9.12 | 85.0% |
| `REAP-37.5% (20e)` | 9.72 | 2.06x | 3.44 | 8.65 | 80.7% |
| `REAP-50% (16e)` | 9.01 | 2.22x | 3.39 | 8.04 | 75.0% |