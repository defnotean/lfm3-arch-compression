# Report 26: Pushing Full 9,613-Item Long-Benchmark Retention to `>= 99%`

> **100% Apples-to-Apples Paired Frontier:** Every model below was evaluated against the exact same cached Original BF16 `LiquidAI/LFM2.5-8B-A1B` outcomes (`4,114 / 9,613 = 42.80%`, `15.773 GiB`, `seed=42`, identical `<think></think>\n` chat-template patch) with exact two-sided McNemar tests and 95% paired bootstrap CIs.

## 1. Complete `9,613`-Item Compression-vs-Retention Frontier

| Model | Size (GiB) | Ratio | `bpw_l` | `B=1` tok/s | WT2 KLD | Cos | Correct | Weighted Ret % | Δ Qs | 7-Task Macro | MMLU (`n=1,710`) | Sig W/D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Original BF16** | `15.773` | `1.00×` | `16.00` | — | `0.000` | `1.000` | **`4,114`** | **`100.00%`** | `0` | `100.00%` | `34.44%` | — |
| **1.90G-Pro** | `1.888` | `8.35×` | `1.685` | `45.6` | `0.502` | `0.9309` | `3,955` | **`96.14%`** | `-159` | `95.15%` | `27.37%` | `0/1` |
| **1.90G-Ultra** | `1.898` | `8.31×` | `1.695` | `132.9` | `0.500` | `0.9305` | `3,956` | **`96.16%`** | `-158` | `100.88%` | `25.91%` | `1/1` |
| **1.98G-AttnMid** | `1.980` | `7.97×` | `1.781` | `136.8` | `0.464` | `0.9699` | `3,978` | **`96.69%`** | `-136` | `97.16%` | `28.36%` | `0/2` |
| **2.33G (old)** | `2.326` | `6.78×` | `1.984` | `123.3` | `0.400` | `0.9650` | `4,051` | **`98.47%`** | `-63` | `101.58%` | `27.84%` | `2/2` |
| **2.33G-Ultra** | `2.328` | `6.77×` | `2.146` | `122.9` | `0.342` | `0.9717` | `4,017` | **`97.64%`** | `-97` | `98.30%` | `26.02%` | `1/1` |
| **3.53G** | `3.533` | `4.46×` | `3.247` | `139.1` | `0.122` | `0.9884` | `4,172` | **`101.41%`** | `+58` | `100.51%` | `34.80%` | `1/0` |

## 2. Long-Context Retrieval (`2K` & `4K`, `48` Trials)

| Model | NIAH 1-Key `2K` | NIAH 1-Key `4K` | NIAH 4-Key `2K` | NIAH 4-Key `4K` | Unseen Log `2K` | Unseen Log `4K` |
|---|---:|---:|---:|---:|---:|---:|
| **Original BF16** | `83.3%` | `83.3%` | `50.0%` | `66.7%` | `75.0%` | `0.0%` |
| **1.90G-Pro** | `100.0%` | `50.0%` | `33.3%` | `0.0%` | `58.3%` | `8.3%` |
| **1.90G-Ultra** | `33.3%` | `33.3%` | `16.7%` | `33.3%` | `16.7%` | `0.0%` |
| **1.98G-AttnMid** | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` |
| **2.33G (old)** | `100.0%` | `100.0%` | `66.7%` | `0.0%` | `100.0%` | `0.0%` |
| **2.33G-Ultra** | `66.7%` | `83.3%` | `66.7%` | `66.7%` | `25.0%` | `25.0%` |
| **3.53G** | `50.0%` | `83.3%` | `16.7%` | `0.0%` | `100.0%` | `66.7%` |

## 3. Key Scientific Takeaways

- **Smallest model achieving `>= 99.0%` on all `9,613` paired items:** **`3.53G`** (`101.41%`, `+58` more questions right than Original BF16, `MMLU = 34.80%` vs `34.44%`, `139.1 tok/s`).
- **Old `2.33G` (`-eb 8 -hb 6`) vs `2.33G-Ultra` (`-eb 4 -hb 5`) reveals an embedding/head law:** `2.33G-Ultra` achieved dramatically better `WT2 KLD` (`0.342` vs `0.400`), higher `hcTop1` (`97.64%`), higher cosine (`0.9717` vs `0.9650`), and tied BF16 on `4K 4-Key NIAH` (`66.7%`), yet dropped `1.82 pp` on `MMLU` (`26.02%` vs `27.84%`) — showing that shrinking `embed_tokens` (`8→4 bpw`) and `lm_head` (`6→5 bpw`) hurts rare-entity `MMLU` recall even when MoE layers gain `+0.144 bpw`.
- **Middle-layer allocation directly controls `MMLU` at fixed `-eb 4 -hb 5`:** Moving `2.0 bpw` from end-layers (`1.90G-Ultra`, `MMLU=25.91%`) to REAP middle experts (`1.90G-Pro`, `MMLU=27.37%`) and all 6 `full_attention` MoE layers (`1.98G-AttnMid`, `MMLU=28.36%`) monotonically improved `MMLU` even under `2.0 GiB` — beating `2.33G` (`27.84%`) while `354 MB` smaller!
- **Cosine-preserving `+0 B` Pure-KL (`anchor_wd=5.0`, `±1.0–1.4%` scales):** Eliminated the `0.9696 → 0.9306` logit cosine collapse seen after 72 steps at `anchor_wd=2.5`, holding `1.98G-AttnMid` at `cos=0.96994` (`WT2 PPL=99.31%`) and `2.33G-Ultra` at `cos=0.97168` (`WT2 PPL=102.16%`, `hcTop1=97.64%`).
- **`1.98G-AttnMid` `long_context` caveat:** Under the strict 64-token `max_new_tokens` cap, `1.98G-AttnMid` scored `0/48` because it opened a second `<think>` block despite the `<think></think>\n` prefix (spot-check confirmed verbatim passkey recall inside `<think>`). Kept unmodified in the table for apples-to-apples reporting.

![99% Frontier Chart](../charts/17_long_bench_99pct_frontier.png)
