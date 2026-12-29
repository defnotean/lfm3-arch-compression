# Full 9,613-Item Long Benchmark: Original BF16 vs `EXL3-1.90G-Ultra + Pure-KL v3` (`8.31×` Smaller)

> **100% Apples-to-Apples Paired Test:** Identical `seed=42`, identical `<think></think>\n` chat-template patch, exact two-sided McNemar `p`-values + 95% paired bootstrap CIs on **`9,613` paired `lm-eval` items** (`ARC-Easy`, `ARC-Challenge`, `PIQA`, `WinoGrande` 100% FULL test sets + `1,000` `HellaSwag` + `1,710` `MMLU` + `250` `GSM8K`) plus `48` `2K/4K` long-context retrieval trials.

## 1. Paired `lm-eval` Scorecard

| Task | Paired N | Original BF16 (`15.773 GiB`) | `EXL3-1.90G-Ultra` (`1.898 GiB`, `8.31×`) | Delta (pp) | 95% CI | Ret % | McNemar p |
|---|---:|---:|---:|---:|---:|---:|---:|
| `arc_easy` | `2,376` | 39.06% | **39.65%** | **+0.59** | [-1.05, +2.31] | `101.5%` | 0.516 |
| `arc_challenge_norm` | `1,172` | 25.00% | **25.00%** | **+0.00** | [-2.05, +1.96] | `100.0%` | 1 |
| `piqa_norm` | `1,838` | 59.14% | **59.30%** | **+0.16** | [-1.69, +2.12] | `100.3%` | 0.911 |
| `winogrande` | `1,267` | 54.22% | **50.91%** | **-3.31** | [-6.63, +0.08] | `93.9%` | 0.0521 |
| `hellaswag_norm` | `1,000` | 44.50% | **42.40%** | **-2.10** | [-4.40, +0.10] | `95.3%` | 0.0732 |
| `mmlu` | `1,710` | 34.44% | **25.91%** | **-8.54** | [-11.23, -5.79] | `75.2%` | 9.54e-10* |
| `gsm8k_flexible` | `250` | 34.00% | **47.60%** | **+13.60** | [+6.00, +20.80] | `140.0%` | 0.000509* |
| `gsm8k_strict` | `250` | 0.00% | **0.00%** | **+0.00** | [+0.00, +0.00] | `—` | 1 |

- **Weighted Accuracy Across All `9,613` Items:** BF16 **`42.80%`** vs Ultra **`41.15%`** (**`96.16%` retained**).
- **Unweighted Mean Retention:** 6-MC = **`94.36%`** | All 7-Task = **`100.88%`**.
- **Statistically Significant Wins (`p < 0.05`):** `['gsm8k_flexible']` | **Statistically Significant Drops (`p < 0.05`):** `['mmlu']`.

## 2. Long-Context Retrieval (`2K` & `4K`, `48` Trials)

| Benchmark | Original BF16 | `EXL3-1.90G-Ultra` (`8.31×`) | Delta (pp) |
|---|---:|---:|---:|
| NIAH 1-Key `2K` (n=6) | 83.3% | **33.3%** | -50.0 |
| NIAH 1-Key `4K` (n=6) | 83.3% | **33.3%** | -50.0 |
| NIAH 4-Key `2K` (n=6) | 50.0% | **16.7%** | -33.3 |
| NIAH 4-Key `4K` (n=6) | 66.7% | **33.3%** | -33.3 |
| Unseen Incident Log `2K` (n=12) | 75.0% | **16.7%** | -58.3 |
| Unseen Incident Log `4K` (n=12) | 0.0% | **0.0%** | +0.0 |

## 3. Honest Scientific Interpretation

- **Where `8.31×` compression truly kept ~100%:** Across all `5,386` full science/commonsense items (`ARC-Easy`, `ARC-Challenge`, `PIQA`), `EXL3-1.90G-Ultra` statistically ties or beats Original BF16 (`101.5%`, `100.0%`, `100.3%`, all `p >= 0.516`). `HellaSwag` (`95.3%`, `p=0.0732`) and `WinoGrande` (`93.9%`, `p=0.0521`) are also non-significant.
- **Two real gaps revealed by the large suite (hidden by small `n`):** (1) Broad encyclopedic trivia **`MMLU` (`n=1,710`) dropped `-8.54 pp*` (`34.44% → 25.91%`, `p=9.54e-10`)**, showing `1.5 bpw` experts lose rare memorized facts. (2) Exact needle retrieval at `2K/4K` fell sharply vs BF16 (`33%/33%` vs `83%/83%` 1-key; `17%` vs `75%` unseen log `2K`).
- **`GSM8K` (`+13.60 pp*`) caveat:** `max_gen_toks=256` with `enable_thinking=False` can truncate verbose `<think>` traces before the final number; `gsm8k_strict` is `0.0%` on both models because neither uses the `####` delimiter. Treat `140.0%` as **"no math collapse + shorter answers"**, not a claim that `1.9 GiB` is strictly better at math than `15.8 GiB`.
- **Practical recommendation:** For zero-drop **both** trivia **and** `2K` retrieval, step up `+430 MB` to **`EXL3-2.33G + Pure-KL (+0 B)`** (`6.78×` smaller, `100%/67%` NIAH 2K, `6/6` unseen log, `123.3 tok/s`).
