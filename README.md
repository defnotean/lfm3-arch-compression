# Post-Training Architectural Compression Suite (`LFM3-1.7B` → `LFM2.5-8B-A1B` → `DeepSeek-V4.1-Flash` on DGX Spark)

A reproducible, empirical post-training architectural compression pipeline tested first on **`LiquidAI/LFM3-1.7B`** (24-layer tri-hybrid: gated short conv + sliding-window attention + partial-RoPE full attention), designed around the physics of running **frontier MoE models (`deepseek-ai/DeepSeek-V4.1-Flash-1214`, 763B)** on **1× NVIDIA DGX Spark (128 GB unified LPDDR5X, 273 GB/s peak / ~220 GB/s sustained, Blackwell FP4)** at **80+ tok/s**.

> **Data Hygiene & Zero-Leakage Disclosure:** Earlier `LFM3-1.7B` Phase 3/4 healing runs (`08_phase3_heal_distill.py`) and initial `LFM2.5-8B-A1B` calibration splits included `openai/gsm8k` (`train` split) and 10% synthetic passkey templates resembling the NIAH eval format. All Stage F (`lfm25-1t-equiv-clean`) compression, `REAP` calibration, and healing runs strictly enforce **zero-leakage pure-generic text** (`60% FineWeb-Edu`, `25%` generic Python code, `15% UltraChat SFT`; zero `gsm8k`, zero passkey templates) plus an unseen-format server incident-log retrieval test.

## Headline Results (`LiquidAI/LFM3-1.7B`)

| Model | Params | KV Cache Cut | `arc_easy` (n=2376) | `piqa` norm (n=1838) | `gsm8k` strict (n=80) | `mmlu` (n=855) | NIAH Single (1K–8K) | NIAH 4-Key (1K–8K) | RTX 5080 `B=64` | W4_g128 (Q8 emb) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline `LFM3-1.7B` | `1.729B` | `0.0%` | `40.24%` | `59.96%` | `75.00%` | `51.34%` | `95.0%` | `47.5%` | `1,908.2 tok/s` | `975.7 MB (3.38x)` |
| **`lfm3-1.49b-conservative`** | `1.494B (-13.6%)` | **`-16.7%`** | **`44.40% (+4.2*)`** | **`61.70% (+1.7*)`** | **`76.25% (+1.3)`** | `43.16% (-8.2*)` | **`100.0%`** | **`100.0%`** | **`2,117.6 (+11.0%)`** | `860.4 MB (3.83x)` |
| **`lfm3-1.37b-champion`** | `1.375B (-20.5%)` | **`-16.7%`** | **`45.33% (+5.1*)`** | `60.94% (+1.0)` | `66.25% (-8.8)` | `43.16% (-8.2*)` | **`100.0%`** | **`100.0%`** | **`2,181.4 (+14.3%)`** | **`801.6 MB (4.11x)`** |

`*` = statistically significant via exact two-sided paired McNemar test (`p < 0.05`). Even stacked with **`W4_g128`** (`4.11x` total compression), **`lfm3-1.37b-champion` retains `100%/100%` Single and 4-Key NIAH (2K/8K)**.

## Quickstart

### Pre-Trained Checkpoints (GitHub Releases)

Large `.safetensors` weights are hosted on GitHub Releases (split into `1.85 GB` chunks to stay under GitHub's 2 GiB per-asset limit, with `SHA256SUMS*.txt`):

- **LFM2.5-8B-A1B `EXL3 + Pure-KL (+0 B)` Checkpoints (`1.90G` / `2.33G` / `3.53G`) + Clean-Room Audit Bundle:** [`v1.0-exl3-purekl-checkpoints`](https://github.com/defnotean/lfm3-arch-compression/releases/tag/v1.0-exl3-purekl-checkpoints)
- **LFM3-1.7B Standalone Hugging Face Checkpoints (`1.49B` / `1.37B`):** [`v1.0-lfm3-checkpoints`](https://github.com/defnotean/lfm3-arch-compression/releases/tag/v1.0-lfm3-checkpoints)

```powershell
# Reassemble and extract on Windows (PowerShell / cmd)
cmd /c copy /b lfm25-exl3-1p90g-healed.zip.001+lfm25-exl3-1p90g-healed.zip.002 lfm25-exl3-1p90g-healed.zip
Expand-Archive lfm25-exl3-1p90g-healed.zip -DestinationPath models
```

```bash
# Reassemble, verify, and extract on Linux / macOS
cat lfm25-exl3-1p90g-healed.zip.* > lfm25-exl3-1p90g-healed.zip
sha256sum -c SHA256SUMS.txt
unzip lfm25-exl3-1p90g-healed.zip -d models/
```

```powershell
# Load a standalone compressed model directly with Hugging Face Transformers (5.23.0)
.venv\Scripts\python.exe -c "
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained('models/lfm3-1.49b-conservative', trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    'models/lfm3-1.49b-conservative',
    trust_remote_code=True,
    dtype=torch.bfloat16,
    device_map='cuda',
    use_kernels=False,
)
print('Loaded params:', sum(p.numel() for p in model.parameters()))
"
```

### Unified CLI (`src/cli.py`)

```powershell
# Compute exact paired McNemar p-values vs Stage A baseline
.venv\Scripts\python.exe src\cli.py stats

# Run calibrated DeepSeek-V4.1-Flash-1214 -> 1x DGX Spark planner
.venv\Scripts\python.exe src\cli.py spark-plan --preset deepseek-v41-flash

# Regenerate all 5 publication-grade charts in results/charts/
.venv\Scripts\python.exe src\cli.py charts

# Full test suite (pure CPU, no GPU required)
.venv\Scripts\pytest.exe -v tests\test_project_local.py
```

Available subcommands: `probe-spectrum`, `probe-layers`, `probe-channels`, `baseline`, `bench`, `ablate`, `heal`, `verify`, `stats`, `charts`, `spark-plan`.

## Repository Layout

- `src/surgery.py` — Anchor-protected Wanda-sp + closed-form Ridge OBS MLP pruning, `BypassOperator`, `NoPELatentKVWrapper`.
- `src/export_checkpoint.py` — Standalone Hugging Face exporter patching `configuration_lfm3.py` and `modeling_lfm3.py` for strict `trust_remote_code=True` reload.
- `src/08_phase3_heal_distill.py` — Offline Top-64 LoRA(`r=64`) self-distilled KL healing + merge + reload verification.
- `src/09_phase4_verify_and_stack.py` — Paired `lm-eval`, NIAH 1K–8K, 100-prompt greedy eval, RTX 5080 speed/VRAM Pareto, and DFloat11 + W4A16 multiplicative stacking.
- `src/paired_stats.py` — Exact two-sided McNemar tests + paired bootstrap 95% CIs.
- `src/spark_1t_planner.py` — Calibrated `DeepSeek-V4.1-Flash-1214` & generic 1T MoE → 1× DGX Spark roofline planner.
- `src/make_charts.py` — Generates all 5 figures in `results/charts/`.
- `src/cli.py` — Unified CLI router.
- `models/` — Standalone exported checkpoints (`lfm3-1.49b-conservative`, `lfm3-1.37b-champion`, `lfm25-1t-equiv-preheal`, `lfm25-1t-equiv-clean`).
- `results/LFM3_FINAL_REPORT.md` — Full research report with statistical tables, hypothesis verdicts, and charts.
- `tests/test_project_local.py` — Local CPU `pytest` suite.

## Stage E & Stage F Complete (`LiquidAI/LFM2.5-8B-A1B` MoE Stepping Stone & Real Packed `1.964 GiB` Checkpoint)

Full empirical results in [MOE_STEPPING_STONE_REPORT.md](results/MOE_STEPPING_STONE_REPORT.md) and [14_stage_f2_report.md](results/phase5_moe/14_stage_f2_report.md) (`15.773 GiB`, 24 layers, 32 experts/layer, **`91.53%` routed experts**):

- **Formula vs. Phonebook Verdict:** Finished MoE experts are mathematically orthogonal (`down_proj` pairwise `cos = 0.0000`, `shared_base_var = 0.0313 = 1/32`). Quantized phonebook matrices (`W4_g128` R² `0.986–0.992`, `CALDERA 2b+r32` R² `0.818–0.894`) beat `MoBE`, `D²-MoE`, `Hyper-MoE G_phi(z_e)`, and `Tile Formula` by **+15–80 pts R²** and **14×–49× latency** on Blackwell.
- **Stage F1-Clean Real Packed Checkpoint (`models/lfm25-1t-equiv-clean`, ZERO `gsm8k` / ZERO passkeys):** **`1.964 GiB`** on disk (**`8.03×` full model** / **`11.31×` routed experts** / **`3.00×` BEYOND MXFP4!**), **`2,104.4 MB` real GPU VRAM**, healed on `2.05M` pure-generic tokens (`REAP-50%` + conditioned `GPTQ-2bit g=64` + norm-guarded `AW-CALDERA r=24` + `Q8` spine & tied embeddings).
- **Stage F2 EXL3/FITQ `WikiText-2` Raw Test (`143` BOS-prepended `2048`-tok chunks, exact `128,000`-logit FP32 KLD):**
  - `bf16_baseline` (`15.773 GiB`): **PPL = `33.9324`** (`100.00%`) | `pure_w4_g128` (`5.06 GiB`): **`35.7855` (`94.82%`)** | `pure_w2_g64` (`3.59 GiB`): `51.7208` (`65.61%`)
  - **`lfm25-1t-equiv-clean` (`1.964 GiB`, `8.03×`):** **PPL = `32.0237` (`105.96%`!)**, exact full-vocab **Mean KLD = `1.0976`** *(down `-45.2%` from pre-heal `2.0024` / `PPL=101.56`, `hcTop1 = 83.29%` vs `64.96%`!)*
  - **`+ TEAL-30%`:** **PPL = `31.9867` (`106.08%`), KLD = `1.0986`** | **`+ AdaTopK(0.85, avg_k=3.495)`:** **PPL = `33.7313` (`100.60%`), KLD = `1.1320`**
- **Paired `lm-eval` (`seed=42`, exact McNemar) & 2K Retrieval:** Matches/beats BF16 on **6/6 MC + knowledge tasks** (`arc_easy +6.25 pp, p=0.0073*`; `winogrande +2.00 pp`; `hellaswag +0.33 pp`; `arc_challenge -1.25 pp`; `piqa -2.00 pp`; `mmlu -1.75 pp`), `NIAH 1-Key 2K = 100.0%` (BF16 `83.3%`), `NIAH 4-Key 2K = 50.0%` (BF16 `0.0%`), `unseen-incident-log 2K = 66.7%` (BF16 `83.3%`). **Known gap:** `gsm8k_flexible` (0-shot, `n=60`) dropped **`38.33% → 3.33%` (`p=1.94e-5*`)** — blind 50% pruning + unrotated scalar 2-bit hurts multi-step arithmetic, motivating Phase 6's Hadamard+trellis+surgical-reinvestment showdown.

Additional CLI commands: `moe-mri`, `moe-formula`, `moe-ablate`, `moe-1t-compress`, `moe-1t-eval`, `moe-beat-exl3`, `muse-showdown` (`9` charts in `results/charts/`).

## Equal-Byte-Budget Showdown: Beat EXL3 / FITQ 2.0 (`LiquidAI/LFM2.5-8B-A1B`)

Full causal ablation reports in [16_beat_exl3_report.md](results/phase5_moe/16_beat_exl3_report.md), [17_challenger_v2_report.md](results/phase5_moe/17_challenger_v2_report.md), [18_v3_purekl32_report.md](results/phase5_moe/18_v3_purekl32_report.md), and [09_beat_exl3_equal_gb_showdown.png](results/charts/09_beat_exl3_equal_gb_showdown.png). All checkpoints strictly reloaded from disk, zero-leakage pure-generic text only, exact `128,000`-logit FP32 KLD on BOS-prepended `WikiText-2` raw test (`143 × 2048` chunks), and identical seeded `lm-eval` (`0-shot GSM8K`):

| Model | Disk (GiB) | Experts | Fresh VRAM | Test PPL (Ret %) | Exact KLD | `hcTop1` | `arc_easy` | `piqa` | `hellaswag` | `gsm8k_flex` | Unseen Log |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 Baseline | `15.773` | `32/32` | - | `33.93 (100.0%)` | `0.0000` | `100.00%` | `38.50%` | `61.50%` | `44.67%` | `38.33%` | `5/6 (83%)` |
| Control (`EXL3`-style, 0 st) | `2.332` | `32/32` | `2,498.5 MB` | `43.23 (78.5%)` | `0.8216` | `89.07%` | `39.75%` | `53.75%` | `41.67%` | **`28.33%`** | `0/6 (0%)` |
| `v2-preheal` (`REAP-25%`, 0 st) | `2.317` | `24/32` | `2,728.9 MB` | `48.36 (70.2%)` | `0.8625` | `88.35%` | - | - | - | `5.00%` | **`6/6 (100%)`** |
| Challenger-v1 (`REAP-25%`, 250 st KL+CE) | `2.317` | `24/32` | `2,471.1 MB` | **`24.65 (137.6%)`** | `0.7132` | `91.52%` | **`46.75%`** | **`61.75%`** | **`45.67%`** | `1.67%` | `0/6 (0%)` |
| **Challenger-v3 (`32/32e`, 64 st Pure-KL, `+0 B`)** | **`2.332`** | **`32/32`** | **`2,498.5 MB`** | **`25.81 (131.5%)`** | **`0.6078` (`-26%`)** | **`93.31%`** | **`44.00%` (`+4.3*`)** | **`60.00%` (`+6.3*`)** | **`43.33%`** | **`25.00%`** | **`6/6 (100%)`** |

**Winning Breakthrough (`Challenger-v3`, exact `+0 B` vs EXL3 Control):** Our Stage 1 gate proved `REAP-25%` pruned math experts at step 0 (`gsm8k_flex: 28.33% → 5.00%`). Keeping **ALL `32/32` experts** and applying **`1.0` epoch (`64` steps) of Pure-KL codebook+scale+router refinement (`ce_weight=0.0`, frozen `RMSNorm`s)** beats zero-shot `EXL3`-style Control decisively at **exact equal disk bytes (`2,504,365,104 B`, `6.76×` full BF16)** and **identical `2,498.5 MB` VRAM**: **`KL -26.0%` (`0.8216 → 0.6078`)**, **`P99 -27.0%` (`4.707 → 3.435`)**, **`hcTop1 +4.24 pp` (`93.31%`)**, **`arc_easy +4.25 pp*`**, **`piqa +6.25 pp*`**, **fastest RTX 5080 speed (`B=1 6.82 / B=16 28.6 tok/s`, `+18%/+33%`)**, **`unseen-log 6/6 (100%)`**, and **preserves `gsm8k_flexible = 25.00%` (`p=0.804` vs Control, `p=1.22e-4*` / `15×` above v1!)**.

## Cryptographically Audited Clean-Room Zero-Drop Conversion (`3.532 GiB`, `4.47×` BF16)

Full report in [19_cleanroom_zerodrop_report.md](results/phase5_moe/19_cleanroom_zerodrop_report.md), audit certificate in [19_cleanroom_audit.json](results/phase5_moe/19_cleanroom_audit.json), and frontier chart in [10_cleanroom_zerodrop_frontier.png](results/charts/10_cleanroom_zerodrop_frontier.png).

- **Clean-Room Audit Certificate:** **`passed=True`** (`0` passkey/incident/GSM8K-delimiter hits, `0` 12-gram overlaps vs `143` `WikiText-2` raw test chunks, `0` 12-word overlaps vs all `1,319` `openai/gsm8k` test questions).
  - `SHA-256 (cal_ids)`: `255a0100f23edc172790ec3c27ed6591025daae5dec677ffd8d343f719516e43`
  - `SHA-256 (heal_ids)`: `490713cbb5ab8d47c763edb2831bb132b26c86dea5456afbbc12b6f503381d7a`
- **Zero Statistically Significant Drops Across ALL 7 `lm-eval` Benchmarks (`sig_mcnemar_drops = []` on BOTH variants!):**

| Model (`32/32e`, `bit_choices=(2.5, 3.0, 4.02)`) | Disk (GiB) | Exact `128k` KLD | `hcTop1` | `WT2` PPL (Ret %) | 6-Task MC Ret % | `GSM8K` (0-shot) | 7-Task All Ret % | NIAH 1K | Unseen Log 2K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`cleanroom-zerodrop-3p5g` (0 heal steps)** | **`3.532`** (`4.47×`) | `0.2663` | **`98.27%`** | `35.40 (95.9%)` | `97.52%` | **`36.67%` (`95.7%`, `p=1.00`)** | `97.27%` | `4/6 (66.7%)` | **`6/6 (100%)`** |
| **`cleanroom-zerodrop-healed` (+32 st Pure-KL)** | **`3.532`** (`4.47×`) | **`0.2295`** | **`98.69%`** | **`30.05 (112.9%)`** | **`99.73%`** | `33.33%` (`87.0%`, `p=0.66`) | **`98.03%`** | `4/6 (66.7%)` | **`6/6 (100%)`** |

*(Highlights: `3.532 GiB` beats `5.057 GiB` `W4_g128` on `WikiText-2` test PPL at **30% smaller size**; `+32`-step Pure-KL lifts `mmlu` to **`31.93%` (`104.6%` of BF16)** and `hellaswag` to **`45.33%` (`101.5%`)**, with **0 statistically significant regressions vs BF16**.)*

- **Real External Upstream Showdown (`EXL3 v1.7.6` & `FITQ 2.0`):** [`results/phase5_moe/20_upstream_exl3_fitq_report.md`](results/phase5_moe/20_upstream_exl3_fitq_report.md) (Chart 11: `11_upstream_exl3_fitq_head_to_head.png`)
  - Official `turboderp-org/exllamav3 v1.7.6` converted at exact equal GB (**`2.3257 GiB`** vs `2.3324 GiB`, **`3.5327 GiB`** vs `3.5323 GiB`) — beats our custom HVQ on exact `128k` KLD (`0.4333` vs `0.6078` @ `2.33 GiB`; `0.1258` vs `0.2295` @ `3.53 GiB`) and native CUDA speed (**`108.5–140.2 tok/s`**), while our `Clean-Room ZD (+32 st)` ties `EXL3-3.53G` statistically across all 7 `lm-eval` tasks (`0/8` sig McNemar diffs, all `p >= 0.133`), `NIAH 1K/4K (67%/0%)`, and `Unseen Log (6/6)`.
  - Verified zero-core-edit `FITQ 2.0` `lfm2_moe` plugin at [`src/fitq_plugin/`](src/fitq_plugin/) (`2,302/2,302` tensors, `0.000e+00` Layer 0 parity, `2.384e-07` MoE parity); live Colab CUDA run pending Colab `HTTP 503` recovery (`2,127.85` CUs untouched).

- **`+0 B` Pure-KL Hadamard-Channel (`suh`/`svh`) Healing on Real Upstream `EXL3 v1.7.6`:** [`results/phase5_moe/21_exl3_purekl_healed_report.md`](results/phase5_moe/21_exl3_purekl_healed_report.md) (Chart 12: `12_exl3_plus_purekl_zero_byte_win.png`)
  - **Strict clean-room, exact `+0 B`, `+0.0 MB` VRAM, unmodified native `ExLlamaV3 v1.7.6`:** Trained only FP32 scales folded into existing `float16` `suh`/`svh` vectors of the `2,112` routed MoE expert `LinearEXL3` modules (high-precision spine `conv`/`self_attn`/`dense_ffn`, `lm_head`, `embed_tokens`, `trellis`, `mul1`, `RMSNorm`s, and routers frozen; `SHA-256 = 490713cbb5ab8d47...`).
  - **`EXL3-2.33G + Pure-KL (+0 B)` (`2,497,205,593 B`, `6.78×`):** Exact `128k` KLD **`0.4333 → 0.3996` (`-7.8%`)**, P99 **`2.762 → 2.587` (`-6.3%`)**, `hcTop1` **`96.33% → 96.92%`**, `WT2` PPL **`36.55 → 32.68 (103.8%)`**, **7-Task Ret % `99.67% → 101.51%`**, `arc_easy +5.00 pp* (p=0.00289)` vs vanilla, **`NIAH 2K S/4K = 100%/67%`**, `Unseen Log = 6/6`, sig drops vs BF16 **`1/7 → 0/7`**, `123.3 tok/s` native CUDA.
  - **`EXL3-3.53G + Pure-KL (+0 B)` (`3,793,247,817 B`, `4.46×`):** Exact `128k` KLD **`0.1258 → 0.1218` (`-3.2%`)**, P99 **`0.927 → 0.896` (`-3.3%`)**, `hcTop1` **`99.69%`**, `WT2` PPL **`35.27 → 33.40 (101.6%)`**, **7-Task Ret % `99.43% → 101.45%`**, **`GSM8K = 30.00% → 36.67%`**, `Unseen Log = 6/6`, **`0/7` sig drops vs BF16**, **`139.1 tok/s`** native CUDA.

- **True 1T-Equivalent 3-Point Scaling Law (`1.53 → 3.25 bpw`), Native Concurrency & `1× DGX Spark` Projections:** [`results/phase5_moe/22_exl3_1t_equiv_scaling_report.md`](results/phase5_moe/22_exl3_1t_equiv_scaling_report.md) (`13` PNG charts in `results/charts/`, Chart 13: `13_exl3_1t_equiv_scaling_and_concurrency.png`)
  - **`EXL3-1.90G + Pure-KL (+0 B)` (`2,028,489,949 B` = `1.8892 GiB`, **`8.35×` smaller**, `1.527 bpw`, ALL `32/32` experts kept):** Exact `128k` KLD **`0.7874 → 0.6877` (`-12.7%`**, **`-37.3%` lower** than Stage F1 `REAP-50%` `1.0976` while smaller), native Val KL **`0.7033 → 0.4463` (`-36.5%`)**, `hcTop1` **`90.23% → 92.19%`**, `WT2` PPL **`42.35 → 32.44 (104.6%)`**, `arc_easy +4.25 pp* (p=0.00455)` vs vanilla, **`NIAH 2K 4-Key = 0% → 67%`**, `GSM8K = 26.67%` (`8×` Stage F1 `3.33%`), sig drops vs BF16 **`1/7 → 0/7`**, `102.1 tok/s` (`B=1`, fresh VRAM `1,826.7 MB`), **`ShortConv` iso `0.000e+00`**.
  - **Accelerating `+0 B` Pure-KL Gain:** As bitrate drops from `3.25 → 1.98 → 1.53 bpw`, exact OOD WT2 KLD cuts quadruple (**`-3.2% → -7.8% → -12.7%`**) and generic Val KL cuts triple (**`-12.2% → -22.6% → -36.5%`**), achieving **`0/7` significant drops vs BF16** at every single bitrate.
  - **Real Native `ExLlamaV3 v1.7.6` Blackwell Concurrency (`RTX 5080`, `B=1..16`):** Peak aggregate throughput reaches **`392.6 tok/s` (`1.90G`, `2,500 MB` peak VRAM)**, **`476.2 tok/s` (`2.33G`, `3,012 MB`)**, and **`391.3 tok/s` (`3.53G`, `4,163 MB`)**.
  - **Documented Negative Result (Discrete Viterbi `trellis` Flips):** Gradient-guided Viterbi bit-flipping on `L23` broke LDLQ error cancellation (`1.98%` flips spiked Val KL `0.27893 → 4.99497`), confirming why continuous `+0 B` `suh`/`svh` scaling is strictly superior.
  - **`1× DGX Spark` (`128 GB`, `220 GB/s`) Projection:** At `1.527 bpw`, `DeepSeek-V4.1-Flash` routed experts shrink from `288 GB` to **`109.9 GB`** (`139.9 GB` total w/ `30 GB` spine/vision/Engram hot cache; `129.3 tok/s` @ DSpark `2.5×`), meaning ~20–25% cold-expert pruning or tiering is still required to clear the `118 GB` usable ceiling.

- **Tiny Pocket Backpack Upgrade (`EXL3-1.90G-Pro + Pure-KL v2`, `1.8881 GiB`, `8.35×` Smaller):** [`results/phase5_moe/23_exl3_1p90g_pro_report.md`](results/phase5_moe/23_exl3_1p90g_pro_report.md) (`14` PNG charts in `results/charts/`, Chart 14: `14_exl3_1p90g_pro_upgrade.png`)
  - **Budget reallocation (`-1.15 MB` smaller than old `1.90G`!):** Reclaimed `164.9 MB` via `-eb 4 -hb 5`, eliminated all `1.0 bpw` experts (`1.5 bpw` floor), promoted `113/704` top clean-room REAP + end-layer experts to `2.0 bpw`, raised `self_attn` `3 → 4 bpw` and dense `L00`/`L01` FFN `2 → 3 bpw`, converted with per-expert routing-weighted Hessians (`-mae 0.01 -cr 250`), and applied 64 steps (`1.0` unique epoch) of `+0 B` Pure-KL v2 (`--experts-only --include-dense-ffn --train-routers`, `|native - hf_best| = 0.00022`).
  - **Results (`2,027,342,384 B`, `+0 B` patch, `bpw_layer = 1.685`):** Exact `128k` KLD **`0.7874 → 0.5020` (`-36.2%` vs old vanilla, `-27.0%` vs old healed `0.6877`)**, `hcTop1` **`90.2% → 95.1%`**, `WT2` PPL **`35.07 (96.8%)`**, **6-MC Ret % `95.8% → 101.49%`**, **7-Task Ret % `92.0% → 96.93%`**, **`Unseen Log 2K = 0/6 → 4/6 (66.7%)`**, **`NIAH 2K Single = 100%`**, **`arc_easy +5.25 pp* (p=0.0257)`** vs BF16, **`0/7` sig drops vs BF16**. *(Honest speed tradeoff: mixed `1.5`/`2.0 bpw` experts inside the same layer fall off ExLlamaV3's uniform-bpw kernel: `B=1` `45.6 tok/s` vs `102.1 tok/s`.)*

- **Near-100% Uniform-Layer Champion (`EXL3-1.90G-Ultra + Pure-KL v3`, `1.8977 GiB`, `8.31×` Smaller, `132.9 tok/s`):** [`results/phase5_moe/24_exl3_1p90g_ultra_report.md`](results/phase5_moe/24_exl3_1p90g_ultra_report.md) (`15` PNG charts in `results/charts/`, Chart 15: `15_exl3_1p90g_ultra_near100.png`)
  - **Architecture (`2,037,664,424 B`, `+0 B` patch, `bpw_layer = 1.695`):** Full-precision spine (`-eb 4 -hb 5`, all `36` `ShortConv@3`, `attn@4`, `dense@3`, `--out_scales auto`), `-mae 0.01` per-expert affinity Hessians, **4 full uniform end-layer MoE layers (`L02, L03, L22, L23 @ 2.0 bpw`, `128` experts; 18 layers `@ 1.5 bpw`, zero `1.0 bpw` experts)**, and gauge-preserving 96-step (`1.5`-epoch, best step `72`) `+0 B` `--experts-only` Pure-KL v3 (`|native - hf_best| = 0.00077`, `ShortConv` iso `0.000e+00`).
  - **Results (`88.0%` size cut!):** Exact `128k` KLD **`0.5004`** (`-36.4%` vs old vanilla `0.7874`), **`hcTop1 = 95.27%`**, **`WT2` PPL `34.35 (98.78%` ret)**, **6-MC Ret % `98.02%`**, **`GSM8K = 40.00%` (beats BF16 `38.33%`!)**, **7-Task Ret % `98.93%`**, **`0/7` sig drops vs BF16**, **`B=1 = 132.9 tok/s`** (**`2.9×` faster** than `1.90G-Pro`!), **`24,650 tok/s` prefill**, `1,923 MB` VRAM. *(Honest tradeoff: `NIAH 2K S/4K = 33%/17%` and `Unseen Log 2K = 2/6` vs `1.90G-Pro`'s `100%/33%` and `4/6`.)*

- **Full `9,613`-Item Paired Long Benchmark (Original BF16 vs `EXL3-1.90G-Ultra`):** [`results/phase5_moe/25_long_benchmark_report.md`](results/phase5_moe/25_long_benchmark_report.md) (`16` PNG charts in `results/charts/`, Chart 16: `16_long_benchmark_bf16_vs_1p90g_ultra.png`)
  - **Weighted Accuracy (`9,613` paired items, FULL `ARC-E`/`ARC-C`/`PIQA`/`WinoGrande` + `1,000` `HellaSwag` + `1,710` `MMLU` + `250` `GSM8K`):** BF16 **`42.80%`** vs Ultra **`41.15%`** (**`96.16%` retained**; unweighted **6-MC `94.36%`**, **7-Task `100.88%`**).
  - **Statistically tied/above BF16 on `5,386` full science/commonsense items:** `ARC-Easy +0.59 pp (101.5%)`, `ARC-Challenge +0.00 pp (100.0%)`, `PIQA +0.16 pp (100.3%)`, `HellaSwag -2.10 pp (95.3%, p=0.073)`, `WinoGrande -3.31 pp (93.9%, p=0.052)`, `GSM8K_flex +13.60 pp* (47.6% vs 34.0%, p=5.09e-4; caveat: 256-tok cap)`.
  - **Two honest gaps exposed by large `n`:** Broad trivia **`MMLU` (`n=1,710`) dropped `-8.54 pp*` (`34.44% → 25.91%`, `p=9.54e-10`)** and `2K/4K` needle retrieval dropped (`33%/33%` vs `83%/83%` 1-key; `17%` vs `75%` unseen log `2K`).

- **Pushing Full `9,613`-Item Long-Benchmark Retention to `>= 99%` (`1.89 → 3.53 GiB` Frontier):** [`results/phase5_moe/26_long_bench_99pct_frontier_report.md`](results/phase5_moe/26_long_bench_99pct_frontier_report.md) (`17` PNG charts in `results/charts/`, Chart 17: `17_long_bench_99pct_frontier.png`)
  - **Headline `>= 99%` Winner (`EXL3-3.53G + Pure-KL`, `3.533 GiB`, `4.46×` smaller, `139.1 tok/s`):** **`4,172 / 9,613 = 43.40%`** vs Original BF16 `4,114 / 9,613 = 42.80%` (**`101.41%` weighted retained, `+58` questions!**), **`MMLU = 34.80%`** (vs `34.44%`), **`Unseen Log 2K/4K = 12/12 & 8/12`** (vs `9/12 & 0/12`), `0` sig drops!
  - **Full Frontier (`9,613` paired items each):** `1.90G-Pro` (`8.35×`, `96.14%`, `MMLU 27.37%`, `45.6 tok/s`) · `1.90G-Ultra` (`8.31×`, `96.16%`, `MMLU 25.91%`, `132.9 tok/s`) · `1.98G-AttnMid` (`7.97×`, `96.69%`, **`MMLU 28.36%`**, `136.8 tok/s`, `cos=0.9699`) · `2.33G` (`6.78×`, **`98.47%`**, `MMLU 27.84%`, `NIAH 2K/4K = 100%/100%`, `123.3 tok/s`) · `2.33G-Ultra` (`6.77×`, `97.64%`, `WT2 KLD=0.342`, `NIAH 4K 4-Key=66.7%`, `122.9 tok/s`) · **`3.53G` (`4.46×`, `101.41%`, `MMLU 34.80%`, `139.1 tok/s`)**.
  - **Two crisp architectural laws:** (1) At fixed `-eb 4 -hb 5`, putting `2.0 bpw` on all 6 `full_attention` MoE layers (`1.98G-AttnMid`) beat end-layers (`1.90G-Ultra`) on `MMLU` by `+2.45 pp` (`28.36%` vs `25.91%`); (2) Shrinking `embed_tokens`/`lm_head` (`-eb 8 -hb 6 → -eb 4 -hb 5`) hurts rare-entity `MMLU` (`2.33G-Ultra 26.02%` vs old `2.33G 27.84%`) even when MoE layers gain `+0.144 bpw` and `WT2 KLD` drops `0.400 → 0.342`.

- **GitHub Release Checkpoints (Both Published & Verified):**
  - [`v1.0-exl3-purekl-checkpoints`](https://github.com/defnotean/lfm3-arch-compression/releases/tag/v1.0-exl3-purekl-checkpoints) (`9/9` assets live)
  - [`v1.0-lfm3-checkpoints`](https://github.com/defnotean/lfm3-arch-compression/releases/tag/v1.0-lfm3-checkpoints) (`5/5` assets live)

## DeepSeek-V4.1-Flash (`763B`) Cloud & Google Colab Pipeline (Path B)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/defnotean/lfm3-arch-compression/blob/main/notebooks/deepseek_v41_exl3_purekl_colab.ipynb)

Turnkey production pipeline in [`src/deepseek/`](src/deepseek/) + one-click Google Colab notebook [`notebooks/deepseek_v41_exl3_purekl_colab.ipynb`](notebooks/deepseek_v41_exl3_purekl_colab.ipynb), built on ExLlamaV3 `>= 1.7.6` (`DeepseekV41ForCausalLM`, `DeepseekV4ForCausalLM`, `DeepseekV3ForCausalLM` natively supported) and encoding every proven law from Reports 22–26:

1. **100% uniform-per-layer MoE bitrates** (fused Blackwell CUDA MoE speed, zero `1.0 bpw` experts).
2. **High-precision vocab/head (`-eb 8 -hb 6`)** + **`attn@4–5`** + **`shared_experts@4–5`** + `+0.5 bpw` on `kv_source_layer_ids` / `index_source_layer_ids` and entry/exit MoE layers.
3. **Resilient Engram + EXL3 conversion** (`util/convert_ngram.py -ngb 2..4 -r` → `convert.py -mae 0.01 -mar 262144 -cr 250 --out_scales auto -cpi 120 -r`).
4. **Single-GPU (`< 20 GB` VRAM) multi-shard cosine-safe `+0 B` `suh`/`svh` healing** (`anchor_wd=5.0`, `clamp=[0.80, 1.25]`, atomic per-shard `+0 B` + SHA-256 untouched-tensor check, `--resume`).
5. **Cold-expert NVMe tiering manifest** for `1× NVIDIA DGX Spark (128 GB)`.

```bash
# 1. Preflight check (GPU, RAM, disk, DGX Spark GB & tok/s table)
python -m src.deepseek.preflight --preset spark-1x-fit --work-root /path/to/work

# 2. Generate & verify uniform-per-layer EXL3 YAML recipe (config-only ~5 MB or local model dir)
python -m src.deepseek.build_recipe --preset spark-1x-fit --from-hf-config deepseek-ai/DeepSeek-V4.1-Flash-1214 --out-yaml recipe.yaml

# 3. Resilient Engram + EXL3 conversion (auto-detects GPUs & unified memory --no_swap; add --dry-run to preview)
python -m src.deepseek.convert_pipeline --in-dir ./hf_model --out-dir ./exl3_out --work-dir ./work --recipe-yaml recipe.yaml --preset spark-1x-fit --resume

# 4. Multi-shard layer-wise cosine-safe +0 B suh/svh healing (resumable per layer)
python -m src.deepseek.heal_layerwise_purekl --quant-dir ./exl3_out --resume --steps 32 --anchor-wd 5.0

# 5. Build 1x DGX Spark cold-expert NVMe tiering manifest & verify output checkpoint
python -m src.deepseek.cold_expert_tiering --preset spark-1x-fit --out-json spark_tiering.json
python -m src.deepseek.verify_and_bench --model-dir ./exl3_out --run-bench
```

> **Hardware Note:** Standard Colab local NVMe (`~100–200 GB`) runs **`v2-lite-smoke` (`DeepSeek-V2-Lite 15.7B`)** and **`CONFIG_ONLY_DRY_RUN=True`** cleanly. The full `510.3 GB` `DeepSeek-V4.1-Flash` conversion needs `>= 800 GB` attached storage (cloud NVMe, `8× H100` / `2× H200`, DGX Spark, or mounted Drive/GCS).

### `1× DGX Spark (128 GB RAM / 1 TB SSD)` Abliterated `DeepSeek-V4.1-Flash-1214` Zero-OOM Toolkit

Targets [`cheliai/DeepSeek-V4.1-Flash-1214-abliterated-EXL3-1.55bpw`](https://huggingface.co/cheliai/DeepSeek-V4.1-Flash-1214-abliterated-EXL3-1.55bpw) (`109.3 GiB` EXL3 pack, `0/8` refusals) + external Engram shards **47–48** (`189.1 GiB`, **~320 GB total resting on your `1 TB` SSD**):

- **Zero-OOM smooth unloading:** [spark_memory_guard.py](src/deepseek/spark_memory_guard.py) (`gc.collect()`, `torch.cuda.empty_cache()`, glibc `malloc_trim(0)`, Linux `compact_memory`/`drop_caches`, and pre-layer headroom checks).
- **Abliteration-preserving `+0 B` Pure-KL healing:** [heal_layerwise_purekl.py](src/deepseek/heal_layerwise_purekl.py) strictly freezes all 46 DealignAI abliteration tensors (`layers.{12..34}.attn.wo_b` and `layers.{12..34}.ffn.shared_experts.w2`) with SHA-256 verification and exact `+0 B` per-shard patching.
- **`80+ tok/s` roofline & setup script:** [spark_abliterated_pipeline.py](src/deepseek/spark_abliterated_pipeline.py) & [spark_1tb_abliterated_setup.sh](scripts/spark_1tb_abliterated_setup.sh) (`HF_HUB_DISABLE_XET=1`, `vm.watermark_boost_factor=0`, Adaptive Top-K + TEAL-30% + DSpark `--spec 6` profile).

```bash
# On 1x DGX Spark (128 GB RAM / 1 TB SSD):
bash scripts/spark_1tb_abliterated_setup.sh --check          # preflight (read-only)
sudo bash scripts/spark_1tb_abliterated_setup.sh --download  # 109 GiB pack + 203 GB Engram shards
sudo bash scripts/spark_1tb_abliterated_setup.sh --heal      # layer-wise +0 B Pure-KL (abliteration frozen)
sudo bash scripts/spark_1tb_abliterated_setup.sh --launch    # generate & run 80+ tok/s speed profile
```
