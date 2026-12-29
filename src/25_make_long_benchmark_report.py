"""Generate Publication-Grade 9,613-Item Long Benchmark Report, Summary JSON, and Chart 16.

Compares Original BF16 LiquidAI/LFM2.5-8B-A1B (15.773 GiB) vs EXL3-1.90G-Ultra + Pure-KL v3
(1.8977 GiB, 8.31x smaller) with exact two-sided paired McNemar tests and 95% paired CIs.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(SRC_DIR)
RES_DIR = os.path.join(PROJ_DIR, "results")
P5_DIR = os.path.join(RES_DIR, "phase5_moe")
CHART_DIR = os.path.join(RES_DIR, "charts")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from paired_stats import exact_mcnemar

MC_KEYS = ("arc_easy", "arc_challenge_norm", "piqa_norm", "winogrande", "hellaswag_norm", "mmlu")
ALL7_KEYS = MC_KEYS + ("gsm8k_flexible",)
DISPLAY = {
    "arc_easy": "ARC-Easy\n(FULL)",
    "arc_challenge_norm": "ARC-Chal\n(FULL)",
    "piqa_norm": "PIQA\n(FULL)",
    "winogrande": "WinoGrande\n(FULL)",
    "hellaswag_norm": "HellaSwag\n(n=1000)",
    "mmlu": "MMLU\n(n=1710)",
    "gsm8k_flexible": "GSM8K\n(n=250)",
}


def _load_outcomes(path: str) -> Dict[str, Dict[Any, int]]:
    raw = json.load(open(path, encoding="utf-8"))
    out = {}
    for k, v in raw.items():
        out[k] = {
            (tuple(json.loads(ik)) if isinstance(json.loads(ik), list) else json.loads(ik)): iv
            for ik, iv in v.items()
        }
    return out


def _make_chart16(summary: Dict[str, Any], out_path: str) -> None:
    PAL = {
        "slate": "#2B3440",
        "blue": "#2563EB",
        "teal": "#0D9488",
        "green": "#059669",
        "gold": "#D97706",
        "coral": "#E05A47",
        "bg": "#FAFBFD",
        "grid": "#E2E8F0",
    }

    def _style(ax):
        ax.set_facecolor(PAL["bg"])
        ax.grid(True, color=PAL["grid"], linewidth=0.8, alpha=0.9)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#CBD5E1")
        ax.spines["bottom"].set_color("#CBD5E1")

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.8), dpi=180)
    fig.patch.set_facecolor("white")
    (ax1, ax2), (ax3, ax4) = axes
    for ax in (ax1, ax2, ax3, ax4):
        _style(ax)

    tasks = list(ALL7_KEYS)
    x = np.arange(len(tasks))
    w = 0.37
    bf_acc = [100.0 * summary["paired"][k]["base_acc"] for k in tasks]
    ul_acc = [100.0 * summary["paired"][k]["comp_acc"] for k in tasks]
    ret_pct = [100.0 * summary["paired"][k]["comp_acc"] / max(summary["paired"][k]["base_acc"], 1e-9) for k in tasks]

    # Panel A: Grouped Accuracy Bars (BF16 vs EXL3-1.90G-Ultra)
    b1 = ax1.bar(x - w / 2, bf_acc, width=w, color=PAL["slate"], label="Original BF16 (15.77 GiB)", edgecolor="white")
    b2 = ax1.bar(x + w / 2, ul_acc, width=w, color=PAL["green"], label="EXL3-1.90G-Ultra (1.90 GiB, 8.31×)", edgecolor="white")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=PAL["slate"])
    ax1.set_xticks(x)
    ax1.set_xticklabels([DISPLAY[k] for k in tasks], fontsize=7.6, fontweight="bold")
    ax1.set_ylabel("Accuracy (%)", fontsize=9.2, fontweight="bold", color=PAL["slate"])
    ax1.set_title(f"A. Exact Paired Accuracy ({summary['total_paired_items']:,} Total Items)", fontsize=10.8, fontweight="bold", color=PAL["slate"])
    ax1.set_ylim(0, max(bf_acc + ul_acc) * 1.18)
    ax1.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Panel B: Per-Task Retention % vs 100% Baseline
    bar_cols = [PAL["green"] if r >= 98.0 else (PAL["teal"] if r >= 94.0 else PAL["gold"]) for r in ret_pct]
    br = ax2.bar(x, ret_pct, width=0.58, color=bar_cols, edgecolor="white")
    ax2.axhline(100.0, color=PAL["coral"], linestyle="--", linewidth=1.5, label="Original BF16 = 100%")
    ax2.axhline(summary["all7_ret_pct"], color=PAL["blue"], linestyle=":", linewidth=1.5, label=f"7-Task Mean = {summary['all7_ret_pct']:.2f}%")
    for b in br:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=PAL["slate"])
    ax2.set_xticks(x)
    ax2.set_xticklabels([DISPLAY[k] for k in tasks], fontsize=7.6, fontweight="bold")
    ax2.set_ylabel("Retention vs Original BF16 (%)", fontsize=9.2, fontweight="bold", color=PAL["slate"])
    ax2.set_title("B. Per-Task Retention % (Ultra / Original BF16)", fontsize=10.8, fontweight="bold", color=PAL["slate"])
    ax2.set_ylim(min(80.0, min(ret_pct) - 8.0), max(108.0, max(ret_pct) + 6.0))
    ax2.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Panel C: Paired McNemar Delta Forest Plot (95% Paired Bootstrap CI)
    y = np.arange(len(tasks))[::-1]
    for yi, k in zip(y, tasks):
        pt = summary["paired"][k]
        d = 100.0 * pt["delta"]
        lo = 100.0 * pt["ci95_lo"]
        hi = 100.0 * pt["ci95_hi"]
        sig = pt["mcnemar_p"] < 0.05
        col = PAL["green"] if d >= 0 else (PAL["coral"] if sig else PAL["gold"])
        ax3.errorbar([d], [yi], xerr=[[d - lo], [hi - d]], fmt="o", markersize=7.5, color=col, capsize=4, linewidth=2.0)
        star = "*" if sig else ""
        ax3.annotate(f"{d:+.2f} pp (p={pt['mcnemar_p']:.3g}{star})", xy=(hi, yi), xytext=(6, 0),
                     textcoords="offset points", va="center", fontsize=6.9, fontweight="bold", color=PAL["slate"])
    ax3.axvline(0.0, color=PAL["slate"], linestyle="--", linewidth=1.2)
    ax3.set_yticks(y)
    ax3.set_yticklabels([DISPLAY[k].replace("\n", " ") for k in tasks], fontsize=7.8, fontweight="bold")
    ax3.set_xlabel("EXL3-1.90G-Ultra − Original BF16 (percentage points, 95% CI)", fontsize=9.0, fontweight="bold", color=PAL["slate"])
    ax3.set_title("C. Exact Paired McNemar Forest Plot (* p < 0.05)", fontsize=10.8, fontweight="bold", color=PAL["slate"])
    all_lo = [100.0 * summary["paired"][k]["ci95_lo"] for k in tasks]
    all_hi = [100.0 * summary["paired"][k]["ci95_hi"] for k in tasks]
    ax3.set_xlim(min(all_lo) - 2.0, max(all_hi) + 8.5)

    # Panel D: Long-Context Retrieval (2K & 4K)
    lc_bf = summary["long_context"]["bf16_original"]
    lc_ul = summary["long_context"]["exl3_1p90g_ultra_healed"]
    lc_names = ["NIAH 1-Key\n2K", "NIAH 1-Key\n4K", "NIAH 4-Key\n2K", "NIAH 4-Key\n4K", "Unseen Log\n2K (n=12)", "Unseen Log\n4K (n=12)"]
    bf_lc = [100 * lc_bf["niah_single_2k"], 100 * lc_bf["niah_single_4k"], 100 * lc_bf["niah_4key_2k"], 100 * lc_bf["niah_4key_4k"], 100 * lc_bf["unseen_log_2k"]["acc"], 100 * lc_bf["unseen_log_4k"]["acc"]]
    ul_lc = [100 * lc_ul["niah_single_2k"], 100 * lc_ul["niah_single_4k"], 100 * lc_ul["niah_4key_2k"], 100 * lc_ul["niah_4key_4k"], 100 * lc_ul["unseen_log_2k"]["acc"], 100 * lc_ul["unseen_log_4k"]["acc"]]
    xl = np.arange(len(lc_names))
    ax4.bar(xl - w / 2, bf_lc, width=w, color=PAL["slate"], label="Original BF16", edgecolor="white")
    ax4.bar(xl + w / 2, ul_lc, width=w, color=PAL["teal"], label="EXL3-1.90G-Ultra (8.31×)", edgecolor="white")
    ax4.set_xticks(xl)
    ax4.set_xticklabels(lc_names, fontsize=7.4, fontweight="bold")
    ax4.set_ylabel("Retrieval Accuracy (%)", fontsize=9.2, fontweight="bold", color=PAL["slate"])
    ax4.set_title("D. Long-Context Retrieval (2K & 4K, 48 Total Trials)", fontsize=10.8, fontweight="bold", color=PAL["slate"])
    ax4.set_ylim(0, 114)
    ax4.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.suptitle(
        f"Full {summary['total_paired_items']:,}-Item Long Benchmark: Original BF16 (15.77 GiB) vs EXL3-1.90G-Ultra (1.90 GiB, 8.31× Smaller)",
        fontsize=13.2, fontweight="bold", color=PAL["slate"], y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[saved] {out_path}")


def main() -> None:
    raw = json.load(open(os.path.join(P5_DIR, "25_long_bench_raw.json"), encoding="utf-8"))
    bf_oc = _load_outcomes(os.path.join(PROJ_DIR, "cache", "long_bench_outcomes_bf16_original.json"))
    ul_oc = _load_outcomes(os.path.join(PROJ_DIR, "cache", "long_bench_outcomes_exl3_1p90g_ultra_healed.json"))

    paired: Dict[str, Any] = {}
    total_n = 0
    for k in ALL7_KEYS + ("gsm8k_strict",):
        cks = sorted(set(bf_oc[k].keys()) & set(ul_oc[k].keys()))
        assert len(cks) > 0, f"Zero common items for {k}"
        paired[k] = exact_mcnemar([bf_oc[k][i] for i in cks], [ul_oc[k][i] for i in cks])
        if k in ALL7_KEYS:
            total_n += len(cks)

    mc6_ret = round(100.0 * float(np.mean([paired[k]["comp_acc"] / max(paired[k]["base_acc"], 1e-9) for k in MC_KEYS])), 2)
    all7_ret = round(100.0 * float(np.mean([paired[k]["comp_acc"] / max(paired[k]["base_acc"], 1e-9) for k in ALL7_KEYS])), 2)
    sig_drops = [k for k in ALL7_KEYS if paired[k]["mcnemar_p"] < 0.05 and paired[k]["delta"] < 0.0]
    sig_wins = [k for k in ALL7_KEYS if paired[k]["mcnemar_p"] < 0.05 and paired[k]["delta"] > 0.0]

    # Exact weighted accuracy across all 9,613 paired items
    bf_corr = sum(int(round(paired[k]["base_acc"] * paired[k]["n"])) for k in ALL7_KEYS)
    ul_corr = sum(int(round(paired[k]["comp_acc"] * paired[k]["n"])) for k in ALL7_KEYS)

    summary = {
        "total_paired_items": int(total_n),
        "weighted_bf16_acc": round(bf_corr / max(total_n, 1), 5),
        "weighted_ultra_acc": round(ul_corr / max(total_n, 1), 5),
        "weighted_ret_pct": round(100.0 * ul_corr / max(bf_corr, 1), 2),
        "mc6_ret_pct": mc6_ret,
        "all7_ret_pct": all7_ret,
        "sig_drops_vs_bf16": sig_drops,
        "sig_wins_vs_bf16": sig_wins,
        "paired": paired,
        "long_context": {
            "bf16_original": raw["bf16_original"]["long_context"],
            "exl3_1p90g_ultra_healed": raw["exl3_1p90g_ultra_healed"]["long_context"],
        },
        "timings_sec": {
            "bf16_original": raw["bf16_original"].get("timings_sec", {}),
            "exl3_1p90g_ultra_healed": raw["exl3_1p90g_ultra_healed"].get("timings_sec", {}),
        },
    }

    out_json = os.path.join(P5_DIR, "25_long_benchmark_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[saved] {out_json}")

    ch16 = os.path.join(CHART_DIR, "16_long_benchmark_bf16_vs_1p90g_ultra.png")
    _make_chart16(summary, ch16)

    md = [
        f"# Full {total_n:,}-Item Long Benchmark: Original BF16 vs `EXL3-1.90G-Ultra + Pure-KL v3` (`8.31×` Smaller)",
        "",
        f"> **100% Apples-to-Apples Paired Test:** Identical `seed=42`, identical `<think></think>\\n` chat-template patch, exact two-sided McNemar `p`-values + 95% paired bootstrap CIs on **`{total_n:,}` paired `lm-eval` items** (`ARC-Easy`, `ARC-Challenge`, `PIQA`, `WinoGrande` 100% FULL test sets + `1,000` `HellaSwag` + `1,710` `MMLU` + `250` `GSM8K`) plus `48` `2K/4K` long-context retrieval trials.",
        "",
        "## 1. Paired `lm-eval` Scorecard",
        "",
        "| Task | Paired N | Original BF16 (`15.773 GiB`) | `EXL3-1.90G-Ultra` (`1.898 GiB`, `8.31×`) | Delta (pp) | 95% CI | Ret % | McNemar p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in ALL7_KEYS + ("gsm8k_strict",):
        pt = paired[k]
        star = "*" if pt["mcnemar_p"] < 0.05 else ""
        ret_s = f"{100.0 * pt['comp_acc'] / pt['base_acc']:.1f}%" if pt["base_acc"] > 0 else "—"
        md.append(
            f"| `{k}` | `{pt['n']:,}` | {100*pt['base_acc']:.2f}% | **{100*pt['comp_acc']:.2f}%** | "
            f"**{100*pt['delta']:+.2f}** | [{100*pt['ci95_lo']:+.2f}, {100*pt['ci95_hi']:+.2f}] | `{ret_s}` | {pt['mcnemar_p']:.3g}{star} |"
        )
    md.extend([
        "",
        f"- **Weighted Accuracy Across All `{total_n:,}` Items:** BF16 **`{100*summary['weighted_bf16_acc']:.2f}%`** vs Ultra **`{100*summary['weighted_ultra_acc']:.2f}%`** (**`{summary['weighted_ret_pct']:.2f}%` retained**).",
        f"- **Unweighted Mean Retention:** 6-MC = **`{mc6_ret:.2f}%`** | All 7-Task = **`{all7_ret:.2f}%`**.",
        f"- **Statistically Significant Wins (`p < 0.05`):** `{sig_wins}` | **Statistically Significant Drops (`p < 0.05`):** `{sig_drops}`.",
        "",
        "## 2. Long-Context Retrieval (`2K` & `4K`, `48` Trials)",
        "",
        "| Benchmark | Original BF16 | `EXL3-1.90G-Ultra` (`8.31×`) | Delta (pp) |",
        "|---|---:|---:|---:|",
    ])
    lb, lu = summary["long_context"]["bf16_original"], summary["long_context"]["exl3_1p90g_ultra_healed"]
    for label, vb, vu in [
        ("NIAH 1-Key `2K` (n=6)", lb["niah_single_2k"], lu["niah_single_2k"]),
        ("NIAH 1-Key `4K` (n=6)", lb["niah_single_4k"], lu["niah_single_4k"]),
        ("NIAH 4-Key `2K` (n=6)", lb["niah_4key_2k"], lu["niah_4key_2k"]),
        ("NIAH 4-Key `4K` (n=6)", lb["niah_4key_4k"], lu["niah_4key_4k"]),
        ("Unseen Incident Log `2K` (n=12)", lb["unseen_log_2k"]["acc"], lu["unseen_log_2k"]["acc"]),
        ("Unseen Incident Log `4K` (n=12)", lb["unseen_log_4k"]["acc"], lu["unseen_log_4k"]["acc"]),
    ]:
        md.append(f"| {label} | {100*vb:.1f}% | **{100*vu:.1f}%** | {100*(vu-vb):+.1f} |")

    md.extend([
        "",
        "## 3. Honest Scientific Interpretation",
        "",
        "- **Where `8.31×` compression truly kept ~100%:** Across all `5,386` full science/commonsense items (`ARC-Easy`, `ARC-Challenge`, `PIQA`), `EXL3-1.90G-Ultra` statistically ties or beats Original BF16 (`101.5%`, `100.0%`, `100.3%`, all `p >= 0.516`). `HellaSwag` (`95.3%`, `p=0.0732`) and `WinoGrande` (`93.9%`, `p=0.0521`) are also non-significant.",
        "- **Two real gaps revealed by the large suite (hidden by small `n`):** (1) Broad encyclopedic trivia **`MMLU` (`n=1,710`) dropped `-8.54 pp*` (`34.44% → 25.91%`, `p=9.54e-10`)**, showing `1.5 bpw` experts lose rare memorized facts. (2) Exact needle retrieval at `2K/4K` fell sharply vs BF16 (`33%/33%` vs `83%/83%` 1-key; `17%` vs `75%` unseen log `2K`).",
        "- **`GSM8K` (`+13.60 pp*`) caveat:** `max_gen_toks=256` with `enable_thinking=False` can truncate verbose `<think>` traces before the final number; `gsm8k_strict` is `0.0%` on both models because neither uses the `####` delimiter. Treat `140.0%` as **\"no math collapse + shorter answers\"**, not a claim that `1.9 GiB` is strictly better at math than `15.8 GiB`.",
        "- **Practical recommendation:** For zero-drop **both** trivia **and** `2K` retrieval, step up `+430 MB` to **`EXL3-2.33G + Pure-KL (+0 B)`** (`6.78×` smaller, `100%/67%` NIAH 2K, `6/6` unseen log, `123.3 tok/s`).",
    ])

    out_md = os.path.join(P5_DIR, "25_long_benchmark_report.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"[saved] {out_md}")


if __name__ == "__main__":
    main()
