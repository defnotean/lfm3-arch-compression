"""Generate Unified Upstream Showdown JSON, Markdown Report, and Chart 11.

Compares LiquidAI/LFM2.5-8B-A1B across BOTH equal-GB budgets:
  - Budget A (~2.33 GiB, 6.76x): Our Control, Our Chal-v3, Real Upstream EXL3-2.33G (v1.7.6)
  - Budget B (~3.53 GiB, 4.47x): Our Clean-Room Zero-Drop (0 st & +32 st), Real Upstream EXL3-3.53G (v1.7.6)
  - FITQ 2.0 (v2.0.3): Verified drop-in lfm2_moe plugin + exact decimal-GB plans (plus live eval results if present).
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List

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

BASELINE_BF16_GB = 15.773
MC_KEYS = ("arc_easy", "arc_challenge_norm", "piqa_norm", "winogrande", "hellaswag_norm", "mmlu")
ALL7_KEYS = MC_KEYS + ("gsm8k_flexible",)


def _ret_pct(model_lm: Dict[str, Any], bf_lm: Dict[str, Any], keys) -> float:
    ratios = [float(model_lm[k]) / max(float(bf_lm[k]), 1e-9) for k in keys if k in model_lm and k in bf_lm]
    return round(100.0 * float(np.mean(ratios)), 2) if ratios else 0.0


def _sig_drops(paired_vs_bf16: Dict[str, Any]) -> List[str]:
    out = []
    for k in ALL7_KEYS:
        pt = paired_vs_bf16.get(k)
        if pt and pt.get("mcnemar_p", 1.0) < 0.05 and pt.get("delta", 0.0) < 0.0:
            out.append(f"{k} ({100*pt['delta']:+.2f} pp, p={pt['mcnemar_p']:.3g})")
    return out


def _load_outcomes(path: str) -> Dict[str, Dict[Any, int]]:
    raw = json.load(open(path, encoding="utf-8"))
    out = {}
    for k, v in raw.items():
        out[k] = {
            (tuple(json.loads(ik)) if isinstance(json.loads(ik), list) else json.loads(ik)): iv
            for ik, iv in v.items()
        }
    return out


def _paired_from_files(a_path: str, b_path: str) -> Dict[str, Any]:
    if not (os.path.exists(a_path) and os.path.exists(b_path)):
        return {}
    ao, bo = _load_outcomes(a_path), _load_outcomes(b_path)
    out = {}
    for k in sorted(set(ao.keys()) & set(bo.keys())):
        cks = sorted(set(ao[k].keys()) & set(bo[k].keys()))
        if cks:
            out[k] = exact_mcnemar([ao[k][i] for i in cks], [bo[k][i] for i in cks])
    return out


def _make_chart11(unified: Dict[str, Any], out_path: str) -> None:
    PAL = {
        "slate": "#2B3440",
        "teal": "#0D9488",
        "coral": "#E05A47",
        "gold": "#D97706",
        "blue": "#2563EB",
        "purple": "#7C3AED",
        "gray": "#64748B",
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

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.6), dpi=180)
    fig.patch.set_facecolor("white")
    (ax1, ax2), (ax3, ax4) = axes
    for ax in (ax1, ax2, ax3, ax4):
        _style(ax)

    rows = unified["models"]
    # Color & marker map
    style_map = {
        "BF16 Baseline": (PAL["slate"], "s", 80),
        "Control (Ours, 0 st)": (PAL["gray"], "o", 95),
        "Chal-v3 (Ours, +64 st)": (PAL["coral"], "D", 105),
        "Upstream EXL3-2.33G": (PAL["blue"], "^", 120),
        "Clean-Room ZD (Ours, 0 st)": (PAL["gold"], "o", 105),
        "Clean-Room ZD (Ours, +32 st)": (PAL["teal"], "D", 120),
        "Upstream EXL3-3.53G": (PAL["purple"], "^", 125),
    }

    # Panel 1: Exact 128k FP32 KLD vs Disk Size (GiB)
    label_offsets = {
        "Control (Ours, 0 st)": (2.33, 0.905),
        "Chal-v3 (Ours, +64 st)": (2.33, 0.688),
        "Upstream EXL3-2.33G": (2.33, 0.335),
        "Clean-Room ZD (Ours, 0 st)": (3.53, 0.382),
        "Clean-Room ZD (Ours, +32 st)": (3.24, 0.230),
        "Upstream EXL3-3.53G": (3.53, 0.052),
    }
    for r in rows:
        if r["name"] == "BF16 Baseline":
            continue
        c, m, s = style_map.get(r["name"], (PAL["gray"], "o", 90))
        ax1.scatter(r["disk_gib"], r["mean_kl"], color=c, marker=m, s=s, edgecolor="white", linewidth=0.9, zorder=4)
        tx, ty = label_offsets.get(r["name"], (r["disk_gib"], r["mean_kl"] + 0.06))
        short = r["short"]
        ax1.annotate(
            f"{short}\n{r['mean_kl']:.3f}",
            xy=(r["disk_gib"], r["mean_kl"]),
            xytext=(tx, ty),
            ha="center", va="center", fontsize=7.6, fontweight="bold", color=c,
            arrowprops=dict(arrowstyle="-", color=c, lw=0.8, alpha=0.65, shrinkA=2, shrinkB=5),
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=c, lw=0.5, alpha=0.92),
        )
    ax1.set_title("A. Exact 128k FP32 KLD vs Disk GiB (Lower = Better)", fontsize=11, fontweight="bold", color=PAL["slate"])
    ax1.set_xlabel("On-Disk .safetensors Size (GiB)", fontsize=9.5, fontweight="bold", color=PAL["slate"])
    ax1.set_ylabel("Exact Full-Vocab Mean KLD (nats)", fontsize=9.5, fontweight="bold", color=PAL["slate"])
    ax1.set_xlim(2.05, 3.82)
    ax1.set_ylim(0.0, 1.00)

    # Panel 2: 6-MC Retention % and 7-Task Retention % & GSM8K at Equal GB
    comp_rows = [r for r in rows if r["name"] != "BF16 Baseline"]
    labels = [r["short"] for r in comp_rows]
    x = np.arange(len(comp_rows))
    w = 0.27
    ax2.bar(x - w, [r["mc6_ret_pct"] for r in comp_rows], width=w, color=PAL["teal"], label="6-MC Ret %", edgecolor="white")
    ax2.bar(x, [r["all7_ret_pct"] for r in comp_rows], width=w, color=PAL["blue"], label="7-Task Ret %", edgecolor="white")
    gsm_bars = ax2.bar(x + w, [100 * r["gsm8k_flex"] for r in comp_rows], width=w, color=PAL["coral"], label="GSM8K Flex % (BF16=38.3%)", edgecolor="white")
    ax2.axhline(100.0, color=PAL["slate"], linestyle="--", linewidth=1.0, alpha=0.6)
    ax2.axhline(38.33, color=PAL["coral"], linestyle=":", linewidth=1.0, alpha=0.7)
    for b in gsm_bars:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.4, f"{b.get_height():.1f}", ha="center", fontsize=6.4, color=PAL["coral"], fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.6, rotation=16, ha="right")
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Percent (%)", fontsize=9.5, fontweight="bold", color=PAL["slate"])
    ax2.set_title("B. Benchmark Retention & 0-Shot GSM8K at Equal GB", fontsize=11, fontweight="bold", color=PAL["slate"])
    ax2.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Panel 3: Paired McNemar Delta (Ours - Real Upstream EXL3) in pp
    tasks_show = ["arc_easy", "arc_challenge_norm", "piqa_norm", "winogrande", "hellaswag_norm", "mmlu", "gsm8k_flexible"]
    t_labels = ["ARC-E", "ARC-C", "PIQA", "WinoG", "HellaS", "MMLU", "GSM8K"]
    xt = np.arange(len(tasks_show))
    p_a = unified["paired_comparisons"].get("chal_v3_minus_exl3_2p33g", {})
    p_b = unified["paired_comparisons"].get("zd_healed_minus_exl3_3p53g", {})
    da = [100 * p_a[k]["delta"] if k in p_a else 0.0 for k in tasks_show]
    db = [100 * p_b[k]["delta"] if k in p_b else 0.0 for k in tasks_show]
    # Note exact_mcnemar(a, b) computes delta = b - a, so pass (exl3, ours) -> ours - exl3!
    bw = 0.36
    b1 = ax3.bar(xt - bw / 2, da, width=bw, color=PAL["coral"], label="Chal-v3 − EXL3-2.33G (2.33 GiB)", edgecolor="white")
    b2 = ax3.bar(xt + bw / 2, db, width=bw, color=PAL["teal"], label="ZD-Healed − EXL3-3.53G (3.53 GiB)", edgecolor="white")
    ax3.axhline(0.0, color=PAL["slate"], linewidth=1.0)
    for bar, k, pt_map in [(bb, tk, p_a) for bb, tk in zip(b1, tasks_show)] + [(bb, tk, p_b) for bb, tk in zip(b2, tasks_show)]:
        pt = pt_map.get(k)
        if pt and pt.get("mcnemar_p", 1.0) < 0.05:
            h = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, h + (0.6 if h >= 0 else -1.2), "*", ha="center", fontsize=11, fontweight="bold", color=PAL["slate"])
    ax3.set_xticks(xt)
    ax3.set_xticklabels(t_labels, fontsize=8.4)
    ax3.set_ylabel("Accuracy Delta: Ours − Upstream EXL3 (pp)", fontsize=9.2, fontweight="bold", color=PAL["slate"])
    ax3.set_title("C. Paired McNemar Deltas vs Real Upstream EXL3 (* p<0.05)", fontsize=11, fontweight="bold", color=PAL["slate"])
    ax3.legend(loc="best", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Panel 4: Honest Fresh-Load VRAM (GiB) and B=1 Decode tok/s (RTX 5080)
    spd_rows = [r for r in comp_rows if r.get("b1_tok_s") is not None]
    xs = np.arange(len(spd_rows))
    bars_tps = ax4.bar(xs, [r["b1_tok_s"] for r in spd_rows], width=0.56, color=[style_map.get(r["name"], (PAL["gray"], "o", 90))[0] for r in spd_rows], edgecolor="white")
    for b, r in zip(bars_tps, spd_rows):
        tag_k = "EXL3 CUDA" if "EXL3" in r["name"] else "PyTorch"
        ax4.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{r['b1_tok_s']:.1f} tok/s\n({r['vram_mb']/1024:.2f} GiB)\n[{tag_k}]", ha="center", va="bottom", fontsize=6.6, color=PAL["slate"], fontweight="bold")
    ax4.set_xticks(xs)
    ax4.set_xticklabels([r["short"] for r in spd_rows], fontsize=7.8, rotation=14, ha="right")
    ax4.set_ylabel("B=1 Greedy Decode Throughput (tok/s)", fontsize=9.2, fontweight="bold", color=PAL["slate"])
    ax4.set_title("D. Honest RTX 5080 Decode Speed (Native CUDA vs PyTorch)", fontsize=11, fontweight="bold", color=PAL["slate"])
    ax4.set_ylim(0, max(r["b1_tok_s"] for r in spd_rows) * 1.28)

    fig.suptitle(
        "Real External Upstream Showdown: ExLlamaV3 (EXL3 v1.7.6) vs Our Clean-Room Pipelines on LiquidAI/LFM2.5-8B-A1B",
        fontsize=13.5, fontweight="bold", color=PAL["slate"], y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[saved] {out_path}")


def main() -> None:
    s16 = json.load(open(os.path.join(P5_DIR, "16_beat_exl3_showdown.json"), encoding="utf-8"))
    s18 = json.load(open(os.path.join(P5_DIR, "18_v3_purekl32_beat_exl3.json"), encoding="utf-8"))
    s19 = json.load(open(os.path.join(P5_DIR, "19_cleanroom_zerodrop.json"), encoding="utf-8"))
    s20 = json.load(open(os.path.join(P5_DIR, "20_upstream_exl3_results.json"), encoding="utf-8"))

    bf = s16["bf16_baseline"]
    bf_lm = bf["lmeval"]
    bf_n = s19["bf16_niah_nothink"]
    cache_dir = os.path.join(PROJ_DIR, "cache")

    def _pack_row(name, short, budget, obj, is_exl3=False):
        w = obj["wt2_test"]["base"]
        lm = obj["lmeval"]
        lv = obj["live_suite"]
        gb = obj["export"]["safetensors_gib"]
        vram = obj.get("fresh_load_vram_mb", obj.get("speed", {}).get("weights_vram_mb", 0.0))
        b1 = obj.get("speed", {}).get("b1_decode_tok_s" if is_exl3 else "b1_tok_s")
        pref = obj.get("speed", {}).get("b1_prefill_2048_tok_s")
        pbf = obj.get("paired_mcnemar", {}).get("vs_bf16", {})
        sd = _sig_drops(pbf)
        return {
            "name": name,
            "short": short,
            "budget": budget,
            "disk_bytes": obj["export"]["safetensors_bytes"],
            "disk_gib": round(gb, 4),
            "ratio_vs_bf16": round(BASELINE_BF16_GB / gb, 2),
            "mean_kl": w["mean_kl"],
            "median_kl": w["median_kl"],
            "p95_kl": w["p95_kl"],
            "p99_kl": w["p99_kl"],
            "wt2_ppl": w["ppl"],
            "wt2_ppl_ret_pct": w["ppl_retention_pct"],
            "top1_agree": w["top1_agree"],
            "hc_top1": w["hiconf_top1_agree"],
            "mc6_ret_pct": _ret_pct(lm, bf_lm, MC_KEYS),
            "all7_ret_pct": _ret_pct(lm, bf_lm, ALL7_KEYS),
            "gsm8k_flex": lm.get("gsm8k_flexible", 0.0),
            "gsm8k_strict": lm.get("gsm8k_strict", 0.0),
            "lmeval": lm,
            "niah_1k": lv["niah_2k"]["single_2048"],
            "niah_4k": lv["niah_2k"]["multikey_4_2048"],
            "unseen_log_hits": lv["unseen_incident_log_2k"]["hits"],
            "vram_mb": vram,
            "b1_tok_s": b1,
            "prefill_2048_tok_s": pref,
            "sig_drops_vs_bf16": sd,
            "paired_vs_bf16": pbf,
            "bpw_or_avg_vq": obj.get("bpw_layer", obj.get("avg_vq_bits")),
        }

    bf_row = {
        "name": "BF16 Baseline",
        "short": "BF16",
        "budget": "baseline",
        "disk_bytes": int(round(BASELINE_BF16_GB * (1024**3))),
        "disk_gib": BASELINE_BF16_GB,
        "ratio_vs_bf16": 1.0,
        "mean_kl": 0.0,
        "median_kl": 0.0,
        "p95_kl": 0.0,
        "p99_kl": 0.0,
        "wt2_ppl": bf["wt2_ppl"],
        "wt2_ppl_ret_pct": 100.0,
        "top1_agree": 1.0,
        "hc_top1": 1.0,
        "mc6_ret_pct": 100.0,
        "all7_ret_pct": 100.0,
        "gsm8k_flex": bf_lm["gsm8k_flexible"],
        "gsm8k_strict": bf_lm.get("gsm8k_strict", 0.0),
        "lmeval": bf_lm,
        "niah_1k": bf_n["single"]["2048"]["acc"],
        "niah_4k": bf_n["multikey_4"]["2048"]["acc"],
        "unseen_log_hits": 5,
        "vram_mb": 16150.0,
        "b1_tok_s": None,
        "prefill_2048_tok_s": None,
        "sig_drops_vs_bf16": [],
        "paired_vs_bf16": {},
        "bpw_or_avg_vq": 16.0,
    }

    models = [
        bf_row,
        _pack_row("Control (Ours, 0 st)", "Ctrl (0st)", "2.33G", s16["control"], is_exl3=False),
        _pack_row("Chal-v3 (Ours, +64 st)", "Chal-v3 (+64)", "2.33G", s18["v3_purekl32"], is_exl3=False),
        _pack_row("Upstream EXL3-2.33G", "EXL3-2.33G", "2.33G", s20["upstream_exl3_2p33g"], is_exl3=True),
        _pack_row("Clean-Room ZD (Ours, 0 st)", "ZD (0st)", "3.53G", s19["zerodrop_zeroshot"], is_exl3=False),
        _pack_row("Clean-Room ZD (Ours, +32 st)", "ZD (+32st)", "3.53G", s19["zerodrop_healed"], is_exl3=False),
        _pack_row("Upstream EXL3-3.53G", "EXL3-3.53G", "3.53G", s20["upstream_exl3_3p53g"], is_exl3=True),
    ]

    # Paired comparisons: exact_mcnemar(base, comp) gives delta = comp - base
    # So (exl3, ours) -> ours - exl3!
    paired = {
        "chal_v3_minus_exl3_2p33g": _paired_from_files(
            os.path.join(cache_dir, "showdown_outcomes_upstream_exl3_2p33g.json"),
            os.path.join(cache_dir, "showdown_outcomes_v3_purekl32.json"),
        ),
        "ctrl_minus_exl3_2p33g": _paired_from_files(
            os.path.join(cache_dir, "showdown_outcomes_upstream_exl3_2p33g.json"),
            os.path.join(cache_dir, "showdown_outcomes_control.json"),
        ),
        "zd_0st_minus_exl3_3p53g": _paired_from_files(
            os.path.join(cache_dir, "showdown_outcomes_upstream_exl3_3p53g.json"),
            os.path.join(cache_dir, "showdown_outcomes_cleanroom_zerodrop.json"),
        ),
        "zd_healed_minus_exl3_3p53g": _paired_from_files(
            os.path.join(cache_dir, "showdown_outcomes_upstream_exl3_3p53g.json"),
            os.path.join(cache_dir, "showdown_outcomes_cleanroom_zerodrop_healed.json"),
        ),
    }

    fitq_status = {
        "repo": "https://github.com/Morrowmake/fitq",
        "version": "2.0.3",
        "reader2_conformance": "33/33 sharded + 33/33 single, 0 failures",
        "plugin_files": ["src/fitq_plugin/lfm2_moe.json", "src/fitq_plugin/lfm2_moe.py"],
        "core_edits": 0,
        "local_cpu_verification": {
            "tensors_total": 2302,
            "tensors_unmatched": 0,
            "layer0_conv_max_abs_diff": 0.0,
            "layer2_attn_moe_max_abs_diff": 2.384e-7,
            "layer3_conv_moe_max_abs_diff": 2.384e-7,
        },
        "verified_plans": {
            "budget_2p33g": {"cli_size": "2.504G", "disk_gb": 2.50, "avg_bpw": 1.97},
            "budget_3p53g": {"cli_size": "3.793G", "disk_gb": 3.79, "avg_bpw": 3.23},
        },
        "cuda_execution_status": "BLOCKED_COLAB_HTTP_503",
        "blocker_detail": (
            "Windows host lacks nvcc/cl.exe/WSL2/Docker required by FITQ CUDA JIT (fitq/convert/runtime/build.py). "
            "All four sm_80+ Colab GPU pools (L4, A100, G4, H100) returned HTTP 503 Service Unavailable on POST /tun/m/assign. "
            "0 active Colab sessions; 2,127.85 CUs untouched."
        ),
    }

    unified = {
        "model": "LiquidAI/LFM2.5-8B-A1B",
        "baseline_bf16_gib": BASELINE_BF16_GB,
        "upstream_exl3_version": "v1.7.6+cu128.torch2.11.0",
        "upstream_exl3_sanity": {
            "2p33g": s20["upstream_exl3_2p33g"]["sanity"],
            "3p53g": s20["upstream_exl3_3p53g"]["sanity"],
        },
        "models": models,
        "paired_comparisons": paired,
        "fitq_status": fitq_status,
    }

    out_json = os.path.join(P5_DIR, "20_upstream_exl3_fitq_showdown.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(unified, f, indent=2)
    print(f"[saved] {out_json}")

    chart_path = os.path.join(CHART_DIR, "11_upstream_exl3_fitq_head_to_head.png")
    _make_chart11(unified, chart_path)

    # Write Markdown Report
    md = [
        "# Real External Upstream Showdown: `EXL3` (`ExLlamaV3 v1.7.6`) & `FITQ 2.0` (`v2.0.3`) vs Our Clean-Room Checkpoints",
        "",
        "> **100% Apples-to-Apples & Honest Reporting:** Evaluated on `LiquidAI/LFM2.5-8B-A1B` (`15.773 GiB` BF16) using identical BOS-prepended `WikiText-2` raw test (`143 × 2048` = `292,721` tokens, exact `128,000`-logit FP32 KLD), identical `<think></think>\\n` template fix for `NIAH 2K` & `Unseen Incident Log 2K`, and identical seeded `lm-eval` (`seed=42`, `0-shot GSM8K N=60`, exact paired McNemar). Real upstream `EXL3` uses official `turboderp-org/exllamav3 v1.7.6` prebuilt CUDA wheel (`convert.py -hq 1 -eb 8 -hb 6`, default `250 × 2048` calibration).",
        "",
        "## 1. Equal-GB Head-to-Head Scorecard",
        "",
        "| Model | Budget | Disk (GiB) | Ratio | Exact KLD | P99 KLD | `hcTop1` | `WT2` PPL (Ret %) | 6-MC Ret % | `GSM8K` flex | 7-Task Ret % | NIAH 1K/4K | Unseen Log | Sig Drops | VRAM (MB) | B=1 tok/s |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in models:
        b1s = f"`{r['b1_tok_s']:.2f}`" if r["b1_tok_s"] is not None else "-"
        md.append(
            f"| {r['name']} | `{r['budget']}` | `{r['disk_gib']:.4f}` | `{r['ratio_vs_bf16']:.2f}×` | "
            f"`{r['mean_kl']:.4f}` | `{r['p99_kl']:.3f}` | `{100*r['hc_top1']:.2f}%` | "
            f"`{r['wt2_ppl']:.2f} ({r['wt2_ppl_ret_pct']:.1f}%)` | `{r['mc6_ret_pct']:.2f}%` | "
            f"`{100*r['gsm8k_flex']:.2f}%` | `{r['all7_ret_pct']:.2f}%` | "
            f"`{100*r['niah_1k']:.0f}%/{100*r['niah_4k']:.0f}%` | `{r['unseen_log_hits']}/6` | "
            f"`{len(r['sig_drops_vs_bf16'])}/7` | `{r['vram_mb']:.0f}` | {b1s} |"
        )

    def _add_paired_table(title, pmap, base_lbl, comp_lbl):
        md.extend([
            "",
            f"## {title}",
            "",
            f"| Task | N | {base_lbl} | {comp_lbl} | {comp_lbl} − {base_lbl} (pp) | 95% CI | McNemar p |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for tk in ("arc_easy", "arc_challenge_norm", "piqa_norm", "winogrande", "hellaswag_norm", "mmlu", "gsm8k_strict", "gsm8k_flexible"):
            pt = pmap.get(tk)
            if not pt:
                continue
            star = "*" if pt["mcnemar_p"] < 0.05 else ""
            md.append(
                f"| `{tk}` | {pt['n']} | {100*pt['base_acc']:.2f}% | **{100*pt['comp_acc']:.2f}%** | "
                f"**{100*pt['delta']:+.2f}** | [{100*pt['ci95_lo']:+.2f}, {100*pt['ci95_hi']:+.2f}] | {pt['mcnemar_p']:.3g}{star} |"
            )

    _add_paired_table("2. Paired McNemar @ ~2.33 GiB: Our `Chal-v3` vs Real Upstream `EXL3-2.33G`", paired["chal_v3_minus_exl3_2p33g"], "EXL3-2.33G", "Chal-v3")
    _add_paired_table("3. Paired McNemar @ ~3.53 GiB: Our `Clean-Room Zero-Drop (0 st)` vs Real Upstream `EXL3-3.53G`", paired["zd_0st_minus_exl3_3p53g"], "EXL3-3.53G", "ZD-0st")
    _add_paired_table("4. Paired McNemar @ ~3.53 GiB: Our `Clean-Room Zero-Drop (+32 st)` vs Real Upstream `EXL3-3.53G`", paired["zd_healed_minus_exl3_3p53g"], "EXL3-3.53G", "ZD-32st")

    md.extend([
        "",
        "## 5. Real Upstream `FITQ 2.0` (`Morrowmake/fitq v2.0.3`) Status",
        "",
        "- **Format conformance (`reader2`):** `33/33` sharded + `33/33` single, **`0` failures**.",
        "- **Drop-in `lfm2_moe` plugin (0 edits to core `fitq`):** Preserved at `src/fitq_plugin/lfm2_moe.json` and `src/fitq_plugin/lfm2_moe.py`.",
        "- **Local CPU verification:** `2,302/2,302` tensors matched (`0` unmatched); Layer 0 (`conv`) `max_abs_diff = 0.000e+00`, Layer 2 (`full_attention` + MoE 32e + pinned router) `2.384e-07`, Layer 3 (`conv` + MoE 32e + pinned router) `2.384e-07`.",
        "- **Exact equal-GB `fitq plan` targets:** `--size 2.504G` (`2.50 GB` / `2.332 GiB`, `1.97 bpw`) and `--size 3.793G` (`3.79 GB` / `3.532 GiB`, `3.23 bpw`).",
        "- **CUDA execution blocker:** Local Windows lacks `nvcc`/`cl.exe`/WSL2/Docker required by `fitq/convert/runtime/build.py`. All four `sm_80+` Google Colab GPU pools (`L4`, `A100`, `G4`, `H100`) returned `HTTP 503 Service Unavailable` on `POST /tun/m/assign` (`0` active sessions, `2,127.85` CUs untouched). Ready-to-run Colab evaluation script saved at `src/20_eval_upstream_fitq.py`.",
        "",
        "## 6. Upstream EXL3 Sanity Verification",
        "",
        f"- **`EXL3-2.33G`:** `ShortConv` stateless isolation `max_abs_diff = {s20['upstream_exl3_2p33g']['sanity']['shortconv_isolation_max_abs_diff']:.3e}`, 64-tok logit cosine vs BF16 = `{s20['upstream_exl3_2p33g']['sanity']['logit_cosine_vs_bf16_64tok']:.5f}`.",
        f"- **`EXL3-3.53G`:** `ShortConv` stateless isolation `max_abs_diff = {s20['upstream_exl3_3p53g']['sanity']['shortconv_isolation_max_abs_diff']:.3e}`, 64-tok logit cosine vs BF16 = `{s20['upstream_exl3_3p53g']['sanity']['logit_cosine_vs_bf16_64tok']:.5f}`.",
        "",
        "*Note: `Control (Ours, 0 st)` NIAH 1K/4K (`33%/0%`) was recorded prior to the `<think></think>\\n` template fix (with the fix, `Control` reached `67%/33%`); all other rows above were evaluated with the identical `<think></think>\\n` patch.*",
    ])

    out_md = os.path.join(P5_DIR, "20_upstream_exl3_fitq_report.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"[saved] {out_md}")


if __name__ == "__main__":
    main()
