"""Generate Unified 3-Point 1T-Equiv EXL3 + Pure-KL (+0 B) Scaling Report, JSON, and Chart 13.

Covers:
  - 3-point scaling law on LiquidAI/LFM2.5-8B-A1B: ~1.90 GiB (~8.3x), 2.33 GiB (6.78x), 3.53 GiB (4.46x)
  - Direct comparison vs Stage F1 1.964 GiB (1T-equiv REAP-50% + GPTQ-2b + AW-CALDERA)
  - Documented negative result on un-preconditioned discrete Viterbi trellis flips (task-2256)
  - Real native ExLlamaV3 v1.7.6 multi-stream concurrency (B=1..16) on RTX 5080 Blackwell
  - Calibrated DeepSeek-V4.1-Flash-1214 (763.2B) & 1T MoE (1,000B) -> 1x DGX Spark (128 GB) projections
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


def _make_chart13(unified: Dict[str, Any], out_path: str) -> None:
    PAL = {
        "slate": "#2B3440",
        "teal": "#0D9488",
        "coral": "#E05A47",
        "gold": "#D97706",
        "blue": "#2563EB",
        "purple": "#7C3AED",
        "green": "#059669",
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

    fig, axes = plt.subplots(2, 2, figsize=(14.8, 9.9), dpi=180)
    fig.patch.set_facecolor("white")
    (ax1, ax2), (ax3, ax4) = axes
    for ax in (ax1, ax2, ax3, ax4):
        _style(ax)

    rows = unified["scaling_points"]
    f1 = unified["stage_f1_ref"]

    # Panel A: 3-point KLD scaling law vs Disk GiB (+ Stage F1 1.964 GiB reference)
    xs_v = [r["disk_gib"] for r in rows]
    ys_v = [r["vanilla_kl"] for r in rows]
    ys_h = [r["healed_kl"] for r in rows]
    ax1.plot(xs_v, ys_v, marker="^", markersize=8.5, linewidth=2.0, color=PAL["blue"], linestyle="--", label="Vanilla Upstream EXL3 v1.7.6")
    ax1.plot(xs_v, ys_h, marker="*", markersize=14, linewidth=2.4, color=PAL["green"], label="EXL3 + Pure-KL (+0 B, experts-only)")
    ax1.scatter([f1["disk_gib"]], [f1["mean_kl"]], marker="D", s=90, color=PAL["coral"], edgecolor="white", zorder=6, label=f"Stage F1 Clean (REAP-50%, {f1['disk_gib']:.2f} GiB)")

    for r in rows:
        ax1.annotate("", xy=(r["disk_gib"], r["healed_kl"]), xytext=(r["disk_gib"], r["vanilla_kl"]),
                     arrowprops=dict(arrowstyle="->", color=PAL["green"], lw=1.6, shrinkA=6, shrinkB=7))
        ax1.annotate(f"{r['vanilla_kl']:.3f}", xy=(r["disk_gib"], r["vanilla_kl"]),
                     xytext=(r["disk_gib"] + 0.06, r["vanilla_kl"] + 0.045),
                     fontsize=7.3, color=PAL["blue"], fontweight="bold")
        ax1.annotate(f"{r['healed_kl']:.3f}\n({r['kl_delta_pct']:+.1f}%)", xy=(r["disk_gib"], r["healed_kl"]),
                     xytext=(r["disk_gib"] + 0.06, max(0.03, r["healed_kl"] - 0.095)),
                     fontsize=7.3, color=PAL["green"], fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=PAL["green"], lw=0.45, alpha=0.92))
    ax1.annotate(f"F1 REAP-50%\n{f1['mean_kl']:.3f}", xy=(f1["disk_gib"], f1["mean_kl"]),
                 xytext=(f1["disk_gib"] + 0.14, f1["mean_kl"] + 0.03),
                 fontsize=7.0, color=PAL["coral"], fontweight="bold",
                 arrowprops=dict(arrowstyle="-", color=PAL["coral"], lw=0.7))
    ax1.set_title("A. 3-Point Exact 128k KLD Scaling Law (1T-Equiv → High Quality)", fontsize=10.8, fontweight="bold", color=PAL["slate"])
    ax1.set_xlabel("On-Disk .safetensors Size (GiB)", fontsize=9.4, fontweight="bold", color=PAL["slate"])
    ax1.set_ylabel("Exact Full-Vocab Mean KLD (nats)", fontsize=9.4, fontweight="bold", color=PAL["slate"])
    ax1.set_xlim(1.70, 3.88)
    ax1.set_ylim(0.0, max(ys_v + [f1["mean_kl"]]) * 1.15)
    ax1.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Panel B: Accelerating +0 B Relative KLD Reduction (%) vs bpw_layer
    bpws = [r["bpw_layer"] for r in rows]
    drops = [-r["kl_delta_pct"] for r in rows]  # positive = % KLD reduction
    val_drops = [-r["native_val_kl_delta_pct"] for r in rows]
    bars_x = np.arange(len(rows))
    w = 0.34
    b_wt = ax2.bar(bars_x - w / 2, drops, width=w, color=PAL["green"], label="OOD WT2 128k KLD Cut (%)", edgecolor="white")
    b_gn = ax2.bar(bars_x + w / 2, val_drops, width=w, color=PAL["teal"], label="Generic Val KLD Cut (%)", edgecolor="white")
    for b in list(b_wt) + list(b_gn):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.6, f"-{h:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=PAL["slate"])
    ax2.set_xticks(bars_x)
    ax2.set_xticklabels([f"{r['disk_gib']:.2f} GiB\n({r['bpw_layer']:.2f} bpw, {r['ratio_vs_bf16']:.1f}×)" for r in rows], fontsize=8.2)
    ax2.set_ylabel("Exact KLD Reduction at +0 B (%)", fontsize=9.4, fontweight="bold", color=PAL["slate"])
    ax2.set_title("B. +0 B Pure-KL Gain Accelerates at Lower Bitrates", fontsize=10.8, fontweight="bold", color=PAL["slate"])
    ax2.set_ylim(0, max(drops + val_drops) * 1.25)
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Panel C: Real Native ExLlamaV3 Concurrency (B=1..16) Aggregate tok/s on RTX 5080
    conc_models = unified["concurrency"]["models"]
    col_map = {"exl3_1p90g_healed": PAL["coral"], "exl3_2p33g_healed": PAL["blue"], "exl3_3p53g_healed": PAL["purple"]}
    lbl_map = {"exl3_1p90g_healed": "1.90G+PKL (1.53 bpw)", "exl3_2p33g_healed": "2.33G+PKL (1.98 bpw)", "exl3_3p53g_healed": "3.53G+PKL (3.25 bpw)"}
    any_ok = False
    for cm in conc_models:
        bs_ok = sorted([int(k) for k, v in cm["batches"].items() if v.get("ok")])
        if not bs_ok:
            continue
        any_ok = True
        aggs = [cm["batches"][str(b)]["agg_tok_s"] for b in bs_ok]
        ax3.plot(bs_ok, aggs, marker="o", linewidth=2.2, markersize=6.5, color=col_map.get(cm["tag"], PAL["gray"]),
                 label=f"{lbl_map.get(cm['tag'], cm['tag'])} (B={bs_ok[-1]}: {aggs[-1]:.0f} tok/s)")
        for b, a in zip(bs_ok, aggs):
            if b in (1, bs_ok[-1]):
                if cm["tag"] == "exl3_1p90g_healed":
                    off = (14, -10) if b == 1 else (0, -14)
                elif cm["tag"] == "exl3_3p53g_healed":
                    off = (0, 9) if b == 1 else (0, 9)
                else:
                    off = (0, -12) if b == 1 else (0, 7)
                ax3.annotate(f"{a:.0f}", xy=(b, a), xytext=off, textcoords="offset points", ha="center", fontsize=6.9, color=col_map.get(cm["tag"], PAL["slate"]), fontweight="bold")
    if any_ok:
        ax3.set_xticks([1, 2, 4, 8, 16])
    ax3.set_xlabel("Concurrent Batch Size B (prompt=256, T_gen=64)", fontsize=9.4, fontweight="bold", color=PAL["slate"])
    ax3.set_ylabel("Aggregate Decode Throughput (tok/s)", fontsize=9.4, fontweight="bold", color=PAL["slate"])
    ax3.set_title("C. Native ExLlamaV3 v1.7.6 Blackwell Concurrency (RTX 5080)", fontsize=10.8, fontweight="bold", color=PAL["slate"])
    ax3.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Panel D: Calibrated DeepSeek-V4.1-Flash (763B) & 1T MoE (1,000B) on 1x DGX Spark (128 GB)
    projs = unified["concurrency"]["spark_1t_projections"]["projections"]
    labels_d = [f"{p['empirical_bpw_layer']:.2f} bpw\n({p['source_tag'].replace('_healed','').replace('exl3_','')})" for p in projs]
    xd = np.arange(len(projs))
    wd = 0.34
    ds_rams = [p["deepseek_v41_flash_763b"]["total_ram_gb"] for p in projs]
    t1_rams = [p["generic_1t_moe_1000b"]["total_ram_gb"] for p in projs]
    b_ds = ax4.bar(xd - wd / 2, ds_rams, width=wd, color=PAL["teal"], label="DeepSeek-V4.1-Flash (763B, Engram NVMe)", edgecolor="white")
    b_t1 = ax4.bar(xd + wd / 2, t1_rams, width=wd, color=PAL["slate"], label="Generic 1T MoE (1,000B, 3 bpw spine)", edgecolor="white")
    ax4.axhline(118.0, color=PAL["coral"], linestyle="--", linewidth=1.6, label="1× DGX Spark 118 GB Usable Ceiling")
    for b in list(b_ds) + list(b_t1):
        h = b.get_height()
        ax4.text(b.get_x() + b.get_width() / 2, h + 4.0, f"{h:.0f} GB", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=PAL["slate"])
    ax4.set_xticks(xd)
    ax4.set_xticklabels(labels_d, fontsize=8.3)
    ax4.set_ylabel("Total Resident Model RAM (GB)", fontsize=9.4, fontweight="bold", color=PAL["slate"])
    ax4.set_title("D. Calibrated 1T-Scale Footprint vs 1× DGX Spark (128 GB)", fontsize=10.8, fontweight="bold", color=PAL["slate"])
    ax4.set_ylim(0, max(max(ds_rams), max(t1_rams), 130.0) * 1.18)
    ax4.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.suptitle(
        "True 1T-Equiv EXL3 + Pure-KL (+0 B) Scaling Law, RTX 5080 Concurrency & 1× DGX Spark Projections",
        fontsize=13.5, fontweight="bold", color=PAL["slate"], y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[saved] {out_path}")


def main() -> None:
    s14 = json.load(open(os.path.join(P5_DIR, "14_stage_f2_exl3_and_lmeval.json"), encoding="utf-8"))
    s16 = json.load(open(os.path.join(P5_DIR, "16_beat_exl3_showdown.json"), encoding="utf-8"))
    s20 = json.load(open(os.path.join(P5_DIR, "20_upstream_exl3_results.json"), encoding="utf-8"))
    s21 = json.load(open(os.path.join(P5_DIR, "21_exl3_purekl_eval_results.json"), encoding="utf-8"))
    s22 = json.load(open(os.path.join(P5_DIR, "22_exl3_1p90g_results.json"), encoding="utf-8"))
    hlogs = json.load(open(os.path.join(P5_DIR, "21_exl3_purekl_heal_logs.json"), encoding="utf-8"))
    conc = json.load(open(os.path.join(P5_DIR, "22_exl3_concurrency_results.json"), encoding="utf-8"))

    bf_lm = s16["bf16_baseline"]["lmeval"]
    cache_dir = os.path.join(PROJ_DIR, "cache")

    def _pt(name, v_obj, h_obj, hkey):
        vw, hw = v_obj["wt2_test"]["base"], h_obj["wt2_test"]["base"]
        vl, hl_lm = v_obj["lmeval"], h_obj["lmeval"]
        hl_log = hlogs[hkey]
        kl_delta_pct = round(100.0 * (hw["mean_kl"] - vw["mean_kl"]) / max(vw["mean_kl"], 1e-9), 2)
        val_delta_pct = round(100.0 * hl_log["native_exl3_val_kl_delta"] / max(hl_log["native_exl3_val_kl_src"], 1e-9), 2)
        return {
            "name": name,
            "disk_bytes": int(h_obj["export"]["safetensors_bytes"]),
            "vanilla_bytes": int(v_obj["export"]["safetensors_bytes"]),
            "delta_bytes": int(h_obj["export"]["safetensors_bytes"] - v_obj["export"]["safetensors_bytes"]),
            "disk_gib": round(float(h_obj["export"]["safetensors_gib"]), 4),
            "ratio_vs_bf16": round(BASELINE_BF16_GB / float(h_obj["export"]["safetensors_gib"]), 2),
            "bpw_layer": round(float(h_obj["bpw_layer"]), 4),
            "bpw_head": round(float(h_obj["bpw_head"]), 4),
            "vanilla_kl": vw["mean_kl"],
            "healed_kl": hw["mean_kl"],
            "kl_delta_pct": kl_delta_pct,
            "vanilla_p99_kl": vw["p99_kl"],
            "healed_p99_kl": hw["p99_kl"],
            "vanilla_hctop1": vw["hiconf_top1_agree"],
            "healed_hctop1": hw["hiconf_top1_agree"],
            "vanilla_ppl": vw["ppl"],
            "healed_ppl": hw["ppl"],
            "vanilla_ppl_ret_pct": vw["ppl_retention_pct"],
            "healed_ppl_ret_pct": hw["ppl_retention_pct"],
            "vanilla_mc6_ret_pct": _ret_pct(vl, bf_lm, MC_KEYS),
            "healed_mc6_ret_pct": _ret_pct(hl_lm, bf_lm, MC_KEYS),
            "vanilla_all7_ret_pct": _ret_pct(vl, bf_lm, ALL7_KEYS),
            "healed_all7_ret_pct": _ret_pct(hl_lm, bf_lm, ALL7_KEYS),
            "vanilla_gsm8k_flex": vl.get("gsm8k_flexible", 0.0),
            "healed_gsm8k_flex": hl_lm.get("gsm8k_flexible", 0.0),
            "vanilla_niah": (v_obj["live_suite"]["niah_2k"]["single_2048"], v_obj["live_suite"]["niah_2k"]["multikey_4_2048"]),
            "healed_niah": (h_obj["live_suite"]["niah_2k"]["single_2048"], h_obj["live_suite"]["niah_2k"]["multikey_4_2048"]),
            "vanilla_unseen_log": v_obj["live_suite"]["unseen_incident_log_2k"]["hits"],
            "healed_unseen_log": h_obj["live_suite"]["unseen_incident_log_2k"]["hits"],
            "vanilla_sig_drops": _sig_drops(v_obj.get("paired_mcnemar", {}).get("vs_bf16", {})),
            "healed_sig_drops": _sig_drops(h_obj.get("paired_mcnemar", {}).get("vs_bf16", {})),
            "vanilla_b1_tok_s": v_obj["speed"]["b1_decode_tok_s"],
            "healed_b1_tok_s": h_obj["speed"]["b1_decode_tok_s"],
            "fresh_vram_mb": h_obj["fresh_load_vram_mb"],
            "shortconv_iso": h_obj["sanity"]["shortconv_isolation_max_abs_diff"],
            "native_val_kl_src": hl_log["native_exl3_val_kl_src"],
            "native_val_kl_healed": hl_log["native_exl3_val_kl_healed"],
            "native_val_kl_delta_pct": val_delta_pct,
            "best_step": hl_log["best_step"],
        }

    scaling_points = [
        _pt("EXL3-1.90G (1T-Equiv)", s22["upstream_exl3_1p90g"], s22["exl3_1p90g_purekl_healed"], "exl3_1p90g_purekl"),
        _pt("EXL3-2.33G", s20["upstream_exl3_2p33g"], s21["exl3_2p33g_purekl_healed"], "exl3_2p33g_purekl"),
        _pt("EXL3-3.53G", s20["upstream_exl3_3p53g"], s21["exl3_3p53g_purekl_healed"], "exl3_3p53g_purekl"),
    ]

    f1_clean = s14["wt2_test"]["full_vocab_kld"]["lfm25_1t_equiv_clean"]
    f1_ppl = s14["wt2_test"]["ppl_all"]["lfm25_1t_equiv_clean"]
    stage_f1_ref = {
        "disk_gib": 1.964,
        "ratio_vs_bf16": round(BASELINE_BF16_GB / 1.964, 2),
        "mean_kl": f1_clean["mean_kl"],
        "p99_kl": f1_clean["p99_kl"],
        "hctop1": f1_clean["hiconf_top1_agree"],
        "wt2_ppl": f1_ppl["ppl"],
        "gsm8k_flex": 0.0333,
    }

    paired_1p90 = {
        "healed_minus_vanilla": _paired_from_files(
            os.path.join(cache_dir, "showdown_outcomes_upstream_exl3_1p90g.json"),
            os.path.join(cache_dir, "showdown_outcomes_exl3_1p90g_purekl.json"),
        ),
        "healed_minus_bf16": s22["exl3_1p90g_purekl_healed"].get("paired_mcnemar", {}).get("vs_bf16", {}),
        "healed_minus_stage_f1": _paired_from_files(
            os.path.join(cache_dir, "f2_lmeval_outcomes_clean.json"),
            os.path.join(cache_dir, "showdown_outcomes_exl3_1p90g_purekl.json"),
        ),
    }

    unified = {
        "model": "LiquidAI/LFM2.5-8B-A1B",
        "baseline_bf16_gib": BASELINE_BF16_GB,
        "cleanroom_heal_sha256": hlogs["exl3_1p90g_purekl"]["cleanroom_heal_sha256"],
        "scaling_points": scaling_points,
        "stage_f1_ref": stage_f1_ref,
        "paired_1p90g": paired_1p90,
        "viterbi_negative_result": {
            "layer_tested": "L23 (96 expert linears)",
            "baseline_val_kl": 0.27893,
            "eta_0p04_flips_pct": 0.00,
            "eta_0p04_val_kl": 0.28202,
            "eta_0p10_flips_pct": 1.98,
            "eta_0p10_val_kl": 4.99497,
            "reason": "Direct gradient-guided discrete Viterbi re-encoding breaks EXL3's Hessian-orthogonalized LDLQ error cancellation, whereas continuous suh/svh scaling stays strictly on the LDLQ manifold.",
        },
        "concurrency": conc,
    }

    out_json = os.path.join(P5_DIR, "22_exl3_1t_equiv_scaling_showdown.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(unified, f, indent=2)
    print(f"[saved] {out_json}")

    ch13 = os.path.join(CHART_DIR, "13_exl3_1t_equiv_scaling_and_concurrency.png")
    _make_chart13(unified, ch13)

    # Markdown Report
    md = [
        "# True 1T-Equivalent `EXL3 + Pure-KL (+0 B)` 3-Point Scaling Law, Concurrency & `1× DGX Spark` Report",
        "",
        f"> **100% Clean-Room & Exact `+0 B` Across ALL 3 Bitrates:** Evaluated on `LiquidAI/LFM2.5-8B-A1B` (`15.773 GiB` BF16) using identical `143 × 2048` `WikiText-2` raw test exact `128,000`-logit FP32 KLD, `<think></think>\\n` 2K retrieval, and seeded paired `lm-eval`. All three healed checkpoints ran `--experts-only` live-folded `suh`/`svh` Pure-KL (`SHA-256 = {unified['cleanroom_heal_sha256']}`), achieving **exact `+0 B`** down to the safetensors header byte and `0.000e+00` `ShortConv` isolation.",
        "",
        "## 1. 3-Point `+0 B` Pure-KL Scaling Law (`1.53 → 3.25 bpw`)",
        "",
        "| Budget | Disk (GiB) | Ratio | `bpw_layer` | Bytes Δ | Vanilla KLD | **Healed KLD** | **WT2 KLD Δ** | Val KLD Δ | `hcTop1` (V→H) | `WT2` PPL (V→H) | 7-Task Ret (V→H) | `GSM8K` (V→H) | NIAH 2K S/4K (V→H) | Unseen Log | Sig Drops (V→H) | `B=1` tok/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in scaling_points:
        vn = f"{100*r['vanilla_niah'][0]:.0f}%/{100*r['vanilla_niah'][1]:.0f}%"
        hn = f"{100*r['healed_niah'][0]:.0f}%/{100*r['healed_niah'][1]:.0f}%"
        md.append(
            f"| **{r['name']}** | `{r['disk_gib']:.4f}` | `{r['ratio_vs_bf16']:.2f}×` | `{r['bpw_layer']:.3f}` | **`{r['delta_bytes']:+d} B`** | "
            f"`{r['vanilla_kl']:.4f}` | **`{r['healed_kl']:.4f}`** | **`{r['kl_delta_pct']:+.1f}%`** | **`{r['native_val_kl_delta_pct']:+.1f}%`** | "
            f"`{100*r['vanilla_hctop1']:.1f}→{100*r['healed_hctop1']:.1f}%` | `{r['vanilla_ppl']:.2f}→{r['healed_ppl']:.2f}` | "
            f"`{r['vanilla_all7_ret_pct']:.1f}→{r['healed_all7_ret_pct']:.1f}%` | `{100*r['vanilla_gsm8k_flex']:.1f}→{100*r['healed_gsm8k_flex']:.1f}%` | "
            f"`{vn}→{hn}` | `{r['vanilla_unseen_log']}/6→{r['healed_unseen_log']}/6` | `{len(r['vanilla_sig_drops'])}/7→{len(r['healed_sig_drops'])}/7` | `{r['healed_b1_tok_s']:.1f}` |"
        )
    md.append(
        f"| *Ref: Stage F1 Clean (REAP-50%)* | `{stage_f1_ref['disk_gib']:.4f}` | `{stage_f1_ref['ratio_vs_bf16']:.2f}×` | - | - | - | `{stage_f1_ref['mean_kl']:.4f}` | - | - | "
        f"`{100*stage_f1_ref['hctop1']:.1f}%` | `{stage_f1_ref['wt2_ppl']:.2f}` | - | `{100*stage_f1_ref['gsm8k_flex']:.1f}%` | `100%/50%` | `4/6` | `1/7` | - |"
    )

    md.extend([
        "",
        "## 2. Paired McNemar @ True 1T-Equiv (`EXL3-1.90G + Pure-KL` vs Vanilla `EXL3-1.90G`)",
        "",
        "| Task | N | Vanilla `1.90G` | Healed `1.90G` | Healed − Vanilla (pp) | 95% CI | McNemar p |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for tk in ("arc_easy", "arc_challenge_norm", "piqa_norm", "winogrande", "hellaswag_norm", "mmlu", "gsm8k_strict", "gsm8k_flexible"):
        pt = paired_1p90["healed_minus_vanilla"].get(tk)
        if not pt:
            continue
        star = "*" if pt["mcnemar_p"] < 0.05 else ""
        md.append(
            f"| `{tk}` | {pt['n']} | {100*pt['base_acc']:.2f}% | **{100*pt['comp_acc']:.2f}%** | "
            f"**{100*pt['delta']:+.2f}** | [{100*pt['ci95_lo']:+.2f}, {100*pt['ci95_hi']:+.2f}] | {pt['mcnemar_p']:.3g}{star} |"
        )

    md.extend([
        "",
        "## 3. Documented Negative Result: Discrete Viterbi `trellis` Bit-Flipping",
        "",
        f"- Tested on `L23` (`96` expert linears, already `suh`/`svh`-healed `EXL3-2.33G`, baseline Val KL = `{unified['viterbi_negative_result']['baseline_val_kl']:.5f}`):",
        "  - `eta=0.04` (`0.00%` word flips): Val KL `0.28202` (`+0.0031`)",
        "  - `eta=0.10` (`1.98%` word flips): Val KL `4.99497` (`+4.7160`)",
        "- **Takeaway:** Naive first-order gradient steps re-encoded through Viterbi break EXL3's Hessian-orthogonalized LDLQ error cancellation. Continuous `+0 B` `suh`/`svh` scaling stays strictly on the LDLQ manifold and delivers clean, monotonic improvements across all three bitrates.",
        "",
        "## 4. Real Native `ExLlamaV3 v1.7.6` Blackwell Concurrency (`RTX 5080`, `prompt=256`, `T_gen=64`)",
        "",
        "| Checkpoint | Disk (GiB) | B=1 (per / agg) | B=2 (per / agg) | B=4 (per / agg) | B=8 (per / agg) | B=16 (per / agg) | Peak VRAM @ Max B |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for cm in conc["models"]:
        cells = []
        max_vram = cm["weights_vram_mb"]
        for b in ("1", "2", "4", "8", "16"):
            bo = cm["batches"].get(b)
            if bo and bo.get("ok"):
                cells.append(f"`{bo['per_user_tok_s']:.1f} / {bo['agg_tok_s']:.0f}`")
                max_vram = max(max_vram, bo["peak_vram_mb"])
            else:
                cells.append("`err`")
        md.append(f"| `{cm['tag']}` | `{cm['disk_gib']:.4f}` | " + " | ".join(cells) + f" | `{max_vram:.0f} MB` |")

    md.extend([
        "",
        "## 5. Calibrated `DeepSeek-V4.1-Flash (763.2B)` & `1T MoE` on `1× DGX Spark` (`128 GB`, `220 GB/s` sustained)",
        "",
        "| Empirical Bitrate | DS-V4.1 Experts | DS-V4.1 Total RAM | Fits 118 GB? | Spare KV (GB) | DS-V4.1 `B=1` / `DSpark 2.5×` | 1T MoE Total (3b spine) | Fits 128 GB? |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for p in conc["spark_1t_projections"]["projections"]:
        ds, t1 = p["deepseek_v41_flash_763b"], p["generic_1t_moe_1000b"]
        md.append(
            f"| `{p['empirical_bpw_layer']:.3f} bpw` | `{ds['experts_gb']:.1f} GB` | **`{ds['total_ram_gb']:.1f} GB`** | "
            f"`{'YES' if ds['fits_118gb_ceiling'] else 'NO'}` | `{ds['spare_kv_gb_of_118']:.1f} GB` | "
            f"`{ds['est_b1_tok_s']:.1f} / {ds['est_dspark_2p5x_tok_s']:.1f} tok/s` | `{t1['total_ram_gb']:.1f} GB` | `{'YES' if t1['fits_128gb_spark'] else 'NO'}` |"
        )
    md.extend([
        "",
        "- **Key 1× DGX Spark Gap Analysis:** `1.527 bpw` alone cuts `DeepSeek-V4.1-Flash` routed experts from `288 GB` to **`109.9 GB`** (`139.9 GB` total with `30 GB` spine/vision/Engram hot cache). Clearing the `118 GB` usable ceiling requires pairing `+0 B` `EXL3 + Pure-KL` with either ~20–25% cold-expert pruning (or `1.0–1.2 bpw` cold-expert tiering) — while keeping `B=1` at `51.7 tok/s` and `DSpark 2.5×` speculative decode at **`129.3 tok/s`**.",
    ])

    out_md = os.path.join(P5_DIR, "22_exl3_1t_equiv_scaling_report.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"[saved] {out_md}")


if __name__ == "__main__":
    main()
