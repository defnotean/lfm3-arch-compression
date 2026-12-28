"""Generate Unified EXL3 + Pure-KL (+0 B) Healed Showdown JSON, Markdown Report, and Chart 12.

Compares LiquidAI/LFM2.5-8B-A1B across BOTH equal-GB budgets:
  - Budget A (~2.33 GiB, 6.76x): Control, Chal-v3, Vanilla Upstream EXL3-2.33G, EXL3-2.33G + Pure-KL (+0 B)
  - Budget B (~3.53 GiB, 4.47x): Clean-Room ZD (0 st / +32 st), Vanilla Upstream EXL3-3.53G, EXL3-3.53G + Pure-KL (+0 B)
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


def _make_chart12(unified: Dict[str, Any], out_path: str) -> None:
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

    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.8), dpi=180)
    fig.patch.set_facecolor("white")
    (ax1, ax2), (ax3, ax4) = axes
    for ax in (ax1, ax2, ax3, ax4):
        _style(ax)

    rows = unified["models"]
    by_name = {r["name"]: r for r in rows}

    # Panel A: Exact 128k FP32 KLD Pareto Frontier showing exact +0 B vertical arrows
    style_a = {
        "Control (Ours, 0 st)": (PAL["gray"], "o", 80),
        "Chal-v3 (Ours, +64 st)": (PAL["coral"], "D", 90),
        "Vanilla EXL3-2.33G": (PAL["blue"], "^", 110),
        "EXL3-2.33G + Pure-KL (+0 B)": (PAL["green"], "*", 180),
        "Clean-Room ZD (Ours, 0 st)": (PAL["gold"], "o", 85),
        "Clean-Room ZD (Ours, +32 st)": (PAL["teal"], "D", 95),
        "Vanilla EXL3-3.53G": (PAL["purple"], "^", 115),
        "EXL3-3.53G + Pure-KL (+0 B)": (PAL["green"], "*", 180),
    }
    label_offsets_a = {
        "Control (Ours, 0 st)": (2.33, 0.90),
        "Chal-v3 (Ours, +64 st)": (2.33, 0.695),
        "Vanilla EXL3-2.33G": (2.63, 0.455),
        "EXL3-2.33G + Pure-KL (+0 B)": (2.62, max(0.06, by_name["EXL3-2.33G + Pure-KL (+0 B)"]["mean_kl"] - 0.055)),
        "Clean-Room ZD (Ours, 0 st)": (3.53, 0.365),
        "Clean-Room ZD (Ours, +32 st)": (3.18, 0.245),
        "Vanilla EXL3-3.53G": (3.20, 0.160),
        "EXL3-3.53G + Pure-KL (+0 B)": (3.20, 0.068),
    }
    for r in rows:
        if r["name"] == "BF16 Baseline":
            continue
        c, m, s = style_a.get(r["name"], (PAL["gray"], "o", 85))
        ax1.scatter(r["disk_gib"], r["mean_kl"], color=c, marker=m, s=s, edgecolor="white", linewidth=0.9, zorder=5)
        tx, ty = label_offsets_a.get(r["name"], (r["disk_gib"], r["mean_kl"] + 0.06))
        ax1.annotate(
            f"{r['short']}\n{r['mean_kl']:.4f}",
            xy=(r["disk_gib"], r["mean_kl"]),
            xytext=(tx, ty),
            ha="center", va="center", fontsize=7.2, fontweight="bold", color=c,
            arrowprops=dict(arrowstyle="-", color=c, lw=0.8, alpha=0.65, shrinkA=2, shrinkB=5),
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=c, lw=0.5, alpha=0.94),
            zorder=6,
        )
    # Draw vertical +0 B arrows between vanilla EXL3 and healed EXL3
    for base_n, heal_n in [
        ("Vanilla EXL3-2.33G", "EXL3-2.33G + Pure-KL (+0 B)"),
        ("Vanilla EXL3-3.53G", "EXL3-3.53G + Pure-KL (+0 B)"),
    ]:
        rb, rh = by_name[base_n], by_name[heal_n]
        ax1.annotate(
            "",
            xy=(rh["disk_gib"], rh["mean_kl"]),
            xytext=(rb["disk_gib"], rb["mean_kl"]),
            arrowprops=dict(arrowstyle="->", color=PAL["green"], lw=2.2, shrinkA=6, shrinkB=8),
            zorder=4,
        )
    ax1.set_title("A. Exact 128k FP32 KLD vs Disk GiB (+0 B Vertical Drop)", fontsize=11, fontweight="bold", color=PAL["slate"])
    ax1.set_xlabel("On-Disk .safetensors Size (GiB)", fontsize=9.5, fontweight="bold", color=PAL["slate"])
    ax1.set_ylabel("Exact Full-Vocab Mean KLD (nats)", fontsize=9.5, fontweight="bold", color=PAL["slate"])
    ax1.set_xlim(2.08, 3.82)
    ax1.set_ylim(0.0, 0.99)

    # Panel B: Clean-Room Held-Out Generic Val KL Healing Curves
    hl = unified["heal_logs"]
    mbs_lbl, acc_lbl = 4, 4
    for tag, prefix, col, ls in [
        ("exl3_2p33g_purekl", "EXL3-2.33G", PAL["blue"], "-"),
        ("exl3_3p53g_purekl", "EXL3-3.53G", PAL["purple"], "-"),
    ]:
        if tag not in hl:
            continue
        cfg_t = hl[tag]["config"]
        mbs_lbl = cfg_t.get("mbs", mbs_lbl)
        acc_lbl = cfg_t.get("acc", acc_lbl)
        lbl = f"{prefix} (lr={cfg_t['lr']:.0e}, {cfg_t['steps']} st)"
        vc = hl[tag]["val_curve"]
        xs = [p["step"] for p in vc]
        ys = [p["val_kl"] for p in vc]
        ax2.plot(xs, ys, marker="o", linewidth=2.2, markersize=6.5, color=col, linestyle=ls, label=f"{lbl}  (best={hl[tag]['hf_best_val_kl']:.4f} @ st {hl[tag]['best_step']})")
        bs = hl[tag]["best_step"]
        bk = hl[tag]["hf_best_val_kl"]
        ax2.scatter([bs], [bk], s=140, marker="*", color=PAL["green"], edgecolor="white", linewidth=0.7, zorder=6)
        ax2.annotate(
            f"{bk:.4f}\n(Δ={bk - hl[tag]['hf_val_kl_0']:+.4f})",
            xy=(bs, bk), xytext=(bs - (0 if "2p33g" in tag else 1.5), bk + (0.025 if "2p33g" in tag else 0.028)),
            ha="center", va="center", fontsize=7.5, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=col, lw=0.5, alpha=0.92),
        )
    ax2.set_ylim(0.08, 0.39)
    ax2.set_xlim(-1, 34)
    ax2.set_title("B. Clean-Room Held-Out Generic Val KL Curves (Zero WT2/GSM8K)", fontsize=11, fontweight="bold", color=PAL["slate"])
    ax2.set_xlabel(f"Pure-KL Optimization Step (mbs={mbs_lbl}, acc={acc_lbl}, unique seqs)", fontsize=9.5, fontweight="bold", color=PAL["slate"])
    ax2.set_ylabel("Generic Val Top-64+Tail KL (nats)", fontsize=9.5, fontweight="bold", color=PAL["slate"])
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Panel C: Paired McNemar Delta (Healed EXL3 - Vanilla EXL3) in pp
    tasks_show = ["arc_easy", "arc_challenge_norm", "piqa_norm", "winogrande", "hellaswag_norm", "mmlu", "gsm8k_flexible"]
    t_labels = ["ARC-E", "ARC-C", "PIQA", "WinoG", "HellaS", "MMLU", "GSM8K"]
    xt = np.arange(len(tasks_show))
    pa = unified["paired_comparisons"].get("exl3_2p33g_healed_minus_vanilla", {})
    pb = unified["paired_comparisons"].get("exl3_3p53g_healed_minus_vanilla", {})
    da = [100 * pa[k]["delta"] if k in pa else 0.0 for k in tasks_show]
    db = [100 * pb[k]["delta"] if k in pb else 0.0 for k in tasks_show]
    bw = 0.36
    b1 = ax3.bar(xt - bw / 2, da, width=bw, color=PAL["blue"], label="EXL3-2.33G+PKL − Vanilla", edgecolor="white")
    b2 = ax3.bar(xt + bw / 2, db, width=bw, color=PAL["purple"], label="EXL3-3.53G+PKL − Vanilla", edgecolor="white")
    ax3.axhline(0.0, color=PAL["slate"], linewidth=1.0)
    for bar, k, pmap in [(bb, tk, pa) for bb, tk in zip(b1, tasks_show)] + [(bb, tk, pb) for bb, tk in zip(b2, tasks_show)]:
        pt = pmap.get(k)
        if pt and pt.get("mcnemar_p", 1.0) < 0.05:
            h = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, h + (0.6 if h >= 0 else -1.2), "*", ha="center", fontsize=11, fontweight="bold", color=PAL["slate"])
    ax3.set_xticks(xt)
    ax3.set_xticklabels(t_labels, fontsize=8.4)
    ax3.set_ylabel("Accuracy Delta: Healed − Vanilla EXL3 (pp)", fontsize=9.2, fontweight="bold", color=PAL["slate"])
    ax3.set_title("C. Paired McNemar: EXL3 + Pure-KL (+0 B) vs Vanilla EXL3 (* p<0.05)", fontsize=11, fontweight="bold", color=PAL["slate"])
    ax3.set_ylim(-6.0, 7.8)
    ax3.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Panel D: Native RTX 5080 Blackwell Decode Speed & VRAM Invariance
    spd_names = [
        "Vanilla EXL3-2.33G",
        "EXL3-2.33G + Pure-KL (+0 B)",
        "Vanilla EXL3-3.53G",
        "EXL3-3.53G + Pure-KL (+0 B)",
    ]
    spd_rows = [by_name[n] for n in spd_names if n in by_name and by_name[n].get("b1_tok_s") is not None]
    cols_d = [PAL["blue"], PAL["green"], PAL["purple"], PAL["green"]]
    xs = np.arange(len(spd_rows))
    bars_d = ax4.bar(xs, [r["b1_tok_s"] for r in spd_rows], width=0.55, color=cols_d[: len(spd_rows)], edgecolor="white")
    for b, r in zip(bars_d, spd_rows):
        ax4.text(
            b.get_x() + b.get_width() / 2, b.get_height() + 2.2,
            f"{r['b1_tok_s']:.1f} tok/s\n{r['vram_mb']:.0f} MB VRAM\n{r['disk_gib']:.4f} GiB",
            ha="center", va="bottom", fontsize=7.4, color=PAL["slate"], fontweight="bold",
        )
    ax4.set_xticks(xs)
    ax4.set_xticklabels([r["short"] for r in spd_rows], fontsize=8.0, rotation=10, ha="right")
    ax4.set_ylabel("Native ExLlamaV3 B=1 Decode (tok/s)", fontsize=9.2, fontweight="bold", color=PAL["slate"])
    ax4.set_title("D. Zero Speed / VRAM / Byte Overhead (Native ExLlamaV3 v1.7.6)", fontsize=11, fontweight="bold", color=PAL["slate"])
    ax4.set_ylim(0, max(r["b1_tok_s"] for r in spd_rows) * 1.30)

    fig.suptitle(
        "Clean-Room +0 B Pure-KL (suh/svh) Healing on Real Upstream ExLlamaV3 v1.7.6 — LiquidAI/LFM2.5-8B-A1B",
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
    hlogs = json.load(open(os.path.join(P5_DIR, "21_exl3_purekl_heal_logs.json"), encoding="utf-8"))
    s21 = json.load(open(os.path.join(P5_DIR, "21_exl3_purekl_eval_results.json"), encoding="utf-8"))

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
            "sig_drops_vs_bf16": _sig_drops(pbf),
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
        _pack_row("Vanilla EXL3-2.33G", "EXL3-2.33G", "2.33G", s20["upstream_exl3_2p33g"], is_exl3=True),
        _pack_row("EXL3-2.33G + Pure-KL (+0 B)", "EXL3-2.33G+PKL", "2.33G", s21["exl3_2p33g_purekl_healed"], is_exl3=True),
        _pack_row("Clean-Room ZD (Ours, 0 st)", "ZD (0st)", "3.53G", s19["zerodrop_zeroshot"], is_exl3=False),
        _pack_row("Clean-Room ZD (Ours, +32 st)", "ZD (+32st)", "3.53G", s19["zerodrop_healed"], is_exl3=False),
        _pack_row("Vanilla EXL3-3.53G", "EXL3-3.53G", "3.53G", s20["upstream_exl3_3p53g"], is_exl3=True),
        _pack_row("EXL3-3.53G + Pure-KL (+0 B)", "EXL3-3.53G+PKL", "3.53G", s21["exl3_3p53g_purekl_healed"], is_exl3=True),
    ]

    paired = {
        "exl3_2p33g_healed_minus_vanilla": _paired_from_files(
            os.path.join(cache_dir, "showdown_outcomes_upstream_exl3_2p33g.json"),
            os.path.join(cache_dir, "showdown_outcomes_exl3_2p33g_purekl.json"),
        ),
        "exl3_3p53g_healed_minus_vanilla": _paired_from_files(
            os.path.join(cache_dir, "showdown_outcomes_upstream_exl3_3p53g.json"),
            os.path.join(cache_dir, "showdown_outcomes_exl3_3p53g_purekl.json"),
        ),
        "exl3_2p33g_healed_minus_chal_v3": _paired_from_files(
            os.path.join(cache_dir, "showdown_outcomes_v3_purekl32.json"),
            os.path.join(cache_dir, "showdown_outcomes_exl3_2p33g_purekl.json"),
        ),
        "exl3_3p53g_healed_minus_zd_healed": _paired_from_files(
            os.path.join(cache_dir, "showdown_outcomes_cleanroom_zerodrop_healed.json"),
            os.path.join(cache_dir, "showdown_outcomes_exl3_3p53g_purekl.json"),
        ),
    }

    byte_checks = {
        "2p33g": {
            "vanilla_bytes": s20["upstream_exl3_2p33g"]["export"]["safetensors_bytes"],
            "healed_bytes": s21["exl3_2p33g_purekl_healed"]["export"]["safetensors_bytes"],
            "delta_bytes": s21["exl3_2p33g_purekl_healed"]["export"]["safetensors_bytes"] - s20["upstream_exl3_2p33g"]["export"]["safetensors_bytes"],
        },
        "3p53g": {
            "vanilla_bytes": s20["upstream_exl3_3p53g"]["export"]["safetensors_bytes"],
            "healed_bytes": s21["exl3_3p53g_purekl_healed"]["export"]["safetensors_bytes"],
            "delta_bytes": s21["exl3_3p53g_purekl_healed"]["export"]["safetensors_bytes"] - s20["upstream_exl3_3p53g"]["export"]["safetensors_bytes"],
        },
    }

    unified = {
        "model": "LiquidAI/LFM2.5-8B-A1B",
        "baseline_bf16_gib": BASELINE_BF16_GB,
        "upstream_exl3_version": "v1.7.6+cu128.torch2.11.0",
        "cleanroom_heal_sha256": hlogs["exl3_2p33g_purekl"]["cleanroom_heal_sha256"],
        "byte_equality_checks": byte_checks,
        "healed_sanity": {
            "2p33g": s21["exl3_2p33g_purekl_healed"]["sanity"],
            "3p53g": s21["exl3_3p53g_purekl_healed"]["sanity"],
        },
        "heal_logs": hlogs,
        "models": models,
        "paired_comparisons": paired,
    }

    out_json = os.path.join(P5_DIR, "21_exl3_purekl_healed_showdown.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(unified, f, indent=2)
    print(f"[saved] {out_json}")

    chart_path = os.path.join(CHART_DIR, "12_exl3_plus_purekl_zero_byte_win.png")
    _make_chart12(unified, chart_path)

    # Write Markdown Report
    cfg_sample = hlogs["exl3_2p33g_purekl"]["config"]
    exp_only = bool(cfg_sample.get("experts_only", False))
    n_wrap = int(cfg_sample.get("wrapped_linears", 2112 if exp_only else 2178))
    scope_desc = (
        f"the `{n_wrap:,}` routed MoE expert `LinearEXL3` modules (high-precision spine `conv`/`self_attn`/`dense_ffn`, `lm_head`, `embed_tokens`, `trellis`, `mul1`, `RMSNorm`s, and MoE routers strictly **FROZEN**)"
        if exp_only
        else f"the `{n_wrap:,}` transformer `LinearEXL3` modules (`lm_head`, `embed_tokens`, `trellis`, `mul1`, `RMSNorm`s, `ShortConv` kernels, and MoE routers strictly **FROZEN**)"
    )
    md = [
        "# `+0 B` Pure-KL Hadamard-Channel (`suh`/`svh`) Healing on Real Upstream `EXL3 v1.7.6`",
        "",
        f"> **100% Clean-Room & Exact `+0 B` Proof:** Trained ONLY FP32 multiplicative scales folded algebraically into the existing `float16` `suh`/`svh` vectors of {scope_desc}. Pure-KL (`ce=0.0`) on audited `cache/lfm25_generic_heal_1024.pt` (`SHA-256 = {unified['cleanroom_heal_sha256']}`, `0` WT2/GSM8K/passkey overlaps). Checkpoint selection used **only** held-out generic `cache/lfm25_generic_teacher_eval.pt`. Reloaded and benchmarked with **unmodified native upstream `ExLlamaV3 v1.7.6`**.",
        "",
        "## 1. Exact Byte-Equality & Native Compatibility Verification",
        "",
        "| Budget | Vanilla `model.safetensors` | Healed `model.safetensors` | Disk Delta | Best Step | Generic Val KL (HF) | Generic Val KL (Native EXL3) | `ShortConv` Iso | VRAM Δ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lbl, bk, hkey, ekey, vkey in [
        ("`2.33 GiB`", "2p33g", "exl3_2p33g_purekl", "exl3_2p33g_purekl_healed", "upstream_exl3_2p33g"),
        ("`3.53 GiB`", "3p53g", "exl3_3p53g_purekl", "exl3_3p53g_purekl_healed", "upstream_exl3_3p53g"),
    ]:
        hl = hlogs[hkey]
        ev_h = s21[ekey]
        ev_v = s20[vkey]
        bc = byte_checks[bk]
        v_delta = ev_h["fresh_load_vram_mb"] - ev_v["fresh_load_vram_mb"]
        md.append(
            f"| {lbl} | `{bc['vanilla_bytes']:,} B` | `{bc['healed_bytes']:,} B` | **`{bc['delta_bytes']:+d} B`** | "
            f"`{hl['best_step']}` | `{hl['hf_val_kl_0']:.4f} → {hl['hf_best_val_kl']:.4f}` (`{hl['hf_val_kl_delta']:+.4f}`) | "
            f"`{hl['native_exl3_val_kl_src']:.4f} → {hl['native_exl3_val_kl_healed']:.4f}` (`{hl['native_exl3_val_kl_delta']:+.4f}`) | "
            f"`{ev_h['sanity']['shortconv_isolation_max_abs_diff']:.2e}` | `{v_delta:+.1f} MB` |"
        )

    md.extend([
        "",
        "## 2. Full Equal-GB Before/After Scorecard (`LiquidAI/LFM2.5-8B-A1B`)",
        "",
        "| Model | Budget | Disk (GiB) | Ratio | Exact KLD | P99 KLD | `hcTop1` | `WT2` PPL (Ret %) | 6-MC Ret % | `GSM8K` flex | 7-Task Ret % | NIAH 1K/4K | Unseen Log | Sig Drops | VRAM (MB) | B=1 tok/s |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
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

    _add_paired_table("3. Paired McNemar @ `2.33 GiB`: `EXL3-2.33G + Pure-KL` vs Vanilla `EXL3-2.33G`", paired["exl3_2p33g_healed_minus_vanilla"], "Vanilla", "Healed")
    _add_paired_table("4. Paired McNemar @ `3.53 GiB`: `EXL3-3.53G + Pure-KL` vs Vanilla `EXL3-3.53G`", paired["exl3_3p53g_healed_minus_vanilla"], "Vanilla", "Healed")

    md.extend([
        "",
        "## 5. Exact Summary Deltas vs Vanilla Upstream `EXL3`",
        "",
    ])
    for lbl, vn, hn in [
        ("`2.33 GiB`", "Vanilla EXL3-2.33G", "EXL3-2.33G + Pure-KL (+0 B)"),
        ("`3.53 GiB`", "Vanilla EXL3-3.53G", "EXL3-3.53G + Pure-KL (+0 B)"),
    ]:
        rv, rh = next(r for r in models if r["name"] == vn), next(r for r in models if r["name"] == hn)
        kl_pct = 100.0 * (rh["mean_kl"] - rv["mean_kl"]) / max(rv["mean_kl"], 1e-9)
        p99_pct = 100.0 * (rh["p99_kl"] - rv["p99_kl"]) / max(rv["p99_kl"], 1e-9)
        hc_pp = 100.0 * (rh["hc_top1"] - rv["hc_top1"])
        md.append(
            f"- **{lbl} (`+0 B`):** Exact KLD `{rv['mean_kl']:.4f} → {rh['mean_kl']:.4f}` (**`{kl_pct:+.1f}%`**), "
            f"P99 KLD `{rv['p99_kl']:.3f} → {rh['p99_kl']:.3f}` (**`{p99_pct:+.1f}%`**), "
            f"`hcTop1` `{100*rv['hc_top1']:.2f}% → {100*rh['hc_top1']:.2f}%` (`{hc_pp:+.2f} pp`), "
            f"`WT2` PPL `{rv['wt2_ppl']:.2f} → {rh['wt2_ppl']:.2f}`, "
            f"`B=1` speed `{rv['b1_tok_s']:.2f} → {rh['b1_tok_s']:.2f} tok/s`, "
            f"sig drops vs BF16: `{len(rv['sig_drops_vs_bf16'])}/7 → {len(rh['sig_drops_vs_bf16'])}/7`."
        )

    out_md = os.path.join(P5_DIR, "21_exl3_purekl_healed_report.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"[saved] {out_md}")


if __name__ == "__main__":
    main()
