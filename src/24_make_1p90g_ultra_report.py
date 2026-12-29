"""Generate EXL3-1.90G-Ultra + Pure-KL v3 (+0 B) Final Push Report, JSON, and Chart 15.

Compares the full progression on LiquidAI/LFM2.5-8B-A1B (15.773 GiB BF16):
  1. EXL3-1.90G + Pure-KL v1 (1.8892 GiB, 1.527 bpw, uniform majority)
  2. EXL3-1.90G-Pro + Pure-KL v2 (1.8881 GiB, 1.685 bpw, mixed REAP 1.5/2.0, routers)
  3. EXL3-1.90G-Ultra (Vanilla: 1.8977 GiB, 1.695 bpw, full-spine uniform end-4)
  4. EXL3-1.90G-Ultra + Pure-KL v3 (+0 B, 96 st, gauge-preserving experts-only)
  5. EXL3-2.33G + Pure-KL (+0 B, 2.3257 GiB, reference)
  6. EXL3-3.53G + Pure-KL (+0 B, 3.5327 GiB, reference)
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


def _ret_pct(lm: Dict[str, Any], bf_lm: Dict[str, Any], keys) -> float:
    vals = [float(lm[k]) / max(float(bf_lm[k]), 1e-9) for k in keys if k in lm and k in bf_lm]
    return round(100.0 * float(np.mean(vals)), 2) if vals else 0.0


def _sig_drops(paired_vs_bf16: Dict[str, Any]) -> List[str]:
    out = []
    for k in ALL7_KEYS:
        pt = paired_vs_bf16.get(k)
        if pt and pt.get("mcnemar_p", 1.0) < 0.05 and pt.get("delta", 0.0) < 0.0:
            out.append(f"{k} ({100*pt['delta']:+.2f} pp, p={pt['mcnemar_p']:.3g})")
    return out


def _sig_wins(paired_vs_bf16: Dict[str, Any]) -> List[str]:
    out = []
    for k in ALL7_KEYS:
        pt = paired_vs_bf16.get(k)
        if pt and pt.get("mcnemar_p", 1.0) < 0.05 and pt.get("delta", 0.0) > 0.0:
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


def _make_chart15(summary: Dict[str, Any], out_path: str) -> None:
    PAL = {
        "slate": "#2B3440",
        "blue": "#2563EB",
        "teal": "#0D9488",
        "green": "#059669",
        "gold": "#D97706",
        "coral": "#E05A47",
        "purple": "#7C3AED",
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

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.9), dpi=180)
    fig.patch.set_facecolor("white")
    (ax1, ax2), (ax3, ax4) = axes
    for ax in (ax1, ax2, ax3, ax4):
        _style(ax)

    rows = summary["models"]
    labels = [
        "1.90G\n+PKL v1",
        "1.90G-Pro\n+PKL v2",
        "1.90G-Ultra\nVanilla",
        "1.90G-Ultra\n+PKL v3",
        "2.33G+PKL\n(Ref)",
        "3.53G+PKL\n(Ref)",
    ]
    cols = ["#64748B", PAL["gold"], "#94A3B8", PAL["green"], PAL["blue"], PAL["purple"]]
    x = np.arange(len(rows))

    # Panel A: Exact 128k WT2 KLD & hcTop1
    kls = [r["mean_kl"] for r in rows]
    bars = ax1.bar(x, kls, width=0.60, color=cols, edgecolor="white")
    for b, r in zip(bars, rows):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.014, f"{h:.3f}\n({100*r['hc_top1']:.1f}%)",
                 ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=PAL["slate"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.7, fontweight="bold")
    ax1.set_ylabel("Exact 128k Mean KLD (nats, lower = better)", fontsize=9.2, fontweight="bold", color=PAL["slate"])
    ax1.set_title("A. Exact 128k KLD & hcTop1 Progression", fontsize=10.8, fontweight="bold", color=PAL["slate"])
    ax1.set_ylim(0, max(kls) * 1.25)

    # Panel B: 6-MC & 7-Task Capability Retention (%) vs BF16
    w = 0.36
    mc6 = [r["mc6_ret_pct"] for r in rows]
    all7 = [r["all7_ret_pct"] for r in rows]
    b1 = ax2.bar(x - w / 2, mc6, width=w, color=PAL["teal"], label="6-Task MC Avg Ret %", edgecolor="white")
    b2 = ax2.bar(x + w / 2, all7, width=w, color=PAL["slate"], label="All 7-Task Avg Ret % (incl. GSM8K)", edgecolor="white")
    ax2.axhline(100.0, color=PAL["coral"], linestyle="--", linewidth=1.4, label="BF16 Baseline (100%)")
    ax2.axhline(98.0, color=PAL["gold"], linestyle=":", linewidth=1.3, label="98% Target Line")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.35, f"{h:.1f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=PAL["slate"])
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.7, fontweight="bold")
    ax2.set_ylabel("Mean Retention vs BF16 (%)", fontsize=9.2, fontweight="bold", color=PAL["slate"])
    ax2.set_title("B. Capability Retention vs BF16 (0/7 Sig Drops on ALL Healed)", fontsize=10.8, fontweight="bold", color=PAL["slate"])
    ax2.set_ylim(85, 108)
    ax2.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Panel C: Retrieval & 0-shot GSM8K
    w4 = 0.19
    n_s = [100.0 * r["niah_2k_single"] for r in rows]
    n_4 = [100.0 * r["niah_2k_4key"] for r in rows]
    ulog = [100.0 * r["unseen_log_hits"] / 6.0 for r in rows]
    gsm = [100.0 * r["gsm8k_flex"] for r in rows]
    ax3.bar(x - 1.5 * w4, n_s, width=w4, color=PAL["blue"], label="NIAH 2K Single", edgecolor="white")
    ax3.bar(x - 0.5 * w4, n_4, width=w4, color=PAL["teal"], label="NIAH 2K 4-Key", edgecolor="white")
    ax3.bar(x + 0.5 * w4, ulog, width=w4, color=PAL["green"], label="Unseen Log 2K", edgecolor="white")
    ax3.bar(x + 1.5 * w4, gsm, width=w4, color=PAL["coral"], label="GSM8K 0-shot", edgecolor="white")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=7.7, fontweight="bold")
    ax3.set_ylabel("Accuracy (%)", fontsize=9.2, fontweight="bold", color=PAL["slate"])
    ax3.set_title("C. Retrieval (NIAH + Unseen Log) & 0-Shot Math", fontsize=10.8, fontweight="bold", color=PAL["slate"])
    ax3.set_ylim(0, 114)
    ax3.legend(loc="upper left", fontsize=7.2, ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Panel D: Native ExLlamaV3 Blackwell B=1 Speed vs 7-Task Retention (Pareto!)
    offset_map = {
        "1.90G +PKL v1": (0, 10, "center"),
        "1.90G-Pro +PKL v2": (0, -22, "center"),
        "1.90G-Ultra Vanilla": (0, -22, "center"),
        "1.90G-Ultra +PKL v3": (-10, 10, "right"),
        "2.33G+PKL (Ref)": (-10, 8, "right"),
        "3.53G+PKL (Ref)": (0, 10, "center"),
    }
    for r, lbl, c in zip(rows, labels, cols):
        lbl_flat = lbl.replace("\n", " ")
        sz = 200 if "Ultra +PKL" in lbl_flat else (150 if "Pro +PKL" in lbl_flat else 115)
        mk = "*" if "Ultra +PKL" in lbl_flat else "o"
        ax4.scatter([r["b1_tok_s"]], [r["all7_ret_pct"]], s=sz, color=c, marker=mk, edgecolor="white", linewidth=1.2, zorder=5)
        dx, dy, ha = offset_map.get(lbl_flat, (0, 10, "center"))
        ax4.annotate(f"{lbl_flat}\n({r['b1_tok_s']:.0f} tok/s, {r['all7_ret_pct']:.1f}%)",
                     xy=(r["b1_tok_s"], r["all7_ret_pct"]),
                     xytext=(dx, dy),
                     textcoords="offset points",
                     ha=ha,
                     fontsize=6.7, fontweight="bold", color=PAL["slate"])
    ax4.axhline(100.0, color=PAL["coral"], linestyle="--", linewidth=1.2, alpha=0.8)
    ax4.axhline(98.0, color=PAL["gold"], linestyle=":", linewidth=1.2, alpha=0.8)
    ax4.set_xlabel("Native ExLlamaV3 v1.7.6 B=1 Decode Speed (tok/s)", fontsize=9.2, fontweight="bold", color=PAL["slate"])
    ax4.set_ylabel("All 7-Task Mean Retention vs BF16 (%)", fontsize=9.2, fontweight="bold", color=PAL["slate"])
    ax4.set_title("D. Quality–Speed Pareto (Uniform Layers Restore Fused Kernel)", fontsize=10.8, fontweight="bold", color=PAL["slate"])
    ax4.set_xlim(25, 165)
    ax4.set_ylim(89.5, 104.5)

    fig.suptitle(
        "Pushing 1.90 GiB (8.3× Smaller) Near 100%: Uniform-Layer EXL3-1.90G-Ultra + Pure-KL v3 (+0 B)",
        fontsize=13.5, fontweight="bold", color=PAL["slate"], y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[saved] {out_path}")


def main() -> None:
    s16 = json.load(open(os.path.join(P5_DIR, "16_beat_exl3_showdown.json"), encoding="utf-8"))
    s21 = json.load(open(os.path.join(P5_DIR, "21_exl3_purekl_eval_results.json"), encoding="utf-8"))
    s22 = json.load(open(os.path.join(P5_DIR, "22_exl3_1p90g_results.json"), encoding="utf-8"))
    s23 = json.load(open(os.path.join(P5_DIR, "23_exl3_1p90g_pro_results.json"), encoding="utf-8"))
    s24 = json.load(open(os.path.join(P5_DIR, "24_exl3_1p90g_ultra_results.json"), encoding="utf-8"))
    hlogs = json.load(open(os.path.join(P5_DIR, "21_exl3_purekl_heal_logs.json"), encoding="utf-8"))
    bf_lm = s16["bf16_baseline"]["lmeval"]

    def _row(name: str, obj: Dict[str, Any]) -> Dict[str, Any]:
        wt = obj["wt2_test"]["base"]
        lm = obj["lmeval"]
        vs_bf = obj.get("paired_mcnemar", {}).get("vs_bf16", {})
        return {
            "name": name,
            "disk_bytes": int(obj["export"]["safetensors_bytes"]),
            "disk_gib": round(float(obj["export"]["safetensors_gib"]), 4),
            "ratio_vs_bf16": round(BASELINE_BF16_GB / float(obj["export"]["safetensors_gib"]), 2),
            "bpw_layer": round(float(obj["bpw_layer"]), 4),
            "bpw_head": round(float(obj["bpw_head"]), 4),
            "fresh_vram_mb": obj["fresh_load_vram_mb"],
            "shortconv_iso": obj["sanity"]["shortconv_isolation_max_abs_diff"],
            "cos_vs_bf16": obj["sanity"]["logit_cosine_vs_bf16_64tok"],
            "mean_kl": wt["mean_kl"],
            "p99_kl": wt["p99_kl"],
            "hc_top1": wt["hiconf_top1_agree"],
            "wt2_ppl": wt["ppl"],
            "wt2_ppl_ret_pct": wt["ppl_retention_pct"],
            "mc6_ret_pct": _ret_pct(lm, bf_lm, MC_KEYS),
            "all7_ret_pct": _ret_pct(lm, bf_lm, ALL7_KEYS),
            "arc_easy": lm["arc_easy"],
            "arc_challenge_norm": lm["arc_challenge_norm"],
            "piqa_norm": lm["piqa_norm"],
            "winogrande": lm["winogrande"],
            "hellaswag_norm": lm["hellaswag_norm"],
            "mmlu": lm["mmlu"],
            "gsm8k_flex": lm["gsm8k_flexible"],
            "niah_2k_single": obj["live_suite"]["niah_2k"]["single_2048"],
            "niah_2k_4key": obj["live_suite"]["niah_2k"]["multikey_4_2048"],
            "unseen_log_hits": obj["live_suite"]["unseen_incident_log_2k"]["hits"],
            "sig_drops_vs_bf16": _sig_drops(vs_bf),
            "sig_wins_vs_bf16": _sig_wins(vs_bf),
            "b1_tok_s": obj["speed"]["b1_decode_tok_s"],
        }

    models = [
        _row("EXL3-1.90G + Pure-KL v1 (+0 B)", s22["exl3_1p90g_purekl_healed"]),
        _row("EXL3-1.90G-Pro + Pure-KL v2 (+0 B)", s23["exl3_1p90g_pro_purekl_healed"]),
        _row("EXL3-1.90G-Ultra (Vanilla)", s24["upstream_exl3_1p90g_ultra"]),
        _row("EXL3-1.90G-Ultra + Pure-KL v3 (+0 B)", s24["exl3_1p90g_ultra_purekl_healed"]),
        _row("EXL3-2.33G + Pure-KL (+0 B, Ref)", s21["exl3_2p33g_purekl_healed"]),
        _row("EXL3-3.53G + Pure-KL (+0 B, Ref)", s21["exl3_3p53g_purekl_healed"]),
    ]

    cache_dir = os.path.join(PROJ_DIR, "cache")
    paired = {
        "ultra_healed_minus_pro_healed": _paired_from_files(
            os.path.join(cache_dir, "showdown_outcomes_exl3_1p90g_pro_purekl.json"),
            os.path.join(cache_dir, "showdown_outcomes_exl3_1p90g_ultra_purekl.json"),
        ),
        "ultra_healed_minus_old_healed": _paired_from_files(
            os.path.join(cache_dir, "showdown_outcomes_exl3_1p90g_purekl.json"),
            os.path.join(cache_dir, "showdown_outcomes_exl3_1p90g_ultra_purekl.json"),
        ),
        "ultra_healed_minus_ultra_vanilla": _paired_from_files(
            os.path.join(cache_dir, "showdown_outcomes_upstream_exl3_1p90g_ultra.json"),
            os.path.join(cache_dir, "showdown_outcomes_exl3_1p90g_ultra_purekl.json"),
        ),
    }

    hlog = hlogs["exl3_1p90g_ultra_purekl_v3"]
    summary = {
        "cleanroom_heal_sha256": hlog["cleanroom_heal_sha256"],
        "byte_equality_check": {
            "src_bytes": hlog["export_stats"]["src_bytes"],
            "out_bytes": hlog["export_stats"]["out_bytes"],
            "delta_bytes": hlog["export_stats"]["delta_bytes"],
            "modified_tensors": hlog["export_stats"]["modified_tensors"],
            "untouched_bitwise_equal": hlog["export_stats"]["untouched_bitwise_equal"],
        },
        "native_val_kl_check": {
            "src_kl": hlog["native_exl3_val_kl_src"],
            "healed_kl": hlog["native_exl3_val_kl_healed"],
            "delta": hlog["native_exl3_val_kl_delta"],
            "native_vs_hf_abs_diff": hlog["native_vs_hf_abs_diff"],
            "best_step": hlog["best_step"],
        },
        "yaqa_probe_ablation": {
            "disk_bytes": 2036354618,
            "disk_gib": 1.8965,
            "bpw_layer": 1.7261,
            "bpw_head": 4.0079,
            "vanilla_native_val_kl": 0.46858,
            "b1_decode_tok_s": 134.98,
            "finding": "Uniform-per-layer MoE bitrates restore 3-4x fused Blackwell speed (134.98 tok/s vs 34-46 tok/s on mixed-bpw Pro), while -hb 4 and conv.in@2.5 slightly hurt vanilla Val KL (+0.021 vs Pro).",
        },
        "models": models,
        "paired_mcnemar": paired,
    }

    out_json = os.path.join(P5_DIR, "24_exl3_1p90g_ultra_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[saved] {out_json}")

    ch15 = os.path.join(CHART_DIR, "15_exl3_1p90g_ultra_near100.png")
    _make_chart15(summary, ch15)

    md = [
        "# Pushing `1.90 GiB` (`8.3×` Smaller) Near `100%`: `EXL3-1.90G-Ultra + Pure-KL v3 (+0 B)`",
        "",
        f"> **100% Clean-Room, Exact `+0 B`, Fused Uniform-Layer Blackwell Speed:** Combines full-precision spine (`-eb 4 -hb 5`, all `36` `ShortConv@3`, `attn@4`, `dense@3`, `--out_scales auto`), `-mae 0.01` per-expert routing-weighted Hessians, **4 full uniform end-layer MoE layers (`L02, L03, L22, L23 @ 2.0 bpw`, `128` experts; remaining 18 layers `@ 1.5 bpw`)**, and gauge-preserving 96-step (`1.5`-epoch, best step `{hlog['best_step']}`, `SHA-256 = {summary['cleanroom_heal_sha256']}`) `+0 B` `--experts-only` Pure-KL v3.",
        "",
        "## 1. Complete `1.90 GiB` Progression vs Higher-Bitrate References (`LiquidAI/LFM2.5-8B-A1B`, `15.773 GiB` BF16)",
        "",
        "| Model | Disk (GiB) | `bpw_layer` | Exact KLD | P99 KLD | `hcTop1` | `WT2` PPL (Ret %) | **6-MC Ret %** | **7-Task Ret %** | `GSM8K` | NIAH 2K S/4K | Unseen Log | Sig Drops | `B=1` tok/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in models:
        md.append(
            f"| **{r['name']}** | `{r['disk_gib']:.4f}` | `{r['bpw_layer']:.3f}` | **`{r['mean_kl']:.4f}`** | `{r['p99_kl']:.3f}` | `{100*r['hc_top1']:.2f}%` | "
            f"`{r['wt2_ppl']:.2f} ({r['wt2_ppl_ret_pct']:.1f}%)` | **`{r['mc6_ret_pct']:.2f}%`** | **`{r['all7_ret_pct']:.2f}%`** | "
            f"`{100*r['gsm8k_flex']:.1f}%` | `{100*r['niah_2k_single']:.0f}% / {100*r['niah_2k_4key']:.0f}%` | **`{r['unseen_log_hits']}/6`** | "
            f"`{len(r['sig_drops_vs_bf16'])}/7` | **`{r['b1_tok_s']:.1f}`** |"
        )

    md.extend([
        "",
        "## 2. Clean Ablation: YAQA Fisher `hout_diag` & Uniform-Layer Speed Recovery",
        "",
        "| Probe | Disk (GiB) | `bpw_layer` / `head` | `ShortConv` | Vanilla Val KL | `B=1` tok/s | Finding |",
        "|---|---:|---:|---:|---:|---:|---|",
        "| `1.90G-Pro` (REAP mixed 1.5/2.0) | `1.8881` | `1.685 / 5.01` | `3.0 bpw` | **`0.44802`** | `34–46` | Best vanilla KL; mixed-bpw breaks fused kernel |",
        "| `1.90G-Ultra` Probe A (YAQA + uniform `L2,3,4,6,7,8`) | `1.8965` | `1.726 / 4.01` | `in 2.5 / out 3` | `0.46858` | **`134.98`** | **3–4× speed restored!** `-hb 4` + `conv.in@2.5` hurt KL |",
        f"| `1.90G-Ultra` Final (auto + uniform `L2,3,22,23`) | `1.8977` | `1.695 / 5.01` | `3.0 bpw` | `0.46122` | **`{models[2]['b1_tok_s']:.2f}`** | Restores fused speed + full spine fidelity |",
        "",
        "## 3. Exact `+0 B` & Native Reload Parity Checks (`EXL3-1.90G-Ultra + Pure-KL v3`)",
        "",
        f"- **Safetensors size:** `{hlog['export_stats']['src_bytes']:,} B` → `{hlog['export_stats']['out_bytes']:,} B` (**`delta = {hlog['export_stats']['delta_bytes']:+d} B`**, `modified = {hlog['export_stats']['modified_tensors']}`, `untouched bitwise equal = {hlog['export_stats']['untouched_bitwise_equal']}`).",
        f"- **Native `ExLlamaV3` Val KL:** `{hlog['native_exl3_val_kl_src']:.5f}` → **`{hlog['native_exl3_val_kl_healed']:.5f}`** (`delta = {hlog['native_exl3_val_kl_delta']:+.5f}`, **`|native_healed - hf_best| = {hlog['native_vs_hf_abs_diff']:.5f}`**).",
        f"- **ShortConv stateless isolation:** `{models[3]['shortconv_iso']:.3e}`.",
        f"- **Significant wins vs BF16 (`p < 0.05`):** `{models[3]['sig_wins_vs_bf16']}` | **Significant drops vs BF16:** `{models[3]['sig_drops_vs_bf16']}`.",
    ])

    out_md = os.path.join(P5_DIR, "24_exl3_1p90g_ultra_report.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"[saved] {out_md}")


if __name__ == "__main__":
    main()
