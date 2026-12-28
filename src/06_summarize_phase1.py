import argparse
import os
from typing import Any, Dict, List

import numpy as np

from common import load_json


def fmt_pct(x):
    return "N/A" if x is None else f"{100.0 * x:.2f}%"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="/content/runs/phase1")
    parser.add_argument("--out", default="/content/runs/phase1/phase1_mri_report.md")
    args = parser.parse_args()

    s1 = load_json(os.path.join(args.run_dir, "01_spectrum_and_basis.json"))
    s2 = load_json(os.path.join(args.run_dir, "02_layers_and_gates.json"))
    s3 = load_json(os.path.join(args.run_dir, "03_channels_and_mlp.json"))
    s4 = load_json(os.path.join(args.run_dir, "04_baseline_capabilities.json"))
    s5 = load_json(os.path.join(args.run_dir, "05_baseline_speed.json"))

    env = s1["env"]
    pinfo = env["params"]
    lines: List[str] = []
    lines.append("# Phase 1 Diagnostic MRI Report — `LiquidAI/LFM3-1.7B`")
    lines.append("")
    lines.append(f"- **GPU:** `{env['gpu'].get('name')}` ({env['gpu'].get('vram_gb')} GB VRAM, CUDA `{env['gpu'].get('cuda_version')}`)")
    lines.append(f"- **Stack:** PyTorch `{env['torch']}`, Transformers `{env['transformers']}`, Triton `{env['triton']}`")
    lines.append(f"- **Total Unique Parameters:** `{pinfo['total_unique']:,}` (tied embeddings: `{pinfo['tied_embeddings']}`)")
    lines.append(f"- **Calibration Corpus:** `{s1['corpus_meta']['cal_seqs']}x{s1['corpus_meta']['seq_len']}` tokens stratified across prose/math/code/chat")
    lines.append("")

    # 1. Param & DFloat11 Breakdown
    lines.append("## 1. Parameter & Lossless DFloat11 Exponent-Entropy Breakdown")
    lines.append("")
    lines.append("| Component | Exact Params | % of Total |")
    lines.append("|---|---:|---:|")
    for k, v in pinfo["counts"].items():
        if v > 0:
            lines.append(f"| `{k}` | `{v:,}` | {pinfo['percentages'][k]:.3f}% |")
    lines.append("")
    df = s1["dfloat11_entropy"]["overall"]
    lines.append(f"**DFloat11 Exact Bit-Level Lossless Bound (BF16):** exponent entropy = **`{df['exponent_entropy_bits']}` bits** → **`{df['df11_avg_bits_per_param']}` bits/param** (**`{df['df11_lossless_reduction_pct']}%` bit-exact VRAM reduction**, zero architectural change).")
    lines.append("")
    lines.append("| Group | Params | Exp Entropy (bits) | DF11 bits/param | Lossless Cut |")
    lines.append("|---|---:|---:|---:|---:|")
    for g, st in s1["dfloat11_entropy"]["by_group"].items():
        lines.append(f"| `{g}` | `{st['params']:,}` | {st['exponent_entropy_bits']} | {st['df11_avg_bits_per_param']} | {st['df11_lossless_reduction_pct']}% |")
    lines.append("")

    # 2. Whitened SVD Spectrum vs k_breakeven
    lines.append("## 2. Activation-Whitened Single-Matrix SVD Spectrum vs `k_breakeven` (H1, H3)")
    lines.append("")
    lines.append("| Matrix Role | Shape | `k_breakeven` | Avg `erank` | `r95` | `r99` | `r99.9` | Headroom `r99` | Headroom `r99.9` | Raw `r99` |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for role, st in s1["summary_by_role"].items():
        lines.append(
            f"| `{role}` | `{st['shape']}` | {st['k_breakeven']} | {st['avg_erank']} | {st['avg_r95']} | "
            f"{st['avg_r99']} | {st['avg_r999']} | {st['avg_headroom_r99']:+.3f} | {st['avg_headroom_r999']:+.3f} | {st['avg_raw_r99']} |"
        )
    lines.append("")

    # 3. Cross-Layer Basis Sharing & Recursive Residual (H6)
    lines.append("## 3. Cross-Layer Shared-Basis & Recursive Residual MRI (H6 — 1T MoE Transfer)")
    lines.append("")
    lines.append("| Group | #Layers | Shape | Adj CosSim | Adj RelDiff | Basis `g=2` ratio@99% | Best `g` ratio@95% | Best `g` ratio@99% |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|")
    for gname, st in s1["cross_layer_basis_sharing"].items():
        bs = st["basis_sharing"]
        g2_r99 = bs.get("g=2", {}).get("param_ratio_r99")
        best95_k = min(bs.keys(), key=lambda k: bs[k]["param_ratio_r95"])
        best99_k = min(bs.keys(), key=lambda k: bs[k]["param_ratio_r99"])
        lines.append(
            f"| `{gname}` | {st['num_layers']} | `{st['shape']}` | {st['avg_adj_cos_sim']:.4f} | {st['avg_adj_rel_diff']:.3f} | "
            f"{g2_r99 if g2_r99 is not None else 'N/A'} | {best95_k}: {bs[best95_k]['param_ratio_r95']} | {best99_k}: {bs[best99_k]['param_ratio_r99']} |"
        )
    lines.append("")

    # 4. 24-Layer Redundancy Map (BI, CKA, LOLO-KL)
    lines.append("## 4. 24-Layer Redundancy Map (BI, CKA, Exact LOLO-KL)")
    lines.append("")
    lolo_map = {(x["layer"], x["variant"]): x for x in s2["lolo_kl"]}
    lines.append("| Layer | Type | BI | RelΔ | Adj CKA | KL (full) | KL (op) | KL (mlp) | hcTop1 (full) | hcTop1 (op) | hcTop1 (mlp) |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for i, lt in enumerate(s2["layer_types"]):
        fb = lolo_map[(i, "full_block")]
        op = lolo_map[(i, "operator_only")]
        ml = lolo_map[(i, "mlp_only")]
        lines.append(
            f"| {i:02d} | `{lt[:4]}` | {s2['block_influence'][i]:.4f} | {s2['rel_delta_norm'][i]:.3f} | {s2['adjacent_cka'][i]:.4f} | "
            f"{fb['mean_kl']:.4f} | {op['mean_kl']:.4f} | {ml['mean_kl']:.4f} | "
            f"{fb['hiconf_top1_agree']:.4f} | {op['hiconf_top1_agree']:.4f} | {ml['hiconf_top1_agree']:.4f} |"
        )
    lines.append("")

    # Rank lowest LOLO-KL candidates
    top_op = sorted([x for x in s2["lolo_kl"] if x["variant"] == "operator_only"], key=lambda x: x["mean_kl"])[:6]
    top_full = sorted([x for x in s2["lolo_kl"] if x["variant"] == "full_block"], key=lambda x: x["mean_kl"])[:6]
    lines.append("**Top 6 Lowest-KL Full-Block Bypass Candidates:** " + ", ".join(f"`L{x['layer']} ({x['type'][:4]}: KL={x['mean_kl']:.4f})`" for x in top_full))
    lines.append("")
    lines.append("**Top 6 Lowest-KL Operator-Only Bypass Candidates:** " + ", ".join(f"`L{x['layer']} ({x['type'][:4]}: KL={x['mean_kl']:.4f})`" for x in top_op))
    lines.append("")

    # 5. Head-Gates + 50% NoPE KV + Sandwich Norms
    lines.append("## 5. Attention Head-Gates, 50%-NoPE KV Subspace & Sandwich Norms (H2, H4)")
    lines.append("")
    lines.append("| Layer | Type | Head Gate Means (min..max) | Idle (<0.1) max | KV Group Means |")
    lines.append("|---:|---|---|---:|---|")
    for k, st in s2["head_gates"].items():
        means = [h["mean"] for h in st["per_head"]]
        idles = [h["idle_lt_0.1"] for h in st["per_head"]]
        gm = ", ".join(f"G{g['kv_group']}={g['mean']:.2f}" for g in st["kv_groups"])
        lines.append(f"| {st['layer']:02d} | `{st['type'][:4]}` | {min(means):.3f}..{max(means):.3f} | {max(idles):.3f} | {gm} |")
    lines.append("")
    lines.append("### Global GQA 50%-NoPE vs 50%-RoPE KV Subspace Effective Rank")
    lines.append("")
    lines.append("| Layer | `k_rope` (256) `erank/r95/r99` | `k_nope` (256) `erank/r95/r99` | `v` (512) `erank/r95/r99` | `[k_nope, v]` (768) `erank/r95/r99` |")
    lines.append("|---|---|---|---|---|")
    for lk, st in s2["global_kv_subspace_spectra"].items():
        kr, kn, vv, knv = st["k_rope"], st["k_nope"], st["v"], st["knope_v"]
        lines.append(
            f"| `{lk}` | {kr['erank']}/{kr['r95']}/{kr['r99']} | {kn['erank']}/{kn['r95']}/{kn['r99']} | "
            f"{vv['erank']}/{vv['r95']}/{vv['r99']} | {knv['erank']}/{knv['r95']}/{knv['r99']} |"
        )
    lines.append("")
    post_op_cvs = [x["post_operator_norm"]["cv"] for x in s2["sandwich_norms"] if "post_operator_norm" in x]
    post_ff_cvs = [x["post_ffn_norm"]["cv"] for x in s2["sandwich_norms"] if "post_ffn_norm" in x]
    post_op_mm = [x["post_operator_norm"]["max_over_min"] for x in s2["sandwich_norms"] if "post_operator_norm" in x]
    post_ff_mm = [x["post_ffn_norm"]["max_over_min"] for x in s2["sandwich_norms"] if "post_ffn_norm" in x]
    lines.append(f"**Sandwich Post-Norm Non-Uniformity (H4):** `post_operator_norm` CV={np.mean(post_op_cvs):.3f} (max/min={np.max(post_op_mm):.1f}×); `post_ffn_norm` CV={np.mean(post_ff_cvs):.3f} (max/min={np.max(post_ff_mm):.1f}×). Confirms diagonal post-norms break exact SliceGPT orthogonal commutation.")
    lines.append("")

    # 6. SwiGLU Channel Saliency & Width-Cut Simulation
    lines.append("## 6. SwiGLU Channel Saliency & Analytic Width-Cut Simulation (H1)")
    lines.append("")
    dead_tot = sum(x["dead_neurons"] for x in s3["layer_stats"])
    cbias_tot = sum(x["const_bias_neurons"] for x in s3["layer_stats"])
    lines.append(f"- **Total truly dead neurons:** `{dead_tot}` / `{24 * s3['d_ff']:,}`")
    lines.append(f"- **Total constant-bias / closed-gate neurons:** `{cbias_tot}` / `{24 * s3['d_ff']:,}`")
    lines.append(f"- **Avg Spearman correlation vs Empirical Fisher:** Wanda-sp = **`{s3['avg_spearman_wanda_vs_fisher']:.4f}`**, FLAP = **`{s3['avg_spearman_flap_vs_fisher']:.4f}`**, Taylor-Abs = **`{s3['avg_spearman_wanda_vs_taylor_abs']:.4f}`**")
    lines.append("")
    lines.append("| Cut % | Uniform `k` | RelErr Unif Wanda | RelErr Unif FLAP (no bias) | RelErr Unif FLAP (+bias) | Het FLAP `k` range | RelErr Het FLAP (+bias) |")
    lines.append("|---|---:|---:|---:|---:|---|---:|")
    for k, st in s3["width_cut_simulation"].items():
        lines.append(
            f"| `{k}` | {st['uniform_k']} | {st['avg_rel_err_unif_wanda']:.4f} | {st['avg_rel_err_unif_flap_nobias']:.4f} | "
            f"{st['avg_rel_err_unif_flap_with_bias']:.4f} | {st['het_min_k']}..{st['het_max_k']} (avg {st['het_mean_k']}) | {st['avg_rel_err_het_flap_with_bias']:.4f} |"
        )
    lines.append("")

    # 7. Locked Baseline Capabilities & NIAH
    lines.append("## 7. Locked Baseline Capability Scorecard (Tier 2 + Tier 3 NIAH)")
    lines.append("")
    lines.append("### `lm-eval` Results")
    lines.append("")
    lines.append("| Suite | Task | Primary Metric | Score | StdErr |")
    lines.append("|---|---|---|---:|---:|")
    for suite, sdata in s4.get("lm_eval", {}).items():
        if sdata.get("returncode") != 0:
            lines.append(f"| `{suite}` | ERROR (rc={sdata.get('returncode')}) | - | - | - |")
            continue
        for tname, tres in sdata.get("results", {}).items():
            # Pick main acc/exact_match/prompt_level_strict_acc
            chosen = None
            for cand in (
                "acc_norm,none", "acc,none", "exact_match,strict-match", "exact_match,flexible-extract",
                "prompt_level_strict_acc,none", "inst_level_strict_acc,none", "exact_match,none",
            ):
                if cand in tres:
                    chosen = cand
                    break
            if chosen is None:
                continue
            se_key = chosen.replace(",", "_stderr,")
            lines.append(f"| `{suite}` | `{tname}` | `{chosen}` | {tres[chosen]:.4f} | {tres.get(se_key, 'N/A')} |")
    lines.append("")
    lines.append("### NIAH Hybrid Recall Matrix (Single-Needle & 4-Key Multi-Needle)")
    lines.append("")
    lines.append(f"- **Single-Needle overall:** `{100*s4['niah']['single_overall']:.1f}%` | **4-Key Multi-Needle overall:** `{100*s4['niah']['multikey_4_overall']:.1f}%`")
    lines.append("")
    lines.append("| Context `L` | Single-Needle | 4-Key Multi-Needle |")
    lines.append("|---:|---:|---:|")
    for L in ("1024", "2048", "4096", "8192", "16384"):
        lines.append(f"| `{L}` | {100*s4['niah']['single'][L]['acc']:.1f}% | {100*s4['niah']['multikey_4'][L]['acc']:.1f}% |")
    lines.append("")

    # 8. Speed, VRAM, Concurrency & DGX Spark Projection
    lines.append("## 8. Locked Baseline Speed, VRAM & Concurrency (Eager + Compile)")
    lines.append("")
    lines.append(f"- **Weights VRAM (BF16):** `{s5['weights_vram_mb']} MB` | **`B_max` by `L`:** `{s5['b_max_by_L']}`")
    lines.append("")
    lines.append("| `L` | `B` | TTFT (ms) | Prefill tok/s | Median TPOT (ms) | Per-User tok/s | Agg Decode tok/s | Peak VRAM (MB) |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in s5["eager_sdpa"]:
        if c["oom"]:
            lines.append(f"| {c['L']} | {c['B']} | **OOM** | - | - | - | - | - |")
        else:
            lines.append(
                f"| {c['L']} | {c['B']} | {c['ttft_ms']:.1f} | {c['prefill_tok_s']:.0f} | "
                f"{c['median_tpot_ms']:.2f} | {c['per_user_tok_s']:.1f} | {c['agg_decode_tok_s']:.1f} | {c['peak_alloc_mb']:.0f} |"
            )
    lines.append("")
    tc = s5["torch_compile_decode"]
    if tc.get("ok"):
        lines.append("### `torch.compile(mode='reduce-overhead')` Decode (`L=512`)")
        lines.append("")
        for c in tc["cells"]:
            lines.append(f"- `B={c['B']}`: TPOT=`{c['median_tpot_ms']:.2f} ms`, Per-User=`{c['per_user_tok_s']:.1f} tok/s`, Agg=`{c['agg_decode_tok_s']:.1f} tok/s`")
    else:
        lines.append(f"### `torch.compile` Decode Note: `{tc.get('error')}`")
    lines.append("")
    lines.append("### DGX Spark GB10 Projection (273 GB/s, 95 GB Usable)")
    lines.append("")
    lines.append("| Scenario | Weights (GB) | Rem KV (GB) | B=1 Ceiling (tok/s) | Est Max B @ 2K/8K/32K |")
    lines.append("|---|---:|---:|---:|---|")
    for pr in s5["dgx_spark_projection"]["projections"]:
        mc = pr["max_concurrency_est"]
        lines.append(f"| {pr['label']} | {pr['weights_gb']} | {pr['remaining_kv_gb']} | {pr['theoretical_b1_decode_tok_s']} | {mc['L=2048']} / {mc['L=8192']} / {mc['L=32768']} |")
    lines.append("")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[saved] {args.out} ({len(lines)} lines)", flush=True)


if __name__ == "__main__":
    main()
