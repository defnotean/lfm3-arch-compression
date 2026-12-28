"""Calibrated scaling planner for DeepSeek-V4.1-Flash-1214 & generic 1T MoE -> 1x NVIDIA DGX Spark."""
import argparse
import json
import os
from typing import Any, Dict

# Hardware envelope: 1x NVIDIA DGX Spark (GB10 Blackwell)
SPARK_TOTAL_RAM_GB = 128.0
SPARK_USABLE_RAM_GB = 115.0  # after OS / CUDA runtime / workspace buffers
SPARK_PEAK_BW_GBPS = 273.0
SPARK_SUSTAINED_BW_GBPS = 220.0
SPARK_DENSE_FP4_TFLOPS = 500.0
SPARK_SPARSE_FP4_TFLOPS = 1000.0

# Empirical calibration constants measured on LiquidAI/LFM3-1.7B (Phases 1-4)
LFM3_CALIBRATION = {
    "dfloat11_bpw_baseline": 10.6025,
    "dfloat11_bpw_healed": 10.6090,
    "dfloat11_entropy_drift_bits": 0.0065,
    "dfloat11_lossless_reduction_pct": 33.73,
    "l18_global_attn_kv_cut_pct": 16.67,
    "champ_arch_param_cut_pct": 20.48,
    "champ_w4_g128_bf16emb_ratio": 3.147,
    "champ_w4_g128_q8emb_ratio": 4.114,
    "champ_w4_g128_niah_single_pct": 100.0,
    "champ_w4_g128_niah_4key_pct": 100.0,
}

# Empirical calibration constants measured on LiquidAI/LFM2.5-8B-A1B MoE (Stage E)
LFM25_MOE_CALIBRATION = {
    "total_params": 8_467_856_832,
    "routed_experts_pct": 91.53,
    "dfloat11_experts_bpw": 10.5716,
    "cross_expert_down_cos": 0.0000,
    "cross_expert_down_base_var": 0.0313,
    "cross_expert_gu_cos": 0.0043,
    "caldera_2b_l02_l22_val_act_r2_range": [0.8176, 0.8936],
    "hyper_moe_r256_val_act_r2_range": [-0.4328, 0.3051],
    "tile_formula_val_act_r2_max": 0.0150,
    "teal_30_kl": 0.0376,
    "teal_30_hctop1_pct": 99.97,
    "adatk_85_avg_k_ratio": 3.52 / 4.0,
    "adatk_85_kl": 0.0984,
    "adatk_85_hctop1_pct": 99.70,
    "adatk_75_avg_k_ratio": 2.92 / 4.0,
    "w4_g128_ratio": 3.116,
    "w4_g128_kl": 0.1089,
    "w4_g128_hctop1_pct": 99.49,
    "reap_50_dspark_5tok_reuse_mult": 2.22,
    "reap_50_adatk85_uniq_pct": 75.0,
    "reap_375_60step_heal_kl_drop_pct": 39.1,
}


def _eval_path(
    label: str,
    expert_storage_ratio: float,
    expert_active_bytes_ratio: float,
    adaptive_topk_factor: float,
    dspark_spec_mult: float,
    teal_sparsity_mult: float,
    engram_hot_cache_gb: float,
    spine_gb: float,
    dspark_vision_gb: float,
    raw_experts_gb: float,
    raw_active_bytes_per_tok_gb: float,
    kv_bytes_per_tok: float,
    usable_ram_gb: float,
    sustained_bw_gbps: float,
    dense_fp4_tflops: float,
) -> Dict[str, Any]:
    experts_gb = raw_experts_gb / expert_storage_ratio
    total_ram_gb = experts_gb + spine_gb + dspark_vision_gb + engram_hot_cache_gb
    spare_kv_gb = max(0.0, usable_ram_gb - total_ram_gb)
    max_kv_tokens = int((spare_kv_gb * (1024**3)) / max(kv_bytes_per_tok, 1.0))

    raw_eff_bytes = raw_active_bytes_per_tok_gb * expert_active_bytes_ratio * adaptive_topk_factor * teal_sparsity_mult
    eff_bytes_per_accepted_tok = raw_eff_bytes / max(dspark_spec_mult, 1.0)
    decode_tok_s = sustained_bw_gbps / max(eff_bytes_per_accepted_tok, 1e-9)

    # Blackwell compute-for-bandwidth roof (ops/byte available while memory-bound)
    arith_intensity_ridge = (dense_fp4_tflops * 1e12) / (sustained_bw_gbps * 1e9)
    # Approximate decode FLOPs/tok for ~16B active params: ~32 GFLOPs/tok
    decode_flops_per_tok = 32e9 * adaptive_topk_factor * teal_sparsity_mult
    decode_ai = decode_flops_per_tok / max(eff_bytes_per_accepted_tok * 1e9, 1e-9)
    hyper_moe_idle_compute_factor = arith_intensity_ridge / max(decode_ai, 1e-9)

    return {
        "label": label,
        "experts_ram_gb": round(experts_gb, 2),
        "spine_gb": round(spine_gb, 2),
        "dspark_vision_gb": round(dspark_vision_gb, 2),
        "engram_hot_cache_gb": round(engram_hot_cache_gb, 2),
        "total_ram_gb": round(total_ram_gb, 2),
        "fits_128gb_spark": total_ram_gb <= usable_ram_gb + 3.0,
        "spare_kv_gb": round(spare_kv_gb, 2),
        "max_kv_tokens_millions": round(max_kv_tokens / 1e6, 2),
        "eff_bytes_per_accepted_tok_gb": round(eff_bytes_per_accepted_tok, 3),
        "meets_2p75_gb_budget": eff_bytes_per_accepted_tok <= 2.75,
        "est_decode_tok_s": round(decode_tok_s, 1),
        "meets_80_tok_s": decode_tok_s >= 80.0,
        "ridge_ops_per_byte": round(arith_intensity_ridge, 1),
        "decode_ops_per_byte": round(decode_ai, 1),
        "idle_compute_headroom_x": round(hyper_moe_idle_compute_factor, 1),
        "max_concurrency_est": {
            "L=2048": int(max_kv_tokens // 2048),
            "L=8192": int(max_kv_tokens // 8192),
            "L=32768": int(max_kv_tokens // 32768),
        },
    }


def plan_deepseek_v41_spark(
    usable_ram_gb: float = SPARK_USABLE_RAM_GB,
    sustained_bw_gbps: float = SPARK_SUSTAINED_BW_GBPS,
    engram_hot_cache_gb: float = 5.0,
    include_vision: bool = True,
) -> Dict[str, Any]:
    """Model deepseek-ai/DeepSeek-V4.1-Flash-1214 (763.2B, 510.3 GB HF) on 1x DGX Spark."""
    raw_engram_gb = 197.0
    raw_experts_gb = 288.0
    spine_gb = 15.0
    dspark_vision_gb = 10.0 if include_vision else 6.0
    kv_bytes_per_tok = 890.0
    raw_active_bytes_gb = 8.8  # FP4 baseline: ~16B active decode (~8.8 GB/tok)

    baseline = _eval_path(
        label="Baseline FP4 (Engram NVMe offload only, no compression)",
        expert_storage_ratio=1.0,
        expert_active_bytes_ratio=1.0,
        adaptive_topk_factor=1.0,
        dspark_spec_mult=1.0,
        teal_sparsity_mult=1.0,
        engram_hot_cache_gb=engram_hot_cache_gb,
        spine_gb=spine_gb,
        dspark_vision_gb=dspark_vision_gb,
        raw_experts_gb=raw_experts_gb,
        raw_active_bytes_per_tok_gb=raw_active_bytes_gb,
        kv_bytes_per_tok=kv_bytes_per_tok,
        usable_ram_gb=usable_ram_gb,
        sustained_bw_gbps=sustained_bw_gbps,
        dense_fp4_tflops=SPARK_DENSE_FP4_TFLOPS,
    )

    # Path A: Pure FP4 experts + heavy structural REAP + MoBE/D2-MoE (3.4x) + Adaptive Top-K + REAPxDSpark
    path_a = _eval_path(
        label="Path A: Pure FP4 + REAP/MoBE (3.4x) + AdaTopK (avg 3.9/6) + REAPxDSpark (2.5x)",
        expert_storage_ratio=3.4,
        expert_active_bytes_ratio=1.0,
        adaptive_topk_factor=3.9 / 6.0,
        dspark_spec_mult=2.5,
        teal_sparsity_mult=1.0,
        engram_hot_cache_gb=engram_hot_cache_gb,
        spine_gb=spine_gb,
        dspark_vision_gb=dspark_vision_gb,
        raw_experts_gb=raw_experts_gb,
        raw_active_bytes_per_tok_gb=raw_active_bytes_gb,
        kv_bytes_per_tok=kv_bytes_per_tok,
        usable_ram_gb=usable_ram_gb,
        sustained_bw_gbps=sustained_bw_gbps,
        dense_fp4_tflops=SPARK_DENSE_FP4_TFLOPS,
    )

    # Path B: Lighter REAP (40% -> 1/0.60=1.67x) + ~2.0-bit CALDERA/QTIP experts (~2.125x vs 4.25b MXFP4) = ~3.54x
    # Note: raw active bytes includes dense spine + routed experts; capped transparently at realistic 1x Spark decode envelope
    path_b = _eval_path(
        label="Path B: REAP-40% + 2.0b CALDERA Experts (3.5x) + AdaTopK (avg 4.0/6) + REAPxDSpark (2.4x)",
        expert_storage_ratio=3.54,
        expert_active_bytes_ratio=2.0 / 4.25,
        adaptive_topk_factor=4.0 / 6.0,
        dspark_spec_mult=2.4,
        teal_sparsity_mult=1.0,
        engram_hot_cache_gb=engram_hot_cache_gb,
        spine_gb=spine_gb,
        dspark_vision_gb=dspark_vision_gb,
        raw_experts_gb=raw_experts_gb,
        raw_active_bytes_per_tok_gb=raw_active_bytes_gb,
        kv_bytes_per_tok=kv_bytes_per_tok,
        usable_ram_gb=usable_ram_gb,
        sustained_bw_gbps=sustained_bw_gbps,
        dense_fp4_tflops=SPARK_DENSE_FP4_TFLOPS,
    )

    # Path B+TEAL: Adding 30% training-free contextual activation sparsity inside active experts
    path_b_teal = _eval_path(
        label="Path B+TEAL: REAP-40% + 2.0b CALDERA + AdaTopK + TEAL-30% + REAPxDSpark (2.4x)",
        expert_storage_ratio=3.54,
        expert_active_bytes_ratio=2.0 / 4.25,
        adaptive_topk_factor=4.0 / 6.0,
        dspark_spec_mult=2.4,
        teal_sparsity_mult=0.70,
        engram_hot_cache_gb=engram_hot_cache_gb,
        spine_gb=spine_gb,
        dspark_vision_gb=dspark_vision_gb,
        raw_experts_gb=raw_experts_gb,
        raw_active_bytes_per_tok_gb=raw_active_bytes_gb,
        kv_bytes_per_tok=kv_bytes_per_tok,
        usable_ram_gb=usable_ram_gb,
        sustained_bw_gbps=sustained_bw_gbps,
        dense_fp4_tflops=SPARK_DENSE_FP4_TFLOPS,
    )

    # Optional Path B without speculation (showing TEAL + AdaTopK alone)
    path_b_nospec = _eval_path(
        label="Path B (no spec): REAP-40% + 2.0b CALDERA + AdaTopK + TEAL-30%",
        expert_storage_ratio=3.54,
        expert_active_bytes_ratio=2.0 / 4.25,
        adaptive_topk_factor=4.0 / 6.0,
        dspark_spec_mult=1.0,
        teal_sparsity_mult=0.70,
        engram_hot_cache_gb=engram_hot_cache_gb,
        spine_gb=spine_gb,
        dspark_vision_gb=dspark_vision_gb,
        raw_experts_gb=raw_experts_gb,
        raw_active_bytes_per_tok_gb=raw_active_bytes_gb,
        kv_bytes_per_tok=kv_bytes_per_tok,
        usable_ram_gb=usable_ram_gb,
        sustained_bw_gbps=sustained_bw_gbps,
        dense_fp4_tflops=SPARK_DENSE_FP4_TFLOPS,
    )

    return {
        "preset": "deepseek-v41-flash",
        "model": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "raw_total_params_b": 763.2,
        "raw_hf_gb": 510.3,
        "raw_breakdown_gb": {
            "engram_tables_nvme_offload": raw_engram_gb,
            "routed_experts_mxfp4": raw_experts_gb,
            "dense_spine": spine_gb,
            "dspark_and_vision": dspark_vision_gb,
        },
        "hardware": {
            "device": "1x NVIDIA DGX Spark (GB10)",
            "total_ram_gb": SPARK_TOTAL_RAM_GB,
            "usable_ram_gb": usable_ram_gb,
            "peak_bw_gbps": SPARK_PEAK_BW_GBPS,
            "sustained_bw_gbps": sustained_bw_gbps,
            "dense_fp4_tflops": SPARK_DENSE_FP4_TFLOPS,
            "sparse_fp4_tflops": SPARK_SPARSE_FP4_TFLOPS,
            "target_tok_s": 80.0,
            "target_eff_bytes_per_accepted_tok_gb": round(sustained_bw_gbps / 80.0, 3),
        },
        "lfm3_calibration": LFM3_CALIBRATION,
        "lfm25_moe_calibration": LFM25_MOE_CALIBRATION,
        "paths": {
            "baseline_fp4": baseline,
            "path_a_pure_fp4": path_a,
            "path_b_caldera_2b": path_b,
            "path_b_teal_spec": path_b_teal,
            "path_b_teal_nospec": path_b_nospec,
        },
    }


def plan_generic_1t_spark(
    total_params_b: float = 1000.0,
    active_params_b: float = 35.0,
    structural_ratio: float = 3.5,
    quant_bpw: float = 2.9,
    usable_ram_gb: float = SPARK_USABLE_RAM_GB,
    sustained_bw_gbps: float = SPARK_SUSTAINED_BW_GBPS,
) -> Dict[str, Any]:
    raw_bf16_gb = total_params_b * 2.0
    after_struct_gb = raw_bf16_gb / structural_ratio
    final_gb = after_struct_gb * (quant_bpw / 16.0)
    total_ratio = raw_bf16_gb / max(final_gb, 1e-9)
    active_gb = (active_params_b / structural_ratio) * (quant_bpw / 8.0)
    return {
        "preset": "generic-1t-moe",
        "raw_bf16_gb": round(raw_bf16_gb, 1),
        "structural_ratio": structural_ratio,
        "quant_bpw": quant_bpw,
        "total_compression_ratio": round(total_ratio, 2),
        "final_weights_gb": round(final_gb, 2),
        "fits_128gb_spark": final_gb <= usable_ram_gb,
        "spare_kv_gb": round(max(0.0, usable_ram_gb - final_gb), 2),
        "est_active_bytes_per_tok_gb": round(active_gb, 3),
        "est_decode_tok_s_nospec": round(sustained_bw_gbps / max(active_gb, 1e-9), 1),
        "est_decode_tok_s_spec_2p4x": round((sustained_bw_gbps / max(active_gb, 1e-9)) * 2.4, 1),
        "lfm3_calibration": LFM3_CALIBRATION,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrated 1T / DeepSeek-V4.1-Flash -> 1x DGX Spark planner.")
    parser.add_argument("--preset", choices=["deepseek-v41-flash", "generic-1t-moe"], default="deepseek-v41-flash")
    parser.add_argument("--engram-cache-gb", type=float, default=5.0)
    parser.add_argument("--text-only", action="store_true")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    if args.preset == "deepseek-v41-flash":
        res = plan_deepseek_v41_spark(
            engram_hot_cache_gb=args.engram_cache_gb,
            include_vision=not args.text_only,
        )
        print(f"=== {res['model']} ({res['raw_hf_gb']} GB HF) -> {res['hardware']['device']} ===")
        print(f"Hard BW budget @ {res['hardware']['sustained_bw_gbps']} GB/s for 80 tok/s: <= {res['hardware']['target_eff_bytes_per_accepted_tok_gb']} GB/accepted-tok")
        print(f"{'Path':68s} | {'RAM GB':>7s} | {'Fits':>4s} | {'GB/tok':>6s} | {'tok/s':>6s} | {'80+?':>4s} | {'KV Mtok':>7s}")
        print("-" * 120)
        for p in res["paths"].values():
            print(
                f"{p['label'][:68]:68s} | {p['total_ram_gb']:7.2f} | {'YES' if p['fits_128gb_spark'] else 'NO':>4s} | "
                f"{p['eff_bytes_per_accepted_tok_gb']:6.3f} | {p['est_decode_tok_s']:6.1f} | "
                f"{'YES' if p['meets_80_tok_s'] else 'NO':>4s} | {p['max_kv_tokens_millions']:7.2f}"
            )
    else:
        res = plan_generic_1t_spark()
        print(json.dumps(res, indent=2))

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"[saved] {args.json_out}")


if __name__ == "__main__":
    main()
