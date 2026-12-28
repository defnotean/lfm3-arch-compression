"""Real Native ExLlamaV3 Blackwell Concurrency Benchmark (B=1..16) & Calibrated 1T -> DGX Spark Projections.

Runs inside D:\\lfm3-upstream\\venv-exl3 (exllamav3 v1.7.6).
Measures real batched decode throughput, per-user latency, VRAM, and effective bandwidth
across all three +0 B Pure-KL healed checkpoints (1.90 / 2.33 / 3.53 GiB) on RTX 5080,
then projects calibrated DeepSeek-V4.1-Flash-1214 (763.2B) and 1T MoE (1,000B) footprints
and decode speeds on 1x NVIDIA DGX Spark (128 GB unified LPDDR5X, 220 GB/s sustained).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch
from exllamav3 import Cache, Config, Model

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(SRC_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from common import save_json

# Hardware constants (matching src/spark_1t_planner.py)
SPARK_TOTAL_RAM_GB = 128.0
SPARK_USABLE_RAM_GB = 115.0
SPARK_CEILING_GB = 118.0
SPARK_SUSTAINED_BW_GBPS = 220.0
RTX5080_PEAK_BW_GBPS = 960.0

DEFAULT_MODELS = [
    ("exl3_1p90g_healed", r"D:\lfm3-upstream\models\lfm25-exl3-1p90g-healed"),
    ("exl3_2p33g_healed", r"D:\lfm3-upstream\models\lfm25-exl3-2p33g-healed"),
    ("exl3_3p53g_healed", r"D:\lfm3-upstream\models\lfm25-exl3-3p53g-healed"),
]


def _free() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _model_disk_bytes(model_dir: str) -> int:
    return sum(
        os.path.getsize(os.path.join(model_dir, fn))
        for fn in os.listdir(model_dir)
        if fn.endswith(".safetensors")
    )


def _estimate_active_bytes_per_step_gb(model_disk_bytes: int, b: int, n_experts: int = 32, top_k: int = 4) -> float:
    """Expected unique routed expert bytes read per decode step for batch size B (coupon-collector) + spine."""
    spine_frac = 0.0847
    exp_frac = 1.0 - spine_frac
    # Expected unique experts activated per layer when B tokens each pick top_k uniformly from n_experts
    p_miss = 1.0 - top_k / float(n_experts)
    uniq_frac = 1.0 - (p_miss ** max(b, 1))
    active_frac = spine_frac + exp_frac * uniq_frac
    return (model_disk_bytes / 1e9) * active_frac


def _bench_single_model(tag: str, model_dir: str, batches: List[int], prompt_len: int = 256, t_gen: int = 64) -> Dict[str, Any]:
    print(f"\n=== Concurrency Bench: {tag} ({model_dir}) ===", flush=True)
    disk_bytes = _model_disk_bytes(model_dir)
    max_b = max(batches)
    max_cap = max_b * 512

    cfg = Config.from_directory(model_dir)
    model = Model.from_config(cfg)
    cache = Cache(model, max_num_tokens=max_cap)
    model.load(device="cuda:0", progressbar=False)
    bpw_layer, bpw_head, _ = model.get_storage_info()
    weights_vram_mb = round(torch.cuda.memory_allocated() / (1024**2), 1)
    print(f"  Loaded | disk={disk_bytes / (1024**3):.4f} GiB | bpw_layer={bpw_layer:.4f} bpw_head={bpw_head:.4f} | weights_vram={weights_vram_mb:.1f} MB", flush=True)

    results_by_b: Dict[str, Any] = {}
    for b in batches:
        prompt = torch.randint(1000, 50000, (b, prompt_len), dtype=torch.long)
        bs_tuple = (b, 512)
        agg_list: List[float] = []
        per_list: List[float] = []
        peak_mb = weights_vram_mb
        err_msg = None
        try:
            for it in range(4):
                torch.cuda.reset_peak_memory_stats()
                rs = None
                try:
                    p_pre = {
                        "attn_mode": "flash_attn",
                        "cache": cache,
                        "past_len": 0,
                        "batch_shape": bs_tuple,
                    }
                    model.prefill(input_ids=prompt[:, :-1], params=p_pre)
                    rs = p_pre.get("recurrent_states")
                    last_tok = prompt[:, -1:].contiguous()
                    past = prompt_len - 1
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(t_gen):
                        p_step = {
                            "attn_mode": "flash_attn",
                            "cache": cache,
                            "past_len": past,
                            "batch_shape": bs_tuple,
                        }
                        if rs is not None:
                            p_step["recurrent_states"] = rs
                        logits = model.forward(input_ids=last_tok, params=p_step)
                        if rs is None:
                            rs = p_step.get("recurrent_states")
                        nxt = torch.argmax(logits[:, -1:, :], dim=-1).to(device="cpu", dtype=torch.long).contiguous()
                        last_tok = nxt
                        past += 1
                    torch.cuda.synchronize()
                    dt = time.perf_counter() - t0
                    cur_peak = torch.cuda.max_memory_allocated() / (1024**2)
                    peak_mb = max(peak_mb, cur_peak)
                    if it >= 1:
                        per_tps = t_gen / max(dt, 1e-9)
                        per_list.append(per_tps)
                        agg_list.append(b * per_tps)
                finally:
                    if rs:
                        for r in rs:
                            r.free()
        except Exception as e:
            err_msg = f"{type(e).__name__}: {e}"
            print(f"  [B={b:2d}] ERROR: {err_msg}", flush=True)
            results_by_b[str(b)] = {"batch_size": b, "ok": False, "error": err_msg}
            continue

        med_per = float(np.median(per_list))
        med_agg = float(np.median(agg_list))
        est_bytes_gb = _estimate_active_bytes_per_step_gb(disk_bytes, b)
        eff_bw_gbps = est_bytes_gb * med_per
        results_by_b[str(b)] = {
            "batch_size": b,
            "ok": True,
            "per_user_tok_s": round(med_per, 2),
            "agg_tok_s": round(med_agg, 2),
            "peak_vram_mb": round(peak_mb, 1),
            "est_active_read_gb_per_step": round(est_bytes_gb, 3),
            "effective_bw_gb_s": round(eff_bw_gbps, 1),
            "pct_rtx5080_peak_bw": round(100.0 * eff_bw_gbps / RTX5080_PEAK_BW_GBPS, 1),
        }
        print(
            f"  [B={b:2d}] per_user={med_per:6.2f} tok/s | agg={med_agg:7.2f} tok/s | peak_vram={peak_mb:6.1f} MB | est_bw={eff_bw_gbps:5.1f} GB/s ({100*eff_bw_gbps/RTX5080_PEAK_BW_GBPS:.1f}%)",
            flush=True,
        )

    del model, cache
    _free()
    return {
        "tag": tag,
        "model_dir": model_dir,
        "disk_bytes": int(disk_bytes),
        "disk_gib": round(disk_bytes / (1024**3), 4),
        "bpw_layer": round(float(bpw_layer), 4),
        "bpw_head": round(float(bpw_head), 4),
        "weights_vram_mb": weights_vram_mb,
        "prompt_len": prompt_len,
        "t_gen": t_gen,
        "batches": results_by_b,
    }


def _project_1t_spark(measured_models: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Project calibrated DeepSeek-V4.1-Flash-1214 (763.2B) & 1T MoE (1,000B) on 1x DGX Spark (128 GB)."""
    # DeepSeek-V4.1-Flash-1214: 288 GB MXFP4 experts (576B @ 4 bpw), spine=15 GB, vision/dspark=10 GB, engram_hot=5 GB
    ds_experts_params = 576e9
    ds_overhead_gb = 15.0 + 10.0 + 5.0  # spine + dspark/vision + engram hot cache
    ds_active_expert_params = 16.0e9
    ds_active_spine_gb = 1.2

    # Generic 1T MoE: 1,000B total params, 91.5% routed experts (915B), ~32B active (8.5% spine + top-4/top-8)
    moe1t_experts_params = 915e9
    moe1t_spine_params = 85e9
    moe1t_spine_gb = moe1t_spine_params * 0.5 / 1e9  # ~42.5 GB at 4 bpw spine OR ~31.9 GB at 3 bpw spine
    moe1t_spine_3b_gb = moe1t_spine_params * (3.0 / 8.0) / 1e9
    moe1t_active_expert_params = 30.0e9  # conservative 3% active routed params (e.g. 256e top-8)
    moe1t_active_spine_gb = 4.0

    projections = []
    for m in measured_models:
        bpw = float(m["bpw_layer"])
        # Exact bytes/param including small suh/svh/mul1 overhead (bpw_layer already includes EXL3 metadata!)
        bytes_per_param = bpw / 8.0

        # DeepSeek-V4.1-Flash-1214 (763.2B, Engram offloaded to NVMe)
        ds_exp_gb = (ds_experts_params * bytes_per_param) / 1e9
        ds_tot_gb = ds_exp_gb + ds_overhead_gb
        ds_active_gb = (ds_active_expert_params * bytes_per_param) / 1e9 + ds_active_spine_gb
        ds_b1_tps = SPARK_SUSTAINED_BW_GBPS / ds_active_gb
        ds_spec25_tps = SPARK_SUSTAINED_BW_GBPS / (ds_active_gb / 2.5)

        # Generic 1T MoE (1,000B, 91.5% routed experts, 3 bpw spine)
        t1_exp_gb = (moe1t_experts_params * bytes_per_param) / 1e9
        t1_tot_gb = t1_exp_gb + moe1t_spine_3b_gb
        # Also note dense/all-in-RAM 1T at bpw_layer + 6b head
        t1_active_gb = (moe1t_active_expert_params * bytes_per_param) / 1e9 + moe1t_active_spine_gb
        t1_b1_tps = SPARK_SUSTAINED_BW_GBPS / t1_active_gb

        projections.append({
            "source_tag": m["tag"],
            "empirical_bpw_layer": round(bpw, 4),
            "deepseek_v41_flash_763b": {
                "experts_gb": round(ds_exp_gb, 1),
                "spine_vision_engram_gb": round(ds_overhead_gb, 1),
                "total_ram_gb": round(ds_tot_gb, 1),
                "spare_kv_gb_of_118": round(max(0.0, SPARK_CEILING_GB - ds_tot_gb), 1),
                "fits_115gb_usable": ds_tot_gb <= SPARK_USABLE_RAM_GB,
                "fits_118gb_ceiling": ds_tot_gb <= SPARK_CEILING_GB,
                "active_gb_per_tok": round(ds_active_gb, 2),
                "est_b1_tok_s": round(ds_b1_tps, 1),
                "est_dspark_2p5x_tok_s": round(ds_spec25_tps, 1),
            },
            "generic_1t_moe_1000b": {
                "experts_gb": round(t1_exp_gb, 1),
                "spine_3bpw_gb": round(moe1t_spine_3b_gb, 1),
                "total_ram_gb": round(t1_tot_gb, 1),
                "fits_128gb_spark": t1_tot_gb <= SPARK_TOTAL_RAM_GB,
                "active_gb_per_tok_30b": round(t1_active_gb, 2),
                "est_b1_tok_s_30b_active": round(t1_b1_tps, 1),
            },
        })

    return {
        "dgx_spark_specs": {
            "total_ram_gb": SPARK_TOTAL_RAM_GB,
            "usable_ram_gb": SPARK_USABLE_RAM_GB,
            "ceiling_ram_gb": SPARK_CEILING_GB,
            "sustained_bw_gbps": SPARK_SUSTAINED_BW_GBPS,
        },
        "projections": projections,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", default=os.path.join(PROJ_DIR, "results", "phase5_moe", "22_exl3_concurrency_results.json"))
    ap.add_argument("--batches", default="1,2,4,8,16")
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--t-gen", type=int, default=64)
    args = ap.parse_args()

    batches = [int(x.strip()) for x in args.batches.split(",") if x.strip()]
    models_out: List[Dict[str, Any]] = []
    for tag, mdir in DEFAULT_MODELS:
        if not os.path.isdir(mdir):
            print(f"[SKIP] Missing {mdir}", flush=True)
            continue
        models_out.append(_bench_single_model(tag, mdir, batches=batches, prompt_len=args.prompt_len, t_gen=args.t_gen))

    payload = {
        "hardware": "NVIDIA GeForce RTX 5080 (16 GB Blackwell sm_120)",
        "exllamav3_version": "1.7.6+cu128.torch2.11.0",
        "models": models_out,
        "spark_1t_projections": _project_1t_spark(models_out),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    save_json(payload, args.out_json)
    print(f"\n[DONE] Saved concurrency & 1T scaling -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
