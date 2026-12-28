import argparse
import gc
import time
from typing import Any, Dict, List

import numpy as np
import torch
from transformers import DynamicCache

from common import DEFAULT_MODEL, get_env_fingerprint, load_model_and_tokenizer, save_json, set_seed


def measure_cell(model, B: int, L: int, T_gen: int = 64, warmup: int = 2, iters: int = 4) -> Dict[str, Any]:
    vocab = model.config.vocab_size
    # Avoid special tokens near top/bottom
    prompt = torch.randint(1000, min(vocab - 1000, 50000), (B, L), device="cuda", dtype=torch.long)

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    prefill_ms = []
    tpot_ms = []
    decode_total_ms = []

    def make_cache():
        try:
            return DynamicCache(config=model.config)
        except TypeError:
            return DynamicCache()

    try:
        with torch.no_grad():
            for it in range(warmup + iters):
                cache = make_cache()
                torch.cuda.synchronize()
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)

                e0.record()
                out = model(input_ids=prompt, past_key_values=cache, use_cache=True)
                e1.record()
                torch.cuda.synchronize()
                pf_time = e0.elapsed_time(e1)

                next_tok = out.logits[:, -1:, :].argmax(dim=-1)
                step_events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(T_gen)]

                gc.disable()
                try:
                    t_d0 = torch.cuda.Event(enable_timing=True)
                    t_d1 = torch.cuda.Event(enable_timing=True)
                    t_d0.record()
                    for s in range(T_gen):
                        step_events[s][0].record()
                        out_s = model(input_ids=next_tok, past_key_values=cache, use_cache=True)
                        next_tok = out_s.logits[:, -1:, :].argmax(dim=-1)
                        step_events[s][1].record()
                    t_d1.record()
                    torch.cuda.synchronize()
                finally:
                    gc.enable()

                if it >= warmup:
                    prefill_ms.append(pf_time)
                    decode_total_ms.append(t_d0.elapsed_time(t_d1))
                    tpot_ms.extend([s0.elapsed_time(s1) for s0, s1 in step_events])

                del cache, out, out_s, next_tok

        peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024**2)
        peak_res_mb = torch.cuda.max_memory_reserved() / (1024**2)
        med_pf = float(np.median(prefill_ms))
        med_tpot = float(np.median(tpot_ms))
        p95_tpot = float(np.percentile(tpot_ms, 95))
        return {
            "B": B,
            "L": L,
            "oom": False,
            "ttft_ms": round(med_pf, 2),
            "prefill_tok_s": round((B * L) / (med_pf / 1000.0), 1),
            "median_tpot_ms": round(med_tpot, 3),
            "p95_tpot_ms": round(p95_tpot, 3),
            "per_user_tok_s": round(1000.0 / max(med_tpot, 1e-6), 2),
            "agg_decode_tok_s": round(B * 1000.0 / max(med_tpot, 1e-6), 1),
            "decode_total_ms": round(float(np.median(decode_total_ms)), 2),
            "peak_alloc_mb": round(peak_alloc_mb, 1),
            "peak_reserved_mb": round(peak_res_mb, 1),
        }
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {"B": B, "L": L, "oom": True}
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            torch.cuda.empty_cache()
            return {"B": B, "L": L, "oom": True}
        raise


def test_torch_compile_decode(model, B_list: List[int], L: int = 512, T_gen: int = 32) -> Dict[str, Any]:
    results = {"ok": False, "cells": []}
    try:
        # Compile model.forward with reduce-overhead (CUDA graphs)
        # First warm up a single eager step on fixed shapes
        print("[05] Testing torch.compile(mode='reduce-overhead') decode compatibility...", flush=True)
        compiled_model = torch.compile(model, mode="reduce-overhead", fullgraph=False)
        for B in B_list:
            prompt = torch.randint(1000, 50000, (B, L), device="cuda", dtype=torch.long)
            try:
                cache = DynamicCache(config=model.config)
            except TypeError:
                cache = DynamicCache()
            with torch.no_grad():
                out = model(input_ids=prompt, past_key_values=cache, use_cache=True)
                next_tok = out.logits[:, -1:, :].argmax(dim=-1)
                # Warmup compile
                for _ in range(5):
                    if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                        torch.compiler.cudagraph_mark_step_begin()
                    out_s = compiled_model(input_ids=next_tok, past_key_values=cache, use_cache=True)
                    next_tok = out_s.logits[:, -1:, :].argmax(dim=-1).clone()
                torch.cuda.synchronize()
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                for _ in range(T_gen):
                    if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                        torch.compiler.cudagraph_mark_step_begin()
                    out_s = compiled_model(input_ids=next_tok, past_key_values=cache, use_cache=True)
                    next_tok = out_s.logits[:, -1:, :].argmax(dim=-1).clone()
                e1.record()
                torch.cuda.synchronize()
                tpot = e0.elapsed_time(e1) / T_gen
                results["cells"].append({
                    "B": B,
                    "L": L,
                    "median_tpot_ms": round(tpot, 3),
                    "per_user_tok_s": round(1000.0 / max(tpot, 1e-6), 2),
                    "agg_decode_tok_s": round(B * 1000.0 / max(tpot, 1e-6), 1),
                })
                print(f"  [compile] L={L} B={B:2d} | TPOT={tpot:.3f}ms | agg={B*1000/tpot:.1f} tok/s", flush=True)
            del cache, out, out_s
        results["ok"] = True
    except Exception as e:
        results["error"] = f"{type(e).__name__}: {e}"
        print(f"  [compile] skipped/failed: {results['error']}", flush=True)
    return results


def dgx_spark_projection(weights_bytes_bf16: int, n_global: int, n_swa: int, n_conv: int, n_kv: int, head_dim: int, d_model: int, conv_k: int, swa_w: int) -> Dict[str, Any]:
    bw_gbps = 273.0
    usable_gb = 95.0  # out of 128 GB unified LPDDR5X after OS/runtime/activations
    kv_per_tok_bf16 = 2 * n_global * n_kv * head_dim * 2
    swa_fixed_bf16 = 2 * n_swa * swa_w * n_kv * head_dim * 2
    conv_fixed_bf16 = n_conv * d_model * (conv_k - 1) * 2
    fixed_state_bf16 = swa_fixed_bf16 + conv_fixed_bf16

    def proj(weight_bytes: int, kv_bytes_per_elem: float, label: str):
        w_gb = weight_bytes / (1024**3)
        rem_gb = max(usable_gb - w_gb, 0.0)
        kv_scale = kv_bytes_per_elem / 2.0
        max_b = {}
        for L in (2048, 8192, 32768):
            per_seq_b = (L * kv_per_tok_bf16 + fixed_state_bf16) * kv_scale
            max_b[f"L={L}"] = int((rem_gb * (1024**3)) // per_seq_b)
        b1_tok_s = bw_gbps / (weight_bytes / 1e9)
        return {
            "label": label,
            "weights_gb": round(w_gb, 3),
            "remaining_kv_gb": round(rem_gb, 2),
            "theoretical_b1_decode_tok_s": round(b1_tok_s, 1),
            "max_concurrency_est": max_b,
        }

    return {
        "spark_bw_gbps": bw_gbps,
        "spark_usable_mem_gb": usable_gb,
        "bf16_kv_per_token_bytes": kv_per_tok_bf16,
        "bf16_fixed_state_per_seq_bytes": fixed_state_bf16,
        "projections": [
            proj(weights_bytes_bf16, 2.0, "LFM3-1.7B BF16 weights + BF16 KV"),
            proj(int(weights_bytes_bf16 * (4.25 / 16.0)), 1.0, "LFM3-1.7B NVFP4 (~4.25bpw) + FP8 KV"),
            proj(int(1e12 * 2), 2.0, "Ref: 1T MoE BF16 (doesn't fit)"),
            proj(int(1e12 * (4.25 / 8.0)), 1.0, "Ref: 1T MoE NVFP4 (doesn't fit)"),
            proj(int(85e9), 1.0, "Target: 1T compressed to 85 GB (active=10GB->27 tok/s)"),
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", default="/content/runs/phase1/05_baseline_speed.json")
    args = parser.parse_args()

    t_start = time.time()
    set_seed(42)
    model, _tokenizer = load_model_and_tokenizer(args.model)
    env = get_env_fingerprint(model)
    weights_vram_mb = torch.cuda.memory_allocated() / (1024**2)
    print(f"[05] Weights loaded: {weights_vram_mb:.1f} MB VRAM", flush=True)

    lengths = [512, 2048, 8192]
    batches = [1, 4, 8, 16, 32, 64, 128]
    eager_cells = []
    b_max_by_L = {}

    for L in lengths:
        b_max = 0
        for B in batches:
            res = measure_cell(model, B=B, L=L, T_gen=64, warmup=2, iters=4)
            eager_cells.append(res)
            if res["oom"]:
                print(f"  [eager] L={L:4d} B={B:3d} -> OOM", flush=True)
                break
            b_max = B
            print(
                f"  [eager] L={L:4d} B={B:3d} | TTFT={res['ttft_ms']:7.1f}ms ({res['prefill_tok_s']:7.0f} tok/s) | "
                f"TPOT={res['median_tpot_ms']:6.2f}ms | agg={res['agg_decode_tok_s']:7.1f} tok/s | "
                f"peakVRAM={res['peak_alloc_mb']:7.1f}MB",
                flush=True,
            )
        b_max_by_L[str(L)] = b_max

    compile_res = test_torch_compile_decode(model, B_list=[1, 8, 32], L=512, T_gen=32)

    cfg = model.config
    lts = list(cfg.layer_types)
    spark = dgx_spark_projection(
        weights_bytes_bf16=int(env["params"]["total_unique"] * 2),
        n_global=lts.count("full_attention"),
        n_swa=lts.count("sliding_attention"),
        n_conv=lts.count("conv"),
        n_kv=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        d_model=cfg.hidden_size,
        conv_k=cfg.conv_L_cache,
        swa_w=cfg.sliding_window,
    )

    out = {
        "env": env,
        "weights_vram_mb": round(weights_vram_mb, 1),
        "elapsed_sec": round(time.time() - t_start, 1),
        "eager_sdpa": eager_cells,
        "b_max_by_L": b_max_by_L,
        "torch_compile_decode": compile_res,
        "dgx_spark_projection": spark,
    }
    save_json(out, args.out)
    print(f"[05] Done in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
