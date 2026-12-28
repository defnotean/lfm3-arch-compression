"""Stage E3: End-to-end MoE ablations on LiquidAI/LFM2.5-8B-A1B (REAP, AdaTopK, TEAL, W4, CALDERA 2b, Path B combo, and REAP-37.5% healing)."""
import argparse
import gc
import importlib.util
import math
import os
import time
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import build_or_load_corpus, load_json, save_json, set_seed
from eval_fast_gate import eval_tier1_kl
from moe_utils import (
    MOE_MODEL_ID,
    apply_adaptive_topk,
    apply_expert_quant_or_caldera,
    apply_reap_pruning,
    apply_teal_sparsity,
    load_lfm25_hybrid,
    materialize_all_on_cuda,
    unique_model_bytes,
)

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(SRC_DIR)
BASELINE_BF16_GB = 15.773


def _free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _eval_niah_2k(model, tok) -> Dict[str, Any]:
    spec = importlib.util.spec_from_file_location("b04", os.path.join(SRC_DIR, "04_baseline_capabilities.py"))
    b04 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b04)
    res = b04.run_niah_suite(model, tok, lengths=[2048], depths=[0.2, 0.5, 0.8], trials=2)
    return {
        "single_2048": res["single"]["2048"]["acc"],
        "multikey_4_2048": res["multikey_4"]["2048"]["acc"],
    }


def _bench_gpu_speed(model, L: int = 256, T_gen: int = 32) -> Dict[str, Any]:
    from transformers import DynamicCache
    out: Dict[str, Any] = {}
    for B in (1, 16):
        prompt = torch.randint(1000, 50000, (B, L), device="cuda", dtype=torch.long)
        pf_ms, tp_ms = [], []
        try:
            with torch.no_grad():
                for it in range(3):
                    cache = DynamicCache(config=model.config)
                    torch.cuda.synchronize()
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record()
                    o = model(input_ids=prompt, past_key_values=cache, use_cache=True)
                    e1.record()
                    torch.cuda.synchronize()
                    pf_t = e0.elapsed_time(e1)
                    nxt = o.logits[:, -1:, :].argmax(dim=-1)
                    d0, d1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    d0.record()
                    for _ in range(T_gen):
                        os_ = model(input_ids=nxt, past_key_values=cache, use_cache=True)
                        nxt = os_.logits[:, -1:, :].argmax(dim=-1)
                    d1.record()
                    torch.cuda.synchronize()
                    if it >= 1:
                        pf_ms.append(pf_t)
                        tp_ms.append(d0.elapsed_time(d1) / T_gen)
                    del cache, o, os_, nxt
            med_tp = float(np.median(tp_ms))
            out[f"b{B}_per_user_tok_s"] = round(1000.0 / max(med_tp, 1e-6), 2)
            out[f"b{B}_agg_tok_s"] = round(B * 1000.0 / max(med_tp, 1e-6), 1)
        except Exception as e:
            out[f"b{B}_error"] = f"{type(e).__name__}: {e}"
            torch.cuda.empty_cache()
    return out


class _QuickLoRA(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scaling = alpha / r
        dev = base.weight.device
        self.A = nn.Parameter(torch.empty((r, base.in_features), device=dev, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros((base.out_features, r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        o = self.base(x)
        return o + (self.scaling * ((x.float() @ self.A.T) @ self.B.T)).to(o.dtype)

    @torch.no_grad()
    def merge(self) -> nn.Linear:
        W = self.base.weight.detach().float() + self.scaling * (self.B.detach() @ self.A.detach())
        nl = nn.Linear(self.base.in_features, self.base.out_features, bias=(self.base.bias is not None), device=W.device, dtype=self.base.weight.dtype)
        nl.weight.copy_(W.to(self.base.weight.dtype))
        if self.base.bias is not None:
            nl.bias.copy_(self.base.bias.detach().to(self.base.weight.dtype))
        return nl


def build_or_load_heal_teacher(model_id: str, cache_dir: str, n_seqs: int = 256, seq_len: int = 256) -> Dict[str, Any]:
    tc_path = os.path.join(cache_dir, "moe_heal_teacher.pt")
    if os.path.exists(tc_path):
        print(f"[heal-tc] Loading cached {tc_path}", flush=True)
        return torch.load(tc_path, weights_only=False)

    print(f"[heal-tc] Computing offline Top-64 teacher cache ({n_seqs}x{seq_len}) via hook-free streamer...", flush=True)
    t0 = time.time()
    m, tok = load_lfm25_hybrid(model_id, gpu_layers=18, dtype=torch.bfloat16)
    corpus = build_or_load_corpus(tok, cache_path=os.path.join(cache_dir, "lfm25_corpus_cache.pt"), cal_seqs=64, eval_seqs=16, seq_len=512, seed=42)
    # Use tail halves of calibration sequences reshaped cleanly to 256-tok chunks (disjoint from eval!)
    raw = corpus["cal"].reshape(-1, seq_len)
    perm = torch.randperm(raw.shape[0], generator=torch.Generator().manual_seed(99))[:n_seqs]
    ids = raw[perm].contiguous()

    N, T = ids.shape
    topk = 64
    tv = torch.empty((N, T - 1, topk), dtype=torch.float16)
    ti = torch.empty((N, T - 1, topk), dtype=torch.int32)
    pt = torch.empty((N, T - 1), dtype=torch.float16)
    with torch.no_grad():
        for s in range(0, N, 2):
            e = min(s + 2, N)
            logits = m(input_ids=ids[s:e].to("cuda"), use_cache=False).logits[:, :-1, :].float()
            lp = F.log_softmax(logits, dim=-1)
            v, i = lp.topk(topk, dim=-1)
            p_t = (1.0 - v.exp().sum(dim=-1).clamp(max=1.0)).clamp(min=0.0)
            tv[s:e] = v.to(torch.float16).cpu()
            ti[s:e] = i.to(torch.int32).cpu()
            pt[s:e] = p_t.to(torch.float16).cpu()
            if s % 64 == 0:
                print(f"  [heal-tc] {e}/{N} ({time.time()-t0:.1f}s)", flush=True)
    del m
    _free()
    payload = {"ids": ids, "tk_vals": tv, "tk_idxs": ti, "p_tail": pt, "topk": topk}
    torch.save(payload, tc_path)
    print(f"[saved] {tc_path} ({os.path.getsize(tc_path)/1024**2:.1f} MB) in {time.time()-t0:.1f}s", flush=True)
    return payload


def heal_reap_model(model, tok, htc: Dict[str, Any], tcache_eval: Dict[str, Any], total_steps: int = 60, micro_bs: int = 1, grad_accum: int = 8) -> Dict[str, Any]:
    for p in model.parameters():
        p.requires_grad_(False)
    n_wrapped = 0
    for ly in model.model.layers:
        if hasattr(ly, "self_attn"):
            for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
                if hasattr(ly.self_attn, name):
                    setattr(ly.self_attn, name, _QuickLoRA(getattr(ly.self_attn, name), r=16, alpha=32.0))
                    n_wrapped += 1
        if hasattr(ly, "conv"):
            for name in ("in_proj", "out_proj"):
                if hasattr(ly.conv, name):
                    setattr(ly.conv, name, _QuickLoRA(getattr(ly.conv, name), r=16, alpha=32.0))
                    n_wrapped += 1
        if hasattr(ly.feed_forward, "gate"):
            ly.feed_forward.gate.weight.requires_grad_(True)
        for nm in ("operator_norm", "ffn_norm"):
            mod = getattr(ly, nm, None)
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad_(True)
    if hasattr(model.model, "embedding_norm"):
        for p in model.model.embedding_norm.parameters():
            p.requires_grad_(True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    print(f"[heal-moe] Wrapped {n_wrapped} linears + routers + norms | trainable={n_train:,}", flush=True)

    model.eval()
    t0 = time.time()
    ev0 = eval_tier1_kl(model, tcache_eval)
    curve = [{"step": 0, "tier1": ev0}]
    print(f"  [heal-moe] step  0 | KL={ev0['mean_kl']:.4f} hcTop1={100*ev0['hiconf_top1_agree']:.2f}%", flush=True)

    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.train()

    opt = torch.optim.AdamW(trainable, lr=4e-4, betas=(0.9, 0.95), weight_decay=0.01)
    ids, tv_all, ti_all, pt_all = htc["ids"], htc["tk_vals"], htc["tk_idxs"], htc["p_tail"]
    N = ids.shape[0]
    rng = np.random.default_rng(42)
    order = rng.permutation(N)
    ptr = 0

    for step in range(1, total_steps + 1):
        prog = step / max(total_steps, 1)
        lr = 4e-4 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))) if step >= 6 else 4e-4 * (step / 6.0)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        sloss = 0.0
        for _ in range(grad_accum):
            if ptr + micro_bs > N:
                order = rng.permutation(N)
                ptr = 0
            idx = order[ptr : ptr + micro_bs]
            ptr += micro_bs
            x = ids[idx].to("cuda")
            tv_t = tv_all[idx].to("cuda", dtype=torch.float32)
            ti_t = ti_all[idx].to("cuda", dtype=torch.long)
            pt_t = pt_all[idx].to("cuda", dtype=torch.float32)
            logits = model(input_ids=x, use_cache=False).logits[:, :-1, :].float()
            lp_s = F.log_softmax(logits, dim=-1)
            lp_g = torch.gather(lp_s, dim=-1, index=ti_t)
            p_t = tv_t.exp()
            p_st = (1.0 - lp_g.exp().sum(dim=-1)).clamp(min=1e-6)
            loss_kl = ((p_t * (tv_t - lp_g)).sum(dim=-1) + pt_t * (pt_t.clamp(min=1e-6).log() - p_st.log())).clamp(min=0.0).mean()
            loss_ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
            loss = (0.9 * loss_kl + 0.1 * loss_ce) / grad_accum
            loss.backward()
            sloss += float(loss.item())
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        if step % 10 == 0 or step == 1:
            print(f"  [heal-moe] step {step:2d}/{total_steps} | loss={sloss:.4f} lr={lr:.2e} | {time.time()-t0:.0f}s", flush=True)
        if step in (total_steps // 2, total_steps):
            opt.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            model.eval()
            model.gradient_checkpointing_disable()
            model.config.use_cache = True
            with torch.no_grad():
                ev = eval_tier1_kl(model, tcache_eval)
            curve.append({"step": step, "tier1": ev})
            print(f"  [EVAL-moe] step {step:2d} | KL={ev['mean_kl']:.4f} hcTop1={100*ev['hiconf_top1_agree']:.2f}%", flush=True)
            if step < total_steps:
                try:
                    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                except TypeError:
                    model.gradient_checkpointing_enable()
                model.config.use_cache = False
                model.train()

    # Merge LoRA cleanly
    for ly in model.model.layers:
        if hasattr(ly, "self_attn"):
            for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
                mod = getattr(ly.self_attn, name, None)
                if isinstance(mod, _QuickLoRA):
                    setattr(ly.self_attn, name, mod.merge())
        if hasattr(ly, "conv"):
            for name in ("in_proj", "out_proj"):
                mod = getattr(ly.conv, name, None)
                if isinstance(mod, _QuickLoRA):
                    setattr(ly.conv, name, mod.merge())
    model.eval()
    return {"trainable_params": n_train, "total_steps": total_steps, "elapsed_sec": round(time.time() - t0, 1), "curve": curve}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MOE_MODEL_ID)
    parser.add_argument("--cache-dir", default=os.path.join(PROJ_DIR, "cache"))
    parser.add_argument("--out-dir", default=os.path.join(PROJ_DIR, "results", "phase5_moe"))
    parser.add_argument("--heal-steps", type=int, default=60)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(42)
    t_all = time.time()

    reap_stats = torch.load(os.path.join(args.cache_dir, "moe_reap_stats.pt"), weights_only=False)
    tcache = torch.load(os.path.join(args.cache_dir, "moe_teacher_eval.pt"), weights_only=False)
    mri = load_json(os.path.join(args.out_dir, "10_moe_mri.json"))
    base_niah = mri["calibration_and_collision"]["baseline_niah_2k"]

    res_path = os.path.join(args.out_dir, "12_moe_ablations.json")
    if args.resume and os.path.exists(res_path):
        results: Dict[str, Any] = load_json(res_path)
        print(f"[resume] Loaded {len(results['experiments'])} existing experiments: {list(results['experiments'].keys())}", flush=True)
    else:
        results = {"model": args.model, "baseline_bf16_gb": BASELINE_BF16_GB, "experiments": {}}

    def _record(key: str, data: Dict[str, Any]):
        results["experiments"][key] = data
        save_json(results, res_path)
        t1 = data["tier1"]
        ni = data.get("niah_2k", {})
        print(
            f"  => [{key}] {data['packed_gb']:.2f} GiB ({data['ratio']:.2f}x) | KL={t1['mean_kl']:.4f} "
            f"hcTop1={100*t1['hiconf_top1_agree']:.2f}% | NIAH s={100*ni.get('single_2048',0):.0f}% "
            f"4k={100*ni.get('multikey_4_2048',0):.0f}%",
            flush=True,
        )

    # M0: Baseline sanity record from E1
    if "M0_baseline" not in results["experiments"]:
        print("\n=== [M0_baseline] Sanity check ===", flush=True)
        _record("M0_baseline", {
            "note": "Unmodified LFM2.5-8B-A1B BF16",
            "packed_gb": BASELINE_BF16_GB,
            "ratio": 1.0,
            "active_experts_k": 4.0,
            "tier1": {"nan": False, "mean_kl": 0.0, "p99_kl": 0.0, "hiconf_top1_agree": 1.0, "top1_agree": 1.0},
            "niah_2k": base_niah,
        })

    # M1-M3: REAP 25%, 37.5%, 50% (all fit 100% permanently on RTX 5080!)
    for key, keep_e, gpu_flag in [
        ("M1_reap_25", 24, True),
        ("M2_reap_375", 20, True),
        ("M3_reap_50", 16, True),
    ]:
        if key in results["experiments"]:
            continue
        print(f"\n=== [{key}] REAP keep={keep_e}/32 ===", flush=True)
        m, tok = load_lfm25_hybrid(args.model, gpu_layers=0)
        info = apply_reap_pruning(m, reap_stats, keep_k_experts=keep_e)
        if gpu_flag:
            materialize_all_on_cuda(m)
        t1 = eval_tier1_kl(m, tcache)
        ni = _eval_niah_2k(m, tok)
        sp = _bench_gpu_speed(m)
        _record(key, {
            "note": f"REAP pruning ({keep_e}/32 experts)",
            "packed_gb": info["storage_gb"],
            "ratio": round(BASELINE_BF16_GB / info["storage_gb"], 3),
            "active_experts_k": 4.0,
            "reap_info": info,
            "tier1": t1,
            "niah_2k": ni,
            "speed_rtx5080": sp,
        })
        del m
        _free()

    # M4 & M4b: Adaptive Top-K (tau=0.85, tau=0.75)
    for key, tau in [("M4_adatk_85", 0.85), ("M4b_adatk_75", 0.75)]:
        print(f"\n=== [{key}] Adaptive Top-K tau={tau} ===", flush=True)
        m, tok = load_lfm25_hybrid(args.model, gpu_layers=18)
        atk = apply_adaptive_topk(m, tau=tau, min_k=2)
        t1 = eval_tier1_kl(m, tcache)
        avg_k = round(atk["get_avg_k"](), 3)
        ni = _eval_niah_2k(m, tok)
        _record(key, {
            "note": f"Adaptive Top-K (tau={tau}, min_k=2)",
            "packed_gb": BASELINE_BF16_GB,
            "ratio": 1.0,
            "active_experts_k": avg_k,
            "tier1": t1,
            "niah_2k": ni,
        })
        del m
        _free()

    # M5: TEAL-30% contextual activation sparsity
    print("\n=== [M5_teal_30] TEAL 30% contextual sparsity ===", flush=True)
    m, tok = load_lfm25_hybrid(args.model, gpu_layers=18)
    apply_teal_sparsity(m, sparsity=0.30)
    t1 = eval_tier1_kl(m, tcache)
    ni = _eval_niah_2k(m, tok)
    _record("M5_teal_30", {
        "note": "Training-free TEAL 30% magnitude sparsity",
        "packed_gb": BASELINE_BF16_GB,
        "ratio": 1.0,
        "active_experts_k": 4.0,
        "teal_keep_frac": 0.70,
        "tier1": t1,
        "niah_2k": ni,
    })
    del m
    _free()

    # M6: Pure W4_g128 on routed experts (spine untouched BF16)
    print("\n=== [M6_w4_g128] W4_g128 routed experts ===", flush=True)
    m, tok = load_lfm25_hybrid(args.model, gpu_layers=18)
    qi = apply_expert_quant_or_caldera(m, mode="w4_g128", baseline_bf16_gb=BASELINE_BF16_GB)
    t1 = eval_tier1_kl(m, tcache)
    ni = _eval_niah_2k(m, tok)
    _record("M6_w4_g128", {
        "note": "W4_g128 symmetric on routed experts (spine BF16)",
        "packed_gb": qi["packed_gb"],
        "ratio": qi["ratio_vs_baseline_bf16"],
        "active_experts_k": 4.0,
        "quant_info": qi,
        "tier1": t1,
        "niah_2k": ni,
    })
    del m
    _free()

    # M7: CALDERA 2-bit (Q2_g64 + per-expert rank-32 BF16 SVD) on routed experts
    print("\n=== [M7_caldera_2b] CALDERA 2-bit (Q2_g64 + r32 SVD) ===", flush=True)
    m, tok = load_lfm25_hybrid(args.model, gpu_layers=18)
    qi = apply_expert_quant_or_caldera(m, mode="caldera_2b", svd_rank=32, baseline_bf16_gb=BASELINE_BF16_GB)
    t1 = eval_tier1_kl(m, tcache)
    ni = _eval_niah_2k(m, tok)
    _record("M7_caldera_2b", {
        "note": "CALDERA 2-bit (Q2_g64 + r32 SVD) on routed experts",
        "packed_gb": qi["packed_gb"],
        "ratio": qi["ratio_vs_baseline_bf16"],
        "active_experts_k": 4.0,
        "quant_info": qi,
        "tier1": t1,
        "niah_2k": ni,
    })
    del m
    _free()

    # M8: DeepSeek-V4.1-Flash Path B Micro-Twin: REAP-25% (24e) x CALDERA-2b x AdaTopK(0.85)
    print("\n=== [M8_path_b_combo] REAP-25% + CALDERA-2b + AdaTopK(0.85) ===", flush=True)
    m, tok = load_lfm25_hybrid(args.model, gpu_layers=0)
    ri = apply_reap_pruning(m, reap_stats, keep_k_experts=24)
    materialize_all_on_cuda(m)
    qi = apply_expert_quant_or_caldera(m, mode="caldera_2b", svd_rank=32, baseline_bf16_gb=BASELINE_BF16_GB)
    atk = apply_adaptive_topk(m, tau=0.85, min_k=2)
    t1 = eval_tier1_kl(m, tcache)
    avg_k = round(atk["get_avg_k"](), 3)
    ni = _eval_niah_2k(m, tok)
    _record("M8_path_b_combo", {
        "note": "Path B Micro-Twin: REAP-25% + CALDERA-2b + AdaTopK(0.85)",
        "packed_gb": qi["packed_gb"],
        "ratio": qi["ratio_vs_baseline_bf16"],
        "active_experts_k": avg_k,
        "reap_info": ri,
        "quant_info": qi,
        "tier1": t1,
        "niah_2k": ni,
    })
    del m
    _free()

    # M9: Fast 60-step self-distilled LoRA + router healing on REAP-37.5% (10.35 GiB -> 100% RTX 5080!)
    print(f"\n=== [M9_reap375_healed] Healing REAP-37.5% ({args.heal_steps} steps) ===", flush=True)
    htc = build_or_load_heal_teacher(args.model, args.cache_dir, n_seqs=256, seq_len=256)
    m, tok = load_lfm25_hybrid(args.model, gpu_layers=0)
    ri = apply_reap_pruning(m, reap_stats, keep_k_experts=20)
    materialize_all_on_cuda(m)
    try:
        hlog = heal_reap_model(m, tok, htc, tcache, total_steps=args.heal_steps, micro_bs=1, grad_accum=8)
        t1_final = eval_tier1_kl(m, tcache)
        ni_final = _eval_niah_2k(m, tok)
        _record("M9_reap375_healed", {
            "note": f"REAP-37.5% + {args.heal_steps}-step LoRA(r=16)+router KL healing",
            "packed_gb": ri["storage_gb"],
            "ratio": round(BASELINE_BF16_GB / ri["storage_gb"], 3),
            "active_experts_k": 4.0,
            "heal_log": hlog,
            "tier1": t1_final,
            "niah_2k": ni_final,
        })
    except torch.cuda.OutOfMemoryError:
        print("[M9] OOM on REAP-37.5% — falling back to healing REAP-50% (8.54 GiB)...", flush=True)
        del m
        _free()
        m, tok = load_lfm25_hybrid(args.model, gpu_layers=0)
        ri50 = apply_reap_pruning(m, reap_stats, keep_k_experts=16)
        materialize_all_on_cuda(m)
        hlog = heal_reap_model(m, tok, htc, tcache, total_steps=args.heal_steps, micro_bs=1, grad_accum=8)
        t1_final = eval_tier1_kl(m, tcache)
        ni_final = _eval_niah_2k(m, tok)
        _record("M9_reap50_healed", {
            "note": f"REAP-50% + {args.heal_steps}-step LoRA(r=16)+router KL healing",
            "packed_gb": ri50["storage_gb"],
            "ratio": round(BASELINE_BF16_GB / ri50["storage_gb"], 3),
            "active_experts_k": 4.0,
            "heal_log": hlog,
            "tier1": t1_final,
            "niah_2k": ni_final,
        })
    del m
    _free()

    results["elapsed_sec"] = round(time.time() - t_all, 1)
    save_json(results, res_path)

    # Markdown report
    lines = [
        "# Stage E3: End-to-End `LiquidAI/LFM2.5-8B-A1B` MoE Ablations & Path B Micro-Twin",
        "",
        "| Experiment | Packed GiB | Ratio vs BF16 | Avg-K | Mean KL | hcTop1 | NIAH 2K Single | NIAH 2K 4-Key |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, d in results["experiments"].items():
        t1 = d["tier1"]
        ni = d.get("niah_2k", {})
        lines.append(
            f"| `{k}` | {d['packed_gb']:.2f} | {d['ratio']:.2f}x | {d.get('active_experts_k', 4.0):.2f} | "
            f"{t1['mean_kl']:.4f} | {100*t1['hiconf_top1_agree']:.2f}% | "
            f"{100*ni.get('single_2048',0):.1f}% | {100*ni.get('multikey_4_2048',0):.1f}% |"
        )
    md_path = os.path.join(args.out_dir, "12_moe_ablations_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[saved] {md_path} | Total elapsed={results['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
