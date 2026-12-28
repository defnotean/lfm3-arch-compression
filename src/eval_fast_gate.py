import gc
import importlib.util
import os
import random
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from transformers import DynamicCache


def precompute_teacher_targets(model, eval_ids: torch.Tensor, batch_size: int = 4, topk: int = 128) -> Dict[str, Any]:
    """Memory-safe Top-K teacher target cache (<16 MB RAM instead of 4+ GB on Colab Standard)."""
    print(f"[gate] Precomputing Top-{topk} teacher targets on {len(eval_ids)}x{eval_ids.shape[1]} tokens...", flush=True)
    tk_vals, tk_idxs, top1s, hiconfs, p_tails = [], [], [], [], []
    with torch.no_grad():
        for s in range(0, len(eval_ids), batch_size):
            batch = eval_ids[s : s + batch_size].to("cuda")
            logits = model(input_ids=batch, use_cache=False).logits[:, :-1, :].float()
            lp = F.log_softmax(logits, dim=-1)
            tv, ti = lp.topk(topk, dim=-1)
            p_sum = tv.exp().sum(dim=-1).clamp(max=1.0)
            pt = (1.0 - p_sum).clamp(min=0.0)
            tk_vals.append(tv.to(torch.float16).cpu())
            tk_idxs.append(ti.to(torch.int32).cpu())
            p_tails.append(pt.to(torch.float16).cpu())
            top1s.append(ti[..., 0].to(torch.int32).cpu())
            hiconfs.append((tv[..., 0].exp() >= 0.80).cpu())
    return {
        "eval_ids": eval_ids,
        "batch_size": batch_size,
        "topk": topk,
        "tk_vals": tk_vals,
        "tk_idxs": tk_idxs,
        "p_tails": p_tails,
        "top1s": top1s,
        "hiconfs": hiconfs,
    }


def eval_tier1_kl(model, tcache: Dict[str, Any]) -> Dict[str, Any]:
    eval_ids = tcache["eval_ids"]
    bs = tcache["batch_size"]
    kl_chunks, jsd_chunks = [], []
    t1_ok = t5_ok = hc_ok = t_tot = hc_tot = 0
    nan_flag = False

    with torch.no_grad():
        for bi, s in enumerate(range(0, len(eval_ids), bs)):
            batch = eval_ids[s : s + bs].to("cuda")
            logits = model(input_ids=batch, use_cache=False).logits[:, :-1, :].float()
            if not torch.isfinite(logits).all():
                nan_flag = True
                break
            lp_m = F.log_softmax(logits, dim=-1)
            tv_t = tcache["tk_vals"][bi].to("cuda", dtype=torch.float32)
            ti_t = tcache["tk_idxs"][bi].to("cuda", dtype=torch.long)
            p_tail_t = tcache["p_tails"][bi].to("cuda", dtype=torch.float32)

            lp_m_gather = torch.gather(lp_m, dim=-1, index=ti_t)
            p_t = tv_t.exp()
            p_m_gather = lp_m_gather.exp()
            # Lumped-tail KL (exact on Top-K + residual bucket)
            p_tail_m = (1.0 - p_m_gather.sum(dim=-1)).clamp(min=1e-12)
            kl_head = (p_t * (tv_t - lp_m_gather)).sum(dim=-1)
            kl_tail = p_tail_t * (p_tail_t.clamp(min=1e-12).log() - p_tail_m.log())
            kl = (kl_head + kl_tail).clamp(min=0.0)

            m_head = 0.5 * (p_t + p_m_gather).clamp(min=1e-12)
            lm_head = m_head.log()
            m_tail = 0.5 * (p_tail_t + p_tail_m).clamp(min=1e-12)
            lm_tail = m_tail.log()
            jsd_t = (p_t * (tv_t - lm_head)).sum(dim=-1) + p_tail_t * (p_tail_t.clamp(min=1e-12).log() - lm_tail)
            jsd_m = (p_m_gather * (lp_m_gather - lm_head)).sum(dim=-1) + p_tail_m * (p_tail_m.log() - lm_tail)
            jsd = (0.5 * (jsd_t + jsd_m)).clamp(min=0.0)

            kl_chunks.append(kl.reshape(-1).cpu().numpy())
            jsd_chunks.append(jsd.reshape(-1).cpu().numpy())

            top5_m = lp_m.topk(5, dim=-1).indices.cpu()
            t1_m = top5_m[..., 0].to(torch.int32)
            t1_t = tcache["top1s"][bi]
            hc = tcache["hiconfs"][bi]
            eq = t1_m == t1_t
            in5 = (top5_m == t1_t.unsqueeze(-1)).any(dim=-1)

            t1_ok += int(eq.sum().item())
            t5_ok += int(in5.sum().item())
            hc_ok += int((eq & hc).sum().item())
            t_tot += int(eq.numel())
            hc_tot += int(hc.sum().item())

    if nan_flag:
        return {"nan": True, "mean_kl": 999.0}

    kl_all = np.concatenate(kl_chunks)
    jsd_all = np.concatenate(jsd_chunks)
    return {
        "nan": False,
        "kl_method": f"top{tcache['topk']}_lumped_tail",
        "mean_kl": round(float(kl_all.mean()), 5),
        "median_kl": round(float(np.median(kl_all)), 5),
        "p95_kl": round(float(np.percentile(kl_all, 95)), 5),
        "p99_kl": round(float(np.percentile(kl_all, 99)), 5),
        "mean_jsd": round(float(jsd_all.mean()), 5),
        "top1_agree": round(t1_ok / max(t_tot, 1), 5),
        "top1_in_top5": round(t5_ok / max(t_tot, 1), 5),
        "hiconf_top1_agree": round(hc_ok / max(hc_tot, 1), 5),
    }


def eval_greedy_fdt(model, tokenizer, refs_subset: List[Dict[str, Any]], max_new_tokens: int = 48) -> Dict[str, Any]:
    exact = 0
    fdts = []
    overlaps = []
    for r in refs_subset:
        inp = tokenizer(r["formatted_prompt"], add_special_tokens=False, return_tensors="pt").to("cuda")
        ref_ids = r["gen_ids"][:max_new_tokens]
        with torch.no_grad():
            out = model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen_ids = out[0][inp["input_ids"].shape[1] :].cpu().tolist()[:max_new_tokens]
        m = min(len(ref_ids), len(gen_ids))
        if ref_ids == gen_ids:
            exact += 1
            fdts.append(m)
            overlaps.append(1.0)
        else:
            fdt = m
            for idx in range(m):
                if ref_ids[idx] != gen_ids[idx]:
                    fdt = idx
                    break
            fdts.append(fdt)
            s_ref, s_gen = set(ref_ids), set(gen_ids)
            overlaps.append(len(s_ref & s_gen) / max(len(s_ref | s_gen), 1))
    return {
        "n_prompts": len(refs_subset),
        "exact_match": round(exact / max(len(refs_subset), 1), 4),
        "mean_fdt": round(float(np.mean(fdts)), 2),
        "avg_token_jaccard": round(float(np.mean(overlaps)), 4),
    }


def eval_niah_fast(model, tokenizer) -> Dict[str, Any]:
    b04_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "04_baseline_capabilities.py")
    spec = importlib.util.spec_from_file_location("b04", b04_path)
    b04 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b04)
    res = b04.run_niah_suite(
        model,
        tokenizer,
        lengths=[2048, 8192],
        depths=[0.2, 0.5, 0.8],
        trials=2,
    )
    return {
        "single_overall": res["single_overall"],
        "single_2048": res["single"]["2048"]["acc"],
        "single_8192": res["single"]["8192"]["acc"],
        "multikey_4_overall": res["multikey_4_overall"],
        "multikey_4_2048": res["multikey_4"]["2048"]["acc"],
        "multikey_4_8192": res["multikey_4"]["8192"]["acc"],
    }


def eval_speed_fast(model, L: int = 512, T_gen: int = 32) -> Dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    w_mb = torch.cuda.memory_allocated() / (1024**2)

    out: Dict[str, Any] = {"weights_vram_mb": round(w_mb, 1)}
    for B in (1, 16):
        prompt = torch.randint(1000, 50000, (B, L), device="cuda", dtype=torch.long)
        torch.cuda.reset_peak_memory_stats()
        pf_ms, tpot_ms = [], []
        try:
            with torch.no_grad():
                for it in range(4):  # 1 warmup + 3 timed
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
                        o_s = model(input_ids=nxt, past_key_values=cache, use_cache=True)
                        nxt = o_s.logits[:, -1:, :].argmax(dim=-1)
                    d1.record()
                    torch.cuda.synchronize()
                    tp_t = d0.elapsed_time(d1) / T_gen
                    if it >= 1:
                        pf_ms.append(pf_t)
                        tpot_ms.append(tp_t)
                    del cache, o, o_s, nxt
            med_tp = float(np.median(tpot_ms))
            out[f"b{B}_ttft_ms"] = round(float(np.median(pf_ms)), 2)
            out[f"b{B}_tpot_ms"] = round(med_tp, 3)
            out[f"b{B}_per_user_tok_s"] = round(1000.0 / max(med_tp, 1e-6), 2)
            out[f"b{B}_agg_tok_s"] = round(B * 1000.0 / max(med_tp, 1e-6), 1)
            out[f"b{B}_peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
        except Exception as e:
            out[f"b{B}_error"] = f"{type(e).__name__}: {e}"
            torch.cuda.empty_cache()
    return out


def evaluate_candidate(
    model,
    tokenizer,
    tcache: Dict[str, Any],
    refs_subset: Optional[List[Dict[str, Any]]] = None,
    run_niah: bool = True,
    run_speed: bool = True,
    run_greedy: bool = True,
) -> Dict[str, Any]:
    t0 = time.time()
    res: Dict[str, Any] = {}
    res["tier1"] = eval_tier1_kl(model, tcache)
    if not res["tier1"]["nan"]:
        if run_greedy and refs_subset:
            res["greedy"] = eval_greedy_fdt(model, tokenizer, refs_subset, max_new_tokens=48)
        if run_niah:
            res["niah"] = eval_niah_fast(model, tokenizer)
        if run_speed:
            res["speed"] = eval_speed_fast(model, L=512, T_gen=32)
    res["eval_sec"] = round(time.time() - t0, 1)
    return res
