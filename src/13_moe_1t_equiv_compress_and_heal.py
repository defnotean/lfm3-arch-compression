"""Stage F1-Clean: Zero-Leakage 1T / DeepSeek-V4.1-Flash equivalent compression on LiquidAI/LFM2.5-8B-A1B.

STRICT ANTI-BENCHMAXXING HYGIENE:
  - ZERO openai/gsm8k, ZERO synthetic passkey/NIAH templates, ZERO eval benchmark train splits!
  - Calibration, eval, and healing use ONLY pure-generic text:
      60% FineWeb-Edu (sample-10BT) + 25% Python code instructions + 15% UltraChat SFT
    with strictly disjoint front (cal), middle (eval), and tail (healing) slices.

Compresses 15.773 GiB BF16 -> ~1.95 GiB REAL bit-packed checkpoint on disk:
  - REAP-50% (16/32 experts = 352/704, 2.00x structural cut) calibrated on pure-generic text
  - Conditioned Block-128 Cholesky GPTQ-2bit (group=64, damp=0.10 -> 2.50 bpw)
  - Norm-guarded Activation-Weighted CALDERA rank-24 (~0.33 bpw -> ~11.3x experts / ~3.0x beyond MXFP4!)
  - Near-lossless PackedQ8Linear (8.125 bpw) dense spine + PackedQ8Embedding tied embeddings
  - 250-step self-distilled CALDERA + router + spine LoRA healing (2.05M pure-generic tokens)
"""
import argparse
import gc
import importlib.util
import math
import os
import random
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import DynamicCache

from common import (
    _fetch_chat_texts,
    _fetch_code_texts,
    _fetch_prose_texts,
    _pack_to_chunks,
    save_json,
    set_seed,
)
from eval_fast_gate import eval_tier1_kl
from moe_caldera import (
    PackedCalderaExperts,
    PackedQ8Embedding,
    PackedQ8Linear,
    PackedQ8LMHead,
    _get_mod,
    _set_mod,
    _spine_linear_specs,
    caldera_aw_svd,
    gptq_quantize_2bit,
    load_packed_lfm25,
    save_packed_lfm25,
)
from moe_utils import (
    MOE_MODEL_ID,
    apply_adaptive_topk,
    load_lfm25_hybrid,
    materialize_all_on_cuda,
    unwrap_layer,
)

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(SRC_DIR)
BASELINE_BF16_GB = 15.773
ORIG_EXPERTS_BF16_GB = 14.437  # 91.53% of 15.773 GiB


def _free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def build_pure_generic_corpora(
    tok,
    cache_dir: str,
    cal_seqs: int = 64,
    eval_seqs: int = 16,
    heal_seqs: int = 1024,
    seq_len: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strictly disjoint pure-generic corpora (60% FineWeb-Edu, 25% Python, 15% UltraChat).

    ZERO gsm8k, ZERO synthetic passkey/NIAH templates, ZERO eval benchmark train splits!
    """
    ce_path = os.path.join(cache_dir, "lfm25_generic_cal_eval.pt")
    h_path = os.path.join(cache_dir, "lfm25_generic_heal_1024.pt")
    if os.path.exists(ce_path) and os.path.exists(h_path):
        print(f"[GenericData] Loading cached {ce_path} & {h_path}", flush=True)
        ce = torch.load(ce_path, weights_only=False)
        h = torch.load(h_path, weights_only=False)
        return ce["cal"], ce["eval"], h

    total_seqs = cal_seqs + eval_seqs + heal_seqs
    n_p = int(round(total_seqs * 0.60))
    n_c = int(round(total_seqs * 0.25))
    n_ch = total_seqs - (n_p + n_c)

    print(f"[GenericData] Fetching pure-generic text (ZERO gsm8k / ZERO passkeys): prose={n_p}, code={n_c}, chat={n_ch} seqs x {seq_len}...", flush=True)
    p_texts, p_src = _fetch_prose_texts(int(n_p * seq_len * 5.2) + 80000)
    c_texts, c_src = _fetch_code_texts(int(n_c * seq_len * 5.2) + 80000)
    ch_texts, ch_src = _fetch_chat_texts(tok, int(n_ch * seq_len * 5.2) + 80000)

    p_all = _pack_to_chunks(p_texts, tok, n_p, seq_len)
    c_all = _pack_to_chunks(c_texts, tok, n_c, seq_len)
    ch_all = _pack_to_chunks(ch_texts, tok, n_ch, seq_len)

    def _split(t: torch.Tensor, n_cal: int, n_ev: int):
        return t[:n_cal], t[n_cal : n_cal + n_ev], t[n_cal + n_ev :]

    p_cal, p_ev, p_hl = _split(p_all, int(round(cal_seqs * 0.60)), int(round(eval_seqs * 0.60)))
    c_cal, c_ev, c_hl = _split(c_all, int(round(cal_seqs * 0.25)), int(round(eval_seqs * 0.25)))
    ch_cal, ch_ev, ch_hl = _split(ch_all, cal_seqs - len(p_cal) - len(c_cal), eval_seqs - len(p_ev) - len(c_ev))

    cal_ids = torch.cat([p_cal, c_cal, ch_cal], dim=0).contiguous()
    eval_ids = torch.cat([p_ev, c_ev, ch_ev], dim=0).contiguous()
    heal_ids = torch.cat([p_hl, c_hl, ch_hl], dim=0).contiguous()
    perm = torch.randperm(heal_ids.shape[0], generator=torch.Generator().manual_seed(42))
    heal_ids = heal_ids[perm].contiguous()

    os.makedirs(cache_dir, exist_ok=True)
    torch.save({
        "cal": cal_ids,
        "eval": eval_ids,
        "sources": {"prose": p_src, "code": c_src, "chat": ch_src},
        "zero_leakage": True,
    }, ce_path)
    torch.save(heal_ids, h_path)
    print(f"[saved] generic cal={tuple(cal_ids.shape)}, eval={tuple(eval_ids.shape)}, heal={tuple(heal_ids.shape)}", flush=True)
    return cal_ids, eval_ids, heal_ids


@torch.no_grad()
def compute_generic_reap_and_eval_teacher(
    model_id: str,
    cal_ids: torch.Tensor,
    eval_ids: torch.Tensor,
    cache_dir: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    reap_p = os.path.join(cache_dir, "lfm25_generic_reap.pt")
    tc_p = os.path.join(cache_dir, "lfm25_generic_teacher_eval.pt")
    if os.path.exists(reap_p) and os.path.exists(tc_p):
        print(f"[GenericCal] Loading cached {reap_p} & {tc_p}", flush=True)
        return torch.load(reap_p, weights_only=False), torch.load(tc_p, weights_only=False)

    print("[GenericCal] Running hook-free streaming REAP calibration + eval teacher targets...", flush=True)
    t0 = time.time()
    m, _ = load_lfm25_hybrid(model_id, gpu_layers=18, dtype=torch.bfloat16)
    moe_layers = [i for i, ly in enumerate(m.model.layers) if hasattr(unwrap_layer(ly).feed_forward, "experts")]
    n_moe, n_exp = len(moe_layers), m.config.num_experts
    reap_sum = np.zeros((n_moe, n_exp), dtype=np.float64)
    freq_cnt = np.zeros((n_moe, n_exp), dtype=np.int64)
    orig_fwds = {}

    for row_i, li in enumerate(moe_layers):
        blk = unwrap_layer(m.model.layers[li]).feed_forward
        orig_fwds[li] = blk.experts.forward

        def _make_reap_hk(ri: int, blk_mod):
            def _hk(hidden_states, top_k_index, top_k_weights):
                out = torch.zeros_like(hidden_states)
                exp = blk_mod.experts
                mask = F.one_hot(top_k_index, num_classes=exp.num_experts + 1).permute(2, 1, 0)
                hits = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
                for e_t in hits:
                    e = int(e_t[0].item())
                    if e == exp.num_experts:
                        continue
                    pos, tid = torch.where(mask[e])
                    cx = hidden_states[tid]
                    gate, up = F.linear(cx, exp.gate_up_proj[e]).chunk(2, dim=-1)
                    ch = exp.act_fn(gate) * up
                    cy = F.linear(ch, exp.down_proj[e])
                    tw = top_k_weights[tid, pos]
                    reap_sum[ri, e] += float((tw.float() * cy.float().norm(dim=-1)).sum().item())
                    freq_cnt[ri, e] += int(tid.numel())
                    out.index_add_(0, tid, (cy * tw[:, None]).to(out.dtype))
                return out
            return _hk

        blk.experts.forward = _make_reap_hk(row_i, blk)

    for s in range(len(cal_ids)):
        m(input_ids=cal_ids[s : s + 1].to("cuda"), use_cache=False)

    for li, fn in orig_fwds.items():
        unwrap_layer(m.model.layers[li]).feed_forward.experts.forward = fn

    # Health check across all 22 MoE layers
    assert (freq_cnt.min(axis=1) > 0).all() and np.isfinite(reap_sum).all(), "REAP health check failed!"
    print(f"[GenericCal] All 22 MoE layers healthy! ({time.time()-t0:.1f}s)", flush=True)

    reap_payload = {"moe_layers": moe_layers, "reap_sum": reap_sum, "freq_cnt": freq_cnt}
    torch.save(reap_payload, reap_p)

    # Precompute Top-128 generic eval teacher targets
    tk_vals, tk_idxs, top1s, hiconfs, p_tails = [], [], [], [], []
    for s in range(len(eval_ids)):
        logits = m(input_ids=eval_ids[s : s + 1].to("cuda"), use_cache=False).logits[:, :-1, :].float()
        lp = F.log_softmax(logits, dim=-1)
        tv, ti = lp.topk(128, dim=-1)
        pt = (1.0 - tv.exp().sum(dim=-1).clamp(max=1.0)).clamp(min=0.0)
        tk_vals.append(tv.to(torch.float16).cpu())
        tk_idxs.append(ti.to(torch.int32).cpu())
        p_tails.append(pt.to(torch.float16).cpu())
        top1s.append(ti[..., 0].to(torch.int32).cpu())
        hiconfs.append((tv[..., 0].exp() >= 0.80).cpu())

    tcache = {
        "eval_ids": eval_ids,
        "batch_size": 1,
        "topk": 128,
        "tk_vals": tk_vals,
        "tk_idxs": tk_idxs,
        "p_tails": p_tails,
        "top1s": top1s,
        "hiconfs": hiconfs,
    }
    torch.save(tcache, tc_p)
    del m
    _free()
    print(f"[saved] {reap_p} & {tc_p} ({time.time()-t0:.1f}s)", flush=True)
    return reap_payload, tcache


def build_or_load_generic_teacher_1024(model_id: str, train_ids: torch.Tensor, cache_path: str) -> Dict[str, Any]:
    if os.path.exists(cache_path):
        print(f"[F1:Teacher] Loading cached {cache_path}", flush=True)
        return torch.load(cache_path, weights_only=False)

    print(f"[F1:Teacher] Computing pure-generic Top-64 teacher cache for {tuple(train_ids.shape)}...", flush=True)
    t0 = time.time()
    m, _ = load_lfm25_hybrid(model_id, gpu_layers=18, dtype=torch.bfloat16)
    N, T = train_ids.shape
    topk = 64
    tv = torch.empty((N, T - 1, topk), dtype=torch.float16)
    ti = torch.empty((N, T - 1, topk), dtype=torch.int32)
    pt = torch.empty((N, T - 1), dtype=torch.float16)
    with torch.no_grad():
        for s in range(0, N, 2):
            e = min(s + 2, N)
            logits = m(input_ids=train_ids[s:e].to("cuda"), use_cache=False).logits[:, :-1, :].float()
            lp = F.log_softmax(logits, dim=-1)
            v, i = lp.topk(topk, dim=-1)
            p_t = (1.0 - v.exp().sum(dim=-1).clamp(max=1.0)).clamp(min=0.0)
            tv[s:e] = v.to(torch.float16).cpu()
            ti[s:e] = i.to(torch.int32).cpu()
            pt[s:e] = p_t.to(torch.float16).cpu()
            if (s // 2) % 64 == 0:
                print(f"  [F1:Teacher] {e}/{N} ({time.time()-t0:.1f}s)", flush=True)
    del m
    _free()
    payload = {"tk_vals": tv, "tk_idxs": ti, "p_tail": pt, "topk": topk}
    torch.save(payload, cache_path)
    print(f"[saved] {cache_path} ({os.path.getsize(cache_path)/1024**2:.1f} MB) in {time.time()-t0:.1f}s", flush=True)
    return payload


def apply_unif_reap50(model, reap_stats: Dict[str, Any], keep_e: int = 16) -> Dict[str, Any]:
    moe_layers = list(reap_stats["moe_layers"])
    reap_sum = np.asarray(reap_stats["reap_sum"], dtype=np.float64)
    total_kept = 0
    with torch.no_grad():
        for row_i, li in enumerate(moe_layers):
            total_kept += keep_e
            blk = unwrap_layer(model.model.layers[li]).feed_forward
            keep_idx = torch.tensor(np.sort(np.argsort(reap_sum[row_i])[::-1][:keep_e]).copy(), dtype=torch.long)
            blk.experts.gate_up_proj = nn.Parameter(blk.experts.gate_up_proj.data[keep_idx.to(blk.experts.gate_up_proj.device)].contiguous(), requires_grad=False)
            blk.experts.down_proj = nn.Parameter(blk.experts.down_proj.data[keep_idx.to(blk.experts.down_proj.device)].contiguous(), requires_grad=False)
            blk.gate.weight = nn.Parameter(blk.gate.weight.data[keep_idx.to(blk.gate.weight.device)].contiguous(), requires_grad=False)
            if getattr(blk, "use_expert_bias", False) and hasattr(blk, "expert_bias"):
                blk.expert_bias = nn.Buffer(blk.expert_bias.data[keep_idx.to(blk.expert_bias.device)].contiguous())
            blk.experts.num_experts = keep_e
            blk.gate.num_experts = keep_e
    return {"total_kept": total_kept, "orig_total": len(moe_layers) * 32, "cut_pct": round(100.0 * (1.0 - total_kept / (len(moe_layers) * 32)), 2)}


@torch.no_grad()
def collect_and_pack_caldera(model, cal_ids: torch.Tensor, rank: int = 24, group_size: int = 64, damp_frac: float = 0.10) -> Dict[str, Any]:
    t0 = time.time()
    moe_layers = [i for i, ly in enumerate(model.model.layers) if hasattr(unwrap_layer(ly).feed_forward, "experts")]
    d_h = model.config.hidden_size
    d_ff = model.config.moe_intermediate_size
    print(f"[F1:GPTQ+CALDERA] Packing r={rank}, g={group_size}, damp={damp_frac} on {len(moe_layers)} MoE layers...", flush=True)

    packed_expert_bytes = 0
    kept_counts: Dict[str, int] = {}

    for c0 in range(0, len(moe_layers), 6):
        chunk = moe_layers[c0 : c0 + 6]
        H_gu_exp: Dict[int, List[torch.Tensor]] = {}
        H_dn_exp: Dict[int, List[torch.Tensor]] = {}
        H_gu_lay: Dict[int, torch.Tensor] = {}
        H_dn_lay: Dict[int, torch.Tensor] = {}
        cnt_exp: Dict[int, List[int]] = {}
        cnt_lay: Dict[int, int] = {}
        orig_fwds = {}

        for li in chunk:
            blk = unwrap_layer(model.model.layers[li]).feed_forward
            E = blk.experts.num_experts
            H_gu_exp[li] = [torch.zeros((d_h, d_h), device="cpu", dtype=torch.float32) for _ in range(E)]
            H_dn_exp[li] = [torch.zeros((d_ff, d_ff), device="cpu", dtype=torch.float32) for _ in range(E)]
            H_gu_lay[li] = torch.zeros((d_h, d_h), device="cuda", dtype=torch.float32)
            H_dn_lay[li] = torch.zeros((d_ff, d_ff), device="cuda", dtype=torch.float32)
            cnt_exp[li] = [0] * E
            cnt_lay[li] = 0
            orig_fwds[li] = blk.experts.forward

            def _make_hk(layer_idx: int, blk_mod):
                def _hk(hidden_states, top_k_index, top_k_weights):
                    out = torch.zeros_like(hidden_states)
                    exp = blk_mod.experts
                    mask = F.one_hot(top_k_index, num_classes=exp.num_experts + 1).permute(2, 1, 0)
                    hits = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
                    for e_t in hits:
                        e = int(e_t[0].item())
                        if e == exp.num_experts:
                            continue
                        pos, tid = torch.where(mask[e])
                        cx = hidden_states[tid]
                        xf = cx.float()
                        g_gu = xf.T @ xf
                        H_gu_lay[layer_idx].add_(g_gu)
                        H_gu_exp[layer_idx][e].add_(g_gu.cpu())

                        gate, up = F.linear(cx, exp.gate_up_proj[e]).chunk(2, dim=-1)
                        ch = exp.act_fn(gate) * up
                        hf = ch.float()
                        g_dn = hf.T @ hf
                        H_dn_lay[layer_idx].add_(g_dn)
                        H_dn_exp[layer_idx][e].add_(g_dn.cpu())

                        n_t = int(tid.numel())
                        cnt_exp[layer_idx][e] += n_t
                        cnt_lay[layer_idx] += n_t
                        cy = F.linear(ch, exp.down_proj[e]) * top_k_weights[tid, pos, None]
                        out.index_add_(0, tid, cy.to(out.dtype))
                    return out
                return _hk

            blk.experts.forward = _make_hk(li, blk)

        for s in range(0, len(cal_ids), 2):
            model(input_ids=cal_ids[s : s + 2].to("cuda"), use_cache=False)

        for li in chunk:
            blk = unwrap_layer(model.model.layers[li]).feed_forward
            blk.experts.forward = orig_fwds[li]
            exp = blk.experts
            E = exp.num_experts
            kept_counts[str(li)] = E
            hl_gu = H_gu_lay.pop(li) / max(cnt_lay[li], 1)
            hl_dn = H_dn_lay.pop(li) / max(cnt_lay[li], 1)

            packed = PackedCalderaExperts(
                num_experts=E,
                hidden_dim=d_h,
                intermediate_dim=d_ff,
                rank=rank,
                group_size=group_size,
                factor_dtype=torch.float32,
            ).to("cuda")

            for e in range(E):
                he_gu = H_gu_exp[li][e].to("cuda") / max(cnt_exp[li][e], 1)
                he_dn = H_dn_exp[li][e].to("cuda") / max(cnt_exp[li][e], 1)
                H_gu = (0.7 * he_gu + 0.3 * hl_gu) if cnt_exp[li][e] >= 64 else hl_gu
                H_dn = (0.7 * he_dn + 0.3 * hl_dn) if cnt_exp[li][e] >= 64 else hl_dn

                W_gu = exp.gate_up_proj.data[e].to("cuda", dtype=torch.float32)
                Wq_gu, pk_gu, sc_gu, zr_gu, L_gu = gptq_quantize_2bit(W_gu, H_gu, group_size=group_size, block_size=128, damp_frac=damp_frac)
                Lg, Rg = caldera_aw_svd(W_gu - Wq_gu, L_gu, rank=rank)
                packed.gu_packed[e].copy_(pk_gu)
                packed.gu_scales[e].copy_(sc_gu)
                packed.gu_zeros[e].copy_(zr_gu)
                packed.gu_L.data[e].copy_(Lg)
                packed.gu_R.data[e].copy_(Rg)

                W_dn = exp.down_proj.data[e].to("cuda", dtype=torch.float32)
                Wq_dn, pk_dn, sc_dn, zr_dn, L_dn = gptq_quantize_2bit(W_dn, H_dn, group_size=group_size, block_size=128, damp_frac=damp_frac)
                Ld, Rd = caldera_aw_svd(W_dn - Wq_dn, L_dn, rank=rank)
                packed.dn_packed[e].copy_(pk_dn)
                packed.dn_scales[e].copy_(sc_dn)
                packed.dn_zeros[e].copy_(zr_dn)
                packed.dn_L.data[e].copy_(Ld)
                packed.dn_R.data[e].copy_(Rd)

            blk.experts = packed
            packed_expert_bytes += packed.exact_packed_bytes(factor_bytes_per_elem=2)
            del H_gu_exp[li], H_dn_exp[li], hl_gu, hl_dn
        _free()
        print(f"  [F1:GPTQ+CALDERA] Packed layers {chunk[0]}..{chunk[-1]} ({time.time()-t0:.1f}s)", flush=True)

    return {
        "kept_experts_per_layer": kept_counts,
        "packed_expert_gb": round(packed_expert_bytes / (1024**3), 3),
        "expert_ratio_vs_bf16": round(ORIG_EXPERTS_BF16_GB / max(packed_expert_bytes / (1024**3), 1e-9), 3),
        "expert_ratio_vs_mxfp4": round((ORIG_EXPERTS_BF16_GB * (4.25 / 16.0)) / max(packed_expert_bytes / (1024**3), 1e-9), 3),
        "elapsed_sec": round(time.time() - t0, 1),
    }


def eval_unseen_incident_log_retrieval(model, tok, target_tokens: int = 2048, n_trials: int = 6) -> Dict[str, Any]:
    """Unseen-format retrieval evaluation: server incident logs with ticket IDs (zero NIAH template overlap!)."""
    services = ["payments-api", "inventory-db", "auth-gateway", "search-indexer", "billing-worker", "stream-ingest"]
    pad_events = [
        "[INFO] cluster-node-04 healthcheck passed; latency p95=18ms, cpu=34%, mem=61%.",
        "[DEBUG] cache refresh completed for region us-east-1; evicted 412 expired sessions.",
        "[INFO] scheduled backup snapshot finished without warnings; throughput=890MB/s.",
        "[INFO] worker pool scaled to 12 replicas following routine traffic curve forecast.",
        "[INFO] TLS certificate rotation verified on ingress controller proxy-edge-02.",
    ]
    hits = 0
    for t in range(n_trials):
        rng = random.Random(9000 + t)
        svc = rng.choice(services)
        ticket = f"INC-{rng.randint(1000, 9999)}-{rng.choice('ABCDEFGHJKLMNPQRSTVWXYZ')}{rng.randint(10, 99)}"
        n_lines = max(20, int(target_tokens / 22))
        lines = [rng.choice(pad_events) for _ in range(n_lines)]
        # Insert 1 target event + 3 distractor events for other services
        distractors = [s for s in services if s != svc][:3]
        ins_pos = int(len(lines) * (0.2 + 0.12 * t))
        ins_pos = min(max(ins_pos, 4), len(lines) - 4)
        lines.insert(ins_pos, f"[ERROR] Critical outage detected on service `{svc}`. Escalated under ticket ID {ticket} to on-call SRE.")
        for di, ds in enumerate(distractors):
            dp = (ins_pos + 11 * (di + 1)) % (len(lines) - 2)
            dtk = f"INC-{rng.randint(1000, 9999)}-{rng.choice('ABCDEFGHJKLMNPQRSTVWXYZ')}{rng.randint(10, 99)}"
            lines.insert(dp, f"[WARN] Elevated retry rate on service `{ds}`. Tracking reference ticket ID {dtk}.")

        log_blob = "\n".join(lines)
        q = f"Review the operational log below and reply ONLY with the exact ticket ID escalated for the Critical outage on service `{svc}`.\n\n{log_blob}"
        try:
            prompt = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        except Exception:
            prompt = q + "\nTicket ID:"
        inp = tok(prompt, add_special_tokens=False, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id)
        ans = tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        if ticket in ans:
            hits += 1
    acc = round(hits / max(n_trials, 1), 4)
    print(f"  [unseen-incident-log] {hits}/{n_trials} ({100*acc:.1f}%)", flush=True)
    return {"hits": hits, "trials": n_trials, "acc": acc}


def run_live_smoke_tests(model, tok) -> Dict[str, Any]:
    prompts = {
        "math": "Solve for x: 3x + 7 = 28. Give the final integer.",
        "code": "Write a concise Python function `is_palindrome(s)` ignoring spaces and case.",
        "qa": "In two sentences, explain why ice floats on liquid water.",
    }
    outputs = {}
    for k, q in prompts.items():
        try:
            txt = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        except Exception:
            txt = f"User: {q}\nAssistant:"
        inp = tok(txt, add_special_tokens=False, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=96, do_sample=False, pad_token_id=tok.pad_token_id)
        outputs[k] = tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        print(f"  [gen:{k}] {repr(outputs[k][:140])}", flush=True)

    spec = importlib.util.spec_from_file_location("b04", os.path.join(SRC_DIR, "04_baseline_capabilities.py"))
    b04 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b04)
    ni = b04.run_niah_suite(model, tok, lengths=[2048], depths=[0.2, 0.5, 0.8], trials=2)
    unseen = eval_unseen_incident_log_retrieval(model, tok, target_tokens=2048, n_trials=6)
    return {
        "generations": outputs,
        "niah_2k": {
            "single_2048": ni["single"]["2048"]["acc"],
            "multikey_4_2048": ni["multikey_4"]["2048"]["acc"],
        },
        "unseen_incident_log_2k": unseen,
    }


def bench_packed_speed(model, L: int = 256, T_gen: int = 32) -> Dict[str, Any]:
    _free()
    w_mb = torch.cuda.memory_allocated() / (1024**2)
    out: Dict[str, Any] = {"weights_vram_mb": round(w_mb, 1)}
    for B in (1, 16):
        prompt = torch.randint(1000, 50000, (B, L), device="cuda", dtype=torch.long)
        tp_ms = []
        try:
            with torch.no_grad():
                for it in range(3):
                    cache = DynamicCache(config=model.config)
                    o = model(input_ids=prompt, past_key_values=cache, use_cache=True)
                    nxt = o.logits[:, -1:, :].argmax(dim=-1)
                    torch.cuda.synchronize()
                    d0, d1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    d0.record()
                    for _ in range(T_gen):
                        os_ = model(input_ids=nxt, past_key_values=cache, use_cache=True)
                        nxt = os_.logits[:, -1:, :].argmax(dim=-1)
                    d1.record()
                    torch.cuda.synchronize()
                    if it >= 1:
                        tp_ms.append(d0.elapsed_time(d1) / T_gen)
                    del cache, o, os_, nxt
            med = float(np.median(tp_ms))
            out[f"b{B}_tok_s"] = round(1000.0 / max(med, 1e-6), 2)
            out[f"b{B}_agg_tok_s"] = round(B * 1000.0 / max(med, 1e-6), 1)
        except Exception as e:
            out[f"b{B}_error"] = f"{type(e).__name__}: {e}"
            torch.cuda.empty_cache()
    print(f"  [speed] VRAM={w_mb:.1f} MB | B=1={out.get('b1_tok_s')} tok/s | B=16={out.get('b16_agg_tok_s')} tok/s", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MOE_MODEL_ID)
    parser.add_argument("--cache-dir", default=os.path.join(PROJ_DIR, "cache"))
    parser.add_argument("--out-dir", default=os.path.join(PROJ_DIR, "results", "phase5_moe"))
    parser.add_argument("--preheal-dir", default=os.path.join(PROJ_DIR, "models", "lfm25-1t-equiv-preheal"))
    parser.add_argument("--save-dir", default=os.path.join(PROJ_DIR, "models", "lfm25-1t-equiv-clean"))
    parser.add_argument("--rank", type=int, default=24)
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=250)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(42)
    t_all = time.time()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    # ---------------- PART 1: PURE-GENERIC ZERO-LEAKAGE DATA & REAP ----------------
    print("\n================ PART 1: PURE-GENERIC ZERO-LEAKAGE DATA & REAP ================", flush=True)
    cal_ids, eval_ids, heal_ids = build_pure_generic_corpora(tok, args.cache_dir, cal_seqs=64, eval_seqs=16, heal_seqs=1024, seq_len=512)
    reap_stats, tcache_eval = compute_generic_reap_and_eval_teacher(args.model, cal_ids, eval_ids, args.cache_dir)

    # ---------------- PART 2: REAP-50% + CONDITIONED GPTQ-2BIT + AW-CALDERA + Q8 SPINE ----------------
    print(f"\n================ PART 2: GPTQ-2BIT + AW-CALDERA (r={args.rank}, g={args.group_size}) + Q8 SPINE ================", flush=True)
    m, _ = load_lfm25_hybrid(args.model, gpu_layers=0)
    reap_info = apply_unif_reap50(m, reap_stats, keep_e=16)
    materialize_all_on_cuda(m)
    pack_info = collect_and_pack_caldera(m, cal_ids, rank=args.rank, group_size=args.group_size, damp_frac=0.10)
    print(
        f"[F1:PackedExperts] {pack_info['packed_expert_gb']:.3f} GiB | "
        f"{pack_info['expert_ratio_vs_bf16']:.2f}x vs BF16 | {pack_info['expert_ratio_vs_mxfp4']:.2f}x vs MXFP4!",
        flush=True,
    )

    spine_specs = _spine_linear_specs(m)
    for path, lora_r in spine_specs:
        old = _get_mod(m, path)
        _set_mod(m, path, PackedQ8Linear.from_linear(old, group_size=128, lora_r=lora_r, lora_alpha=32.0, lora_dtype=torch.float32))
    _free()

    t1_zs = eval_tier1_kl(m, tcache_eval)
    print(f"[F1:ZeroShot] Conditioned GPTQ-2bit + AW-CALDERA + Q8 Spine | KL={t1_zs['mean_kl']:.4f} P99={t1_zs['p99_kl']:.3f} hcTop1={100*t1_zs['hiconf_top1_agree']:.2f}%", flush=True)

    base_recipe = {
        "base_model": args.model,
        "zero_leakage_generic_corpus": True,
        "reap_variant": "unif_reap50_generic",
        "reap_info": reap_info,
        "kept_experts_per_layer": pack_info["kept_experts_per_layer"],
        "caldera_rank": args.rank,
        "expert_group_size": args.group_size,
        "spine_mode": "q8",
        "spine_group_size": 128,
        "q8_embeddings": False,
        "spine_linears": spine_specs,
        "pack_info": pack_info,
    }
    preheal_exp = save_packed_lfm25(m, tok, args.preheal_dir, base_recipe)
    print(f"[F1:PreHealSaved] {args.preheal_dir} ({preheal_exp['safetensors_gb']:.3f} GiB)", flush=True)

    # ---------------- PART 3: PURE-GENERIC SELF-DISTILLED HEALING ----------------
    print(f"\n================ PART 3: {args.steps}-STEP PURE-GENERIC HEALING ================", flush=True)
    htc_path = os.path.join(args.cache_dir, "lfm25_generic_teacher_1024.pt")
    if not os.path.exists(htc_path):
        m.to("cpu")
        _free()
        htc = build_or_load_generic_teacher_1024(args.model, heal_ids, htc_path)
        m.to("cuda")
        _free()
    else:
        htc = build_or_load_generic_teacher_1024(args.model, heal_ids, htc_path)

    for p in m.parameters():
        p.requires_grad_(False)
    for ly in m.model.layers:
        if hasattr(ly.feed_forward, "experts") and isinstance(ly.feed_forward.experts, PackedCalderaExperts):
            exp = ly.feed_forward.experts
            for pname in ("gu_L", "gu_R", "dn_L", "dn_R"):
                getattr(exp, pname).requires_grad_(True)
            ly.feed_forward.gate.weight.requires_grad_(True)
        for nm in ("operator_norm", "ffn_norm"):
            mod = getattr(ly, nm, None)
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad_(True)
    for path, lora_r in spine_specs:
        if lora_r > 0:
            mod = _get_mod(m, path)
            mod.lora_A.requires_grad_(True)
            mod.lora_B.requires_grad_(True)
    if hasattr(m.model, "embedding_norm"):
        for p in m.model.embedding_norm.parameters():
            p.requires_grad_(True)

    trainable = [p for p in m.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    print(f"[F1:Heal] Trainable={n_train:,} params | VRAM base={torch.cuda.memory_allocated()/1024**2:.0f} MB", flush=True)

    if hasattr(m, "enable_input_require_grads"):
        m.enable_input_require_grads()
    try:
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        m.gradient_checkpointing_enable()
    m.config.use_cache = False
    m.train()

    lr_max = 5e-4
    opt = torch.optim.AdamW(trainable, lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01)
    micro_bs, grad_accum = 4, 4
    warmup = 20
    N = heal_ids.shape[0]
    rng = np.random.default_rng(42)
    order = rng.permutation(N)
    ptr = 0
    tokens_seen = 0
    tv_all, ti_all, pt_all = htc["tk_vals"], htc["tk_idxs"], htc["p_tail"]

    curve = [{"step": 0, "tokens_seen": 0, "train_loss": None, "tier1": t1_zs}]
    t_h = time.time()
    eval_steps = sorted(set(list(range(50, args.steps + 1, 50)) + [args.steps]))

    for step in range(1, args.steps + 1):
        if step <= warmup:
            lr = lr_max * (step / warmup)
        else:
            prog = (step - warmup) / max(args.steps - warmup, 1)
            lr = lr_max * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        sloss = skl = sce = 0.0

        for _ in range(grad_accum):
            if ptr + micro_bs > N:
                order = rng.permutation(N)
                ptr = 0
            idx = order[ptr : ptr + micro_bs]
            ptr += micro_bs
            x = heal_ids[idx].to("cuda")
            tv_t = tv_all[idx].to("cuda", dtype=torch.float32)
            ti_t = ti_all[idx].to("cuda", dtype=torch.long)
            pt_t = pt_all[idx].to("cuda", dtype=torch.float32)

            logits = m(input_ids=x, use_cache=False).logits[:, :-1, :].float()
            lp_s = F.log_softmax(logits, dim=-1)
            lp_g = torch.gather(lp_s, dim=-1, index=ti_t)
            p_t = tv_t.exp()
            p_st = (1.0 - lp_g.exp().sum(dim=-1)).clamp(min=1e-6)
            l_kl = ((p_t * (tv_t - lp_g)).sum(dim=-1) + pt_t * (pt_t.clamp(min=1e-6).log() - p_st.log())).clamp(min=0.0).mean()
            l_ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
            loss = (0.90 * l_kl + 0.10 * l_ce) / grad_accum
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")
            loss.backward()
            sloss += float(loss.item())
            skl += float(l_kl.item()) / grad_accum
            sce += float(l_ce.item()) / grad_accum
            tokens_seen += int(x.numel())

        gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        opt.step()

        if step % 20 == 0 or step == 1:
            print(f"  [F1:Heal] step {step:3d}/{args.steps} | loss={sloss:.4f} (kl={skl:.4f}, ce={sce:.4f}) lr={lr:.2e} gn={gn:.2f} | {time.time()-t_h:.0f}s", flush=True)

        if step in eval_steps:
            opt.zero_grad(set_to_none=True)
            _free()
            m.eval()
            m.gradient_checkpointing_disable()
            m.config.use_cache = True
            with torch.no_grad():
                ev = eval_tier1_kl(m, tcache_eval)
            curve.append({"step": step, "tokens_seen": tokens_seen, "train_loss": round(sloss, 5), "tier1": ev})
            print(f"  [EVAL-F1] step {step:3d} | KL={ev['mean_kl']:.4f} P99={ev['p99_kl']:.3f} hcTop1={100*ev['hiconf_top1_agree']:.2f}%", flush=True)
            if step < args.steps:
                try:
                    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                except TypeError:
                    m.gradient_checkpointing_enable()
                m.config.use_cache = False
                m.train()

    # ---------------- PART 4: Q8 EMBED, EXPORT, STRICT RELOAD & VERIFY ----------------
    print("\n================ PART 4: PACKED EXPORT, STRICT RELOAD & VERIFICATION ================", flush=True)
    m.eval()
    m.gradient_checkpointing_disable()
    m.config.use_cache = True

    q8_emb = PackedQ8Embedding.from_embedding(m.model.embed_tokens, group_size=128)
    m.model.embed_tokens = q8_emb
    m.lm_head = PackedQ8LMHead(q8_emb)
    _free()

    final_recipe = dict(base_recipe)
    final_recipe["q8_embeddings"] = True
    final_recipe["embed_group_size"] = 128
    exp_info = save_packed_lfm25(m, tok, args.save_dir, final_recipe)
    full_ratio = round(BASELINE_BF16_GB / max(exp_info["safetensors_gb"], 1e-9), 3)
    print(f"[F1:Export] REAL ON-DISK PACKED MODEL: {exp_info['safetensors_gb']:.3f} GiB ({exp_info['safetensors_mb']:.1f} MB) = {full_ratio:.2f}x FULL-MODEL ({pack_info['expert_ratio_vs_bf16']:.2f}x experts / {pack_info['expert_ratio_vs_mxfp4']:.2f}x vs MXFP4)!", flush=True)

    del m
    _free()

    print(f"[F1:Reload] Strictly reloading {args.save_dir} from disk...", flush=True)
    mr, tokr, _rec = load_packed_lfm25(args.save_dir, device="cuda")
    t1_reloaded = eval_tier1_kl(mr, tcache_eval)
    print(f"  [reloaded base] KL={t1_reloaded['mean_kl']:.4f} P99={t1_reloaded['p99_kl']:.3f} hcTop1={100*t1_reloaded['hiconf_top1_agree']:.2f}%", flush=True)

    for ly in mr.model.layers:
        if hasattr(ly.feed_forward, "experts") and isinstance(ly.feed_forward.experts, PackedCalderaExperts):
            ly.feed_forward.experts.teal_sparsity = 0.30
    t1_teal = eval_tier1_kl(mr, tcache_eval)
    print(f"  [reloaded + TEAL-30%] KL={t1_teal['mean_kl']:.4f} hcTop1={100*t1_teal['hiconf_top1_agree']:.2f}%", flush=True)
    for ly in mr.model.layers:
        if hasattr(ly.feed_forward, "experts") and isinstance(ly.feed_forward.experts, PackedCalderaExperts):
            ly.feed_forward.experts.teal_sparsity = 0.0

    atk = apply_adaptive_topk(mr, tau=0.85, min_k=2)
    t1_adatk = eval_tier1_kl(mr, tcache_eval)
    avg_k = round(atk["get_avg_k"](), 3)
    print(f"  [reloaded + AdaTopK(0.85)] avg_k={avg_k} KL={t1_adatk['mean_kl']:.4f} hcTop1={100*t1_adatk['hiconf_top1_agree']:.2f}%", flush=True)

    del mr
    _free()
    mr2, tokr2, _ = load_packed_lfm25(args.save_dir, device="cuda")
    live = run_live_smoke_tests(mr2, tokr2)
    speed = bench_packed_speed(mr2, L=256, T_gen=32)

    results = {
        "model": args.model,
        "zero_leakage_generic_corpus": True,
        "baseline_bf16_gb": BASELINE_BF16_GB,
        "reap_info": reap_info,
        "pack_info": pack_info,
        "preheal_export": preheal_exp,
        "export": {**exp_info, "full_model_ratio_vs_bf16": full_ratio},
        "healing": {"steps": args.steps, "trainable_params": n_train, "elapsed_sec": round(time.time() - t_h, 1), "curve": curve},
        "reloaded_eval": {
            "base": t1_reloaded,
            "plus_teal_30": t1_teal,
            "plus_adatk_85": {"avg_k": avg_k, "tier1": t1_adatk},
        },
        "live_smoke": live,
        "speed_rtx5080": speed,
        "total_elapsed_sec": round(time.time() - t_all, 1),
    }
    json_path = os.path.join(args.out_dir, "13_1t_equiv_healing.json")
    save_json(results, json_path)

    lines = [
        "# Stage F1-Clean: Zero-Leakage 1T-Equivalent Packed Compression (`LiquidAI/LFM2.5-8B-A1B`)",
        "",
        "> **Zero-Leakage Guarantee:** Calibrated & healed exclusively on generic text (`60% FineWeb-Edu`, `25%` Python code, `15% UltraChat SFT`; **ZERO `gsm8k`, ZERO passkey templates**).",
        "",
        f"- **Real On-Disk Checkpoint:** `{args.save_dir}/model.safetensors` = **`{exp_info['safetensors_gb']:.3f} GiB`** (**`{full_ratio:.2f}x`** full-model vs `15.773 GiB` BF16!)",
        f"- **Routed Experts:** **`{pack_info['packed_expert_gb']:.3f} GiB`** = **`{pack_info['expert_ratio_vs_bf16']:.2f}x` vs BF16** / **`{pack_info['expert_ratio_vs_mxfp4']:.2f}x` BEYOND MXFP4!**",
        f"- **Reloaded RTX 5080 VRAM:** **`{speed['weights_vram_mb']:.1f} MB`** | `B=1: {speed.get('b1_tok_s')} tok/s` | `B=16: {speed.get('b16_agg_tok_s')} tok/s`",
        f"- **Reloaded NIAH 2K:** Single = **`{100*live['niah_2k']['single_2048']:.1f}%`**, 4-Key = **`{100*live['niah_2k']['multikey_4_2048']:.1f}%`**",
        f"- **Unseen-Format Server Log Retrieval (2K):** **`{live['unseen_incident_log_2k']['hits']}/{live['unseen_incident_log_2k']['trials']} ({100*live['unseen_incident_log_2k']['acc']:.1f}%)`**",
        "",
        "## Healing Curve (Pure-Generic Text: `GPTQ-2bit g=64 + AW-CALDERA r=24 + Router + Q8 Spine LoRA`)",
        "",
        "| Step | Tokens Seen | Train Loss | Mean KL | P99 KL | hcTop1 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for pt in curve:
        lines.append(
            f"| {pt['step']} | {pt['tokens_seen']:,} | {pt['train_loss'] if pt['train_loss'] is not None else '-'} | "
            f"{pt['tier1']['mean_kl']:.4f} | {pt['tier1']['p99_kl']:.3f} | {100*pt['tier1']['hiconf_top1_agree']:.2f}% |"
        )
    md_path = os.path.join(args.out_dir, "13_1t_equiv_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[saved] {md_path} | Total elapsed={results['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
