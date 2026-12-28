"""Phase 6: Equal-Byte-Budget 'Beat EXL3 / FITQ 2.0' Showdown on meta-models/Muse-Glimmer-1.5-30B.

HARD RULES:
  - CLOUD 80 GB GPU ONLY (H100-80GB / A100-80GB, >= 75,000 MiB verified via nvidia-smi).
  - Keeps 1.8B vision tower (vision_tower, vision_adapter, vision_projection, perception_emb_norm) 100% FROZEN & INTACT.
  - Zero-leakage pure-generic calibration & healing ONLY (60% FineWeb-Edu, 25% Python code, 15% UltraChat SFT).
  - Exact apples-to-apples EXL3/FITQ eval: Salesforce/wikitext wikitext-2-raw-v1 split='test', BOS-prepended
    non-overlapping 2048-tok chunks, exact FP64 NLL -> PPL & Retention %, exact full-vocab (202,048) FP32 KLD.

Stages (--stage):
  mri          : BF16 baseline (WT2 PPL, unseen 2K incident log, multimodal sanity, lm-eval) + per-layer MRI
                 (block bypass KL, attn bypass KL, gate_proj SVD R^2, MLP act RMS) + pure-generic teacher cache
  control      : Pure Hadamard + 2D-VQ/LDLQ + sensitivity knapsack (EXL3/FITQ-style, <= 12.00 GB, zero surgery/healing)
  challenger_a : Hadamard + 2D-VQ/LDLQ + MRI dead-weight reinvestment + CALDERA r=16 + pure-generic KL healing + TEAL-25%
  challenger_b : Track B Dense -> E=12 x 1664 top-4 Sparse MoE + Hadamard + 2D-VQ/LDLQ + pure-generic KL healing
  all          : Runs mri -> control -> challenger_a -> challenger_b sequentially, saving every stage incrementally.
"""
import argparse
import gc
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer, DynamicCache

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from common import _fetch_chat_texts, _fetch_code_texts, _fetch_prose_texts, _pack_to_chunks, save_json, set_seed
from hadamard_trellis import (
    HadamardVQLinear,
    fwht_block,
    make_hadamard_matrix,
    make_sign_flip,
    solve_bit_allocation,
)
from muse_glimmer_surgery import (
    LowRankGateProj,
    MuseBypassAttn,
    MuseBypassDecoderLayer,
    PackedQ6Linear,
    PackedQ6NormedEmbedding,
    PackedQ8Linear,
    SparseRoutedMuseMLP,
    TEALMuseMLPWrapper,
    VISION_PREFIXES,
    eval_unseen_incident_log_generic,
    make_synthetic_test_image,
    model_exact_storage_bytes,
    trim_muse_mlp_obs,
)
from paired_stats import exact_mcnemar

MODEL_ID = "meta-models/Muse-Glimmer-1.5-30B"
TARGET_TOTAL_BYTES = int(12.00 * 1e9)  # Exact 12.00 GB matched budget w/ 3.60 GB frozen vision intact


def _free() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _verify_80gb_gpu() -> Dict[str, Any]:
    assert torch.cuda.is_available(), "CUDA required — Phase 6 is Cloud 80 GB GPU ONLY!"
    props = torch.cuda.get_device_properties(0)
    total_mib = props.total_memory / (1024**2)
    print(f"[GPU] {props.name} | total_vram={total_mib:.0f} MiB", flush=True)
    if total_mib < 75000.0:
        raise RuntimeError(f"Phase 6 HARD RULE violated: GPU has {total_mib:.0f} MiB < 75,000 MiB required!")
    return {"name": props.name, "total_mib": round(total_mib, 1)}


def _freeze_vision(model: nn.Module) -> None:
    for nm, p in model.named_parameters():
        if any(nm == vp or nm.startswith(vp + ".") for vp in VISION_PREFIXES):
            p.requires_grad_(False)


def _load_muse_bf16(device: str = "cuda"):
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map=device,
        low_cpu_mem_usage=True,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def _load_wt2_bos_chunks(tok, work_dir: str, chunk_len: int = 2048) -> torch.Tensor:
    cp = os.path.join(work_dir, f"muse_wt2_test_bos_{chunk_len}.pt")
    if os.path.exists(cp):
        return torch.load(cp, weights_only=True)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tok("".join(ds["text"]), add_special_tokens=False, return_tensors="pt").input_ids[0]
    body_len = chunk_len - 1
    n_c = ids.numel() // body_len
    bos_id = int(tok.bos_token_id if tok.bos_token_id is not None else 200000)
    chunks = torch.cat([torch.full((n_c, 1), bos_id, dtype=ids.dtype), ids[: n_c * body_len].view(n_c, body_len)], dim=1).contiguous()
    torch.save(chunks, cp)
    print(f"[WT2] Cached {tuple(chunks.shape)} BOS-prepended test chunks (bos={bos_id})", flush=True)
    return chunks


def _build_pure_generic_data(tok, work_dir: str, cal_n: int = 32, eval_n: int = 16, heal_n: int = 512, seq_len: int = 512):
    cp = os.path.join(work_dir, "muse_generic_data.pt")
    if os.path.exists(cp):
        d = torch.load(cp, weights_only=False)
        return d["cal"], d["eval"], d["heal"]
    tot = cal_n + eval_n + heal_n
    np_ = int(round(tot * 0.60))
    nc_ = int(round(tot * 0.25))
    nch_ = tot - np_ - nc_
    print(f"[Data] Fetching pure-generic text (ZERO gsm8k/passkeys/WT2): prose={np_}, code={nc_}, chat={nch_}...", flush=True)
    pt, _ = _fetch_prose_texts(int(np_ * seq_len * 5.2) + 80000)
    ct, _ = _fetch_code_texts(int(nc_ * seq_len * 5.2) + 80000)
    cht, _ = _fetch_chat_texts(tok, int(nch_ * seq_len * 5.2) + 80000)
    p_all = _pack_to_chunks(pt, tok, np_, seq_len)
    c_all = _pack_to_chunks(ct, tok, nc_, seq_len)
    ch_all = _pack_to_chunks(cht, tok, nch_, seq_len)

    def _sp(t, a, b):
        return t[:a], t[a : a + b], t[a + b :]

    pc, pe, ph = _sp(p_all, int(round(cal_n * 0.60)), int(round(eval_n * 0.60)))
    cc, ce, ch = _sp(c_all, int(round(cal_n * 0.25)), int(round(eval_n * 0.25)))
    chc, che, chh = _sp(ch_all, cal_n - len(pc) - len(cc), eval_n - len(pe) - len(ce))
    cal_ids = torch.cat([pc, cc, chc], dim=0).contiguous()
    eval_ids = torch.cat([pe, ce, che], dim=0).contiguous()
    heal_ids = torch.cat([ph, ch, chh], dim=0).contiguous()
    perm = torch.randperm(heal_ids.shape[0], generator=torch.Generator().manual_seed(42))
    heal_ids = heal_ids[perm].contiguous()
    torch.save({"cal": cal_ids, "eval": eval_ids, "heal": heal_ids, "zero_leakage": True}, cp)
    print(f"[Data] Saved generic cal={tuple(cal_ids.shape)} eval={tuple(eval_ids.shape)} heal={tuple(heal_ids.shape)}", flush=True)
    return cal_ids, eval_ids, heal_ids


@torch.no_grad()
def _eval_wt2_ppl_and_kld(
    model_cand: nn.Module,
    model_ref: Optional[nn.Module],
    chunks: torch.Tensor,
    base_ppl: Optional[float] = None,
    slice_len: int = 128,
    tag: str = "",
) -> Dict[str, Any]:
    """Exact FP64 NLL -> PPL, Retention %, and exact full-vocab (202,048-logit FP32) KLD."""
    t0 = time.time()
    n_c, T = chunks.shape
    nll_sum = 0.0
    tok_cnt = 0
    kl_list = []
    top1_hits = hc_cnt = hc_hits = 0

    for i in range(n_c):
        x = chunks[i : i + 1].to("cuda")
        tgt = x[:, 1:]
        cl = model_cand(input_ids=x, use_cache=False).logits[:, :-1, :]
        rl = model_ref(input_ids=x, use_cache=False).logits[:, :-1, :] if model_ref is not None else None
        for s in range(0, T - 1, slice_len):
            e = min(s + slice_len, T - 1)
            c_sl = cl[0, s:e, :].float()
            tg_sl = tgt[0, s:e]
            lp_c = F.log_softmax(c_sl, dim=-1)
            nll_sum += float((-lp_c.gather(-1, tg_sl.unsqueeze(-1)).squeeze(-1)).double().sum().item())
            tok_cnt += int(e - s)
            if rl is not None:
                r_sl = rl[0, s:e, :].float()
                lp_r = F.log_softmax(r_sl, dim=-1)
                p_r = lp_r.exp()
                kl = (p_r * (lp_r - lp_c)).sum(dim=-1).clamp(min=0.0)
                r_max_lp, r_t1 = lp_r.max(dim=-1)
                c_t1 = lp_c.argmax(dim=-1)
                ag = r_t1 == c_t1
                hc = r_max_lp.exp() >= 0.80
                kl_list.append(kl.cpu().numpy().astype(np.float32))
                top1_hits += int(ag.sum().item())
                hc_cnt += int(hc.sum().item())
                hc_hits += int((ag & hc).sum().item())
        del cl, rl
        if (i + 1) % 35 == 0 or (i + 1) == n_c:
            print(f"  [WT2:{tag}] {i+1}/{n_c} PPL={math.exp(nll_sum/max(tok_cnt,1)):.4f} ({time.time()-t0:.1f}s)", flush=True)

    mean_nll = nll_sum / max(tok_cnt, 1)
    ppl = math.exp(mean_nll)
    out: Dict[str, Any] = {
        "chunks": n_c,
        "tokens_scored": tok_cnt,
        "mean_nll": round(mean_nll, 6),
        "ppl": round(ppl, 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    if base_ppl is not None:
        out["ppl_ratio_vs_bf16"] = round(ppl / max(base_ppl, 1e-9), 4)
        out["ppl_retention_pct"] = round(100.0 * base_ppl / max(ppl, 1e-9), 2)
    if kl_list:
        kls = np.concatenate(kl_list, axis=0)
        out.update({
            "kl_method": "exact_full_vocab_fp32",
            "mean_kl": round(float(kls.mean()), 5),
            "median_kl": round(float(np.median(kls)), 5),
            "p95_kl": round(float(np.percentile(kls, 95)), 5),
            "p99_kl": round(float(np.percentile(kls, 99)), 5),
            "top1_agree": round(top1_hits / max(tok_cnt, 1), 5),
            "hiconf_top1_agree": round(hc_hits / max(hc_cnt, 1), 5),
        })
    return out


@torch.no_grad()
def _eval_multimodal_sanity(model: nn.Module, tok, ref_img_logits: Optional[torch.Tensor] = None) -> Tuple[Dict[str, Any], Optional[torch.Tensor]]:
    """Deterministic vision+text sanity check using the frozen vision tower."""
    try:
        proc = AutoProcessor.from_pretrained(MODEL_ID)
        img = make_synthetic_test_image(336, 336)
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "Name the four quadrant colors shown in this image."}]}]
        try:
            inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
        except Exception:
            inp = proc(text="<|image|>Describe the four colored quadrants.", images=img, return_tensors="pt")
        inp = {k: v.to("cuda") if torch.is_tensor(v) else v for k, v in inp.items()}
        out_logits = model(**inp, use_cache=False).logits[:, -1, :].float().detach().cpu()
        gen = model.generate(**inp, max_new_tokens=48, do_sample=False, pad_token_id=tok.pad_token_id)
        txt = tok.decode(gen[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        res: Dict[str, Any] = {"ok": True, "reply": txt[:200], "logits_finite": bool(torch.isfinite(out_logits).all())}
        if ref_img_logits is not None:
            lp_r = F.log_softmax(ref_img_logits, dim=-1)
            lp_c = F.log_softmax(out_logits, dim=-1)
            kl = float((lp_r.exp() * (lp_r - lp_c)).sum(dim=-1).clamp(min=0.0).item())
            res["img_cond_last_tok_kl"] = round(kl, 5)
            res["top1_match"] = bool(lp_r.argmax(-1).item() == lp_c.argmax(-1).item())
        return res, out_logits
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}, None


@torch.no_grad()
def _bench_decode_speed(model: nn.Module, L: int = 256, T_gen: int = 32) -> Dict[str, Any]:
    _free()
    w_mb = torch.cuda.memory_allocated() / (1024**2)
    out: Dict[str, Any] = {"weights_vram_mb": round(w_mb, 1)}
    for B in (1, 16):
        prompt = torch.randint(100, 10000, (B, L), device="cuda", dtype=torch.long)
        times = []
        try:
            for it in range(3):
                cache = DynamicCache(config=model.config.text_config)
                o = model(input_ids=prompt, past_key_values=cache, use_cache=True)
                nxt = o.logits[:, -1:, :].argmax(dim=-1)
                torch.cuda.synchronize()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                for _ in range(T_gen):
                    os_ = model(input_ids=nxt, past_key_values=cache, use_cache=True)
                    nxt = os_.logits[:, -1:, :].argmax(dim=-1)
                e1.record()
                torch.cuda.synchronize()
                if it >= 1:
                    times.append(e0.elapsed_time(e1) / T_gen)
                del cache, o, os_, nxt
            med = float(np.median(times))
            out[f"b{B}_tok_s"] = round(1000.0 / max(med, 1e-6), 2)
            out[f"b{B}_agg_tok_s"] = round(B * 1000.0 / max(med, 1e-6), 1)
        except Exception as e:
            out[f"b{B}_error"] = f"{type(e).__name__}: {e}"
            torch.cuda.empty_cache()
    return out


def _run_lmeval_inprocess(model: nn.Module, tok, tag: str, mc_bs: int = 32, gsm_bs: int = 20) -> Tuple[Dict[str, Any], Dict[str, Dict[Any, int]]]:
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    orig_tie = None
    if isinstance(model.model.language_model.embed_tokens, PackedQ6NormedEmbedding):
        orig_tie = model.tie_weights
        model.tie_weights = lambda *a, **k: None  # type: ignore[method-assign]
    t0 = time.time()
    try:
        lm_obj = HFLM(pretrained=model, tokenizer=tok, batch_size=mc_bs, max_length=2048)
        out_mc = lm_eval.simple_evaluate(model=lm_obj, tasks=["arc_easy", "arc_challenge", "piqa", "winogrande"], limit=400, batch_size=mc_bs, random_seed=42, numpy_random_seed=42, torch_random_seed=42, log_samples=True)
        out_hs = lm_eval.simple_evaluate(model=lm_obj, tasks=["hellaswag"], limit=300, batch_size=mc_bs, random_seed=42, numpy_random_seed=42, torch_random_seed=42, log_samples=True)
        out_mm = lm_eval.simple_evaluate(model=lm_obj, tasks=["mmlu"], limit=5, batch_size=mc_bs, random_seed=42, numpy_random_seed=42, torch_random_seed=42, log_samples=True)
        lm_gsm = HFLM(pretrained=model, tokenizer=tok, batch_size=gsm_bs, max_length=2048)
        out_gs = lm_eval.simple_evaluate(model=lm_gsm, tasks=["gsm8k"], limit=60, num_fewshot=0, batch_size=gsm_bs, gen_kwargs={"max_gen_toks": 256}, random_seed=42, numpy_random_seed=42, torch_random_seed=42, log_samples=True)
    finally:
        if orig_tie is not None:
            model.tie_weights = orig_tie  # type: ignore[method-assign]

    merged_r, merged_s = {}, {}
    for b in (out_mc, out_hs, out_mm, out_gs):
        merged_r.update(b.get("results", {}))
        merged_s.update(b.get("samples", {}))

    summary: Dict[str, Any] = {"elapsed_sec": round(time.time() - t0, 1)}
    outcomes: Dict[str, Dict[Any, int]] = {}
    for key, tn, sm, rm in [
        ("arc_easy", "arc_easy", "acc", "acc,none"),
        ("arc_challenge_norm", "arc_challenge", "acc_norm", "acc_norm,none"),
        ("piqa_norm", "piqa", "acc_norm", "acc_norm,none"),
        ("winogrande", "winogrande", "acc", "acc,none"),
        ("hellaswag_norm", "hellaswag", "acc_norm", "acc_norm,none"),
    ]:
        if tn in merged_r:
            v = merged_r[tn].get(rm, merged_r[tn].get(sm))
            if v is not None:
                summary[key] = round(float(v), 5)
        if tn in merged_s:
            outcomes[key] = {int(r["doc_id"]): int(round(float(r[sm]))) for r in merged_s[tn] if r.get("filter", "none") == "none" and sm in r}

    mm_b = {}
    for tn, rows in merged_s.items():
        if tn.startswith("mmlu_"):
            for r in rows:
                if r.get("filter", "none") == "none" and "acc" in r:
                    mm_b[(tn, int(r["doc_id"]))] = int(round(float(r["acc"])))
    if mm_b:
        outcomes["mmlu"] = mm_b
        summary["mmlu"] = round(float(np.mean(list(mm_b.values()))), 5)
    if "gsm8k" in merged_s:
        gs, gf = {}, {}
        for r in merged_s["gsm8k"]:
            if r.get("exact_match") is None:
                continue
            if r.get("filter") == "strict-match":
                gs[int(r["doc_id"])] = int(round(float(r["exact_match"])))
            elif r.get("filter") == "flexible-extract":
                gf[int(r["doc_id"])] = int(round(float(r["exact_match"])))
        if gs:
            outcomes["gsm8k_strict"] = gs
            summary["gsm8k_strict"] = round(float(np.mean(list(gs.values()))), 5)
        if gf:
            outcomes["gsm8k_flexible"] = gf
            summary["gsm8k_flexible"] = round(float(np.mean(list(gf.values()))), 5)
    print(f"  [lm-eval:{tag}] {summary}", flush=True)
    return summary, outcomes


@torch.no_grad()
def run_stage_mri(work_dir: str, out_dir: str) -> Dict[str, Any]:
    print("\n================ STAGE G1: MUSE-30B MRI, BASELINE & TEACHER CACHE ================", flush=True)
    model, tok = _load_muse_bf16("cuda")
    chunks = _load_wt2_bos_chunks(tok, work_dir, chunk_len=2048)
    cal_ids, eval_ids, heal_ids = _build_pure_generic_data(tok, work_dir, cal_n=32, eval_n=16, heal_n=512, seq_len=512)

    base_bytes = model_exact_storage_bytes(model)
    print(f"[G1] Baseline exact storage: {base_bytes}", flush=True)

    wt2_base = _eval_wt2_ppl_and_kld(model, None, chunks, tag="bf16_baseline")
    mm_base, ref_img_logits = _eval_multimodal_sanity(model, tok)
    if ref_img_logits is not None:
        torch.save(ref_img_logits, os.path.join(work_dir, "bf16_ref_img_logits.pt"))
    inc_base = eval_unseen_incident_log_generic(model, tok, target_tokens=2048, n_trials=6)
    spd_base = _bench_decode_speed(model, L=256, T_gen=32)
    lm_base, out_base = _run_lmeval_inprocess(model, tok, "bf16_baseline", mc_bs=32, gsm_bs=16)
    torch.save(out_base, os.path.join(work_dir, "lmeval_outcomes_bf16.pt"))

    # Pure-generic eval KL reference (first 16 sequences) + teacher cache for 512 heal seqs
    print("[G1] Precomputing pure-generic Top-128 teacher targets...", flush=True)
    tc_eval_vals, tc_eval_idxs, tc_eval_pt = [], [], []
    for i in range(len(eval_ids)):
        lp = F.log_softmax(model(input_ids=eval_ids[i : i + 1].to("cuda"), use_cache=False).logits[:, :-1, :].float(), dim=-1)
        v, idx = lp.topk(128, dim=-1)
        tc_eval_vals.append(v.to(torch.float16).cpu())
        tc_eval_idxs.append(idx.to(torch.int32).cpu())
        tc_eval_pt.append((1.0 - v.exp().sum(-1).clamp(max=1.0)).clamp(min=0.0).to(torch.float16).cpu())

    N_h, T_h = heal_ids.shape
    h_tv = torch.empty((N_h, T_h - 1, 64), dtype=torch.float16)
    h_ti = torch.empty((N_h, T_h - 1, 64), dtype=torch.int32)
    h_pt = torch.empty((N_h, T_h - 1), dtype=torch.float16)
    for s in range(0, N_h, 4):
        e = min(s + 4, N_h)
        lp = F.log_softmax(model(input_ids=heal_ids[s:e].to("cuda"), use_cache=False).logits[:, :-1, :].float(), dim=-1)
        v, idx = lp.topk(64, dim=-1)
        h_tv[s:e] = v.to(torch.float16).cpu()
        h_ti[s:e] = idx.to(torch.int32).cpu()
        h_pt[s:e] = (1.0 - v.exp().sum(-1).clamp(max=1.0)).clamp(min=0.0).to(torch.float16).cpu()
    torch.save({"eval_vals": tc_eval_vals, "eval_idxs": tc_eval_idxs, "eval_pt": tc_eval_pt, "heal_vals": h_tv, "heal_idxs": h_ti, "heal_pt": h_pt}, os.path.join(work_dir, "muse_teacher_cache.pt"))

    # Per-layer MRI: block bypass KL, attn-only bypass KL, gate_proj SVD R^2 (ranks 512, 1024)
    print("[G1] Running 52-layer MRI (block bypass, attn bypass, gate_proj SVD spectra)...", flush=True)
    mri_ids = eval_ids[:8].to("cuda")
    ref_lp = F.log_softmax(model(input_ids=mri_ids, use_cache=False).logits[:, :-1, :].float(), dim=-1)
    ref_p = ref_lp.exp()

    def _kl_vs_ref() -> float:
        cl = F.log_softmax(model(input_ids=mri_ids, use_cache=False).logits[:, :-1, :].float(), dim=-1)
        return float((ref_p * (ref_lp - cl)).sum(-1).clamp(min=0.0).mean().item())

    lm = model.model.language_model
    layers_mri = []
    for li in range(len(lm.layers)):
        orig_ly = lm.layers[li]
        lm.layers[li] = MuseBypassDecoderLayer(li)
        blk_kl = _kl_vs_ref()
        lm.layers[li] = orig_ly

        orig_attn = orig_ly.self_attn
        orig_ly.self_attn = MuseBypassAttn(li)
        attn_kl = _kl_vs_ref()
        orig_ly.self_attn = orig_attn

        # gate_proj exact SVD explained variance @ r=512, 1024
        W_g = orig_attn.gate_proj.weight.detach().float()
        sv = torch.linalg.svdvals(W_g)
        e_tot = float((sv**2).sum().item()) + 1e-12
        r512 = float((sv[:512] ** 2).sum().item()) / e_tot
        r1024 = float((sv[:1024] ** 2).sum().item()) / e_tot

        layers_mri.append({
            "layer": li,
            "type": model.config.text_config.layer_types[li],
            "block_bypass_kl": round(blk_kl, 5),
            "attn_bypass_kl": round(attn_kl, 5),
            "gate_svd_r2_512": round(r512, 4),
            "gate_svd_r2_1024": round(r1024, 4),
        })
        if (li + 1) % 13 == 0:
            print(f"  [G1:MRI] L{li:02d} blk_KL={blk_kl:.4f} attn_KL={attn_kl:.4f} gate_r512={r512:.3f}", flush=True)

    res = {
        "model": MODEL_ID,
        "gpu": _verify_80gb_gpu(),
        "zero_leakage_generic_corpus": True,
        "baseline_bytes": base_bytes,
        "wt2_test": wt2_base,
        "multimodal_sanity": mm_base,
        "unseen_incident_log_2k": inc_base,
        "speed": spd_base,
        "lmeval": lm_base,
        "layers_mri": layers_mri,
    }
    save_json(res, os.path.join(out_dir, "g1_mri_baseline.json"))
    del model
    _free()
    return res


@torch.no_grad()
def _collect_layer_inputs(model: nn.Module, cal_ids: torch.Tensor, target_layers: List[int]) -> Dict[int, Dict[str, torch.Tensor]]:
    """Collect rotated-ready input Hessians cleanly for a subset of layers (low VRAM/RAM footprint)."""
    lm = model.model.language_model
    stats: Dict[int, Dict[str, Any]] = {li: {"attn_in": [], "o_in": [], "mlp_in": [], "down_in": []} for li in target_layers}
    hooks = []

    for li in target_layers:
        ly = lm.layers[li]
        if isinstance(ly, MuseBypassDecoderLayer):
            continue

        def _cap(bucket, key):
            def _hk(_m, inp, _out):
                x = inp[0].detach().reshape(-1, inp[0].shape[-1])
                # Subsample up to 256 tokens/seq to stay blazing fast
                if x.shape[0] > 256:
                    x = x[:: max(1, x.shape[0] // 256)]
                bucket[key].append(x.to("cpu", dtype=torch.float16))
            return _hk

        if not isinstance(ly.self_attn, MuseBypassAttn):
            hooks.append(ly.self_attn.q_proj.register_forward_hook(_cap(stats[li], "attn_in")))
            hooks.append(ly.self_attn.o_proj.register_forward_hook(_cap(stats[li], "o_in")))
        if not isinstance(ly.mlp, SparseRoutedMuseMLP):
            inner_m = ly.mlp.mlp if isinstance(ly.mlp, TEALMuseMLPWrapper) else ly.mlp
            hooks.append(inner_m.gate_proj.register_forward_hook(_cap(stats[li], "mlp_in")))
            hooks.append(inner_m.down_proj.register_forward_hook(_cap(stats[li], "down_in")))

    for s in range(min(len(cal_ids), 24)):
        model(input_ids=cal_ids[s : s + 1].to("cuda"), use_cache=False)
    for h in hooks:
        h.remove()

    out: Dict[int, Dict[str, torch.Tensor]] = {}
    for li, b in stats.items():
        out[li] = {k: torch.cat(v, dim=0) for k, v in b.items() if v}
    return out


def _rot_hessian(X_cpu: torch.Tensor, s_r: torch.Tensor, H_blk: torch.Tensor) -> torch.Tensor:
    X = X_cpu.to("cuda", dtype=torch.float32)
    Xr = fwht_block(X * s_r.to("cuda", dtype=torch.float32), H_blk.to("cuda", dtype=torch.float32))
    return (Xr.T @ Xr) / max(Xr.shape[0], 1)


def _pack_embeddings_and_kv(model: nn.Module) -> None:
    lm = model.model.language_model
    lm.embed_tokens = PackedQ6NormedEmbedding.from_normed_embedding(lm.embed_tokens, group_size=128)
    model.lm_head = PackedQ6Linear.from_linear(model.lm_head, group_size=128)
    for ly in lm.layers:
        if isinstance(ly, MuseBypassDecoderLayer) or isinstance(ly.self_attn, MuseBypassAttn):
            continue
        ly.self_attn.k_proj = PackedQ8Linear.from_linear(ly.self_attn.k_proj, group_size=128)
        ly.self_attn.v_proj = PackedQ8Linear.from_linear(ly.self_attn.v_proj, group_size=128)


def _pack_body_knapsack(
    model: nn.Module,
    cal_ids: torch.Tensor,
    mri: Dict[str, Any],
    target_total_bytes: int,
    caldera_r: int = 0,
    top_caldera_layers: int = 0,
) -> Dict[str, Any]:
    """Solve sensitivity-aware knapsack across all surviving dense projections and pack with Hadamard+2D-VQ/LDLQ."""
    lm = model.model.language_model
    cur_bytes = model_exact_storage_bytes(model)
    # Subtract existing BF16 bytes of modules we are about to VQ-pack
    fixed_bytes = cur_bytes["vision_frozen_gb"] * 1e9 + cur_bytes["emb_lmhead_gb"] * 1e9
    # Add norms & Q8 K/V & LowRankGateProj fixed bytes
    candidates = []
    mod_refs: Dict[str, Tuple[int, str, nn.Linear, str]] = {}
    layer_sens = {row["layer"]: max(row["block_bypass_kl"], 1e-3) for row in mri["layers_mri"]}
    top_sens_layers = set(sorted(layer_sens.keys(), key=lambda l: layer_sens[l], reverse=True)[:top_caldera_layers])

    for li, ly in enumerate(lm.layers):
        if isinstance(ly, MuseBypassDecoderLayer):
            continue
        fixed_bytes += sum(int(p.numel() * p.element_size()) for p in (getattr(ly, nm).weight for nm in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm") if hasattr(ly, nm)))
        w_s = layer_sens.get(li, 0.01)
        cr = caldera_r if li in top_sens_layers else 0

        if not isinstance(ly.self_attn, MuseBypassAttn):
            for pn, hk in (("q_proj", "attn_in"), ("o_proj", "o_in"), ("gate_proj", "attn_in")):
                pm = getattr(ly.self_attn, pn)
                if isinstance(pm, nn.Linear):
                    nm = f"L{li}.attn.{pn}"
                    # Standard rate-distortion curve ~ 2^(-2*b) weighted by MRI layer KL sensitivity
                    mult = 1.6 if pn in ("q_proj", "o_proj") else 0.7
                    candidates.append({
                        "name": nm,
                        "in_features": pm.in_features,
                        "out_features": pm.out_features,
                        "caldera_r": cr if pn in ("q_proj", "o_proj") else 0,
                        "distortions": {b: w_s * mult * (2.0 ** (-1.9 * b)) * (pm.in_features * pm.out_features) for b in (1.5, 2.0, 2.5, 3.0, 4.0)},
                    })
                    mod_refs[nm] = (li, f"self_attn.{pn}", pm, hk)
                else:
                    fixed_bytes += pm.exact_packed_bytes() if hasattr(pm, "exact_packed_bytes") else 0
            for pn in ("k_proj", "v_proj"):
                pm = getattr(ly.self_attn, pn)
                fixed_bytes += pm.exact_packed_bytes() if hasattr(pm, "exact_packed_bytes") else int(pm.weight.numel() * 2)

        inner_m = ly.mlp.mlp if isinstance(ly.mlp, TEALMuseMLPWrapper) else ly.mlp
        if not isinstance(inner_m, SparseRoutedMuseMLP):
            for pn, hk in (("gate_proj", "mlp_in"), ("up_proj", "mlp_in"), ("down_proj", "down_in")):
                pm = getattr(inner_m, pn)
                nm = f"L{li}.mlp.{pn}"
                mult = 1.3 if pn == "down_proj" else 1.0
                candidates.append({
                    "name": nm,
                    "in_features": pm.in_features,
                    "out_features": pm.out_features,
                    "caldera_r": cr if pn == "down_proj" else 0,
                    "distortions": {b: w_s * mult * (2.0 ** (-1.9 * b)) * (pm.in_features * pm.out_features) for b in (1.5, 2.0, 2.5, 3.0, 4.0)},
                })
                mod_refs[nm] = (li, f"mlp.{pn}", pm, hk)

    target_body_bytes = max(int(target_total_bytes - fixed_bytes - 5_000_000), 100_000_000)
    alloc, used_body = solve_bit_allocation(candidates, target_bytes=target_body_bytes)
    avg_bits = float(np.mean(list(alloc.values())))
    print(f"[Pack] Knapsack target_body={target_body_bytes/1e9:.3f} GB -> alloc={used_body/1e9:.3f} GB (avg={avg_bits:.2f} bpw, caldera_r={caldera_r} on {len(top_sens_layers)} layers)", flush=True)

    H_blk = make_hadamard_matrix(128, device="cuda", dtype=torch.float32)
    cand_map = {c["name"]: c for c in candidates}
    for c0 in range(0, len(lm.layers), 8):
        chunk = list(range(c0, min(c0 + 8, len(lm.layers))))
        inps = _collect_layer_inputs(model, cal_ids, chunk)
        for li in chunk:
            ly = lm.layers[li]
            if isinstance(ly, MuseBypassDecoderLayer):
                continue
            for nm, (lli, attr, pm, hk) in [(k, v) for k, v in mod_refs.items() if v[0] == li]:
                b_sel = alloc[nm]
                cr = int(cand_map[nm]["caldera_r"])
                s_r = make_sign_flip(pm.in_features, seed=1000 * li + hash(attr) % 997, device="cuda")
                H_rot = _rot_hessian(inps[li][hk], s_r, H_blk) if hk in inps.get(li, {}) else None
                vq, _err = HadamardVQLinear.from_linear(
                    pm, H_rot=H_rot, bits=b_sel, group_size=128, hadamard_block=128,
                    seed=1000 * li + hash(attr) % 997, caldera_r=cr, damp_frac=0.05, param_dtype=torch.bfloat16,
                )
                del H_rot
                grp, sub = attr.split(".")
                if grp == "self_attn":
                    setattr(ly.self_attn, sub, vq)
                else:
                    inner_m = ly.mlp.mlp if isinstance(ly.mlp, TEALMuseMLPWrapper) else ly.mlp
                    setattr(inner_m, sub, vq)
        _free()
        print(f"  [Pack] Layers {chunk[0]}..{chunk[-1]} quantized!", flush=True)

    return {"avg_bits_alloc": round(avg_bits, 3), "alloc": alloc, "storage": model_exact_storage_bytes(model)}


def _heal_pure_generic_kl(model: nn.Module, heal_ids: torch.Tensor, work_dir: str, steps: int = 200, lr_max: float = 3e-4, tag: str = "") -> Dict[str, Any]:
    tc = torch.load(os.path.join(work_dir, "muse_teacher_cache.pt"), weights_only=False)
    tv_all, ti_all, pt_all = tc["heal_vals"], tc["heal_idxs"], tc["heal_pt"]
    for p in model.parameters():
        p.requires_grad_(False)
    _freeze_vision(model)
    for mod in model.modules():
        if isinstance(mod, HadamardVQLinear):
            mod.codebook.requires_grad_(True)
            mod.scales.requires_grad_(True)
            if mod.caldera_r > 0:
                mod.caldera_L.requires_grad_(True)
                mod.caldera_R.requires_grad_(True)
        elif isinstance(mod, LowRankGateProj):
            for p in mod.parameters():
                p.requires_grad_(True)
        elif isinstance(mod, SparseRoutedMuseMLP):
            mod.router.weight.requires_grad_(True)
    for ly in model.model.language_model.layers:
        if isinstance(ly, MuseBypassDecoderLayer):
            continue
        for nm in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            nmod = getattr(ly, nm, None)
            if nmod is not None:
                for p in nmod.parameters():
                    p.requires_grad_(True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    print(f"[Heal:{tag}] steps={steps} trainable={n_train:,} params", flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()

    opt = torch.optim.AdamW(trainable, lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01)
    rng = np.random.default_rng(42)
    order = rng.permutation(len(heal_ids))
    ptr = 0
    mbs, acc = 2, 4
    t0 = time.time()
    losses = []

    for step in range(1, steps + 1):
        lr = lr_max * (step / 15.0) if step <= 15 else lr_max * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 15) / max(steps - 15, 1))))
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        sl = 0.0
        for _ in range(acc):
            if ptr + mbs > len(heal_ids):
                order = rng.permutation(len(heal_ids))
                ptr = 0
            idx = order[ptr : ptr + mbs]
            ptr += mbs
            x = heal_ids[idx].to("cuda")
            tv = tv_all[idx].to("cuda", dtype=torch.float32)
            ti = ti_all[idx].to("cuda", dtype=torch.long)
            pt = pt_all[idx].to("cuda", dtype=torch.float32)
            logits = model(input_ids=x, use_cache=False).logits[:, :-1, :].float()
            lp_s = F.log_softmax(logits, dim=-1)
            lp_g = lp_s.gather(-1, ti)
            p_st = (1.0 - lp_g.exp().sum(-1)).clamp(min=1e-6)
            l_kl = ((tv.exp() * (tv - lp_g)).sum(-1) + pt * (pt.clamp(min=1e-6).log() - p_st.log())).clamp(min=0.0).mean()
            l_ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
            loss = (0.95 * l_kl + 0.05 * l_ce) / acc
            loss.backward()
            sl += float(loss.item())
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        losses.append(round(sl, 5))
        if step % 25 == 0 or step == 1 or step == steps:
            print(f"  [Heal:{tag}] step {step:3d}/{steps} loss={sl:.4f} lr={lr:.2e} ({time.time()-t0:.0f}s)", flush=True)

    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()
    return {"steps": steps, "trainable_params": n_train, "loss_start": losses[0], "loss_end": losses[-1], "elapsed_sec": round(time.time() - t0, 1)}


def _eval_full_candidate(model: nn.Module, tok, work_dir: str, mri_base: Dict[str, Any], tag: str) -> Dict[str, Any]:
    chunks = _load_wt2_bos_chunks(tok, work_dir, 2048)
    ref_img_p = os.path.join(work_dir, "bf16_ref_img_logits.pt")
    ref_img = torch.load(ref_img_p, weights_only=True) if os.path.exists(ref_img_p) else None
    out_base = torch.load(os.path.join(work_dir, "lmeval_outcomes_bf16.pt"), weights_only=False)
    base_ppl = mri_base["wt2_test"]["ppl"]

    storage = model_exact_storage_bytes(model)
    mm, _ = _eval_multimodal_sanity(model, tok, ref_img_logits=ref_img)
    inc = eval_unseen_incident_log_generic(model, tok, target_tokens=2048, n_trials=6)
    spd = _bench_decode_speed(model, L=256, T_gen=32)
    lm_sum, lm_out = _run_lmeval_inprocess(model, tok, tag, mc_bs=32, gsm_bs=24)
    torch.save(lm_out, os.path.join(work_dir, f"lmeval_outcomes_{tag}.pt"))

    # Load BF16 teacher alongside compact 12 GB student on 80 GB GPU for exact full-vocab 202k KLD
    print(f"[{tag}] Loading BF16 reference on CUDA for exact full-vocab (202k) WikiText-2 test KLD...", flush=True)
    m_ref, _ = _load_muse_bf16("cuda")
    wt2 = _eval_wt2_ppl_and_kld(model, m_ref, chunks, base_ppl=base_ppl, slice_len=128, tag=tag)
    del m_ref
    _free()

    paired_vs_bf16 = {}
    for k in sorted(set(out_base.keys()) & set(lm_out.keys())):
        cks = sorted(set(out_base[k].keys()) & set(lm_out[k].keys()))
        if cks:
            paired_vs_bf16[k] = exact_mcnemar([out_base[k][i] for i in cks], [lm_out[k][i] for i in cks])

    return {
        "tag": tag,
        "storage": storage,
        "wt2_test": wt2,
        "multimodal_sanity": mm,
        "unseen_incident_log_2k": inc,
        "speed": spd,
        "lmeval": lm_sum,
        "paired_vs_bf16": paired_vs_bf16,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["mri", "control", "challenger_a", "challenger_b", "all"], default="all")
    parser.add_argument("--work-dir", default="/content/muse_work")
    parser.add_argument("--out-dir", default="/content/results/phase6_muse")
    parser.add_argument("--target-gb", type=float, default=12.00)
    parser.add_argument("--heal-steps", type=int, default=200)
    args = parser.parse_args()

    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(42)
    _verify_80gb_gpu()
    target_bytes = int(args.target_gb * 1e9)

    mri_p = os.path.join(args.out_dir, "g1_mri_baseline.json")
    if args.stage in ("mri", "all") and not os.path.exists(mri_p):
        mri = run_stage_mri(args.work_dir, args.out_dir)
    else:
        mri = json.load(open(mri_p, encoding="utf-8"))

    if args.stage in ("control", "all"):
        print("\n================ STAGE G2-CONTROL: PURE HADAMARD + 2D-VQ/LDLQ (EXL3/FITQ STYLE) ================", flush=True)
        model, tok = _load_muse_bf16("cuda")
        cal_ids, _, _ = _build_pure_generic_data(tok, args.work_dir)
        _pack_embeddings_and_kv(model)
        pk = _pack_body_knapsack(model, cal_ids, mri, target_total_bytes=target_bytes, caldera_r=0, top_caldera_layers=0)
        res_c = _eval_full_candidate(model, tok, args.work_dir, mri, "control_exl3_style")
        res_c["pack_meta"] = {"avg_bits_alloc": pk["avg_bits_alloc"]}
        save_json(res_c, os.path.join(args.out_dir, "g2_control.json"))
        del model
        _free()

    if args.stage in ("challenger_a", "all"):
        print("\n================ STAGE G2-CHALLENGER A: REINVESTMENT + CALDERA + KL HEAL + TEAL ================", flush=True)
        model, tok = _load_muse_bf16("cuda")
        cal_ids, _, heal_ids = _build_pure_generic_data(tok, args.work_dir)
        _pack_embeddings_and_kv(model)

        # Surgical dead-weight reinvestment driven strictly by Stage G1 MRI:
        # 1) Low-rank factorize self_attn.gate_proj (1.42B) where SVD R^2@1024 >= 0.96
        # 2) Bypass at most 2 lowest-KL attention-only layers if attn_bypass_kl < 0.05
        # 3) Light 12% OBS MLP trim (19968 -> 17536, mult of 128) on 8 flattest middle layers (L12..L40)
        lm = model.model.language_model
        surgery_log = {"lowrank_gates": 0, "bypassed_attn": [], "trimmed_mlps": []}
        for row in mri["layers_mri"]:
            li = row["layer"]
            if row["gate_svd_r2_1024"] >= 0.96:
                lm.layers[li].self_attn.gate_proj, _ = LowRankGateProj.from_linear(lm.layers[li].self_attn.gate_proj, None, rank=1024)
                surgery_log["lowrank_gates"] += 1
        attn_cands = sorted([r for r in mri["layers_mri"] if r["layer"] >= 4 and r["layer"] < 48], key=lambda r: r["attn_bypass_kl"])
        for r in attn_cands[:2]:
            if r["attn_bypass_kl"] < 0.05:
                lm.layers[r["layer"]].self_attn = MuseBypassAttn(r["layer"])
                surgery_log["bypassed_attn"].append(r["layer"])
        mlp_cands = sorted([r for r in mri["layers_mri"] if 10 <= r["layer"] <= 42], key=lambda r: r["block_bypass_kl"])[:8]
        m_layers = [r["layer"] for r in mlp_cands]
        inps_m = _collect_layer_inputs(model, cal_ids[:16], m_layers)
        for li in m_layers:
            if "down_in" in inps_m.get(li, {}):
                rms = inps_m[li]["down_in"].float().pow(2).mean(dim=0).sqrt()
                tinfo = trim_muse_mlp_obs(lm.layers[li].mlp, None, rms, keep_frac=0.88, multiple=128)
                if tinfo["trimmed"]:
                    surgery_log["trimmed_mlps"].append({"layer": li, **tinfo})
        print(f"[Challenger A] Surgery: {surgery_log}", flush=True)

        pk = _pack_body_knapsack(model, cal_ids, mri, target_total_bytes=target_bytes, caldera_r=16, top_caldera_layers=16)
        heal_info = _heal_pure_generic_kl(model, heal_ids, args.work_dir, steps=args.heal_steps, lr_max=3e-4, tag="challenger_a")
        res_a = _eval_full_candidate(model, tok, args.work_dir, mri, "challenger_a_healed")
        res_a["surgery"] = surgery_log
        res_a["heal"] = heal_info
        res_a["pack_meta"] = {"avg_bits_alloc": pk["avg_bits_alloc"]}

        # Stack TEAL-25% runtime contextual sparsity
        for li, ly in enumerate(lm.layers):
            if not isinstance(ly, MuseBypassDecoderLayer):
                ly.mlp = TEALMuseMLPWrapper(ly.mlp, sparsity=0.25)
        chunks = _load_wt2_bos_chunks(tok, args.work_dir, 2048)
        m_ref, _ = _load_muse_bf16("cuda")
        res_a["plus_teal_25_wt2"] = _eval_wt2_ppl_and_kld(model, m_ref, chunks, base_ppl=mri["wt2_test"]["ppl"], slice_len=128, tag="challenger_a_teal25")
        res_a["plus_teal_25_storage"] = model_exact_storage_bytes(model)
        del m_ref
        _free()

        save_json(res_a, os.path.join(args.out_dir, "g2_challenger_a.json"))
        del model
        _free()

    if args.stage in ("challenger_b", "all"):
        print("\n================ STAGE G2-CHALLENGER B: DENSE -> SPARSE MoE (E=12x1664, top-4) ================", flush=True)
        model, tok = _load_muse_bf16("cuda")
        cal_ids, _, heal_ids = _build_pure_generic_data(tok, args.work_dir)
        _pack_embeddings_and_kv(model)

        lm = model.model.language_model
        H_blk = make_hadamard_matrix(128, device="cuda", dtype=torch.float32)
        for li, ly in enumerate(lm.layers):
            moe = SparseRoutedMuseMLP.from_dense_mlp(ly.mlp, num_experts=12, top_k=4)
            # Pack all 12 experts (width 1664 = 13*128) cleanly at 2.0b 2D-VQ (gate/up/down)
            for e in range(12):
                for lst in (moe.gate_projs, moe.up_projs, moe.down_projs):
                    vq, _ = HadamardVQLinear.from_linear(lst[e], H_rot=None, bits=2.0, group_size=128, hadamard_block=128, seed=li * 31 + e, param_dtype=torch.bfloat16)
                    lst[e] = vq
            ly.mlp = moe
            # Pack attn projections (q/o/gate) at 2.0b Hadamard-VQ to match <= 12 GB budget
            for pn in ("q_proj", "o_proj", "gate_proj"):
                pm = getattr(ly.self_attn, pn)
                vq, _ = HadamardVQLinear.from_linear(pm, H_rot=None, bits=2.0, group_size=128, hadamard_block=128, seed=li * 97 + hash(pn) % 53, param_dtype=torch.bfloat16)
                setattr(ly.self_attn, pn, vq)
            if (li + 1) % 13 == 0:
                print(f"  [Challenger B] Converted & packed L{li:02d}/51", flush=True)

        heal_info = _heal_pure_generic_kl(model, heal_ids, args.work_dir, steps=args.heal_steps, lr_max=4e-4, tag="challenger_b_moe")
        res_b = _eval_full_candidate(model, tok, args.work_dir, mri, "challenger_b_moe")
        res_b["heal"] = heal_info
        save_json(res_b, os.path.join(args.out_dir, "g2_challenger_b.json"))
        del model
        _free()

    print("\n[DONE] Phase 6 requested stage(s) finished cleanly!", flush=True)


if __name__ == "__main__":
    main()
