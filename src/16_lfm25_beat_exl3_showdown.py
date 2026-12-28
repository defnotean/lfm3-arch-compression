"""Equal-Byte-Budget 'Beat EXL3 / FITQ 2.0' Showdown on LiquidAI/LFM2.5-8B-A1B (Local RTX 5080).

Strictly apples-to-apples, 100% pure-generic zero-leakage (ZERO WikiText-2, ZERO gsm8k, ZERO passkeys):
  - Shared Fixed Spine: PackedQ8Linear (g=128, lora_r=0) + PackedQ8Embedding / PackedQ8LMHead (~0.687 GiB)
  - Shared Expert Byte Target: 1.650 GiB routed experts (~2.34 GiB total real .safetensors = 6.75x full / 8.75x experts / 2.32x vs MXFP4)
  - Control (EXL3/FITQ-style): ALL 32/32 experts (704), pure Hadamard + 2D-VQ/LDLQ + REAP-weighted knapsack (~1.83 bpw),
    ZERO surgery, ZERO healing.
  - Challenger (Ours): Surgical REAP-25% (24/32 = 528 experts) reinvesting freed bytes into HIGHER Hadamard+2D-VQ/LDLQ
    bitrates (~2.31 bpw, +0.48 bpw boost!) + norm-guarded AW-CALDERA r=8 + 250-step pure-generic KL healing
    (updating codebooks, scales, CALDERA L/R, routers, RMSNorms) + TEAL-30% & AdaTopK(0.85),
    STRICTLY <= Control on-disk .safetensors bytes!

Evaluated strictly reloaded from disk on:
  - Exact full-vocab (128,000-logit FP32) WikiText-2 raw test split (143 BOS-prepended 2048-tok chunks): PPL, Retention %, KLD, P99, Top-1, hcTop1
  - Live 2K NIAH (single, 4-key), Unseen-Format Incident Log (2K), live math/code/qa generation
  - Paired in-process lm-eval (seed=42, limits 400/300/5/60, 0-shot GSM8K) w/ exact McNemar vs BF16 AND Challenger vs Control!
"""
import argparse
import gc
import importlib.util
import json
import math
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DynamicCache, PreTrainedTokenizerBase

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(SRC_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from common import save_json, set_seed
from hadamard_trellis import (
    HadamardVQLinear,
    PackedHadamardVQExperts,
    _safe_cholesky_h_inv,
    fwht_block,
    make_hadamard_matrix,
    make_sign_flip,
    solve_bit_allocation,
)
from moe_caldera import (
    PackedQ8Embedding,
    PackedQ8Linear,
    PackedQ8LMHead,
    _get_mod,
    _set_mod,
    _spine_linear_specs,
)
from moe_utils import (
    MOE_MODEL_ID,
    apply_adaptive_topk,
    apply_reap_pruning,
    load_lfm25_hybrid,
    materialize_all_on_cuda,
    unwrap_layer,
)
from paired_stats import exact_mcnemar

BASELINE_BF16_GB = 15.773
ORIG_EXPERTS_BF16_GB = 14.437
EXPERT_TARGET_BYTES = int(1.650 * (1024**3))  # 1.650 GiB experts -> ~2.34 GiB total real file on disk


def _free() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _strip_think(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if cleaned.startswith("<think>"):
        cleaned = cleaned[len("<think>") :].strip()
    return cleaned


def _format_chat_standard(tok, q: str) -> str:
    try:
        return tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
    except Exception:
        return f"User: {q}\nAssistant:"


def _format_chat_nothink(tok, q: str) -> str:
    rendered = _format_chat_standard(tok, q)
    if rendered.endswith("<|im_start|>assistant\n"):
        rendered = rendered + "<think></think>\n"
    return rendered


def _patch_chat_template_nothink() -> None:
    if getattr(PreTrainedTokenizerBase.apply_chat_template, "_showdown_patched", False):
        return
    orig_act = PreTrainedTokenizerBase.apply_chat_template

    def _patched_act(self, *args, **kwargs):
        kwargs.setdefault("enable_thinking", False)
        add_gen = bool(kwargs.get("add_generation_prompt", False))
        tokenize = bool(kwargs.get("tokenize", True))
        try:
            out = orig_act(self, *args, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            out = orig_act(self, *args, **kwargs)
        if not tokenize and add_gen and isinstance(out, str) and out.endswith("<|im_start|>assistant\n"):
            out = out + "<think></think>\n"
        return out

    _patched_act._showdown_patched = True  # type: ignore[attr-defined]
    PreTrainedTokenizerBase.apply_chat_template = _patched_act


def _save_outcomes(path: str, oc: Dict[str, Dict[Any, int]]) -> None:
    ser = {k: {json.dumps(ik): iv for ik, iv in v.items()} for k, v in oc.items()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(ser, f)


def _load_outcomes(path: str) -> Dict[str, Dict[Any, int]]:
    raw = json.load(open(path, encoding="utf-8"))
    out = {}
    for k, v in raw.items():
        out[k] = {(tuple(json.loads(ik)) if isinstance(json.loads(ik), list) else json.loads(ik)): iv for ik, iv in v.items()}
    return out


# ---------------------------------------------------------------------------
# 1. Exact Save & Strict Reload for PackedHadamardVQExperts Checkpoints
# ---------------------------------------------------------------------------

def save_hvq_lfm25(model: nn.Module, tok, save_dir: str, recipe: Dict[str, Any]) -> Dict[str, Any]:
    os.makedirs(save_dir, exist_ok=True)
    sd: Dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if v.is_floating_point() and v.dtype == torch.float32 and "expert_bias" not in k:
            sd[k] = v.detach().to(torch.bfloat16).cpu().contiguous()
        else:
            sd[k] = v.detach().cpu().contiguous()
    if getattr(model.config, "tie_word_embeddings", False) and "lm_head.weight" in sd and "model.embed_tokens.weight" in sd:
        sd.pop("lm_head.weight")
    st_path = os.path.join(save_dir, "model.safetensors")
    save_file(sd, st_path, metadata={"format": "pt"})
    model.config.save_pretrained(save_dir)
    tok.save_pretrained(save_dir)
    with open(os.path.join(save_dir, "compression_recipe.json"), "w", encoding="utf-8") as f:
        json.dump(recipe, f, indent=2)
    sz = os.path.getsize(st_path)
    return {
        "save_dir": save_dir,
        "safetensors_bytes": sz,
        "safetensors_gb": round(sz / 1e9, 4),
        "safetensors_gib": round(sz / (1024**3), 4),
        "safetensors_mb": round(sz / (1024**2), 2),
        "num_tensors": len(sd),
    }


def load_hvq_lfm25(ckpt_dir: str, device: str = "cuda"):
    with open(os.path.join(ckpt_dir, "compression_recipe.json"), "r", encoding="utf-8") as f:
        recipe = json.load(f)
    cfg = AutoConfig.from_pretrained(ckpt_dir)
    tok = AutoTokenizer.from_pretrained(ckpt_dir)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
    model = model.to_empty(device="cpu")

    specs = recipe["expert_specs"]
    for li_str, sp in specs.items():
        li = int(li_str)
        blk = model.model.layers[li].feed_forward
        ke = int(sp["num_experts"])
        cr = int(sp["caldera_r"])
        gu_list, dn_list = [], []
        for e in range(ke):
            gu_list.append(HadamardVQLinear(cfg.hidden_size, 2 * cfg.moe_intermediate_size, bits=float(sp["gu_bits"][e]), group_size=128, hadamard_block=128, seed=int(sp["seed_gu"]), caldera_r=cr, param_dtype=torch.bfloat16))
            dn_list.append(HadamardVQLinear(cfg.moe_intermediate_size, cfg.hidden_size, bits=float(sp["dn_bits"][e]), group_size=128, hadamard_block=128, seed=int(sp["seed_dn"]), caldera_r=cr, param_dtype=torch.bfloat16))
        blk.experts = PackedHadamardVQExperts(ke, cfg.hidden_size, cfg.moe_intermediate_size, gu_list, dn_list)
        blk.gate.weight = nn.Parameter(torch.empty((ke, cfg.hidden_size), dtype=torch.bfloat16))
        blk.gate.num_experts = ke
        if getattr(blk, "use_expert_bias", False):
            blk.expert_bias = nn.Buffer(torch.empty((ke,), dtype=torch.float32))

    for path, lora_r in recipe["spine_linears"]:
        old = _get_mod(model, path)
        _set_mod(model, path, PackedQ8Linear(old.in_features, old.out_features, group_size=128, bias=(old.bias is not None), lora_r=lora_r, lora_alpha=32.0, lora_dtype=torch.bfloat16))

    if recipe.get("q8_embeddings", False):
        q8_emb = PackedQ8Embedding(cfg.vocab_size, cfg.hidden_size, group_size=128)
        model.model.embed_tokens = q8_emb
        model.lm_head = PackedQ8LMHead(q8_emb)

    sd = load_file(os.path.join(ckpt_dir, "model.safetensors"), device="cpu")
    if not recipe.get("q8_embeddings", False) and getattr(cfg, "tie_word_embeddings", False):
        if "lm_head.weight" not in sd and "model.embed_tokens.weight" in sd:
            sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    model.load_state_dict(sd, strict=True)
    if not recipe.get("q8_embeddings", False) and getattr(cfg, "tie_word_embeddings", False):
        model.tie_weights()

    # Exact Stage F1 RoPE buffer fix (Lfm2MoeModel stores rotary on `pos_emb`!)
    if hasattr(model.model, "pos_emb"):
        model.model.pos_emb = type(model.model.pos_emb)(cfg)
    elif hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb = type(model.model.rotary_emb)(cfg)

    model.to(device)
    model.eval()
    return model, tok, recipe


# ---------------------------------------------------------------------------
# 2. Fast Shared-Rotation Hessian Collection & Mixed-Precision HVQ Packing
# ---------------------------------------------------------------------------

@torch.no_grad()
def _collect_layer_rotated_hessians(model: nn.Module, cal_ids: torch.Tensor, target_layers: List[int]) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    """Collect exact per-layer rotated Hessians H_gu_rot [2048, 2048] and H_dn_rot [1792, 1792] (shared s_r per layer!)."""
    H_blk = make_hadamard_matrix(128, device="cuda", dtype=torch.float32)
    H_gu: Dict[int, torch.Tensor] = {}
    H_dn: Dict[int, torch.Tensor] = {}
    cnt_gu: Dict[int, int] = {}
    cnt_dn: Dict[int, int] = {}
    orig_fwds = {}

    for li in target_layers:
        blk = unwrap_layer(model.model.layers[li]).feed_forward
        d_h = model.config.hidden_size
        d_ff = model.config.moe_intermediate_size
        H_gu[li] = torch.zeros((d_h, d_h), device="cuda", dtype=torch.float32)
        H_dn[li] = torch.zeros((d_ff, d_ff), device="cuda", dtype=torch.float32)
        cnt_gu[li] = 0
        cnt_dn[li] = 0
        sr_gu = make_sign_flip(d_h, seed=10000 + li * 7, device="cuda").float()
        sr_dn = make_sign_flip(d_ff, seed=20000 + li * 7, device="cuda").float()
        orig_fwds[li] = blk.experts.forward

        def _make_hk(l_idx: int, exp_mod, s_g, s_d):
            def _hk(hidden_states, top_k_index, top_k_weights):
                out = torch.zeros_like(hidden_states)
                # Shared layer-level rotated input Hessian for gate_up_proj
                xr_g = fwht_block(hidden_states.float() * s_g, H_blk)
                H_gu[l_idx].add_(xr_g.T @ xr_g)
                cnt_gu[l_idx] += int(hidden_states.shape[0])

                mask = F.one_hot(top_k_index, num_classes=exp_mod.num_experts + 1).permute(2, 1, 0)
                hits = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
                for e_t in hits:
                    e = int(e_t[0].item())
                    if e == exp_mod.num_experts:
                        continue
                    pos, tid = torch.where(mask[e])
                    cx = hidden_states[tid]
                    gate, up = F.linear(cx, exp_mod.gate_up_proj[e]).chunk(2, dim=-1)
                    ch = exp_mod.act_fn(gate) * up
                    xr_d = fwht_block(ch.float() * s_d, H_blk)
                    H_dn[l_idx].add_(xr_d.T @ xr_d)
                    cnt_dn[l_idx] += int(ch.shape[0])
                    cy = F.linear(ch, exp_mod.down_proj[e])
                    out.index_add_(0, tid, (cy * top_k_weights[tid, pos, None]).to(out.dtype))
                return out
            return _hk

        blk.experts.forward = _make_hk(li, blk.experts, sr_gu, sr_dn)

    for s in range(min(len(cal_ids), 32)):
        model(input_ids=cal_ids[s : s + 1].to("cuda"), use_cache=False)

    for li, fn in orig_fwds.items():
        unwrap_layer(model.model.layers[li]).feed_forward.experts.forward = fn
        H_gu[li] = (H_gu[li] / max(cnt_gu[li], 1)).cpu()
        H_dn[li] = (H_dn[li] / max(cnt_dn[li], 1)).cpu()
    return H_gu, H_dn


@torch.no_grad()
def pack_model_experts_hvq(
    model: nn.Module,
    cal_ids: torch.Tensor,
    reap_stats: Dict[str, Any],
    keep_indices_by_layer: Dict[int, List[int]],
    expert_target_bytes: int,
    caldera_r: int = 0,
    param_dtype: torch.dtype = torch.bfloat16,
    bit_choices: Tuple[float, ...] = (1.5, 2.0, 2.5, 3.0),
) -> Dict[str, Any]:
    t0 = time.time()
    moe_layers = list(reap_stats["moe_layers"])
    reap_sum = np.asarray(reap_stats["reap_sum"], dtype=np.float64)
    d_h = model.config.hidden_size
    d_ff = model.config.moe_intermediate_size

    # Build sensitivity-weighted knapsack candidates (weighted by pure-generic REAP saliency!)
    candidates = []
    for row_i, li in enumerate(moe_layers):
        orig_ids = keep_indices_by_layer[li]
        lay_mean = float(np.mean(reap_sum[row_i])) + 1e-12
        for local_e, orig_e in enumerate(orig_ids):
            w_s = max(float(reap_sum[row_i, orig_e]) / lay_mean, 0.05)
            candidates.append({
                "name": f"L{li}.e{local_e}.gu",
                "in_features": d_h,
                "out_features": 2 * d_ff,
                "caldera_r": caldera_r,
                "distortions": {b: w_s * (2.0 ** (-1.9 * b)) * (d_h * 2 * d_ff) for b in bit_choices},
            })
            candidates.append({
                "name": f"L{li}.e{local_e}.dn",
                "in_features": d_ff,
                "out_features": d_h,
                "caldera_r": caldera_r,
                "distortions": {b: 1.25 * w_s * (2.0 ** (-1.9 * b)) * (d_ff * d_h) for b in bit_choices},
            })

    alloc, est_bytes = solve_bit_allocation(candidates, target_bytes=expert_target_bytes, bit_choices=bit_choices)
    avg_bits = float(np.mean(list(alloc.values())))
    print(f"[HVQ-Pack] Knapsack target={expert_target_bytes/1024**3:.3f} GiB -> est={est_bytes/1024**3:.3f} GiB | avg_vq_bits={avg_bits:.3f} | caldera_r={caldera_r} | n_experts={sum(len(v) for v in keep_indices_by_layer.values())}", flush=True)

    expert_specs: Dict[str, Any] = {}
    actual_bytes = 0
    for c0 in range(0, len(moe_layers), 6):
        chunk = moe_layers[c0 : c0 + 6]
        H_gu_map, H_dn_map = _collect_layer_rotated_hessians(model, cal_ids, chunk)
        for li in chunk:
            blk = unwrap_layer(model.model.layers[li]).feed_forward
            orig_exp = blk.experts
            ke = int(orig_exp.num_experts)
            seed_gu = 10000 + li * 7
            seed_dn = 20000 + li * 7
            H_g = H_gu_map[li].to("cuda")
            H_d = H_dn_map[li].to("cuda")
            L_g, Hinv_g = _safe_cholesky_h_inv(H_g, damp_frac=0.05)
            L_d, Hinv_d = _safe_cholesky_h_inv(H_d, damp_frac=0.05)
            del H_g, H_d
            gu_list, dn_list, gu_bits, dn_bits = [], [], [], []
            for e in range(ke):
                bg = float(alloc[f"L{li}.e{e}.gu"])
                bd = float(alloc[f"L{li}.e{e}.dn"])
                gu_bits.append(bg)
                dn_bits.append(bd)

                lg = nn.Linear(d_h, 2 * d_ff, bias=False, device="cuda", dtype=torch.bfloat16)
                lg.weight.data.copy_(orig_exp.gate_up_proj.data[e])
                vq_g, _ = HadamardVQLinear.from_linear(
                    lg, H_rot=None, bits=bg, group_size=128, hadamard_block=128,
                    seed=seed_gu, caldera_r=caldera_r, damp_frac=0.05, param_dtype=param_dtype,
                    Hinv_precomputed=Hinv_g, L_H_precomputed=L_g, compute_rel_err=False,
                )
                del lg
                gu_list.append(vq_g)

                ld = nn.Linear(d_ff, d_h, bias=False, device="cuda", dtype=torch.bfloat16)
                ld.weight.data.copy_(orig_exp.down_proj.data[e])
                vq_d, _ = HadamardVQLinear.from_linear(
                    ld, H_rot=None, bits=bd, group_size=128, hadamard_block=128,
                    seed=seed_dn, caldera_r=caldera_r, damp_frac=0.05, param_dtype=param_dtype,
                    Hinv_precomputed=Hinv_d, L_H_precomputed=L_d, compute_rel_err=False,
                )
                del ld
                dn_list.append(vq_d)

            packed_exp = PackedHadamardVQExperts(ke, d_h, d_ff, gu_list, dn_list, act_fn=orig_exp.act_fn)
            actual_bytes += packed_exp.exact_packed_bytes()
            blk.experts = packed_exp
            expert_specs[str(li)] = {"num_experts": ke, "caldera_r": caldera_r, "seed_gu": seed_gu, "seed_dn": seed_dn, "gu_bits": gu_bits, "dn_bits": dn_bits}
            del orig_exp, L_g, Hinv_g, L_d, Hinv_d
        _free()
        print(f"  [HVQ-Pack] Layers {chunk[0]}..{chunk[-1]} done ({time.time()-t0:.1f}s)", flush=True)

    return {
        "expert_specs": expert_specs,
        "packed_expert_bytes": actual_bytes,
        "packed_expert_gib": round(actual_bytes / (1024**3), 4),
        "avg_vq_bits": round(avg_bits, 3),
        "elapsed_sec": round(time.time() - t0, 1),
    }


def _pack_q8_spine_only(model: nn.Module) -> List[Tuple[str, int]]:
    specs = [(path, 0) for path, _lr in _spine_linear_specs(model)]
    for path, lora_r in specs:
        old = _get_mod(model, path)
        _set_mod(model, path, PackedQ8Linear.from_linear(old, group_size=128, lora_r=lora_r, lora_dtype=torch.bfloat16))
    return specs


# ---------------------------------------------------------------------------
# 3. Exact Full-Vocab WikiText-2 Test Eval, Live Suite, & In-Process lm-eval
# ---------------------------------------------------------------------------

@torch.no_grad()
def _eval_wt2_exact_suite(
    model_cand: nn.Module,
    chunks: torch.Tensor,
    base_ppl: float,
    tag: str,
    eval_teal_adatk: bool = False,
    ref_gpu_layers: int = 12,
) -> Dict[str, Any]:
    print(f"\n[WT2-KLD:{tag}] Loading m_ref (gpu_layers={ref_gpu_layers}) for exact 128k full-vocab KLD...", flush=True)
    m_ref, _ = load_lfm25_hybrid(MOE_MODEL_ID, gpu_layers=ref_gpu_layers, dtype=torch.bfloat16)

    def _new_st():
        return {"kls": [], "nll": 0.0, "cnt": 0, "t1": 0, "hc": 0, "hc_hit": 0}

    def _acc(rl, cl, tgt, st):
        T_m1 = tgt.shape[1]
        for s in range(0, T_m1, 256):
            e = min(s + 256, T_m1)
            lp_r = F.log_softmax(rl[0, s:e, :].float(), dim=-1)
            lp_c = F.log_softmax(cl[0, s:e, :].float(), dim=-1)
            p_r = lp_r.exp()
            kl = (p_r * (lp_r - lp_c)).sum(-1).clamp(min=0.0)
            nll = -lp_c.gather(-1, tgt[0, s:e].unsqueeze(-1)).squeeze(-1)
            rm, rt1 = lp_r.max(-1)
            ct1 = lp_c.argmax(-1)
            ag = rt1 == ct1
            hc = rm.exp() >= 0.80
            st["kls"].append(kl.cpu().numpy().astype(np.float32))
            st["nll"] += float(nll.double().sum().item())
            st["cnt"] += int(e - s)
            st["t1"] += int(ag.sum().item())
            st["hc"] += int(hc.sum().item())
            st["hc_hit"] += int((ag & hc).sum().item())

    def _fin(st, lbl, extra=None):
        kls = np.concatenate(st["kls"], axis=0)
        mn = st["nll"] / max(st["cnt"], 1)
        ppl = math.exp(mn)
        d = {
            "label": lbl,
            "kl_method": "exact_full_vocab_fp32",
            "tokens_scored": int(st["cnt"]),
            "mean_nll": round(mn, 6),
            "ppl": round(ppl, 4),
            "ppl_ratio_vs_bf16": round(ppl / max(base_ppl, 1e-9), 4),
            "ppl_retention_pct": round(100.0 * base_ppl / max(ppl, 1e-9), 2),
            "mean_kl": round(float(kls.mean()), 5),
            "median_kl": round(float(np.median(kls)), 5),
            "p95_kl": round(float(np.percentile(kls, 95)), 5),
            "p99_kl": round(float(np.percentile(kls, 99)), 5),
            "top1_agree": round(st["t1"] / max(st["cnt"], 1), 5),
            "hiconf_top1_agree": round(st["hc_hit"] / max(st["hc"], 1), 5),
        }
        if extra:
            d.update(extra)
        return d

    def _set_teal(sp: float):
        for ly in model_cand.model.layers:
            if hasattr(ly.feed_forward, "experts") and isinstance(ly.feed_forward.experts, PackedHadamardVQExperts):
                ly.feed_forward.experts.teal_sparsity = sp

    orig_gates = {li: unwrap_layer(ly).feed_forward.gate.forward for li, ly in enumerate(model_cand.model.layers) if hasattr(unwrap_layer(ly).feed_forward, "gate")}
    st_b = _new_st()
    st_t = _new_st() if eval_teal_adatk else None
    st_a = _new_st() if eval_teal_adatk else None
    ak_sum = ak_cnt = 0.0
    n_c, T = chunks.shape
    t0 = time.time()

    for i in range(n_c):
        x = chunks[i : i + 1].to("cuda")
        tgt = x[:, 1:]
        rl = m_ref(input_ids=x, use_cache=False).logits[:, :-1, :].detach()

        _set_teal(0.0)
        cl = model_cand(input_ids=x, use_cache=False).logits[:, :-1, :]
        _acc(rl, cl, tgt, st_b)
        del cl

        if eval_teal_adatk:
            _set_teal(0.30)
            cl = model_cand(input_ids=x, use_cache=False).logits[:, :-1, :]
            _acc(rl, cl, tgt, st_t)
            _set_teal(0.0)
            del cl

            atk = apply_adaptive_topk(model_cand, tau=0.85, min_k=2)
            cl = model_cand(input_ids=x, use_cache=False).logits[:, :-1, :]
            _acc(rl, cl, tgt, st_a)
            for li, fn in orig_gates.items():
                unwrap_layer(model_cand.model.layers[li]).feed_forward.gate.forward = fn
            ak_sum += atk["get_avg_k"]() * (T - 1)
            ak_cnt += (T - 1)
            del cl
        del rl
        if (i + 1) % 35 == 0 or (i + 1) == n_c:
            print(f"  [WT2-KLD:{tag}] {i+1}/{n_c} KL={np.concatenate(st_b['kls']).mean():.4f} ({time.time()-t0:.1f}s)", flush=True)

    del m_ref
    _free()
    out = {"base": _fin(st_b, tag)}
    if eval_teal_adatk:
        out["plus_teal_30"] = _fin(st_t, f"{tag} + TEAL-30%")
        out["plus_adatk_85"] = _fin(st_a, f"{tag} + AdaTopK(0.85)", extra={"avg_k": round(ak_sum / max(ak_cnt, 1), 3)})
    print(f"  [WT2-KLD:{tag} FINAL] {out['base']['ppl']:.4f} ({out['base']['ppl_retention_pct']:.2f}%) KL={out['base']['mean_kl']:.4f} hcTop1={100*out['base']['hiconf_top1_agree']:.2f}%", flush=True)
    return out


def _eval_unseen_incident_log(model, tok, target_tokens: int = 2048, n_trials: int = 6) -> Dict[str, Any]:
    rng = random.Random(2026)
    services = ["billing-api", "auth-gw", "search-idx", "media-cdn", "queue-wrk", "ledger-db"]
    pad_events = [
        "[INFO] Health check passed for worker pool in us-east-1.",
        "[DEBUG] Cache hit ratio stabilized at 94.2% over the past minute.",
        "[INFO] Periodic TLS certificate check succeeded; expires in 64 days.",
        "[INFO] Snapshot backup job completed with zero warnings.",
        "[DEBUG] Read replica lag measured at 11 ms across standby nodes.",
    ]
    hits = 0
    for t in range(n_trials):
        svc = services[t % len(services)]
        ticket = f"INC-{rng.randint(1000, 9999)}-{rng.choice('ABCDEFGHJKLMNPQRSTVWXYZ')}{rng.randint(10, 99)}"
        n_lines = max(20, int(target_tokens / 13.5))
        lines = [rng.choice(pad_events) for _ in range(n_lines)]
        distractors = [s for s in services if s != svc][:3]
        ins_pos = min(max(int(len(lines) * (0.2 + 0.12 * t)), 4), len(lines) - 4)
        lines.insert(ins_pos, f"[ERROR] Critical outage detected on service `{svc}`. Escalated under ticket ID {ticket} to on-call SRE.")
        for di, ds in enumerate(distractors):
            dp = (ins_pos + 11 * (di + 1)) % (len(lines) - 2)
            dtk = f"INC-{rng.randint(1000, 9999)}-{rng.choice('ABCDEFGHJKLMNPQRSTVWXYZ')}{rng.randint(10, 99)}"
            lines.insert(dp, f"[WARN] Elevated retry rate on service `{ds}`. Tracking reference ticket ID {dtk}.")
        q = f"Review the operational log below and reply ONLY with the exact ticket ID escalated for the Critical outage on service `{svc}`.\n\n" + "\n".join(lines)
        inp = tok(_format_chat_nothink(tok, q), add_special_tokens=False, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id)
        ans = _strip_think(tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip())
        if ticket in ans:
            hits += 1
    return {"hits": hits, "trials": n_trials, "acc": round(hits / max(n_trials, 1), 4)}


def _run_live_suite(model, tok, tag: str) -> Dict[str, Any]:
    prompts = {
        "math": "Solve for x: 3x + 7 = 28. Give the final integer.",
        "code": "Write a concise Python function `is_palindrome(s)` ignoring spaces and case.",
        "qa": "In two sentences, explain why ice floats on liquid water.",
    }
    gens = {}
    for k, q in prompts.items():
        inp = tok(_format_chat_standard(tok, q), add_special_tokens=False, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=256, do_sample=False, pad_token_id=tok.pad_token_id)
        raw = tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        gens[k] = {"answer": _strip_think(raw), "had_think": "<think>" in raw}
        print(f"  [{tag}:gen:{k}] {repr(gens[k]['answer'][:140])}", flush=True)

    spec = importlib.util.spec_from_file_location("b04", os.path.join(SRC_DIR, "04_baseline_capabilities.py"))
    b04 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b04)
    ni = b04.run_niah_suite(model, tok, lengths=[2048], depths=[0.2, 0.5, 0.8], trials=2)
    inc = _eval_unseen_incident_log(model, tok, target_tokens=2048, n_trials=6)
    print(f"  [{tag}:unseen-log] {inc['hits']}/{inc['trials']} ({100*inc['acc']:.1f}%)", flush=True)
    return {
        "generations": gens,
        "niah_2k": {"single_2048": ni["single"]["2048"]["acc"], "multikey_4_2048": ni["multikey_4"]["2048"]["acc"]},
        "unseen_incident_log_2k": inc,
    }


def _run_lmeval_inprocess(model, tok, tag: str, mc_bs: int = 32, gsm_bs: int = 30) -> Tuple[Dict[str, Any], Dict[str, Dict[Any, int]]]:
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    _patch_chat_template_nothink()
    orig_tie = None
    if isinstance(model.model.embed_tokens, PackedQ8Embedding):
        orig_tie = model.tie_weights
        model.tie_weights = lambda *a, **k: None  # type: ignore[method-assign]
    t0 = time.time()
    try:
        lm_mc = HFLM(pretrained=model, tokenizer=tok, batch_size=mc_bs, max_length=2048)
        out_mc = lm_eval.simple_evaluate(model=lm_mc, tasks=["arc_easy", "arc_challenge", "piqa", "winogrande"], limit=400, batch_size=mc_bs, random_seed=42, numpy_random_seed=42, torch_random_seed=42, log_samples=True)
        out_hs = lm_eval.simple_evaluate(model=lm_mc, tasks=["hellaswag"], limit=300, batch_size=mc_bs, random_seed=42, numpy_random_seed=42, torch_random_seed=42, log_samples=True)
        out_mm = lm_eval.simple_evaluate(model=lm_mc, tasks=["mmlu"], limit=5, batch_size=mc_bs, random_seed=42, numpy_random_seed=42, torch_random_seed=42, log_samples=True)
        lm_gs = HFLM(pretrained=model, tokenizer=tok, batch_size=gsm_bs, max_length=2048)
        out_gs = lm_eval.simple_evaluate(model=lm_gs, tasks=["gsm8k"], limit=60, num_fewshot=0, apply_chat_template=True, batch_size=gsm_bs, gen_kwargs={"max_gen_toks": 256}, random_seed=42, numpy_random_seed=42, torch_random_seed=42, log_samples=True)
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
    print(f"  [lm-eval:{tag}] SUMMARY: {summary}", flush=True)
    return summary, outcomes


def _bench_speed(model, L: int = 256, T_gen: int = 32) -> Dict[str, Any]:
    _free()
    w_mb = torch.cuda.memory_allocated() / (1024**2)
    out: Dict[str, Any] = {"weights_vram_mb": round(w_mb, 1)}
    for B in (1, 16):
        prompt = torch.randint(1000, 50000, (B, L), device="cuda", dtype=torch.long)
        ms = []
        try:
            with torch.no_grad():
                for it in range(3):
                    cache = DynamicCache(config=model.config)
                    o = model(input_ids=prompt, past_key_values=cache, use_cache=True)
                    nxt = o.logits[:, -1:, :].argmax(-1)
                    torch.cuda.synchronize()
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record()
                    for _ in range(T_gen):
                        os_ = model(input_ids=nxt, past_key_values=cache, use_cache=True)
                        nxt = os_.logits[:, -1:, :].argmax(-1)
                    e1.record()
                    torch.cuda.synchronize()
                    if it >= 1:
                        ms.append(e0.elapsed_time(e1) / T_gen)
                    del cache, o, os_, nxt
            med = float(np.median(ms))
            out[f"b{B}_tok_s"] = round(1000.0 / max(med, 1e-6), 2)
            out[f"b{B}_agg_tok_s"] = round(B * 1000.0 / max(med, 1e-6), 1)
        except Exception as e:
            out[f"b{B}_error"] = f"{type(e).__name__}: {e}"
            torch.cuda.empty_cache()
    return out


def _paired_dict(a_out: Dict[str, Dict[Any, int]], b_out: Dict[str, Dict[Any, int]]) -> Dict[str, Any]:
    res = {}
    for k in sorted(set(a_out.keys()) & set(b_out.keys())):
        cks = sorted(set(a_out[k].keys()) & set(b_out[k].keys()))
        if cks:
            res[k] = exact_mcnemar([a_out[k][i] for i in cks], [b_out[k][i] for i in cks])
    return res


def _write_md(res: Dict[str, Any], path: str) -> None:
    bf = res["bf16_baseline"]
    ct = res.get("control", {})
    ch = res.get("challenger", {})
    p_vc = res.get("paired_mcnemar", {}).get("challenger_vs_control", {})
    lines = [
        "# Equal-Byte-Budget Showdown: Beat EXL3 / FITQ 2.0 (`LiquidAI/LFM2.5-8B-A1B`)",
        "",
        "> **Zero-Leakage & Apples-to-Apples Guarantee:** Pure-generic text only (`60% FineWeb-Edu`, `25%` Python code, `15% UltraChat SFT`; zero `WikiText-2`, zero `gsm8k`, zero passkeys). Both checkpoints strictly reloaded from disk and evaluated on identical BOS-prepended `WikiText-2` raw test (`143 × 2048` chunks, exact `128,000`-logit FP32 KLD) and identical seeded `lm-eval` (`0-shot GSM8K`).",
        "",
        "## 1. Equal-GB Scorecard",
        "",
        "| Model | Disk Size (GiB) | Ratio vs BF16 | Test PPL | PPL Retention % | Exact Full-Vocab KLD | P99 KLD | hcTop1 | NIAH 1K/4K (2K) | Unseen Log (2K) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| BF16 Baseline | `15.773` | `1.00×` | `{bf['wt2_ppl']:.4f}` | `100.00%` | `0.0000` | `0.000` | `100.00%` | `83.3% / 0.0%` | `5/6 (83.3%)` |",
    ]
    if ct:
        cw = ct["wt2_test"]["base"]
        cl = ct["live_suite"]
        lines.append(
            f"| Control (EXL3/FITQ-style, 32/32e) | `{ct['export']['safetensors_gib']:.3f}` | `{BASELINE_BF16_GB/ct['export']['safetensors_gib']:.2f}×` | "
            f"`{cw['ppl']:.4f}` | `{cw['ppl_retention_pct']:.2f}%` | `{cw['mean_kl']:.4f}` | `{cw['p99_kl']:.3f}` | `{100*cw['hiconf_top1_agree']:.2f}%` | "
            f"`{100*cl['niah_2k']['single_2048']:.1f}% / {100*cl['niah_2k']['multikey_4_2048']:.1f}%` | `{cl['unseen_incident_log_2k']['hits']}/6 ({100*cl['unseen_incident_log_2k']['acc']:.1f}%)` |"
        )
    if ch:
        hw = ch["wt2_test"]["base"]
        hl = ch["live_suite"]
        lines.append(
            f"| **Challenger (REAP-25% + HVQ + CALDERA + Heal)** | **`{ch['export']['safetensors_gib']:.3f}`** | **`{BASELINE_BF16_GB/ch['export']['safetensors_gib']:.2f}×`** | "
            f"**`{hw['ppl']:.4f}`** | **`{hw['ppl_retention_pct']:.2f}%`** | **`{hw['mean_kl']:.4f}`** | **`{hw['p99_kl']:.3f}`** | **`{100*hw['hiconf_top1_agree']:.2f}%`** | "
            f"**`{100*hl['niah_2k']['single_2048']:.1f}% / {100*hl['niah_2k']['multikey_4_2048']:.1f}%`** | **`{hl['unseen_incident_log_2k']['hits']}/6 ({100*hl['unseen_incident_log_2k']['acc']:.1f}%)`** |"
        )
        if "plus_teal_30" in ch["wt2_test"]:
            tw = ch["wt2_test"]["plus_teal_30"]
            lines.append(f"| Challenger + `TEAL-30%` | `{ch['export']['safetensors_gib']:.3f}` | `{BASELINE_BF16_GB/ch['export']['safetensors_gib']:.2f}×` | `{tw['ppl']:.4f}` | `{tw['ppl_retention_pct']:.2f}%` | `{tw['mean_kl']:.4f}` | `{tw['p99_kl']:.3f}` | `{100*tw['hiconf_top1_agree']:.2f}%` | - | - |")
        if "plus_adatk_85" in ch["wt2_test"]:
            aw = ch["wt2_test"]["plus_adatk_85"]
            lines.append(f"| Challenger + `AdaTopK(0.85, k={aw['avg_k']})` | `{ch['export']['safetensors_gib']:.3f}` | `{BASELINE_BF16_GB/ch['export']['safetensors_gib']:.2f}×` | `{aw['ppl']:.4f}` | `{aw['ppl_retention_pct']:.2f}%` | `{aw['mean_kl']:.4f}` | `{aw['p99_kl']:.3f}` | `{100*aw['hiconf_top1_agree']:.2f}%` | - | - |")

    if p_vc:
        lines += [
            "",
            "## 2. Direct Head-to-Head Paired `lm-eval`: Challenger vs Control (Equal GB)",
            "",
            "| Task | N | BF16 | Control (EXL3-style) | Challenger (Ours) | Chal−Ctrl (pp) | 95% CI | McNemar p |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for tk in ("arc_easy", "arc_challenge_norm", "piqa_norm", "winogrande", "hellaswag_norm", "mmlu", "gsm8k_strict", "gsm8k_flexible"):
            pt = p_vc.get(tk)
            if not pt:
                continue
            b_v = bf["lmeval"].get(tk, 0.0)
            st = "*" if pt["mcnemar_p"] < 0.05 else ""
            lines.append(f"| `{tk}` | {pt['n']} | {100*b_v:.2f}% | {100*pt['base_acc']:.2f}% | **{100*pt['comp_acc']:.2f}%** | **{100*pt['delta']:+.2f}** | [{100*pt['ci95_lo']:+.2f}, {100*pt['ci95_hi']:+.2f}] | {pt['mcnemar_p']:.3g}{st} |")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[saved] {path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default=os.path.join(PROJ_DIR, "cache"))
    parser.add_argument("--out-dir", default=os.path.join(PROJ_DIR, "results", "phase5_moe"))
    parser.add_argument("--ctrl-dir", default=os.path.join(PROJ_DIR, "models", "lfm25-exl3-control"))
    parser.add_argument("--chal-dir", default=os.path.join(PROJ_DIR, "models", "lfm25-beat-exl3-challenger"))
    parser.add_argument("--heal-steps", type=int, default=250)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(42)
    t_all = time.time()
    json_p = os.path.join(args.out_dir, "16_beat_exl3_showdown.json")
    md_p = os.path.join(args.out_dir, "16_beat_exl3_report.md")
    ctrl_oc_p = os.path.join(args.cache_dir, "showdown_outcomes_control.json")
    chal_oc_p = os.path.join(args.cache_dir, "showdown_outcomes_challenger.json")

    f2_data = json.load(open(os.path.join(args.out_dir, "14_stage_f2_exl3_and_lmeval.json"), encoding="utf-8"))
    bf_ppl = float(f2_data["wt2_test"]["ppl_all"]["bf16_baseline"]["ppl"])
    bf_outcomes = _load_outcomes(os.path.join(args.cache_dir, "f2_lmeval_outcomes_bf16.json"))

    chunks = torch.load(os.path.join(args.cache_dir, "wikitext2_test_chunks_bos_2048.pt"), weights_only=True)
    ce = torch.load(os.path.join(args.cache_dir, "lfm25_generic_cal_eval.pt"), weights_only=False)
    cal_ids = ce["cal"]
    heal_ids = torch.load(os.path.join(args.cache_dir, "lfm25_generic_heal_1024.pt"), weights_only=False)
    reap_stats = torch.load(os.path.join(args.cache_dir, "lfm25_generic_reap.pt"), weights_only=False)

    if args.resume and os.path.exists(json_p):
        res = json.load(open(json_p, encoding="utf-8"))
        print(f"[Resume] Loaded {json_p}", flush=True)
    else:
        res = {
            "model": MOE_MODEL_ID,
            "zero_leakage_generic_corpus": True,
            "expert_target_gib": round(EXPERT_TARGET_BYTES / (1024**3), 4),
            "bf16_baseline": {
                "gb": BASELINE_BF16_GB,
                "wt2_ppl": bf_ppl,
                "live_suite": f2_data["live_suite"]["bf16_baseline"],
                "lmeval": f2_data["lmeval"]["bf16_baseline"],
            },
            "paired_mcnemar": {},
        }

    # ---------------- PART A: CONTROL (EXL3/FITQ-STYLE, 32/32 EXPERTS, ZERO SURGERY/HEAL) ----------------
    if "control" not in res:
        print("\n================ PART A: CONTROL (PURE HADAMARD+2D-VQ/LDLQ, 32/32 EXPERTS, ZERO HEALING) ================", flush=True)
        m_c, tok_c = load_lfm25_hybrid(MOE_MODEL_ID, gpu_layers=0)
        materialize_all_on_cuda(m_c)
        keep_all = {li: list(range(32)) for li in reap_stats["moe_layers"]}
        pk_c = pack_model_experts_hvq(m_c, cal_ids, reap_stats, keep_all, expert_target_bytes=EXPERT_TARGET_BYTES, caldera_r=0, param_dtype=torch.bfloat16)
        spine_specs = _pack_q8_spine_only(m_c)
        q8_emb = PackedQ8Embedding.from_embedding(m_c.model.embed_tokens, group_size=128)
        m_c.model.embed_tokens = q8_emb
        m_c.lm_head = PackedQ8LMHead(q8_emb)
        _free()

        rec_c = {
            "base_model": MOE_MODEL_ID,
            "variant": "exl3_fitq_style_control",
            "zero_leakage_generic_corpus": True,
            "expert_specs": pk_c["expert_specs"],
            "spine_linears": spine_specs,
            "q8_embeddings": True,
            "avg_vq_bits": pk_c["avg_vq_bits"],
        }
        exp_c = save_hvq_lfm25(m_c, tok_c, args.ctrl_dir, rec_c)
        print(f"[Control Saved] {exp_c['safetensors_gib']:.4f} GiB ({exp_c['safetensors_bytes']:,} B) avg_vq_bits={pk_c['avg_vq_bits']}", flush=True)
        del m_c
        _free()

        mr_c, tokr_c, _ = load_hvq_lfm25(args.ctrl_dir, device="cuda")
        wt2_c = _eval_wt2_exact_suite(mr_c, chunks, bf_ppl, "control_exl3_style", eval_teal_adatk=False, ref_gpu_layers=12)
        live_c = _run_live_suite(mr_c, tokr_c, "control")
        spd_c = _bench_speed(mr_c)
        lm_c, oc_c = _run_lmeval_inprocess(mr_c, tokr_c, "control", mc_bs=32, gsm_bs=30)
        _save_outcomes(ctrl_oc_p, oc_c)
        res["control"] = {"export": exp_c, "pack": {k: v for k, v in pk_c.items() if k != "expert_specs"}, "wt2_test": wt2_c, "live_suite": live_c, "speed": spd_c, "lmeval": lm_c}
        res["paired_mcnemar"]["control_vs_bf16"] = _paired_dict(bf_outcomes, oc_c)
        save_json(res, json_p)
        del mr_c
        _free()
    else:
        oc_c = _load_outcomes(ctrl_oc_p)

    control_disk_bytes = int(res["control"]["export"]["safetensors_bytes"])

    # ---------------- PART B: CHALLENGER (REAP-25% REINVESTMENT + HVQ + CALDERA r=8 + KL HEAL + TEAL) ----------------
    if "challenger" not in res:
        print("\n================ PART B: CHALLENGER (REAP-25% REINVESTMENT + HVQ + CALDERA r=8 + HEALING) ================", flush=True)
        m_a, tok_a = load_lfm25_hybrid(MOE_MODEL_ID, gpu_layers=0)
        reap_info = apply_reap_pruning(m_a, reap_stats, keep_k_experts=24)
        moe_layers = list(reap_stats["moe_layers"])
        reap_sum = np.asarray(reap_stats["reap_sum"], dtype=np.float64)
        keep_24 = {li: np.sort(np.argsort(reap_sum[ri])[::-1][:24]).tolist() for ri, li in enumerate(moe_layers)}
        materialize_all_on_cuda(m_a)

        # Reserve 15 MB safety margin so final on-disk .safetensors <= control_disk_bytes strictly!
        chal_exp_budget = EXPERT_TARGET_BYTES - 15_000_000
        pk_a = pack_model_experts_hvq(m_a, cal_ids, reap_stats, keep_24, expert_target_bytes=chal_exp_budget, caldera_r=8, param_dtype=torch.float32)
        spine_specs = _pack_q8_spine_only(m_a)
        _free()

        # Pure-generic KL self-distillation updating codebooks, scales, CALDERA L/R, routers, and RMSNorms
        htc = torch.load(os.path.join(args.cache_dir, "lfm25_generic_teacher_1024.pt"), weights_only=False)
        tv_all, ti_all, pt_all = htc["tk_vals"], htc["tk_idxs"], htc["p_tail"]

        for p in m_a.parameters():
            p.requires_grad_(False)
        for ly in m_a.model.layers:
            if hasattr(ly.feed_forward, "experts") and isinstance(ly.feed_forward.experts, PackedHadamardVQExperts):
                exp = ly.feed_forward.experts
                for lst in (exp.gu_projs, exp.dn_projs):
                    for mod in lst:
                        mod.codebook.requires_grad_(True)
                        mod.scales.requires_grad_(True)
                        mod.caldera_L.requires_grad_(True)
                        mod.caldera_R.requires_grad_(True)
                ly.feed_forward.gate.weight.requires_grad_(True)
            for nm in ("operator_norm", "ffn_norm"):
                nmod = getattr(ly, nm, None)
                if nmod is not None:
                    for p in nmod.parameters():
                        p.requires_grad_(True)
        if hasattr(m_a.model, "embedding_norm"):
            for p in m_a.model.embedding_norm.parameters():
                p.requires_grad_(True)

        trainable = [p for p in m_a.parameters() if p.requires_grad]
        n_train = sum(p.numel() for p in trainable)
        print(f"[Chal:Heal] Trainable={n_train:,} params | steps={args.heal_steps} | VRAM={torch.cuda.memory_allocated()/1024**2:.0f} MB", flush=True)

        if hasattr(m_a, "enable_input_require_grads"):
            m_a.enable_input_require_grads()
        m_a.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        m_a.config.use_cache = False
        m_a.train()

        lr_max = 3e-4  # Conservative for joint codebook + scales + CALDERA + router healing
        opt = torch.optim.AdamW(trainable, lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01)
        mbs, acc, warmup = 4, 4, 20
        rng = np.random.default_rng(42)
        order = rng.permutation(heal_ids.shape[0])
        ptr = 0
        t_h = time.time()
        curve = []

        for step in range(1, args.heal_steps + 1):
            lr = lr_max * (step / warmup) if step <= warmup else lr_max * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(args.heal_steps - warmup, 1))))
            for pg in opt.param_groups:
                pg["lr"] = lr
            opt.zero_grad(set_to_none=True)
            sl = skl = sce = 0.0
            for _ in range(acc):
                if ptr + mbs > heal_ids.shape[0]:
                    order = rng.permutation(heal_ids.shape[0])
                    ptr = 0
                idx = order[ptr : ptr + mbs]
                ptr += mbs
                x = heal_ids[idx].to("cuda")
                tv = tv_all[idx].to("cuda", dtype=torch.float32)
                ti = ti_all[idx].to("cuda", dtype=torch.long)
                pt = pt_all[idx].to("cuda", dtype=torch.float32)
                logits = m_a(input_ids=x, use_cache=False).logits[:, :-1, :].float()
                lp_s = F.log_softmax(logits, dim=-1)
                lp_g = lp_s.gather(-1, ti)
                p_st = (1.0 - lp_g.exp().sum(-1)).clamp(min=1e-6)
                l_kl = ((tv.exp() * (tv - lp_g)).sum(-1) + pt * (pt.clamp(min=1e-6).log() - p_st.log())).clamp(min=0.0).mean()
                l_ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
                loss = (0.95 * l_kl + 0.05 * l_ce) / acc
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite healing loss at step {step}: {loss.item()}")
                loss.backward()
                sl += float(loss.item())
                skl += float(l_kl.item()) / acc
                sce += float(l_ce.item()) / acc
            gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
            opt.step()
            if step % 25 == 0 or step in (1, 5, 10) or step == args.heal_steps:
                curve.append({"step": step, "loss": round(sl, 5), "kl": round(skl, 5), "ce": round(sce, 5), "lr": lr})
                print(f"  [Chal:Heal] step {step:3d}/{args.heal_steps} | loss={sl:.4f} (kl={skl:.4f}, ce={sce:.4f}) gn={gn:.2f} ({time.time()-t_h:.0f}s)", flush=True)

        m_a.gradient_checkpointing_disable()
        m_a.config.use_cache = True
        m_a.eval()

        q8_emb = PackedQ8Embedding.from_embedding(m_a.model.embed_tokens, group_size=128)
        m_a.model.embed_tokens = q8_emb
        m_a.lm_head = PackedQ8LMHead(q8_emb)
        _free()

        rec_a = {
            "base_model": MOE_MODEL_ID,
            "variant": "beat_exl3_challenger",
            "zero_leakage_generic_corpus": True,
            "reap_info": reap_info,
            "expert_specs": pk_a["expert_specs"],
            "spine_linears": spine_specs,
            "q8_embeddings": True,
            "avg_vq_bits": pk_a["avg_vq_bits"],
        }
        exp_a = save_hvq_lfm25(m_a, tok_a, args.chal_dir, rec_a)
        print(f"[Challenger Saved] {exp_a['safetensors_gib']:.4f} GiB ({exp_a['safetensors_bytes']:,} B) vs Control {control_disk_bytes:,} B | diff={exp_a['safetensors_bytes'] - control_disk_bytes:+,} B", flush=True)
        assert exp_a["safetensors_bytes"] <= control_disk_bytes, f"BUDGET VIOLATION: Challenger {exp_a['safetensors_bytes']} > Control {control_disk_bytes}!"
        del m_a
        _free()

        mr_a, tokr_a, _ = load_hvq_lfm25(args.chal_dir, device="cuda")
        wt2_a = _eval_wt2_exact_suite(mr_a, chunks, bf_ppl, "challenger_beat_exl3", eval_teal_adatk=True, ref_gpu_layers=12)
        live_a = _run_live_suite(mr_a, tokr_a, "challenger")
        spd_a = _bench_speed(mr_a)
        lm_a, oc_a = _run_lmeval_inprocess(mr_a, tokr_a, "challenger", mc_bs=32, gsm_bs=30)
        _save_outcomes(chal_oc_p, oc_a)

        res["challenger"] = {
            "export": exp_a,
            "reap_info": reap_info,
            "pack": {k: v for k, v in pk_a.items() if k != "expert_specs"},
            "heal": {"steps": args.heal_steps, "trainable_params": n_train, "elapsed_sec": round(time.time() - t_h, 1), "curve": curve},
            "wt2_test": wt2_a,
            "live_suite": live_a,
            "speed": spd_a,
            "lmeval": lm_a,
        }
        res["paired_mcnemar"]["challenger_vs_bf16"] = _paired_dict(bf_outcomes, oc_a)
        res["paired_mcnemar"]["challenger_vs_control"] = _paired_dict(oc_c, oc_a)
        res["total_elapsed_sec"] = round(time.time() - t_all, 1)
        save_json(res, json_p)
        del mr_a
        _free()

    _write_md(res, md_p)
    print(f"\n[DONE] Equal-GB Beat-EXL3 Showdown complete! -> {json_p}", flush=True)


if __name__ == "__main__":
    main()
