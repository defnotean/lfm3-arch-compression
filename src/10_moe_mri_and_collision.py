"""Stage E1: LiquidAI/LFM2.5-8B-A1B MoE MRI, DFloat11 entropy, cross-expert Gram spectra, REAP x DSpark collision reuse."""
import argparse
import gc
import importlib.util
import json
import os
import time
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import build_or_load_corpus, load_json, save_json, set_seed
from eval_fast_gate import precompute_teacher_targets
from moe_utils import load_lfm25_hybrid, unwrap_layer

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(SRC_DIR)
MOE_MODEL_ID = "LiquidAI/LFM2.5-8B-A1B"


def _entropy_bits(counts: np.ndarray) -> float:
    s = counts.sum()
    if s <= 0:
        return 8.0
    probs = counts[counts > 0].astype(np.float64) / float(s)
    return float(-(probs * np.log2(probs)).sum())


def part1_anatomy_and_dfloat11(st_path: str) -> Dict[str, Any]:
    print("[E1:P1] Scanning safetensors anatomy & DFloat11 exponent entropy (zero VRAM)...", flush=True)
    t0 = time.time()
    counts = {
        "embed_tokens": 0,
        "dense_mlp": 0,
        "routed_experts": 0,
        "routers": 0,
        "full_attention": 0,
        "conv": 0,
        "norms": 0,
        "other": 0,
    }
    exp_all = np.zeros(256, dtype=np.int64)
    exp_exp = np.zeros(256, dtype=np.int64)
    exp_spine = np.zeros(256, dtype=np.int64)
    total_params = 0
    total_bytes = 0
    expert_keys: Dict[int, Dict[str, str]] = {}

    with safe_open(st_path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        for k in keys:
            t = f.get_tensor(k)
            n = int(t.numel())
            eb = int(t.element_size())
            total_params += n
            total_bytes += n * eb

            is_expert = False
            if "embed_tokens" in k or "lm_head" in k:
                counts["embed_tokens"] += n
            elif ".experts." in k:
                counts["routed_experts"] += n
                is_expert = True
                parts = k.split(".")
                li = int(parts[parts.index("layers") + 1])
                expert_keys.setdefault(li, {})["gate_up" if "gate_up" in k else "down"] = k
            elif ".feed_forward.gate." in k or "expert_bias" in k:
                counts["routers"] += n
            elif ".feed_forward." in k:
                counts["dense_mlp"] += n
            elif ".self_attn." in k:
                if "norm" in k:
                    counts["norms"] += n
                else:
                    counts["full_attention"] += n
            elif ".conv." in k:
                if "norm" in k:
                    counts["norms"] += n
                else:
                    counts["conv"] += n
            elif "norm" in k:
                counts["norms"] += n
            else:
                counts["other"] += n

            if t.dtype == torch.bfloat16:
                raw = t.view(torch.uint16).numpy().reshape(-1)
                exps = (raw >> 7) & 0xFF
                bc = np.bincount(exps, minlength=256)
                exp_all += bc
                if is_expert:
                    exp_exp += bc
                else:
                    exp_spine += bc

    h_all = _entropy_bits(exp_all)
    h_exp = _entropy_bits(exp_exp)
    h_spine = _entropy_bits(exp_spine)
    pcts = {k: round(100.0 * v / max(total_params, 1), 3) for k, v in counts.items()}
    print(
        f"[E1:P1] total={total_params:,} ({total_bytes/1024**3:.2f} GiB) | experts={pcts['routed_experts']:.2f}% | "
        f"DF11 exp_H: all={h_all:.4f}b ({8+h_all:.3f}bpw), experts={h_exp:.4f}b ({8+h_exp:.3f}bpw), spine={h_spine:.4f}b | {time.time()-t0:.1f}s",
        flush=True,
    )
    return {
        "total_params": total_params,
        "total_bf16_gb": round(total_bytes / (1024**3), 3),
        "counts": counts,
        "percentages": pcts,
        "dfloat11": {
            "all_exp_entropy_bits": round(h_all, 4),
            "all_bpw": round(8.0 + h_all, 4),
            "all_lossless_gb": round(total_params * (8.0 + h_all) / 8.0 / (1024**3), 3),
            "all_reduction_pct": round(100.0 * (1.0 - (8.0 + h_all) / 16.0), 2),
            "experts_exp_entropy_bits": round(h_exp, 4),
            "experts_bpw": round(8.0 + h_exp, 4),
            "experts_reduction_pct": round(100.0 * (1.0 - (8.0 + h_exp) / 16.0), 2),
            "spine_exp_entropy_bits": round(h_spine, 4),
            "spine_bpw": round(8.0 + h_spine, 4),
        },
        "_expert_keys": expert_keys,
    }


def _load_layer_expert_tensor(f, li: int, mat_name: str, num_experts: int = 32) -> torch.Tensor:
    if mat_name == "down":
        return torch.stack(
            [f.get_tensor(f"model.layers.{li}.feed_forward.experts.{e}.w2.weight") for e in range(num_experts)],
            dim=0,
        )
    return torch.stack(
        [
            torch.cat(
                [
                    f.get_tensor(f"model.layers.{li}.feed_forward.experts.{e}.w1.weight"),
                    f.get_tensor(f"model.layers.{li}.feed_forward.experts.{e}.w3.weight"),
                ],
                dim=0,
            )
            for e in range(num_experts)
        ],
        dim=0,
    )


@torch.no_grad()
def part2_cross_expert_gram(st_path: str, expert_keys: Dict[int, Dict[str, str]]) -> Dict[str, Any]:
    print("[E1:P2] Computing exact 32x32 cross-expert Gram spectra across all 22 MoE layers...", flush=True)
    t0 = time.time()
    layer_stats = []
    with safe_open(st_path, framework="pt", device="cpu") as f:
        for li in sorted(expert_keys.keys()):
            row: Dict[str, Any] = {"layer": li}
            for mat_name in ("gate_up", "down"):
                W = _load_layer_expert_tensor(f, li, mat_name, num_experts=32).to("cuda", dtype=torch.float32)  # [32, M, N]
                E = W.shape[0]
                V = W.reshape(E, -1)
                total_norm_sq = float((V * V).sum().item())
                w_mean = V.mean(dim=0, keepdim=True)
                Vc = V - w_mean
                centered_norm_sq = float((Vc * Vc).sum().item())
                shared_base_var_frac = 1.0 - centered_norm_sq / max(total_norm_sq, 1e-18)

                # Pairwise cosine similarity
                norms = V.norm(dim=1, keepdim=True).clamp(min=1e-12)
                Vn = V / norms
                C = (Vn @ Vn.T).cpu().numpy()
                off = C[~np.eye(E, dtype=bool)]

                # Uncentered & centered 32x32 Gram eigenvalues (exact SVD of stacked experts!)
                G = (V @ V.T).double()
                evals_u = torch.linalg.eigvalsh(G).flip(0).clamp(min=0.0).cpu().numpy()
                cum_u = np.cumsum(evals_u) / max(evals_u.sum(), 1e-18)

                Gc = (Vc @ Vc.T).double()
                evals_c = torch.linalg.eigvalsh(Gc).flip(0).clamp(min=0.0).cpu().numpy()
                cum_c = np.cumsum(evals_c) / max(evals_c.sum(), 1e-18)

                def _r(cum, thr):
                    idx = np.searchsorted(cum, thr)
                    return int(min(idx + 1, E))

                # Total variance explained by W_mean + top-r centered modes
                var_at_r = {}
                for r in (4, 8, 12, 16, 24):
                    var_at_r[str(r)] = round(float(shared_base_var_frac + (1.0 - shared_base_var_frac) * cum_c[r - 1]), 5)

                row[mat_name] = {
                    "shape": list(W.shape),
                    "shared_base_var_frac": round(shared_base_var_frac, 5),
                    "cos_mean": round(float(off.mean()), 5),
                    "cos_median": round(float(np.median(off)), 5),
                    "cos_max": round(float(off.max()), 5),
                    "cos_min": round(float(off.min()), 5),
                    "r50_uncentered": _r(cum_u, 0.50),
                    "r80_uncentered": _r(cum_u, 0.80),
                    "r90_uncentered": _r(cum_u, 0.90),
                    "r95_uncentered": _r(cum_u, 0.95),
                    "r50_centered": _r(cum_c, 0.50),
                    "r80_centered": _r(cum_c, 0.80),
                    "r90_centered": _r(cum_c, 0.90),
                    "r95_centered": _r(cum_c, 0.95),
                    "total_var_explained_mean_plus_r": var_at_r,
                }
                del W, V, Vc, Vn, G, Gc
            layer_stats.append(row)
            if li in (2, 8, 12, 18, 22, 23):
                print(
                    f"  L{li:02d} | down: base_var={row['down']['shared_base_var_frac']:.4f} cos={row['down']['cos_mean']:.4f} "
                    f"r90c={row['down']['r90_centered']} var@r8={row['down']['total_var_explained_mean_plus_r']['8']:.4f} | "
                    f"gu: base_var={row['gate_up']['shared_base_var_frac']:.4f} cos={row['gate_up']['cos_mean']:.4f}",
                    flush=True,
                )
    torch.cuda.empty_cache()
    mean_down_base = float(np.mean([r["down"]["shared_base_var_frac"] for r in layer_stats]))
    mean_gu_base = float(np.mean([r["gate_up"]["shared_base_var_frac"] for r in layer_stats]))
    mean_down_cos = float(np.mean([r["down"]["cos_mean"] for r in layer_stats]))
    mean_gu_cos = float(np.mean([r["gate_up"]["cos_mean"] for r in layer_stats]))
    print(f"[E1:P2] Done in {time.time()-t0:.1f}s | mean_base_var down={mean_down_base:.4f} gu={mean_gu_base:.4f} | mean_cos down={mean_down_cos:.4f} gu={mean_gu_cos:.4f}", flush=True)
    return {
        "summary": {
            "num_moe_layers": len(layer_stats),
            "mean_down_shared_base_var": round(mean_down_base, 5),
            "mean_gate_up_shared_base_var": round(mean_gu_base, 5),
            "mean_down_cos": round(mean_down_cos, 5),
            "mean_gate_up_cos": round(mean_gu_cos, 5),
        },
        "layers": layer_stats,
    }


def _simulate_collision_and_adatk(
    all_raw_probs: Dict[int, List[torch.Tensor]],
    expert_bias_cpu: Dict[int, torch.Tensor | None],
    reap_scores: np.ndarray,
    layer_indices: List[int],
    block_size: int = 5,
    top_k: int = 4,
) -> Dict[str, Any]:
    """Exact REAP x DSpark 5-token block expert collision reuse + Adaptive Top-K simulation."""
    n_experts = reap_scores.shape[1]
    cut_specs = [("REAP-0% (32e)", 0), ("REAP-25% (24e)", 8), ("REAP-37.5% (20e)", 12), ("REAP-50% (16e)", 16)]
    taus = [1.0, 0.92, 0.85, 0.75, 0.65]
    results = {}

    for cut_label, n_drop in cut_specs:
        # Compute unique experts per 5-token block & avg_k for each tau
        by_tau = {}
        for tau in taus:
            uniq_blocks = []
            k_totals = []
            for row_i, li in enumerate(layer_indices):
                bias = expert_bias_cpu[li]
                keep_mask = torch.ones(n_experts, dtype=torch.bool)
                if n_drop > 0:
                    drop_ids = np.argsort(reap_scores[row_i])[:n_drop]
                    keep_mask[drop_ids] = False

                for seq_probs in all_raw_probs[li]:
                    # seq_probs: [T, 32] sigmoid probabilities on CPU
                    T = seq_probs.shape[0]
                    p = seq_probs.clone()
                    p_sel = p + bias.unsqueeze(0) if bias is not None else p.clone()
                    if n_drop > 0:
                        p_sel[:, ~keep_mask] = -1e9
                    _, idx = torch.topk(p_sel, k=top_k, dim=-1)  # [T, 4]
                    w = torch.gather(p, dim=-1, index=idx)
                    wn = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-8)

                    if tau < 0.999:
                        csum = torch.cumsum(wn, dim=-1)
                        # Keep minimum k >= 2 such that cumulative weight >= tau
                        n_keep = (csum < tau).sum(dim=-1) + 1
                        n_keep = n_keep.clamp(min=2, max=top_k)
                    else:
                        n_keep = torch.full((T,), top_k, dtype=torch.long)
                    k_totals.append(float(n_keep.float().mean().item()))

                    # 5-token non-overlapping DSpark verification blocks
                    n_blk = T // block_size
                    for b in range(n_blk):
                        s0 = b * block_size
                        uniq_set = set()
                        for off in range(block_size):
                            kk = int(n_keep[s0 + off].item())
                            for j in range(kk):
                                uniq_set.add(int(idx[s0 + off, j].item()))
                        uniq_blocks.append(len(uniq_set))

            mean_k = float(np.mean(k_totals))
            mean_uniq = float(np.mean(uniq_blocks))
            invocations_per_blk = mean_k * block_size
            by_tau[f"tau={tau:.2f}"] = {
                "avg_k": round(mean_k, 3),
                "avg_unique_experts_per_5tok_block": round(mean_uniq, 3),
                "invocations_per_5tok_block": round(invocations_per_blk, 3),
                "collision_reuse_mult": round(invocations_per_blk / max(mean_uniq, 1e-6), 3),
                "effective_bytes_vs_base_pct": round(100.0 * mean_uniq / max(1.0, float(by_tau["tau=1.00"]["avg_unique_experts_per_5tok_block"]) if tau < 0.999 and "tau=1.00" in by_tau else mean_uniq), 2),
            }
        results[cut_label] = by_tau

    # Cross-normalize effective bytes/block vs REAP-0% tau=1.00 baseline
    base_u = results["REAP-0% (32e)"]["tau=1.00"]["avg_unique_experts_per_5tok_block"]
    for cut_label, by_tau in results.items():
        for tk, d in by_tau.items():
            d["unique_vs_reap0_tau1_pct"] = round(100.0 * d["avg_unique_experts_per_5tok_block"] / max(base_u, 1e-6), 2)
    return results


def part3_and_4_calibration_and_baseline(args) -> Dict[str, Any]:
    print(f"[E1:P3] Loading {args.model} via hook-free StreamedDecoderLayer hybrid loader (gpu_layers=18)...", flush=True)
    t0 = time.time()
    model, tok = load_lfm25_hybrid(args.model, gpu_layers=18, dtype=torch.bfloat16)
    print(f"[E1:P3] Loaded in {time.time()-t0:.1f}s (ZERO accelerate hooks, ZERO meta tensors!)", flush=True)

    corpus = build_or_load_corpus(tok, cache_path=os.path.join(PROJ_DIR, "cache", "lfm25_corpus_cache.pt"), cal_seqs=64, eval_seqs=16, seq_len=512, seed=42)
    cal_ids = corpus["cal"]      # [64, 512]
    eval_ids = corpus["probe_eval"]  # [16, 512]

    moe_layers = [i for i, ly in enumerate(model.model.layers) if hasattr(unwrap_layer(ly).feed_forward, "experts")]
    n_moe = len(moe_layers)
    n_exp = model.config.num_experts
    cap_layers = [l for l in (2, 12, 22) if l in moe_layers]
    max_cap_per_exp = 192

    reap_sum = np.zeros((n_moe, n_exp), dtype=np.float64)
    freq_cnt = np.zeros((n_moe, n_exp), dtype=np.int64)
    w_sum = np.zeros((n_moe, n_exp), dtype=np.float64)
    out_norm_sum = np.zeros((n_moe, n_exp), dtype=np.float64)
    all_raw_probs: Dict[int, List[torch.Tensor]] = {l: [] for l in moe_layers}
    expert_bias_cpu: Dict[int, torch.Tensor | None] = {}
    act_x: Dict[int, List[List[torch.Tensor]]] = {l: [[] for _ in range(n_exp)] for l in cap_layers}
    act_h: Dict[int, List[List[torch.Tensor]]] = {l: [[] for _ in range(n_exp)] for l in cap_layers}
    act_cnt: Dict[int, List[int]] = {l: [0] * n_exp for l in cap_layers}

    orig_forwards = {}
    rng = np.random.default_rng(42)

    def make_wrapped_experts_fwd(row_i: int, li: int, block_mod, orig_fn):
        expert_bias_cpu[li] = block_mod.expert_bias.detach().float().cpu().clone() if getattr(block_mod, "use_expert_bias", False) else None

        def wrapped(hidden_states, top_k_index, top_k_weights):
            # Exact single-pass forward + REAP saliency + activation capture
            final_hidden_states = torch.zeros_like(hidden_states)
            experts_mod = block_mod.experts
            with torch.no_grad():
                expert_mask = F.one_hot(top_k_index, num_classes=experts_mod.num_experts + 1)
                expert_mask = expert_mask.permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

                for e_t in expert_hit:
                    e = int(e_t[0].item())
                    if e == experts_mod.num_experts:
                        continue
                    top_k_pos, token_idx = torch.where(expert_mask[e])
                    cur_x = hidden_states[token_idx]
                    gate, up = F.linear(cur_x, experts_mod.gate_up_proj[e]).chunk(2, dim=-1)
                    cur_h = experts_mod.act_fn(gate) * up
                    cur_y = F.linear(cur_h, experts_mod.down_proj[e])
                    tw = top_k_weights[token_idx, top_k_pos]
                    y_norm = cur_y.float().norm(dim=-1)
                    weighted_y = cur_y * tw[:, None]
                    final_hidden_states.index_add_(0, token_idx, weighted_y.to(final_hidden_states.dtype))

                    n_t = int(token_idx.numel())
                    freq_cnt[row_i, e] += n_t
                    w_sum[row_i, e] += float(tw.float().sum().item())
                    out_norm_sum[row_i, e] += float(y_norm.sum().item())
                    reap_sum[row_i, e] += float((tw.float() * y_norm).sum().item())

                    if li in act_x and act_cnt[li][e] < max_cap_per_exp:
                        need = max_cap_per_exp - act_cnt[li][e]
                        take = min(n_t, need)
                        if take < n_t:
                            sel = torch.from_numpy(rng.choice(n_t, size=take, replace=False)).to(cur_x.device)
                            act_x[li][e].append(cur_x[sel].detach().to(torch.float16).cpu())
                            act_h[li][e].append(cur_h[sel].detach().to(torch.float16).cpu())
                        else:
                            act_x[li][e].append(cur_x.detach().to(torch.float16).cpu())
                            act_h[li][e].append(cur_h.detach().to(torch.float16).cpu())
                        act_cnt[li][e] += take
            return final_hidden_states

        return wrapped

    gate_hooks = []
    for row_i, li in enumerate(moe_layers):
        blk = unwrap_layer(model.model.layers[li]).feed_forward
        orig_forwards[li] = blk.experts.forward
        blk.experts.forward = make_wrapped_experts_fwd(row_i, li, blk, orig_forwards[li])

        def make_gate_hk(layer_idx: int):
            def hk(_m, _inp, out):
                # out = (router_logits, routing_weights, selected_experts)
                r_logits = out[0].detach().float()
                probs = r_logits.sigmoid().cpu()
                all_raw_probs[layer_idx].append(probs)
            return hk

        gate_hooks.append(blk.gate.register_forward_hook(make_gate_hk(li)))

    print(f"[E1:P3] Running streaming calibration pass on {tuple(cal_ids.shape)} tokens...", flush=True)
    t_cal = time.time()
    emb_dev = model.get_input_embeddings().weight.device
    with torch.no_grad():
        for s in range(len(cal_ids)):
            batch = cal_ids[s : s + 1].to(emb_dev)
            model(input_ids=batch, use_cache=False)
            if (s + 1) % 16 == 0:
                print(f"  [cal] {s+1}/{len(cal_ids)} seqs ({time.time()-t_cal:.1f}s)", flush=True)

    # Restore original forwards & remove hooks
    for hk in gate_hooks:
        hk.remove()
    for li, fn in orig_forwards.items():
        unwrap_layer(model.model.layers[li]).feed_forward.experts.forward = fn

    # Compute REAP scores (normalized per-token mean weighted output norm)
    reap_mean = reap_sum / np.maximum(freq_cnt, 1)
    w_mean = w_sum / np.maximum(freq_cnt, 1)
    out_norm_mean = out_norm_sum / np.maximum(freq_cnt, 1)

    # Save REAP stats & captured activations
    reap_payload = {
        "moe_layers": moe_layers,
        "reap_sum": reap_sum,
        "reap_mean": reap_mean,
        "freq_cnt": freq_cnt,
        "w_mean": w_mean,
        "out_norm_mean": out_norm_mean,
    }
    os.makedirs(os.path.join(PROJ_DIR, "cache"), exist_ok=True)
    reap_path = os.path.join(PROJ_DIR, "cache", "moe_reap_stats.pt")
    torch.save(reap_payload, reap_path)
    print(f"[saved] {reap_path}", flush=True)

    acts_payload: Dict[int, Dict[str, List[torch.Tensor]]] = {}
    for li in cap_layers:
        xs = [torch.cat(lst, dim=0) if lst else torch.empty((0, model.config.hidden_size), dtype=torch.float16) for lst in act_x[li]]
        hs = [torch.cat(lst, dim=0) if lst else torch.empty((0, model.config.moe_intermediate_size), dtype=torch.float16) for lst in act_h[li]]
        acts_payload[li] = {"x": xs, "h": hs, "counts": [int(x.shape[0]) for x in xs]}
    acts_path = os.path.join(PROJ_DIR, "cache", "moe_layer_acts.pt")
    torch.save(acts_payload, acts_path)
    print(f"[saved] {acts_path} ({os.path.getsize(acts_path)/1024**2:.1f} MB)", flush=True)

    print("[E1:P3] Simulating REAP x DSpark 5-token block expert collision reuse + Adaptive Top-K...", flush=True)
    collision_res = _simulate_collision_and_adatk(all_raw_probs, expert_bias_cpu, reap_sum, moe_layers, block_size=5, top_k=model.config.num_experts_per_tok)
    for cl, bt in collision_res.items():
        r1 = bt["tau=1.00"]
        r85 = bt["tau=0.85"]
        print(
            f"  [{cl:16s}] tau=1.00: uniq={r1['avg_unique_experts_per_5tok_block']:.2f} (reuse={r1['collision_reuse_mult']:.2f}x, {r1['unique_vs_reap0_tau1_pct']:.1f}%) | "
            f"tau=0.85: avg_k={r85['avg_k']:.2f} uniq={r85['avg_unique_experts_per_5tok_block']:.2f} ({r85['unique_vs_reap0_tau1_pct']:.1f}%)",
            flush=True,
        )

    # Part 4: Lock baseline Top-128 teacher eval targets + Fast NIAH L=2048
    print("[E1:P4] Precomputing Top-128 teacher eval targets (16x512)...", flush=True)
    tk_vals, tk_idxs, top1s, hiconfs, p_tails = [], [], [], [], []
    with torch.no_grad():
        for s in range(0, len(eval_ids), 1):
            b = eval_ids[s : s + 1].to(emb_dev)
            logits = model(input_ids=b, use_cache=False).logits[:, :-1, :].float()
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
    tc_path = os.path.join(PROJ_DIR, "cache", "moe_teacher_eval.pt")
    torch.save(tcache, tc_path)
    print(f"[saved] {tc_path} ({os.path.getsize(tc_path)/1024**2:.1f} MB)", flush=True)

    # Baseline Fast NIAH at L=2048 (handles device_map='auto' via patching input device inside tiny wrapper)
    print("[E1:P4] Running baseline Fast NIAH (L=2048, single & 4-key, 6 trials each)...", flush=True)
    spec = importlib.util.spec_from_file_location("b04", os.path.join(SRC_DIR, "04_baseline_capabilities.py"))
    b04 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b04)
    # run_niah_suite calls .to("cuda"); since embedding layer is on cuda:0 under max_memory 12.5GiB, that works directly!
    niah_res = b04.run_niah_suite(model, tok, lengths=[2048], depths=[0.2, 0.5, 0.8], trials=2)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    reap_skew = []
    for row_i, li in enumerate(moe_layers):
        f = freq_cnt[row_i].astype(np.float64)
        rs = reap_sum[row_i]
        reap_skew.append({
            "layer": li,
            "freq_min": int(f.min()),
            "freq_max": int(f.max()),
            "freq_cv": round(float(f.std() / max(f.mean(), 1e-9)), 3),
            "reap_top_bottom_ratio": round(float(rs.max() / max(rs[rs > 0].min(), 1e-12)), 2) if (rs > 0).any() else None,
        })
    print("[E1:Health] Layer routing skew check:", flush=True)
    for r in reap_skew:
        if r["layer"] in (2, 12, 20, 21, 22, 23):
            print(f"  L{r['layer']:02d}: freq=[{r['freq_min']}, {r['freq_max']}] cv={r['freq_cv']} ratio={r['reap_top_bottom_ratio']}", flush=True)
    bad = [r for r in reap_skew if r["freq_min"] <= 0 or r["reap_top_bottom_ratio"] is None]
    if bad:
        print(f"[E1:Health WARNING] {len(bad)} layers have zero-traffic/None REAP: {[r['layer'] for r in bad]}", flush=True)
    else:
        print("[E1:Health OK] ALL 22 MoE layers have healthy non-zero routing and finite REAP!", flush=True)

    return {
        "moe_layers": moe_layers,
        "cal_tokens": int(cal_ids.numel()),
        "reap_skew": reap_skew,
        "collision_and_adatk": collision_res,
        "baseline_niah_2k": {
            "single_2048": niah_res["single"]["2048"]["acc"],
            "multikey_4_2048": niah_res["multikey_4"]["2048"]["acc"],
        },
        "captured_layers_counts": {str(l): acts_payload[l]["counts"] for l in cap_layers},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MOE_MODEL_ID)
    parser.add_argument("--out-dir", default=os.path.join(PROJ_DIR, "results", "phase5_moe"))
    parser.add_argument("--skip-p12", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(42)
    t_all = time.time()
    json_path = os.path.join(args.out_dir, "10_moe_mri.json")

    if args.skip_p12 and os.path.exists(json_path):
        print(f"[E1] Reusing Part 1 & Part 2 from {json_path}", flush=True)
        prev = load_json(json_path)
        p1 = prev["anatomy_and_dfloat11"]
        p2 = prev["cross_expert_gram"]
    else:
        st_path = hf_hub_download(args.model, "model.safetensors")
        print(f"[E1] Using cached safetensors: {st_path}", flush=True)
        p1 = part1_anatomy_and_dfloat11(st_path)
        expert_keys = p1.pop("_expert_keys")
        p2 = part2_cross_expert_gram(st_path, expert_keys)
    p34 = part3_and_4_calibration_and_baseline(args)

    results = {
        "model": args.model,
        "anatomy_and_dfloat11": p1,
        "cross_expert_gram": p2,
        "calibration_and_collision": p34,
        "elapsed_sec": round(time.time() - t_all, 1),
    }
    json_path = os.path.join(args.out_dir, "10_moe_mri.json")
    save_json(results, json_path)

    # Write concise markdown report
    lines = [
        "# Stage E1: `LiquidAI/LFM2.5-8B-A1B` MoE Diagnostic MRI & `REAP × DSpark` Collision Report",
        "",
        f"- **Total Params:** `{p1['total_params']:,}` (`{p1['total_bf16_gb']} GiB` BF16) | **Routed Experts:** `{p1['percentages']['routed_experts']}%`",
        f"- **DFloat11 Lossless Bound:** all=`{p1['dfloat11']['all_bpw']} bpw` (`-{p1['dfloat11']['all_reduction_pct']}%`), experts=`{p1['dfloat11']['experts_bpw']} bpw` (`-{p1['dfloat11']['experts_reduction_pct']}%`)",
        f"- **Cross-Expert Linear Structure (22 MoE layers):**",
        f"  - `down_proj`: mean shared-base var = **`{p2['summary']['mean_down_shared_base_var']:.4f}`**, mean pairwise cosine = **`{p2['summary']['mean_down_cos']:.4f}`**",
        f"  - `gate_up_proj`: mean shared-base var = **`{p2['summary']['mean_gate_up_shared_base_var']:.4f}`**, mean pairwise cosine = **`{p2['summary']['mean_gate_up_cos']:.4f}`**",
        f"- **Baseline NIAH (2K):** Single = **`{100*p34['baseline_niah_2k']['single_2048']:.1f}%`**, 4-Key = **`{100*p34['baseline_niah_2k']['multikey_4_2048']:.1f}%`**",
        "",
        "## `REAP × DSpark` 5-Token Speculative Block Expert Collision Reuse",
        "",
        "| REAP Setting | `tau=1.00` Uniq/5-tok | Reuse Mult | `tau=0.85` Avg-K | `tau=0.85` Uniq/5-tok | vs Baseline % |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cl, bt in p34["collision_and_adatk"].items():
        r1, r85 = bt["tau=1.00"], bt["tau=0.85"]
        lines.append(
            f"| `{cl}` | {r1['avg_unique_experts_per_5tok_block']:.2f} | {r1['collision_reuse_mult']:.2f}x | "
            f"{r85['avg_k']:.2f} | {r85['avg_unique_experts_per_5tok_block']:.2f} | {r85['unique_vs_reap0_tau1_pct']:.1f}% |"
        )
    md_path = os.path.join(args.out_dir, "10_moe_mri_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[saved] {md_path} | Total elapsed={results['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
