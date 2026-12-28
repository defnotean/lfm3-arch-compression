import argparse
import gc
import math
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from common import (
    DEFAULT_MODEL,
    build_or_load_corpus,
    get_env_fingerprint,
    load_model_and_tokenizer,
    save_json,
    set_seed,
)


def spectral_stats_from_sv(s: torch.Tensor, m: int, n: int) -> Dict[str, Any]:
    s = s.detach().double().clamp(min=0.0)
    s_np = s.cpu().numpy()
    total_l1 = float(s_np.sum())
    s_sq = s_np * s_np
    total_l2 = float(s_sq.sum())

    if total_l1 <= 0 or total_l2 <= 0:
        return {"m": m, "n": n, "zero_matrix": True}

    p = s_np / total_l1
    p_nz = p[p > 1e-18]
    erank = float(np.exp(-np.sum(p_nz * np.log(p_nz))))

    q = s_sq / total_l2
    q_nz = q[q > 1e-18]
    erank_sq = float(np.exp(-np.sum(q_nz * np.log(q_nz))))

    cum = np.cumsum(q)
    r_full = len(s_np)
    r90 = int(np.searchsorted(cum, 0.90) + 1)
    r95 = int(np.searchsorted(cum, 0.95) + 1)
    r99 = int(np.searchsorted(cum, 0.99) + 1)
    r999 = int(np.searchsorted(cum, 0.999) + 1)
    r9999 = int(np.searchsorted(cum, 0.9999) + 1)
    k_break = float((m * n) / (m + n))

    return {
        "m": m,
        "n": n,
        "min_dim": r_full,
        "k_breakeven": round(k_break, 1),
        "erank": round(erank, 2),
        "erank_sq": round(erank_sq, 2),
        "r90": r90,
        "r95": r95,
        "r99": r99,
        "r999": r999,
        "r9999": r9999,
        "headroom_r95": round(1.0 - r95 / k_break, 4),
        "headroom_r99": round(1.0 - r99 / k_break, 4),
        "headroom_r999": round(1.0 - r999 / k_break, 4),
        "s_max": float(s_np[0]),
        "s_min": float(s_np[-1]),
        "cond_num": float(s_np[0] / max(s_np[-1], 1e-12)),
    }


def whiten_factor(G: torch.Tensor) -> Tuple[torch.Tensor, str]:
    G = 0.5 * (G + G.T)
    d = G.shape[0]
    tr = float(torch.trace(G).item())
    ridge = 1e-4 * (tr / max(d, 1)) if tr > 0 else 1e-6
    eye = torch.eye(d, dtype=torch.float64, device=G.device)
    try:
        L = torch.linalg.cholesky(G + ridge * eye)
        return L, "cholesky"
    except RuntimeError:
        eigvals, eigvecs = torch.linalg.eigh(G)
        max_e = float(eigvals.max().item())
        eigvals = eigvals.clamp(min=max(max_e * 1e-8, 1e-12))
        L = eigvecs * torch.sqrt(eigvals).unsqueeze(0)
        return L, "eigh_fallback"


def fast_singular_values(M: torch.Tensor) -> torch.Tensor:
    """Fast exact singular values on GPU (avoids slow FP64 cuSOLVER SVD on L4/Ada)."""
    m, n = M.shape
    Mf = M.float()
    if m <= n:
        G = Mf @ Mf.T
    else:
        G = Mf.T @ Mf
    G = 0.5 * (G + G.T)
    evals = torch.linalg.eigvalsh(G).clamp(min=0.0)
    return torch.flip(torch.sqrt(evals), dims=[0])


def analyze_whitened_matrix(W: torch.Tensor, G: torch.Tensor, use_wgwt_if_wide: bool = True) -> Dict[str, Any]:
    m, n = W.shape
    Wf = W.float()
    Gf = 0.5 * (G.float() + G.float().T)
    if use_wgwt_if_wide and m <= n:
        # Exact identity: sigma(W @ L)^2 == eigvalsh(W @ G @ W^T), avoids Cholesky on huge n (e.g. w2=7680)!
        WG = Wf @ Gf
        S = WG @ Wf.T
        S = 0.5 * (S + S.T)
        evals = torch.linalg.eigvalsh(S).clamp(min=0.0)
        s = torch.flip(torch.sqrt(evals), dims=[0])
        method = "wgwt_fp32"
    else:
        L, method = whiten_factor(G)
        M = Wf @ L.float()
        s = fast_singular_values(M)
    stats = spectral_stats_from_sv(s, m, n)
    stats["whiten_method"] = method
    # Also compute raw unwhitened r99 for comparison (fast Gram eigvalsh in fp32)
    s_raw = fast_singular_values(Wf)
    raw_stats = spectral_stats_from_sv(s_raw, m, n)
    stats["raw_erank"] = raw_stats.get("erank")
    stats["raw_r99"] = raw_stats.get("r99")
    stats["raw_r999"] = raw_stats.get("r999")
    return stats


def compute_dfloat11_entropy(model) -> Dict[str, Any]:
    seen_ptrs = set()
    global_counts = torch.zeros(256, dtype=torch.int64)
    total_params = 0
    by_group: Dict[str, torch.Tensor] = {}
    group_params: Dict[str, int] = {}

    def classify(name: str) -> str:
        if "embed_tokens" in name or "lm_head" in name:
            return "embed_tokens"
        if "feed_forward" in name:
            return "feed_forward"
        if ".conv." in name and "norm" not in name:
            return "conv"
        if ".self_attn." in name and "norm" not in name:
            return "attention"
        return "norms_other"

    with torch.no_grad():
        for name, p in model.named_parameters():
            ptr = p.data_ptr()
            if ptr in seen_ptrs or p.dtype != torch.bfloat16:
                continue
            seen_ptrs.add(ptr)
            raw = p.detach().contiguous().view(-1).view(torch.uint16).cpu().numpy()
            exp = torch.from_numpy(((raw >> 7) & 0xFF).astype(np.int64))
            c = torch.bincount(exp, minlength=256)
            global_counts += c
            total_params += int(raw.size)

            g = classify(name)
            by_group[g] = by_group.get(g, torch.zeros(256, dtype=torch.int64)) + c
            group_params[g] = group_params.get(g, 0) + int(raw.size)

    def entropy_stats(counts: torch.Tensor, n: int) -> Dict[str, float]:
        probs = counts.double().numpy() / max(n, 1)
        probs = probs[probs > 0]
        h = float(-np.sum(probs * np.log2(probs)))
        df11_bits = 8.0 + h  # 1 sign + 7 mantissa + Huffman exponent
        return {
            "params": int(n),
            "exponent_entropy_bits": round(h, 4),
            "df11_avg_bits_per_param": round(df11_bits, 4),
            "df11_theoretical_size_ratio": round(df11_bits / 16.0, 4),
            "df11_lossless_reduction_pct": round(100.0 * (1.0 - df11_bits / 16.0), 2),
        }

    return {
        "overall": entropy_stats(global_counts, total_params),
        "by_group": {g: entropy_stats(c, group_params[g]) for g, c in by_group.items()},
    }


def analyze_cross_layer_basis(model) -> Dict[str, Any]:
    layer_types = list(model.config.layer_types)
    groups: Dict[str, List[Tuple[int, torch.Tensor]]] = {
        "mlp_w1": [],
        "mlp_w2": [],
        "mlp_w3": [],
        "conv_in_proj": [],
        "conv_out_proj": [],
        "full_q_proj": [],
        "full_k_proj": [],
        "full_v_proj": [],
        "full_o_proj": [],
        "swa_q_proj": [],
        "swa_k_proj": [],
        "swa_v_proj": [],
        "swa_o_proj": [],
    }
    for i, layer in enumerate(model.model.layers):
        lt = layer_types[i]
        groups["mlp_w1"].append((i, layer.feed_forward.w1.weight))
        groups["mlp_w2"].append((i, layer.feed_forward.w2.weight))
        groups["mlp_w3"].append((i, layer.feed_forward.w3.weight))
        if lt == "conv":
            groups["conv_in_proj"].append((i, layer.conv.in_proj.weight))
            groups["conv_out_proj"].append((i, layer.conv.out_proj.weight))
        elif lt == "full_attention":
            groups["full_q_proj"].append((i, layer.self_attn.q_proj.weight))
            groups["full_k_proj"].append((i, layer.self_attn.k_proj.weight))
            groups["full_v_proj"].append((i, layer.self_attn.v_proj.weight))
            groups["full_o_proj"].append((i, layer.self_attn.o_proj.weight))
        elif lt == "sliding_attention":
            groups["swa_q_proj"].append((i, layer.self_attn.q_proj.weight))
            groups["swa_k_proj"].append((i, layer.self_attn.k_proj.weight))
            groups["swa_v_proj"].append((i, layer.self_attn.v_proj.weight))
            groups["swa_o_proj"].append((i, layer.self_attn.o_proj.weight))

    results: Dict[str, Any] = {}
    for gname, items in groups.items():
        if len(items) < 2:
            continue
        m, n = items[0][1].shape
        print(f"  [basis] {gname}: {len(items)} matrices of shape {m}x{n}", flush=True)

        # Adjacent pair cosine similarity & residual delta rank (Relaxed Recursive SVD-LoRA)
        adj_pairs = []
        for idx in range(len(items) - 1):
            la, Wa = items[idx]
            lb, Wb = items[idx + 1]
            Wa_f = Wa.float()
            Wb_f = Wb.float()
            cos = float(torch.nn.functional.cosine_similarity(Wa_f.reshape(1, -1), Wb_f.reshape(1, -1)).item())
            diff = Wb_f - Wa_f
            rel_diff = float(diff.norm().item() / max(Wa_f.norm().item(), 1e-12))
            s_diff = torch.linalg.svdvals(diff)
            s_sq = (s_diff.double() ** 2).cpu().numpy()
            cum = np.cumsum(s_sq) / max(float(s_sq.sum()), 1e-18)
            adj_pairs.append({
                "pair": [la, lb],
                "cos_sim": round(cos, 5),
                "rel_diff_norm": round(rel_diff, 4),
                "diff_r90": int(np.searchsorted(cum, 0.90) + 1),
                "diff_r95": int(np.searchsorted(cum, 0.95) + 1),
                "diff_r99": int(np.searchsorted(cum, 0.99) + 1),
                "min_dim": min(m, n),
            })

        # Basis sharing: stack along smaller-rank friendly orientation (always compute Gram along shorter side)
        group_sizes = sorted(set([g for g in (2, 4, 6, len(items)) if 2 <= g <= len(items)]))
        basis_stats = {}
        for g in group_sizes:
            # First contiguous chunk of size g (and average across non-overlapping chunks)
            ratios_r95, ratios_r99, ratios_r999 = [], [], []
            ranks_r95, ranks_r99 = [], []
            n_chunks = len(items) // g
            # If m <= n: stack horizontally [m, g*n] so shared basis U is [m, r] and coeffs V_i are [r, n]
            # Wait: joint SVD of [W_1, ..., W_g] has shared left basis U:[m,r], unique coeffs V_l:[r,n]
            # Params = m*r + g*r*n = r*(m + g*n) vs g*m*n
            # Else (m > n): stack vertically [g*m, n] so shared right basis V is [r, n], unique coeffs U_l:[m,r]
            # Params = r*(n + g*m) vs g*m*n
            stack_horiz = m <= n
            dim_s = m if stack_horiz else n
            dim_l = n if stack_horiz else m
            for c_idx in range(n_chunks):
                chunk = [items[c_idx * g + j][1] for j in range(g)]
                # Exact singular values via Gram matrix G = sum_j W_j @ W_j^T (or W_j^T @ W_j)
                # Saves massive VRAM vs materializing full stacked tensor!
                with torch.no_grad():
                    G = torch.zeros((dim_s, dim_s), dtype=torch.float32, device=chunk[0].device)
                    for W in chunk:
                        Wf = W.float()
                        if stack_horiz:
                            G.addmm_(Wf, Wf.T)
                        else:
                            G.addmm_(Wf.T, Wf)
                    G = 0.5 * (G + G.T)
                    evals = torch.linalg.eigvalsh(G).double().clamp(min=0.0)
                    evals = torch.flip(evals, dims=[0]).cpu().numpy()
                total = float(evals.sum())
                cum = np.cumsum(evals) / max(total, 1e-18)
                r95 = int(np.searchsorted(cum, 0.95) + 1)
                r99 = int(np.searchsorted(cum, 0.99) + 1)
                r999 = int(np.searchsorted(cum, 0.999) + 1)
                orig_p = g * m * n
                denom = (dim_s + g * dim_l)
                ratios_r95.append((r95 * denom) / orig_p)
                ratios_r99.append((r99 * denom) / orig_p)
                ratios_r999.append((r999 * denom) / orig_p)
                ranks_r95.append(r95)
                ranks_r99.append(r99)
                del G
            basis_stats[f"g={g}"] = {
                "n_chunks": n_chunks,
                "shared_dim": dim_s,
                "avg_r95": round(float(np.mean(ranks_r95)), 1),
                "avg_r99": round(float(np.mean(ranks_r99)), 1),
                "param_ratio_r95": round(float(np.mean(ratios_r95)), 4),
                "param_ratio_r99": round(float(np.mean(ratios_r99)), 4),
                "param_ratio_r999": round(float(np.mean(ratios_r999)), 4),
            }

        results[gname] = {
            "shape": [m, n],
            "num_layers": len(items),
            "adj_pairs": adj_pairs,
            "avg_adj_cos_sim": round(float(np.mean([p["cos_sim"] for p in adj_pairs])), 5),
            "avg_adj_rel_diff": round(float(np.mean([p["rel_diff_norm"] for p in adj_pairs])), 4),
            "basis_sharing": basis_stats,
        }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--corpus", default="/content/runs/phase1/corpus_cache.pt")
    parser.add_argument("--out", default="/content/runs/phase1/01_spectrum_and_basis.json")
    parser.add_argument("--cal-seqs", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    t_start = time.time()
    set_seed(42)
    model, tokenizer = load_model_and_tokenizer(args.model)
    env = get_env_fingerprint(model)
    corpus = build_or_load_corpus(tokenizer, cache_path=args.corpus, cal_seqs=args.cal_seqs)
    cal_ids = corpus["cal"][: args.cal_seqs]
    layer_types = list(model.config.layer_types)
    num_layers = len(layer_types)

    # Part C: Exact BF16 exponent entropy (DFloat11 bound)
    print("[01] Part C: Computing exact BF16 exponent entropy (DFloat11 bound)...", flush=True)
    df11 = compute_dfloat11_entropy(model)
    print(f"  DFloat11 overall: {df11['overall']}", flush=True)

    # Part B: Cross-layer basis sharing & recursive residual analysis
    print("[01] Part B: Computing cross-layer shared basis & recursive residual stats...", flush=True)
    basis_sharing = analyze_cross_layer_basis(model)

    # Part A Pass 1: All 2048-dim / 512-dim inputs + lm_head input (FP32 accumulation for speed on Ada/L4)
    print("[01] Part A (Pass 1): Collecting FP32 input Gram matrices (non-w2)...", flush=True)
    gram_accum: Dict[str, torch.Tensor] = {}
    counts: Dict[str, int] = {}

    def make_pre_hook(key: str):
        def hook(_mod, inp):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
            g = x.T @ x
            if key not in gram_accum:
                gram_accum[key] = g
                counts[key] = x.shape[0]
            else:
                gram_accum[key].add_(g)
                counts[key] += x.shape[0]
        return hook

    hooks = []
    for i, layer in enumerate(model.model.layers):
        lt = layer_types[i]
        if lt == "conv":
            hooks.append(layer.conv.in_proj.register_forward_pre_hook(make_pre_hook(f"L{i}.op_in")))
            hooks.append(layer.conv.out_proj.register_forward_pre_hook(make_pre_hook(f"L{i}.conv_out_in")))
        else:
            hooks.append(layer.self_attn.q_proj.register_forward_pre_hook(make_pre_hook(f"L{i}.op_in")))
            hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(make_pre_hook(f"L{i}.attn_o_in")))
        hooks.append(layer.feed_forward.w1.register_forward_pre_hook(make_pre_hook(f"L{i}.ffn_in")))
    hooks.append(model.lm_head.register_forward_pre_hook(make_pre_hook("lm_head_in")))

    try:
        with torch.no_grad():
            for start in range(0, len(cal_ids), args.batch_size):
                batch = cal_ids[start : start + args.batch_size].to("cuda")
                model(input_ids=batch, use_cache=False)
                if (start // args.batch_size) % 4 == 0:
                    print(f"  pass1 batch {start}/{len(cal_ids)}", flush=True)
    finally:
        for h in hooks:
            h.remove()

    for k in list(gram_accum.keys()):
        gram_accum[k].div_(max(counts[k], 1))

    print("[01] Part A (Pass 1): Computing whitened SVDs...", flush=True)
    module_spectra: Dict[str, Any] = {}
    for i, layer in enumerate(model.model.layers):
        lt = layer_types[i]
        G_op = gram_accum[f"L{i}.op_in"]
        if lt == "conv":
            W_in = layer.conv.in_proj.weight
            module_spectra[f"L{i}.conv.in_proj_fused"] = analyze_whitened_matrix(W_in, G_op)
            d = W_in.shape[1]
            for s_idx, s_name in enumerate(("B", "C", "x")):
                module_spectra[f"L{i}.conv.in_proj_{s_name}"] = analyze_whitened_matrix(
                    W_in[s_idx * d : (s_idx + 1) * d], G_op
                )
            module_spectra[f"L{i}.conv.out_proj"] = analyze_whitened_matrix(
                layer.conv.out_proj.weight, gram_accum[f"L{i}.conv_out_in"]
            )
        else:
            for pname in ("q_proj", "k_proj", "v_proj"):
                module_spectra[f"L{i}.{lt}.{pname}"] = analyze_whitened_matrix(
                    getattr(layer.self_attn, pname).weight, G_op
                )
            module_spectra[f"L{i}.{lt}.o_proj"] = analyze_whitened_matrix(
                layer.self_attn.o_proj.weight, gram_accum[f"L{i}.attn_o_in"]
            )
        G_ffn = gram_accum[f"L{i}.ffn_in"]
        module_spectra[f"L{i}.mlp.w1"] = analyze_whitened_matrix(layer.feed_forward.w1.weight, G_ffn)
        module_spectra[f"L{i}.mlp.w3"] = analyze_whitened_matrix(layer.feed_forward.w3.weight, G_ffn)
        if i % 4 == 0:
            print(f"  svd layer {i}/{num_layers}", flush=True)

    # lm_head (tied weights, 128000x2048 -> compute G-whitened singular values via eigen of M^T M in FP32!)
    print("[01] Computing whitened spectrum for lm_head (128000x2048)...", flush=True)
    L_lm, m_lm = whiten_factor(gram_accum["lm_head_in"])
    L_lm_f = L_lm.float()
    W_lm = model.lm_head.weight
    d_lm = W_lm.shape[1]
    MtM = torch.zeros((d_lm, d_lm), dtype=torch.float32, device="cuda")
    chunk_rows = 16384
    for r0 in range(0, W_lm.shape[0], chunk_rows):
        Wc = W_lm[r0 : r0 + chunk_rows].float() @ L_lm_f
        MtM.addmm_(Wc.T, Wc)
    MtM = 0.5 * (MtM + MtM.T)
    evals_lm = torch.linalg.eigvalsh(MtM).clamp(min=0.0)
    s_lm = torch.flip(torch.sqrt(evals_lm), dims=[0])
    lm_stats = spectral_stats_from_sv(s_lm, W_lm.shape[0], W_lm.shape[1])
    lm_stats["whiten_method"] = m_lm
    module_spectra["lm_head"] = lm_stats

    gram_accum.clear()
    del MtM, L_lm, L_lm_f
    gc.collect()
    torch.cuda.empty_cache()

    # Part A Pass 2: w2 (7680x7680 FP32 = ~236MB each -> 6 layers at a time, exact W G W^T!)
    print("[01] Part A (Pass 2): Computing whitened SVDs for feed_forward.w2 (6 layers/chunk)...", flush=True)
    chunk_size = 6
    for c_start in range(0, num_layers, chunk_size):
        c_end = min(c_start + chunk_size, num_layers)
        w2_grams: Dict[int, torch.Tensor] = {}
        w2_counts: Dict[int, int] = {}

        def make_w2_hook(lidx: int):
            def hook(_mod, inp):
                x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
                g = x.T @ x
                if lidx not in w2_grams:
                    w2_grams[lidx] = g
                    w2_counts[lidx] = x.shape[0]
                else:
                    w2_grams[lidx].add_(g)
                    w2_counts[lidx] += x.shape[0]
            return hook

        hs = [model.model.layers[i].feed_forward.w2.register_forward_pre_hook(make_w2_hook(i)) for i in range(c_start, c_end)]
        try:
            with torch.no_grad():
                for start in range(0, len(cal_ids), args.batch_size):
                    batch = cal_ids[start : start + args.batch_size].to("cuda")
                    model(input_ids=batch, use_cache=False)
        finally:
            for h in hs:
                h.remove()

        for i in range(c_start, c_end):
            G = w2_grams.pop(i)
            G.div_(max(w2_counts[i], 1))
            module_spectra[f"L{i}.mlp.w2"] = analyze_whitened_matrix(model.model.layers[i].feed_forward.w2.weight, G)
            del G
        w2_grams.clear()
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  w2 layers {c_start}..{c_end-1} done", flush=True)

    # Aggregate summary by matrix role
    def role_of(key: str) -> str:
        if key == "lm_head":
            return "lm_head"
        if "in_proj_fused" in key:
            return "conv.in_proj_fused"
        if "in_proj_" in key:
            return "conv.in_proj_slice"
        if "conv.out_proj" in key:
            return "conv.out_proj"
        for lt in ("full_attention", "sliding_attention"):
            if lt in key:
                return f"{lt}.{key.split('.')[-1]}"
        return f"mlp.{key.split('.')[-1]}"

    summary_by_role: Dict[str, Any] = {}
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for k, v in module_spectra.items():
        if v.get("zero_matrix"):
            continue
        grouped.setdefault(role_of(k), []).append(v)

    for role, vals in grouped.items():
        summary_by_role[role] = {
            "count": len(vals),
            "shape": [vals[0]["m"], vals[0]["n"]],
            "k_breakeven": vals[0]["k_breakeven"],
            "avg_erank": round(float(np.mean([x["erank"] for x in vals])), 1),
            "avg_r90": round(float(np.mean([x["r90"] for x in vals])), 1),
            "avg_r95": round(float(np.mean([x["r95"] for x in vals])), 1),
            "avg_r99": round(float(np.mean([x["r99"] for x in vals])), 1),
            "avg_r999": round(float(np.mean([x["r999"] for x in vals])), 1),
            "avg_headroom_r99": round(float(np.mean([x["headroom_r99"] for x in vals])), 4),
            "avg_headroom_r999": round(float(np.mean([x["headroom_r999"] for x in vals])), 4),
            "avg_raw_r99": round(float(np.mean([x["raw_r99"] for x in vals if x.get("raw_r99") is not None])), 1),
        }

    out = {
        "env": env,
        "corpus_meta": corpus["meta"],
        "elapsed_sec": round(time.time() - t_start, 1),
        "dfloat11_entropy": df11,
        "summary_by_role": summary_by_role,
        "cross_layer_basis_sharing": basis_sharing,
        "module_spectra": module_spectra,
    }
    save_json(out, args.out)
    print("\n=== SUMMARY BY ROLE (Whitened SVD vs k_breakeven) ===", flush=True)
    for role, s in summary_by_role.items():
        print(
            f"  {role:28s} {str(s['shape']):14s} k_brk={s['k_breakeven']:7.1f} | "
            f"erank={s['avg_erank']:6.1f} r95={s['avg_r95']:6.1f} r99={s['avg_r99']:6.1f} r99.9={s['avg_r999']:6.1f} | "
            f"hr99={s['avg_headroom_r99']:+.3f}",
            flush=True,
        )
    print(f"[01] Done in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
