import argparse
import time
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from common import (
    DEFAULT_MODEL,
    build_or_load_corpus,
    load_model_and_tokenizer,
    save_json,
    set_seed,
)


def unbiased_hsic_linear(X: torch.Tensor, Y: torch.Tensor) -> float:
    # X, Y: [m, d] float32, centered
    m = X.shape[0]
    if m < 4:
        return 0.0
    K = X @ X.T
    L = Y @ Y.T
    K.fill_diagonal_(0.0)
    L.fill_diagonal_(0.0)
    sum_KL = torch.sum(K * L)
    sum_K = K.sum()
    sum_L = L.sum()
    term2 = (sum_K * sum_L) / ((m - 1) * (m - 2))
    term3 = (2.0 * torch.sum(K.sum(dim=1) * L.sum(dim=1))) / (m - 2)
    return float(((sum_KL + term2 - term3) / (m * (m - 3))).item())


def sv_metrics(G: torch.Tensor) -> Dict[str, Any]:
    G = 0.5 * (G + G.T)
    evals = torch.linalg.eigvalsh(G.double()).clamp(min=0.0)
    s = torch.flip(torch.sqrt(evals), dims=[0]).cpu().numpy()
    s_l1 = float(s.sum())
    s_sq = s * s
    s_l2 = float(s_sq.sum())
    if s_l1 <= 0 or s_l2 <= 0:
        return {"dim": G.shape[0], "zero": True}
    p = s / s_l1
    p = p[p > 1e-18]
    erank = float(np.exp(-np.sum(p * np.log(p))))
    q = s_sq / s_l2
    cum = np.cumsum(q)
    return {
        "dim": G.shape[0],
        "erank": round(erank, 2),
        "r90": int(np.searchsorted(cum, 0.90) + 1),
        "r95": int(np.searchsorted(cum, 0.95) + 1),
        "r99": int(np.searchsorted(cum, 0.99) + 1),
        "r999": int(np.searchsorted(cum, 0.999) + 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--corpus", default="/content/runs/phase1/corpus_cache.pt")
    parser.add_argument("--out", default="/content/runs/phase1/02_layers_and_gates.json")
    parser.add_argument("--eval-seqs", type=int, default=48)
    parser.add_argument("--lolo-seqs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    t_start = time.time()
    set_seed(42)
    model, tokenizer = load_model_and_tokenizer(args.model)
    corpus = build_or_load_corpus(tokenizer, cache_path=args.corpus)
    eval_ids = corpus["probe_eval"][: args.eval_seqs]
    layer_types = list(model.config.layer_types)
    num_layers = len(layer_types)
    n_q_heads = model.config.num_attention_heads
    n_kv_heads = model.config.num_key_value_heads
    head_dim = model.config.head_dim
    group_size = n_q_heads // n_kv_heads

    # Part E: Sandwich Post-Norm Non-Uniformity Verification (H4)
    print("[02] Part E: Sandwich post-norm statistics...", flush=True)
    sandwich_norms = []
    for i, layer in enumerate(model.model.layers):
        entry = {"layer": i, "type": layer_types[i]}
        for nname in ("operator_norm", "post_operator_norm", "ffn_norm", "post_ffn_norm"):
            mod = getattr(layer, nname, None)
            if mod is None:
                continue
            w = mod.weight.detach().float().abs().cpu().numpy()
            mean = float(w.mean())
            std = float(w.std())
            entry[nname] = {
                "min": round(float(w.min()), 5),
                "max": round(float(w.max()), 5),
                "mean": round(mean, 5),
                "std": round(std, 5),
                "cv": round(std / max(mean, 1e-12), 4),
                "max_over_min": round(float(w.max() / max(w.min(), 1e-8)), 2),
            }
        sandwich_norms.append(entry)

    # Part A + C + D in one clean pass over probe_eval
    print("[02] Parts A/C/D: Collecting hidden states, attention head gates, and global NoPE KV spectra...", flush=True)
    bi_sum = np.zeros(num_layers, dtype=np.float64)
    rel_delta_sum = np.zeros(num_layers, dtype=np.float64)
    tok_count = 0

    # Debiased minibatch linear CKA accumulators (25 states: h0..h24)
    hsic_xx = np.zeros(num_layers + 1, dtype=np.float64)
    hsic_xy = np.zeros((num_layers + 1, num_layers + 1), dtype=np.float64)
    cka_batches = 0

    # Head gate accumulators
    gate_stats_raw: Dict[int, Dict[str, Any]] = {}
    for i, lt in enumerate(layer_types):
        if lt != "conv":
            gate_stats_raw[i] = {"sum": np.zeros(n_q_heads), "sumsq": np.zeros(n_q_heads), "idle": np.zeros(n_q_heads), "n": 0, "samples": []}

    # Global 50% NoPE vs 50% RoPE KV covariance accumulators
    kv_grams: Dict[int, Dict[str, torch.Tensor]] = {}
    kv_counts: Dict[int, int] = {}
    kv_buf: Dict[int, Dict[str, torch.Tensor]] = {}
    for i, lt in enumerate(layer_types):
        if lt == "full_attention":
            kv_grams[i] = {
                "k_rope": torch.zeros((n_kv_heads * 64, n_kv_heads * 64), dtype=torch.float64, device="cuda"),
                "k_nope": torch.zeros((n_kv_heads * 64, n_kv_heads * 64), dtype=torch.float64, device="cuda"),
                "v": torch.zeros((n_kv_heads * head_dim, n_kv_heads * head_dim), dtype=torch.float64, device="cuda"),
                "knope_v": torch.zeros((n_kv_heads * (64 + head_dim), n_kv_heads * (64 + head_dim)), dtype=torch.float64, device="cuda"),
            }
            kv_counts[i] = 0
            kv_buf[i] = {}

    hooks = []

    def make_gate_hook(lidx: int):
        def hook(_mod, _inp, out):
            g = torch.sigmoid(out.detach().float())[:, 1:, :].reshape(-1, n_q_heads)  # excl BOS
            gc_np = g.cpu().numpy()
            st = gate_stats_raw[lidx]
            st["sum"] += gc_np.sum(axis=0)
            st["sumsq"] += (gc_np ** 2).sum(axis=0)
            st["idle"] += (gc_np < 0.1).sum(axis=0)
            st["n"] += gc_np.shape[0]
            if len(st["samples"]) < 4:
                st["samples"].append(gc_np[:: max(1, len(gc_np) // 512)])
        return hook

    def make_knorm_hook(lidx: int):
        def hook(_mod, _inp, out):
            # [B, T, n_kv_heads, head_dim]
            kv_buf[lidx]["k"] = out.detach()[:, 1:, :, :].float()
        return hook

    def make_vproj_hook(lidx: int):
        def hook(_mod, _inp, out):
            # [B, T, n_kv_heads * head_dim]
            B, T, _ = out.shape
            v = out.detach()[:, 1:, :].view(B, T - 1, n_kv_heads, head_dim).float()
            kv_buf[lidx]["v"] = v
            if "k" in kv_buf[lidx]:
                k = kv_buf[lidx].pop("k")
                v = kv_buf[lidx].pop("v")
                k_rope = k[..., :64].reshape(-1, n_kv_heads * 64)
                k_nope = k[..., 64:].reshape(-1, n_kv_heads * 64)
                v_flat = v.reshape(-1, n_kv_heads * head_dim)
                knv = torch.cat([k_nope, v_flat], dim=-1)
                kv_grams[lidx]["k_rope"].add_((k_rope.T @ k_rope).double())
                kv_grams[lidx]["k_nope"].add_((k_nope.T @ k_nope).double())
                kv_grams[lidx]["v"].add_((v_flat.T @ v_flat).double())
                kv_grams[lidx]["knope_v"].add_((knv.T @ knv).double())
                kv_counts[lidx] += k_rope.shape[0]
        return hook

    for i, layer in enumerate(model.model.layers):
        lt = layer_types[i]
        if lt != "conv":
            hooks.append(layer.self_attn.gate_proj.register_forward_hook(make_gate_hook(i)))
        if lt == "full_attention":
            hooks.append(layer.self_attn.k_norm.register_forward_hook(make_knorm_hook(i)))
            hooks.append(layer.self_attn.v_proj.register_forward_hook(make_vproj_hook(i)))

    try:
        with torch.no_grad():
            for start in range(0, len(eval_ids), args.batch_size):
                batch = eval_ids[start : start + args.batch_size].to("cuda")
                out = model(input_ids=batch, output_hidden_states=True, use_cache=False)
                hs = out.hidden_states  # tuple of 25 tensors [B, T, d]
                # Exclude token 0 (BOS/sink)
                n_toks = batch.shape[0] * (batch.shape[1] - 1)
                tok_count += n_toks
                for l in range(num_layers):
                    h0 = hs[l][:, 1:, :].float().reshape(-1, hs[l].shape[-1])
                    h1 = hs[l + 1][:, 1:, :].float().reshape(-1, hs[l + 1].shape[-1])
                    cos = F.cosine_similarity(h0, h1, dim=-1)
                    bi_sum[l] += float((1.0 - cos).sum().item())
                    rd = (h1 - h0).norm(dim=-1) / h0.norm(dim=-1).clamp(min=1e-8)
                    rel_delta_sum[l] += float(rd.sum().item())

                # Debiased minibatch linear CKA on 512 sampled tokens from this batch
                idx_perm = torch.randperm(n_toks, device="cuda")[:512]
                X_list = []
                for l in range(num_layers + 1):
                    xl = hs[l][:, 1:, :].float().reshape(-1, hs[l].shape[-1])[idx_perm]
                    xl = xl - xl.mean(dim=0, keepdim=True)
                    X_list.append(xl)
                for l in range(num_layers + 1):
                    hsic_xx[l] += unbiased_hsic_linear(X_list[l], X_list[l])
                for a in range(num_layers + 1):
                    for b in range(a, num_layers + 1):
                        val = unbiased_hsic_linear(X_list[a], X_list[b])
                        hsic_xy[a, b] += val
                        if a != b:
                            hsic_xy[b, a] += val
                cka_batches += 1
                if (start // args.batch_size) % 4 == 0:
                    print(f"  eval batch {start}/{len(eval_ids)}", flush=True)
    finally:
        for h in hooks:
            h.remove()

    # Finalize CKA matrix
    cka_matrix = np.zeros((num_layers + 1, num_layers + 1), dtype=np.float64)
    for a in range(num_layers + 1):
        for b in range(num_layers + 1):
            denom = np.sqrt(max(hsic_xx[a], 1e-18) * max(hsic_xx[b], 1e-18))
            cka_matrix[a, b] = float(np.clip(hsic_xy[a, b] / denom, 0.0, 1.0))

    # Finalize head gate summary
    head_gates = {}
    for lidx, st in gate_stats_raw.items():
        n = max(st["n"], 1)
        mean = st["sum"] / n
        var = np.maximum(st["sumsq"] / n - mean**2, 0.0)
        std = np.sqrt(var)
        idle = st["idle"] / n
        samp = np.concatenate(st["samples"], axis=0)
        p10 = np.percentile(samp, 10, axis=0)
        p50 = np.percentile(samp, 50, axis=0)
        p90 = np.percentile(samp, 90, axis=0)
        kv_groups = []
        for g_idx in range(n_kv_heads):
            sl = slice(g_idx * group_size, (g_idx + 1) * group_size)
            kv_groups.append({
                "kv_group": g_idx,
                "mean": round(float(mean[sl].mean()), 4),
                "min_head_mean": round(float(mean[sl].min()), 4),
                "max_head_mean": round(float(mean[sl].max()), 4),
                "avg_idle_rate": round(float(idle[sl].mean()), 4),
            })
        head_gates[f"L{lidx}"] = {
            "layer": lidx,
            "type": layer_types[lidx],
            "per_head": [
                {
                    "head": h,
                    "mean": round(float(mean[h]), 4),
                    "std": round(float(std[h]), 4),
                    "p10": round(float(p10[h]), 4),
                    "p50": round(float(p50[h]), 4),
                    "p90": round(float(p90[h]), 4),
                    "idle_lt_0.1": round(float(idle[h]), 4),
                }
                for h in range(n_q_heads)
            ],
            "kv_groups": kv_groups,
        }

    # Finalize Global NoPE vs RoPE KV subspace spectra
    kv_spectra = {}
    for lidx, gd in kv_grams.items():
        cnt = max(kv_counts[lidx], 1)
        kv_spectra[f"L{lidx}"] = {k: sv_metrics(G / cnt) for k, G in gd.items()}
        del gd
    kv_grams.clear()
    torch.cuda.empty_cache()

    # Part B: Exact Leave-One-Layer-Out (LOLO) KL Divergence (24 layers x 3 variants = 72 checks)
    print(f"[02] Part B: Running exact LOLO-KL ({num_layers}x3={num_layers*3} checks on {args.lolo_seqs} seqs)...", flush=True)
    lolo_ids = eval_ids[: args.lolo_seqs]
    # Precompute baseline log-probs on CPU (or chunked FP16/BF16 on CPU to save VRAM)
    base_logprobs = []
    base_top1 = []
    base_hiconf = []
    with torch.no_grad():
        for start in range(0, len(lolo_ids), args.batch_size):
            batch = lolo_ids[start : start + args.batch_size].to("cuda")
            logits = model(input_ids=batch, use_cache=False).logits[:, :-1, :].float()
            lp = F.log_softmax(logits, dim=-1)
            probs_max, top1 = lp.max(dim=-1)
            base_logprobs.append(lp.to(torch.float16).cpu())
            base_top1.append(top1.cpu())
            base_hiconf.append((probs_max.exp() >= 0.80).cpu())

    def eval_lolo_variant(layer_idx: int, variant: str) -> Dict[str, Any]:
        hs = []
        zero_fn = lambda _m, _i, out: torch.zeros_like(out)
        layer = model.model.layers[layer_idx]
        if variant in ("full_block", "operator_only"):
            hs.append(layer.post_operator_norm.register_forward_hook(zero_fn))
        if variant in ("full_block", "mlp_only"):
            hs.append(layer.post_ffn_norm.register_forward_hook(zero_fn))
        kl_all = []
        t1_match = 0
        t1_total = 0
        hc_match = 0
        hc_total = 0
        try:
            with torch.no_grad():
                for bi, start in enumerate(range(0, len(lolo_ids), args.batch_size)):
                    batch = lolo_ids[start : start + args.batch_size].to("cuda")
                    logits = model(input_ids=batch, use_cache=False).logits[:, :-1, :].float()
                    lp_mod = F.log_softmax(logits, dim=-1)
                    lp_base = base_logprobs[bi].to("cuda", dtype=torch.float32)
                    p_base = lp_base.exp()
                    kl = (p_base * (lp_base - lp_mod)).sum(dim=-1).clamp(min=0.0)
                    kl_all.append(kl.reshape(-1).cpu().numpy())

                    top1_mod = lp_mod.argmax(dim=-1).cpu()
                    top1_b = base_top1[bi]
                    hc = base_hiconf[bi]
                    eq = top1_mod == top1_b
                    t1_match += int(eq.sum().item())
                    t1_total += int(eq.numel())
                    hc_match += int((eq & hc).sum().item())
                    hc_total += int(hc.sum().item())
        finally:
            for h in hs:
                h.remove()

        flat_kl = np.concatenate(kl_all)
        return {
            "layer": layer_idx,
            "type": layer_types[layer_idx],
            "variant": variant,
            "mean_kl": round(float(flat_kl.mean()), 5),
            "median_kl": round(float(np.median(flat_kl)), 5),
            "p95_kl": round(float(np.percentile(flat_kl, 95)), 5),
            "p99_kl": round(float(np.percentile(flat_kl, 99)), 5),
            "top1_agree": round(t1_match / max(t1_total, 1), 5),
            "hiconf_top1_agree": round(hc_match / max(hc_total, 1), 5),
        }

    lolo_results = []
    for l in range(num_layers):
        for var in ("full_block", "operator_only", "mlp_only"):
            res = eval_lolo_variant(l, var)
            lolo_results.append(res)
        fb = lolo_results[-3]
        op = lolo_results[-2]
        ml = lolo_results[-1]
        print(
            f"  L{l:02d} ({layer_types[l][:4]}) | BI={bi_sum[l]/tok_count:.4f} | "
            f"LOLO KL full={fb['mean_kl']:.4f} op={op['mean_kl']:.4f} mlp={ml['mean_kl']:.4f} | "
            f"hcTop1 full={fb['hiconf_top1_agree']:.4f}",
            flush=True,
        )

    out = {
        "elapsed_sec": round(time.time() - t_start, 1),
        "layer_types": layer_types,
        "block_influence": [round(float(bi_sum[l] / tok_count), 5) for l in range(num_layers)],
        "rel_delta_norm": [round(float(rel_delta_sum[l] / tok_count), 5) for l in range(num_layers)],
        "adjacent_cka": [round(float(cka_matrix[l, l + 1]), 5) for l in range(num_layers)],
        "cka_matrix": np.round(cka_matrix, 4).tolist(),
        "lolo_kl": lolo_results,
        "head_gates": head_gates,
        "global_kv_subspace_spectra": kv_spectra,
        "sandwich_norms": sandwich_norms,
    }
    save_json(out, args.out)
    print(f"[02] Done in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
