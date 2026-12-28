import argparse
import gc
import time
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from common import (
    DEFAULT_MODEL,
    build_or_load_corpus,
    load_model_and_tokenizer,
    save_json,
    set_seed,
)


def snap_multiple(val: int, mult: int = 128, min_val: int = 256) -> int:
    return max(min_val, int(round(val / mult) * mult))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--corpus", default="/content/runs/phase1/corpus_cache.pt")
    parser.add_argument("--out", default="/content/runs/phase1/03_channels_and_mlp.json")
    parser.add_argument("--cal-seqs", type=int, default=128)
    parser.add_argument("--grad-seqs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    t_start = time.time()
    set_seed(42)
    model, tokenizer = load_model_and_tokenizer(args.model)
    corpus = build_or_load_corpus(tokenizer, cache_path=args.corpus, cal_seqs=args.cal_seqs)
    cal_ids = corpus["cal"][: args.cal_seqs]
    eval_ids = corpus["probe_eval"][:16]
    layer_types = list(model.config.layer_types)
    num_layers = len(layer_types)
    d_ff = model.config.intermediate_size

    # Part A: Activation-based SwiGLU neuron profiling (zero backprop)
    print("[03] Part A: Profiling SwiGLU intermediate activations across cal corpus...", flush=True)
    sum_a = [torch.zeros(d_ff, dtype=torch.float64, device="cuda") for _ in range(num_layers)]
    sumsq_a = [torch.zeros(d_ff, dtype=torch.float64, device="cuda") for _ in range(num_layers)]
    near_zero_cnt = [torch.zeros(d_ff, dtype=torch.int64, device="cuda") for _ in range(num_layers)]
    layer_rms_sum = np.zeros(num_layers, dtype=np.float64)
    tok_cnt = 0

    def make_w2_hook(lidx: int):
        def hook(_mod, inp):
            a = inp[0].detach().reshape(-1, d_ff).float()
            lrms = float(a.pow(2).mean().sqrt().item())
            sum_a[lidx].add_(a.sum(dim=0).double())
            sumsq_a[lidx].add_(a.pow(2).sum(dim=0).double())
            near_zero_cnt[lidx].add_((a.abs() < (0.05 * lrms)).sum(dim=0))
            if lidx == 0:
                nonlocal tok_cnt
                tok_cnt += a.shape[0]
            layer_rms_sum[lidx] += lrms * a.shape[0]
        return hook

    hs = [model.model.layers[i].feed_forward.w2.register_forward_pre_hook(make_w2_hook(i)) for i in range(num_layers)]
    try:
        with torch.no_grad():
            for start in range(0, len(cal_ids), args.batch_size):
                batch = cal_ids[start : start + args.batch_size].to("cuda")
                model(input_ids=batch, use_cache=False)
                if (start // args.batch_size) % 4 == 0:
                    print(f"  act batch {start}/{len(cal_ids)}", flush=True)
    finally:
        for h in hs:
            h.remove()

    wanda_scores = []
    flap_scores = []
    mean_vecs = []
    layer_stats = []
    for i in range(num_layers):
        mean = (sum_a[i] / tok_cnt).float()
        ex2 = (sumsq_a[i] / tok_cnt).float()
        var = (ex2 - mean.pow(2)).clamp(min=0.0)
        std = var.sqrt()
        rms = ex2.sqrt()
        nz_rate = (near_zero_cnt[i].double() / tok_cnt).cpu().numpy()
        w2_norm = model.model.layers[i].feed_forward.w2.weight.detach().float().norm(dim=0)  # [d_ff]
        wanda = (w2_norm * rms).cpu().numpy()
        flap = ((w2_norm.pow(2)) * var).cpu().numpy()

        lrms = float(layer_rms_sum[i] / tok_cnt)
        dead_mask = ((mean.abs() < 0.01 * lrms) & (std < 0.01 * lrms)).cpu().numpy()
        const_bias_mask = ((mean.abs() > 2.0 * std.clamp(min=1e-8)) & (mean.abs() > 0.02 * lrms)).cpu().numpy()

        # Energy concentration
        energy = (w2_norm.pow(2) * ex2).cpu().numpy()
        e_sorted = np.sort(energy)[::-1]
        e_cum = np.cumsum(e_sorted) / max(float(e_sorted.sum()), 1e-18)
        k90 = int(np.searchsorted(e_cum, 0.90) + 1)
        k95 = int(np.searchsorted(e_cum, 0.95) + 1)
        k99 = int(np.searchsorted(e_cum, 0.99) + 1)

        wanda_scores.append(wanda)
        flap_scores.append(flap)
        mean_vecs.append(mean.cpu().numpy())
        layer_stats.append({
            "layer": i,
            "type": layer_types[i],
            "mean_near_zero_rate": round(float(nz_rate.mean()), 4),
            "frac_neurons_gt50pct_near_zero": round(float((nz_rate > 0.5).mean()), 4),
            "dead_neurons": int(dead_mask.sum()),
            "const_bias_neurons": int(const_bias_mask.sum()),
            "k90_energy": k90,
            "k95_energy": k95,
            "k99_energy": k99,
            "k99_frac": round(k99 / d_ff, 4),
            "total_output_energy": float(energy.sum()),
            "total_fluctuation_energy": float(flap.sum()),
            "bias_energy_ratio": round(float((w2_norm.pow(2) * mean.pow(2)).sum().item() / max(float(energy.sum()), 1e-18)), 4),
        })

    # Analytic width-cut simulation: uniform vs global heterogeneous (snapped to mult of 128)
    print("[03] Part A2: Simulating uniform vs heterogeneous SwiGLU width cuts (w/ & w/o FLAP bias folding)...", flush=True)
    # Build global threshold table using normalized FLAP score per layer
    sim_results = {}
    all_wanda_norm = np.concatenate([w / max(np.sqrt(layer_stats[i]["total_output_energy"]), 1e-12) for i, w in enumerate(wanda_scores)])
    all_flap_norm = np.concatenate([f / max(layer_stats[i]["total_fluctuation_energy"], 1e-12) for i, f in enumerate(flap_scores)])

    for cut_pct in (10, 20, 30, 40):
        keep_frac = 1.0 - cut_pct / 100.0
        target_k_unif = snap_multiple(int(d_ff * keep_frac), mult=128)
        target_total_k = num_layers * target_k_unif

        # 1) Uniform per-layer cut (keep top target_k_unif by Wanda vs FLAP)
        unif_wanda_rel, unif_flap_rel = [], []
        for i in range(num_layers):
            w2_norm_sq = model.model.layers[i].feed_forward.w2.weight.detach().float().pow(2).sum(dim=0).cpu().numpy()
            ex2_i = (sumsq_a[i] / tok_cnt).float().cpu().numpy()
            var_i = np.maximum(ex2_i - mean_vecs[i] ** 2, 0.0)
            drop_w = np.argsort(wanda_scores[i])[: d_ff - target_k_unif]
            drop_f = np.argsort(flap_scores[i])[: d_ff - target_k_unif]
            err_w = float((w2_norm_sq[drop_w] * ex2_i[drop_w]).sum() / max(layer_stats[i]["total_output_energy"], 1e-12))
            err_f_nobias = float((w2_norm_sq[drop_f] * ex2_i[drop_f]).sum() / max(layer_stats[i]["total_output_energy"], 1e-12))
            err_f_bias = float((w2_norm_sq[drop_f] * var_i[drop_f]).sum() / max(layer_stats[i]["total_output_energy"], 1e-12))
            unif_wanda_rel.append(err_w)
            unif_flap_rel.append((err_f_nobias, err_f_bias))

        # 2) Global heterogeneous allocation (by normalized FLAP score, snapped to mult 128)
        thresh = np.quantile(all_flap_norm, 1.0 - keep_frac)
        het_ks = [snap_multiple(int((flap_scores[i] / max(layer_stats[i]["total_fluctuation_energy"], 1e-12) >= thresh).sum()), mult=128) for i in range(num_layers)]
        # Adjust sum to match target_total_k
        while sum(het_ks) > target_total_k:
            # Drop 128 from the layer with lowest marginal FLAP loss
            best_i, best_loss = 0, float("inf")
            for i in range(num_layers):
                if het_ks[i] <= 256:
                    continue
                s_norm = np.sort(flap_scores[i] / max(layer_stats[i]["total_fluctuation_energy"], 1e-12))
                loss = float(s_norm[d_ff - het_ks[i] : d_ff - het_ks[i] + 128].sum())
                if loss < best_loss:
                    best_loss, best_i = loss, i
            het_ks[best_i] -= 128
        while sum(het_ks) < target_total_k:
            best_i, best_gain = 0, -1.0
            for i in range(num_layers):
                if het_ks[i] >= d_ff:
                    continue
                s_norm = np.sort(flap_scores[i] / max(layer_stats[i]["total_fluctuation_energy"], 1e-12))
                gain = float(s_norm[d_ff - het_ks[i] - 128 : d_ff - het_ks[i]].sum())
                if gain > best_gain:
                    best_gain, best_i = gain, i
            het_ks[best_i] += 128

        het_nobias, het_bias = [], []
        for i in range(num_layers):
            w2_norm_sq = model.model.layers[i].feed_forward.w2.weight.detach().float().pow(2).sum(dim=0).cpu().numpy()
            ex2_i = (sumsq_a[i] / tok_cnt).float().cpu().numpy()
            var_i = np.maximum(ex2_i - mean_vecs[i] ** 2, 0.0)
            drop_h = np.argsort(flap_scores[i])[: d_ff - het_ks[i]]
            het_nobias.append(float((w2_norm_sq[drop_h] * ex2_i[drop_h]).sum() / max(layer_stats[i]["total_output_energy"], 1e-12)))
            het_bias.append(float((w2_norm_sq[drop_h] * var_i[drop_h]).sum() / max(layer_stats[i]["total_output_energy"], 1e-12)))

        sim_results[f"cut_{cut_pct}pct"] = {
            "uniform_k": target_k_unif,
            "avg_rel_err_unif_wanda": round(float(np.mean(unif_wanda_rel)), 5),
            "avg_rel_err_unif_flap_nobias": round(float(np.mean([x[0] for x in unif_flap_rel])), 5),
            "avg_rel_err_unif_flap_with_bias": round(float(np.mean([x[1] for x in unif_flap_rel])), 5),
            "het_ks": het_ks,
            "het_mean_k": round(float(np.mean(het_ks)), 1),
            "het_min_k": int(min(het_ks)),
            "het_max_k": int(max(het_ks)),
            "avg_rel_err_het_flap_nobias": round(float(np.mean(het_nobias)), 5),
            "avg_rel_err_het_flap_with_bias": round(float(np.mean(het_bias)), 5),
        }

    del sum_a, sumsq_a, near_zero_cnt
    gc.collect()
    torch.cuda.empty_cache()

    # Part B: Gradient Taylor & micro-batched Empirical Fisher validation
    print(f"[03] Part B: Running 1st-order Taylor & micro-batch Empirical Fisher ({args.grad_seqs} seqs)...", flush=True)
    for p in model.parameters():
        p.requires_grad_(False)
    for layer in model.model.layers:
        layer.feed_forward.w1.weight.requires_grad_(True)
        layer.feed_forward.w2.weight.requires_grad_(True)
        layer.feed_forward.w3.weight.requires_grad_(True)

    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.train()

    taylor_signed = [np.zeros(d_ff, dtype=np.float64) for _ in range(num_layers)]
    taylor_abs = [np.zeros(d_ff, dtype=np.float64) for _ in range(num_layers)]
    fisher_emp = [np.zeros(d_ff, dtype=np.float64) for _ in range(num_layers)]

    for s_idx in range(args.grad_seqs):
        model.zero_grad(set_to_none=True)
        batch = cal_ids[s_idx : s_idx + 1].to("cuda")
        out = model(input_ids=batch, labels=batch, use_cache=False)
        out.loss.backward()

        for i, layer in enumerate(model.model.layers):
            w1 = layer.feed_forward.w1.weight
            w3 = layer.feed_forward.w3.weight
            w2 = layer.feed_forward.w2.weight
            # Coupled neuron k: row k of w1, row k of w3, col k of w2
            wg1 = (w1.detach().float() * w1.grad.detach().float())
            wg3 = (w3.detach().float() * w3.grad.detach().float())
            wg2 = (w2.detach().float() * w2.grad.detach().float())

            t_s = (wg1.sum(dim=1) + wg3.sum(dim=1) + wg2.sum(dim=0)).cpu().numpy()
            t_a = (wg1.abs().sum(dim=1) + wg3.abs().sum(dim=1) + wg2.abs().sum(dim=0)).cpu().numpy()
            f_k = 0.5 * (wg1.pow(2).sum(dim=1) + wg3.pow(2).sum(dim=1) + wg2.pow(2).sum(dim=0)).cpu().numpy()

            taylor_signed[i] += t_s
            taylor_abs[i] += t_a
            fisher_emp[i] += f_k

        if s_idx % 4 == 0:
            print(f"  grad seq {s_idx + 1}/{args.grad_seqs} | loss={out.loss.item():.4f}", flush=True)

    spearman_summary = []
    for i in range(num_layers):
        ts = np.abs(taylor_signed[i] / args.grad_seqs)
        ta = taylor_abs[i] / args.grad_seqs
        fi = fisher_emp[i] / args.grad_seqs
        r_wf = float(spearmanr(wanda_scores[i], fi).statistic)
        r_ff = float(spearmanr(flap_scores[i], fi).statistic)
        r_wt = float(spearmanr(wanda_scores[i], ta).statistic)
        r_ws = float(spearmanr(wanda_scores[i], ts).statistic)
        spearman_summary.append({
            "layer": i,
            "type": layer_types[i],
            "spearman_wanda_vs_fisher": round(r_wf, 4),
            "spearman_flap_vs_fisher": round(r_ff, 4),
            "spearman_wanda_vs_taylor_abs": round(r_wt, 4),
            "spearman_wanda_vs_taylor_signed": round(r_ws, 4),
        })

    out = {
        "elapsed_sec": round(time.time() - t_start, 1),
        "d_ff": d_ff,
        "cal_tokens": int(tok_cnt),
        "layer_stats": layer_stats,
        "width_cut_simulation": sim_results,
        "spearman_correlations": spearman_summary,
        "avg_spearman_wanda_vs_fisher": round(float(np.mean([x["spearman_wanda_vs_fisher"] for x in spearman_summary])), 4),
        "avg_spearman_flap_vs_fisher": round(float(np.mean([x["spearman_flap_vs_fisher"] for x in spearman_summary])), 4),
        "avg_spearman_wanda_vs_taylor_abs": round(float(np.mean([x["spearman_wanda_vs_taylor_abs"] for x in spearman_summary])), 4),
    }
    save_json(out, args.out)
    print(
        f"[03] Avg Spearman(Wanda, Fisher)={out['avg_spearman_wanda_vs_fisher']:.4f} | "
        f"FLAP={out['avg_spearman_flap_vs_fisher']:.4f} | "
        f"TaylorAbs={out['avg_spearman_wanda_vs_taylor_abs']:.4f}",
        flush=True,
    )
    print(f"[03] Done in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
