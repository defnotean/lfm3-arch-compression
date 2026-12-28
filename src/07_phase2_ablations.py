import argparse
import gc
import os
import time
from typing import Any, Dict, List

import torch
from transformers import AutoModelForCausalLM

from common import (
    DEFAULT_MODEL,
    build_or_load_corpus,
    load_json,
    load_model_and_tokenizer,
    save_json,
    set_seed,
)
from eval_fast_gate import evaluate_candidate, precompute_teacher_targets
from surgery import (
    apply_full_block_removal,
    apply_nope_kv_latent,
    apply_operator_bypass,
    apply_swiglu_pruning,
    apply_whitened_svd,
    clone_state_to_cpu,
    compute_nope_kv_bases,
    compute_swiglu_obs_solutions,
    model_stats,
    restore_fresh_model,
)


def make_shell_factory(model_id: str):
    def factory():
        m = AutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=True,
            dtype=torch.bfloat16,
            device_map="cuda",
            use_kernels=False,
        )
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        return m
    return factory


def pick_stratified_refs(refs_path: str, n_per_domain: int = 4) -> List[Dict[str, Any]]:
    data = load_json(refs_path)
    by_dom: Dict[str, List[Dict[str, Any]]] = {}
    for r in data["records"]:
        by_dom.setdefault(r["domain"], []).append(r)
    chosen = []
    for d in ("math", "code", "qa", "format"):
        chosen.extend(by_dom.get(d, [])[:n_per_domain])
    return chosen


def write_markdown_report(results: Dict[str, Any], out_path: str):
    lines = [
        "# Phase 2 Controlled Zero-Shot Architecture Surgery Report — `LiquidAI/LFM3-1.7B`",
        "",
        "| Experiment | Params (M) | Param Cut | KV Cut | Mean KL | P99 KL | hcTop1 | FDT/48 | NIAH Single (2K/8K) | NIAH 4-Key (2K/8K) | B=1 tok/s | B=16 tok/s | VRAM (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|",
    ]
    for name, r in results["experiments"].items():
        st = r["stats"]
        t1 = r["eval"]["tier1"]
        gr = r["eval"].get("greedy", {})
        ni = r["eval"].get("niah", {})
        sp = r["eval"].get("speed", {})
        if t1.get("nan"):
            lines.append(f"| `{name}` | {st['total_unique_params']/1e6:.1f} | {st['param_reduction_pct']:.1f}% | {st['kv_reduction_pct']:.1f}% | NaN | - | - | - | - | - | - | - | - |")
            continue
        ns = f"{100*ni['single_2048']:.0f}%/{100*ni['single_8192']:.0f}%" if ni else "-"
        nm = f"{100*ni['multikey_4_2048']:.0f}%/{100*ni['multikey_4_8192']:.0f}%" if ni else "-"
        b1s = f"{sp['b1_per_user_tok_s']:.1f}" if "b1_per_user_tok_s" in sp else "-"
        b16s = f"{sp['b16_agg_tok_s']:.1f}" if "b16_agg_tok_s" in sp else "-"
        vmb = f"{sp['weights_vram_mb']:.0f}" if "weights_vram_mb" in sp else "-"
        fdt = f"{gr['mean_fdt']:.1f}" if gr else "-"
        lines.append(
            f"| `{name}` | {st['total_unique_params']/1e6:.1f} | {st['param_reduction_pct']:.1f}% | {st['kv_reduction_pct']:.1f}% | "
            f"{t1['mean_kl']:.4f} | {t1['p99_kl']:.3f} | {100*t1['hiconf_top1_agree']:.2f}% | {fdt} | "
            f"{ns} | {nm} | {b1s} | {b16s} | {vmb} |"
        )
    lines.append("")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[saved] {out_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--refs", default="/content/runs/phase1_fixed/baseline_greedy_refs.json")
    parser.add_argument("--out-dir", default="/content/runs/phase2")
    parser.add_argument("--cal-seqs", type=int, default=96)
    parser.add_argument("--kl-seqs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    out_json = os.path.join(args.out_dir, "07_phase2_ablations.json")
    out_md = os.path.join(args.out_dir, "phase2_ablation_report.md")
    t_all = time.time()
    set_seed(42)

    model, tokenizer = load_model_and_tokenizer(args.model)
    shell_factory = make_shell_factory(args.model)

    corpus = build_or_load_corpus(tokenizer, cache_path="/content/runs/phase1/corpus_cache.pt", cal_seqs=128, eval_seqs=48)
    cal_ids = corpus["cal"][: args.cal_seqs]
    eval_ids = corpus["probe_eval"][: args.kl_seqs]

    # Precompute reusable Top-K teacher targets (<16MB RAM!), OBS solutions, and NoPE KV PCA bases
    tcache = precompute_teacher_targets(model, eval_ids, batch_size=args.batch_size, topk=128)
    refs_16 = pick_stratified_refs(args.refs, n_per_domain=4) if os.path.exists(args.refs) else []
    obs = compute_swiglu_obs_solutions(
        model,
        cal_ids,
        cut_pcts=(10, 20, 30, 40),
        ridge_scale=1e-4,
        batch_size=args.batch_size,
        chunk_layers=2,  # extra safe on T4 14.6 GB VRAM
        cache_path=os.path.join(args.out_dir, "obs_solutions.pt"),
    )
    kv_bases = compute_nope_kv_bases(
        model,
        cal_ids,
        batch_size=args.batch_size,
        cache_path=os.path.join(args.out_dir, "nope_kv_bases.pt"),
    )

    del model
    gc.collect()
    torch.cuda.empty_cache()

    results: Dict[str, Any] = {"model": args.model, "cal_seqs": args.cal_seqs, "kl_seqs": args.kl_seqs, "experiments": {}}

    def run_exp(name: str, patch_fn, run_niah=True, run_speed=True, run_greedy=True, note=""):
        nonlocal results
        print(f"\n================ EXP: {name} ================", flush=True)
        # Reload fresh model from local NVMe HF cache (~2.8s) — zero CPU RAM bloat!
        m = shell_factory()
        try:
            meta = patch_fn(m) or {}
            st = model_stats(m)
            ev = evaluate_candidate(
                m, tokenizer, tcache, refs_subset=refs_16,
                run_niah=run_niah, run_speed=run_speed, run_greedy=run_greedy,
            )
            results["experiments"][name] = {"note": note, "meta": meta, "stats": st, "eval": ev}
            t1 = ev["tier1"]
            ni = ev.get("niah", {})
            sp = ev.get("speed", {})
            print(
                f"  [{name}] params={st['param_reduction_pct']:+.2f}% kv={st['kv_reduction_pct']:+.2f}% | "
                f"KL={t1.get('mean_kl')} hcTop1={t1.get('hiconf_top1_agree')} | "
                f"NIAH_1={ni.get('single_overall')} NIAH_4={ni.get('multikey_4_overall')} | "
                f"B1={sp.get('b1_per_user_tok_s')} B16={sp.get('b16_agg_tok_s')} | {ev['eval_sec']}s",
                flush=True,
            )
        except Exception as e:
            print(f"  [{name}] ERROR: {type(e).__name__}: {e}", flush=True)
            results["experiments"][name] = {"note": note, "error": f"{type(e).__name__}: {e}", "stats": model_stats(m), "eval": {"tier1": {"nan": True}}}
        finally:
            del m
            gc.collect()
            torch.cuda.empty_cache()
        save_json(results, out_json)
        write_markdown_report(results, out_md)

    # 0. Baseline
    run_exp("00_baseline", lambda m: {"unmodified": True}, note="Unmodified LFM3-1.7B reference")

    # Exp A: SwiGLU width pruning ladder (H1)
    run_exp("A1_unif10_raw", lambda m: apply_swiglu_pruning(m, obs, 10, "unif_raw"), note="Uniform 10% Wanda, no bias")
    run_exp("A2_het10_flap", lambda m: apply_swiglu_pruning(m, obs, 10, "het_flap"), note="Het 10% FLAP + mean bias")
    run_exp("A3_het10_obs",  lambda m: apply_swiglu_pruning(m, obs, 10, "het_obs"),  note="Het 10% FLAP + Ridge OBS w2")
    run_exp("A4_het20_flap", lambda m: apply_swiglu_pruning(m, obs, 20, "het_flap"), note="Het 20% FLAP + mean bias")
    run_exp("A5_het20_obs",  lambda m: apply_swiglu_pruning(m, obs, 20, "het_obs"),  note="Het 20% FLAP + Ridge OBS w2")
    run_exp("A6_het30_obs",  lambda m: apply_swiglu_pruning(m, obs, 30, "het_obs"),  note="Het 30% FLAP + Ridge OBS w2")
    run_exp("A7_het40_obs",  lambda m: apply_swiglu_pruning(m, obs, 40, "het_obs"),  note="Het 40% FLAP + Ridge OBS w2", run_niah=False)

    # Exp B: Hybrid Operator & L18 Global Attention / Conv Depth Surgery
    run_exp("B1_drop_L18_full_attn", lambda m: apply_operator_bypass(m, [18]), note="TEST: Bypass L18 global attn (-16.7% KV)")
    run_exp("B2_drop_conv_L11_L15",  lambda m: apply_operator_bypass(m, [11, 15]), note="Bypass 2 lowest-KL conv ops")
    run_exp("B3_drop_conv_4x",       lambda m: apply_operator_bypass(m, [11, 15, 9, 21]), note="Bypass 4 lowest-KL conv ops")
    run_exp("B4_drop_full_L11",      lambda m: apply_full_block_removal(m, [11]), note="Physically remove full L11 conv block (23L)")
    # B5 negative control: L02 is index 0 of full_attention, so use zero-hook on post_operator_norm (safe for masks!)
    def _neg_l02(m):
        m.model.layers[2].post_operator_norm.register_forward_hook(lambda _mod, _i, out: torch.zeros_like(out))
        return {"hook_bypass": [2]}
    run_exp("B5_neg_drop_L02_full_attn", _neg_l02, run_speed=False, note="Negative control: bypass L02 early global attn")

    # Exp C: GPU Roofline Showdown — Whitened Low-Rank SVD vs Dense Width (H3)
    def _c1_svd(m):
        lts = list(m.config.layer_types)
        specs = []
        for i, lt in enumerate(lts):
            if lt == "full_attention":
                specs += [
                    (f"model.layers.{i}.self_attn.q_proj", 640),
                    (f"model.layers.{i}.self_attn.k_proj", 256),
                    (f"model.layers.{i}.self_attn.o_proj", 640),
                ]
            elif lt == "conv":
                specs.append((f"model.layers.{i}.conv.out_proj", 640))
        # Note: keep tied embed_tokens/lm_head untouched (untying to SVD lm_head alone would ADD params!)
        return apply_whitened_svd(m, cal_ids[:64], specs, batch_size=args.batch_size)
    run_exp("C1_svd_high_headroom", _c1_svd, note="Whitened SVD on attn q/k/o & conv.out (keeps tied emb)")

    def _c2_svd_mlp20(m):
        specs = []
        for i in range(len(m.model.layers)):
            specs += [
                (f"model.layers.{i}.feed_forward.w1", 1280),
                (f"model.layers.{i}.feed_forward.w2", 1280),
                (f"model.layers.{i}.feed_forward.w3", 1280),
            ]
        return apply_whitened_svd(m, cal_ids[:64], specs, batch_size=args.batch_size)
    run_exp("C2_svd_mlp20", _c2_svd_mlp20, run_niah=False, note="H3 Roofline: SVD MLP r=1280 (~21% MLP cut) vs A5_het20_obs")

    # Exp D: 50%-NoPE Joint Latent KV Compression (H2 & 1T Concurrency)
    kv_54 = {2: 256, 6: 256, 10: 256, 14: 256, 18: 64, 22: 192}   # 1280+1536=2816 vs 6144 -> -54.2% KV
    kv_63 = {2: 192, 6: 192, 10: 192, 14: 192, 18: 32, 22: 128}   # 928+1536=2464 -> -59.9% KV
    run_exp("D1_latent_kv_54pct", lambda m: apply_nope_kv_latent(m, kv_bases, kv_54), run_speed=False, note="50%-NoPE latent KV (-54.2% global KV)")
    run_exp("D2_latent_kv_60pct", lambda m: apply_nope_kv_latent(m, kv_bases, kv_63), run_speed=False, note="50%-NoPE latent KV (-59.9% global KV)")

    # Exp E: Smart Combined Champions (auto-selected from Exp B outcome!)
    b1 = results["experiments"].get("B1_drop_L18_full_attn", {})
    b1_safe = (
        not b1.get("eval", {}).get("tier1", {}).get("nan", True)
        and b1["eval"]["tier1"].get("mean_kl", 99) <= 0.05
        and b1["eval"].get("niah", {}).get("single_overall", 0) >= 0.80
    )
    b2 = results["experiments"].get("B2_drop_conv_L11_L15", {})
    b2_safe = (
        not b2.get("eval", {}).get("tier1", {}).get("nan", True)
        and b2["eval"]["tier1"].get("mean_kl", 99) <= 0.12
    )
    print(f"\n[combo-logic] b1_safe(L18)={b1_safe} | b2_safe(L11,L15)={b2_safe}", flush=True)

    def _e1(m):
        info = {"mlp": apply_swiglu_pruning(m, obs, 20, "het_obs")}
        if b1_safe:
            info["op"] = apply_operator_bypass(m, [18])
        elif b2_safe:
            info["op"] = apply_operator_bypass(m, [11, 15])
        info["kv"] = apply_nope_kv_latent(m, kv_bases, kv_54)
        return info
    run_exp("E1_combo_conservative", _e1, note="A5_het20_obs + safe Exp B + D1_latent_kv_54pct")

    def _e2(m):
        ops = ([18] if b1_safe else []) + ([11, 15] if b2_safe else [])
        info = {"mlp": apply_swiglu_pruning(m, obs, 30, "het_obs")}
        if ops:
            info["op"] = apply_operator_bypass(m, ops)
        info["kv"] = apply_nope_kv_latent(m, kv_bases, kv_54)
        return info
    run_exp("E2_combo_aggressive", _e2, note="A6_het30_obs + safe Exp B ops + D1_latent_kv_54pct")

    results["elapsed_sec"] = round(time.time() - t_all, 1)
    save_json(results, out_json)
    write_markdown_report(results, out_md)
    print(f"\n[07] ALL PHASE 2 ABLATIONS COMPLETE in {results['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
