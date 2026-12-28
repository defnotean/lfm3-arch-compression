import argparse
import gc
import importlib.util
import math
import os
import re
import time
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import DEFAULT_MODEL, build_or_load_corpus, load_json, save_json, set_seed
from eval_fast_gate import eval_niah_fast, eval_tier1_kl, precompute_teacher_targets


def _load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_bf16(model_path: str):
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        device_map="cuda",
        use_kernels=False,
    )
    m.eval()
    return m, tok


def _free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _unique_params(model):
    seen = set()
    for name, p in model.named_parameters():
        ptr = p.data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            yield name, p


def eval_greedy_full(model, tokenizer, refs_path: str, max_new_tokens: int = 64) -> Dict[str, Any]:
    data = load_json(refs_path)
    records = data["records"]
    exact = 0
    fdts: List[int] = []
    jaccards: List[float] = []
    corrupted = 0
    by_dom: Dict[str, Dict[str, List[float]]] = {}
    t0 = time.time()

    for i, r in enumerate(records):
        inp = tokenizer(r["formatted_prompt"], add_special_tokens=False, return_tensors="pt").to("cuda")
        ref_ids = r["gen_ids"][:max_new_tokens]
        ref_text = r.get("gen_text", "")
        with torch.no_grad():
            out = model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen_ids = out[0][inp["input_ids"].shape[1] :].cpu().tolist()[:max_new_tokens]
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)

        m = min(len(ref_ids), len(gen_ids))
        is_exact = (ref_ids == gen_ids)
        if is_exact:
            exact += 1
            fdt = m
            jac = 1.0
        else:
            fdt = m
            for idx in range(m):
                if ref_ids[idx] != gen_ids[idx]:
                    fdt = idx
                    break
            s_ref, s_gen = set(ref_ids), set(gen_ids)
            jac = len(s_ref & s_gen) / max(len(s_ref | s_gen), 1)

        fdts.append(fdt)
        jaccards.append(jac)

        # Corruption detector: hash floods or extreme single-char/token repetition absent from reference
        has_hash_flood = ("#####" in gen_text) and ("#####" not in ref_text)
        has_rep_loop = bool(re.search(r"(.{4,20})\1{5,}", gen_text)) and not bool(re.search(r"(.{4,20})\1{5,}", ref_text))
        if has_hash_flood or has_rep_loop:
            corrupted += 1

        d = r.get("domain", "unknown")
        bucket = by_dom.setdefault(d, {"exact": [], "fdt": [], "jac": []})
        bucket["exact"].append(1.0 if is_exact else 0.0)
        bucket["fdt"].append(float(fdt))
        bucket["jac"].append(float(jac))

        if (i + 1) % 25 == 0:
            print(f"    [greedy-100] {i + 1}/{len(records)} ({time.time() - t0:.1f}s)", flush=True)

    dom_summary = {
        d: {
            "n": len(v["exact"]),
            "exact_match": round(float(np.mean(v["exact"])), 4),
            "mean_fdt": round(float(np.mean(v["fdt"])), 2),
            "avg_token_jaccard": round(float(np.mean(v["jac"])), 4),
        }
        for d, v in by_dom.items()
    }
    return {
        "n_prompts": len(records),
        "max_new_tokens": max_new_tokens,
        "exact_match": round(exact / max(len(records), 1), 4),
        "mean_fdt": round(float(np.mean(fdts)), 2),
        "median_fdt": round(float(np.median(fdts)), 2),
        "avg_token_jaccard": round(float(np.mean(jaccards)), 4),
        "corrupted_count": corrupted,
        "by_domain": dom_summary,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def compute_dfloat11_stats(model, baseline_bf16_mb: float = 3297.42) -> Dict[str, Any]:
    exp_counts_all = np.zeros(256, dtype=np.int64)
    exp_counts_lin = np.zeros(256, dtype=np.int64)
    total_params = 0
    bf16_params = 0
    lin_bf16_params = 0
    other_bytes = 0
    raw_bytes = 0

    for name, p in _unique_params(model):
        n = int(p.numel())
        total_params += n
        eb = int(p.element_size())
        raw_bytes += n * eb
        if p.dtype == torch.bfloat16:
            bf16_params += n
            raw_u16 = p.detach().cpu().view(torch.uint16).numpy().reshape(-1)
            exps = (raw_u16 >> 7) & 0xFF
            bc = np.bincount(exps, minlength=256)
            exp_counts_all += bc
            if p.ndim >= 2 and "embed_tokens" not in name and "lm_head" not in name:
                lin_bf16_params += n
                exp_counts_lin += bc
        else:
            other_bytes += n * eb

    def _entropy_bits(counts: np.ndarray) -> float:
        s = counts.sum()
        if s <= 0:
            return 8.0
        probs = counts[counts > 0].astype(np.float64) / float(s)
        return float(-(probs * np.log2(probs)).sum())

    h_all = _entropy_bits(exp_counts_all)
    h_lin = _entropy_bits(exp_counts_lin)
    bpw_all = 8.0 + h_all
    bpw_lin = 8.0 + h_lin
    df11_total_mb = (bf16_params * bpw_all / 8.0 + other_bytes) / (1024**2)
    raw_mb = raw_bytes / (1024**2)
    return {
        "total_unique_params": total_params,
        "bf16_params": bf16_params,
        "linear_bf16_params": lin_bf16_params,
        "raw_bf16_mb": round(raw_mb, 2),
        "exp_entropy_bits_all": round(h_all, 4),
        "dfloat11_bpw_all": round(bpw_all, 4),
        "exp_entropy_bits_linear": round(h_lin, 4),
        "dfloat11_bpw_linear": round(bpw_lin, 4),
        "dfloat11_total_mb": round(df11_total_mb, 2),
        "dfloat11_reduction_vs_own_bf16_pct": round(100.0 * (1.0 - df11_total_mb / max(raw_mb, 1e-9)), 2),
        "dfloat11_reduction_vs_baseline_bf16_pct": round(100.0 * (1.0 - df11_total_mb / baseline_bf16_mb), 2),
        "compression_ratio_vs_baseline_bf16": round(baseline_bf16_mb / max(df11_total_mb, 1e-9), 3),
    }


@torch.no_grad()
def quantize_linear_w4_inplace(model, group_size: int = 128, baseline_bf16_mb: float = 3297.42) -> Dict[str, Any]:
    quantized_elems = 0
    total_groups = 0
    quantized_ptrs = set()

    for _name, mod in model.model.layers.named_modules():
        if isinstance(mod, nn.Linear):
            w = mod.weight.data
            if w.data_ptr() in quantized_ptrs:
                continue
            quantized_ptrs.add(w.data_ptr())
            out_f, in_f = w.shape
            wf = w.float()
            pad = (group_size - (in_f % group_size)) % group_size
            if pad > 0:
                wf_pad = torch.nn.functional.pad(wf, (0, pad))
            else:
                wf_pad = wf
            g = wf_pad.view(out_f, -1, group_size)
            max_abs = g.abs().amax(dim=-1, keepdim=True)
            scale = (max_abs / 7.0).clamp(min=1e-8)
            q = torch.clamp(torch.round(g / scale), -7.0, 7.0)
            deq = (q * scale).view(out_f, -1)[:, :in_f]
            mod.weight.data.copy_(deq.to(w.dtype))

            quantized_elems += int(out_f * in_f)
            total_groups += int(out_f * (wf_pad.shape[1] // group_size))

    unquantized_bytes = 0
    embed_params = 0
    total_params = 0
    for name, p in _unique_params(model):
        total_params += int(p.numel())
        if p.data_ptr() not in quantized_ptrs:
            unquantized_bytes += int(p.numel() * p.element_size())
            if "embed_tokens" in name or "lm_head" in name:
                embed_params += int(p.numel())

    # 4-bit weights + 16-bit scale per group + unquantized params (BF16)
    packed_w4_bytes = quantized_elems * 0.5 + total_groups * 2.0 + unquantized_bytes
    packed_w4_mb = packed_w4_bytes / (1024**2)

    # Also estimate deployed serving size with Q8 (8.125 bpw: 8b + 16b/128 scale) tied embeddings
    embed_savings_bytes = embed_params * (2.0 - 8.125 / 8.0)
    packed_w4_q8emb_mb = (packed_w4_bytes - embed_savings_bytes) / (1024**2)
    eff_bpw = (packed_w4_bytes * 8.0) / max(total_params, 1)
    eff_bpw_q8emb = ((packed_w4_bytes - embed_savings_bytes) * 8.0) / max(total_params, 1)

    return {
        "group_size": group_size,
        "quantized_params": quantized_elems,
        "total_unique_params": total_params,
        "total_groups": total_groups,
        "packed_w4_mb": round(packed_w4_mb, 2),
        "eff_bpw_bf16_emb": round(eff_bpw, 3),
        "ratio_vs_baseline_bf16": round(baseline_bf16_mb / max(packed_w4_mb, 1e-9), 3),
        "reduction_vs_baseline_pct": round(100.0 * (1.0 - packed_w4_mb / baseline_bf16_mb), 2),
        "packed_w4_q8emb_mb": round(packed_w4_q8emb_mb, 2),
        "eff_bpw_q8_emb": round(eff_bpw_q8emb, 3),
        "ratio_w4_q8emb_vs_baseline_bf16": round(baseline_bf16_mb / max(packed_w4_q8emb_mb, 1e-9), 3),
    }


def _summarize_1k_8k(niah_res: Dict[str, Any]) -> Dict[str, Any]:
    keys = ["1024", "2048", "4096", "8192"]
    s_vals = [niah_res["single"][k]["acc"] for k in keys if k in niah_res["single"]]
    m_vals = [niah_res["multikey_4"][k]["acc"] for k in keys if k in niah_res["multikey_4"]]
    out = dict(niah_res)
    out["single_overall_1k_8k"] = round(float(np.mean(s_vals)), 4) if s_vals else None
    out["multikey_4_overall_1k_8k"] = round(float(np.mean(m_vals)), 4) if m_vals else None
    return out


def _write_markdown_summary(results: Dict[str, Any], out_path: str):
    lines = [
        "# Phase 4 Final Verification & Multiplicative Stacking Summary",
        "",
        f"- **GPU:** `{results.get('gpu_name')}` (`{results.get('vram_gb')} GB` VRAM)",
        "",
        "## 1. Capability Evaluation (`lm-eval`, identical seeds/limits to Stage A)",
        "",
        "| Model | `arc_easy` | `arc_challenge` (norm) | `piqa` (norm) | `winogrande` | `hellaswag` (norm, 500) | `gsm8k` (flex, 80) | `gsm8k` (strict, 80) | `ifeval` (inst_strict, 80) | `ifeval` (prompt_strict, 80) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag, lm in results.get("lm_eval", {}).items():
        mc = lm.get("mc_suite", {}).get("results", {})
        hs = lm.get("hellaswag", {}).get("results", {})
        gi = lm.get("gsm8k_ifeval", {}).get("results", {})
        def fmt(v):
            return f"{100*v:.2f}%" if isinstance(v, (int, float)) else "-"
        lines.append(
            f"| `{tag}` | {fmt(mc.get('arc_easy',{}).get('acc,none'))} | "
            f"{fmt(mc.get('arc_challenge',{}).get('acc_norm,none'))} | "
            f"{fmt(mc.get('piqa',{}).get('acc_norm,none'))} | "
            f"{fmt(mc.get('winogrande',{}).get('acc,none'))} | "
            f"{fmt(hs.get('hellaswag',{}).get('acc_norm,none'))} | "
            f"{fmt(gi.get('gsm8k',{}).get('exact_match,flexible-extract'))} | "
            f"{fmt(gi.get('gsm8k',{}).get('exact_match,strict-match'))} | "
            f"{fmt(gi.get('ifeval',{}).get('inst_level_strict_acc,none'))} | "
            f"{fmt(gi.get('ifeval',{}).get('prompt_level_strict_acc,none'))} |"
        )
    lines.append("")
    lines.append("## 2. NIAH & 100-Prompt Greedy Fidelity")
    lines.append("")
    lines.append("| Model | NIAH Single (1K-8K) | NIAH 4-Key (1K-8K) | NIAH Single (16K) | NIAH 4-Key (16K) | Greedy Exact | Mean FDT/64 | Corrupted |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for tag, ng in results.get("niah_and_greedy", {}).items():
        ni = ng.get("niah", {})
        gr = ng.get("greedy_100", {})
        def fp(v):
            return f"{100*v:.1f}%" if isinstance(v, (int, float)) else "-"
        lines.append(
            f"| `{tag}` | {fp(ni.get('single_overall_1k_8k'))} | {fp(ni.get('multikey_4_overall_1k_8k'))} | "
            f"{fp(ni.get('single',{}).get('16384',{}).get('acc'))} | {fp(ni.get('multikey_4',{}).get('16384',{}).get('acc'))} | "
            f"{fp(gr.get('exact_match'))} | {gr.get('mean_fdt','-')} | {gr.get('corrupted_count','-')} |"
        )
    lines.append("")
    lines.append("## 3. Multiplicative Stacking (`DFloat11` + `W4A16`)")
    lines.append("")
    lines.append("| Model | Format | Size (MB) | Ratio vs Base BF16 | Mean KL | hcTop1 | Fast NIAH Single (2K/8K) | Fast NIAH 4-Key (2K/8K) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for tag, st in results.get("multiplicative_stacking", {}).items():
        df11 = st.get("dfloat11", {})
        lines.append(
            f"| `{tag}` | BF16 (exact) | {df11.get('raw_bf16_mb','-')} | {3297.42/max(df11.get('raw_bf16_mb',3297.42),1e-9):.2f}x | "
            f"{st.get('bf16_tier1',{}).get('mean_kl','-')} | {st.get('bf16_tier1',{}).get('hiconf_top1_agree','-')} | "
            f"{st.get('bf16_niah_fast',{}).get('single_2048','-')}/{st.get('bf16_niah_fast',{}).get('single_8192','-')} | "
            f"{st.get('bf16_niah_fast',{}).get('multikey_4_2048','-')}/{st.get('bf16_niah_fast',{}).get('multikey_4_8192','-')} |"
        )
        lines.append(
            f"| `{tag}` | DFloat11 (lossless) | {df11.get('dfloat11_total_mb','-')} | {df11.get('compression_ratio_vs_baseline_bf16','-')}x | "
            f"bit-exact | bit-exact | bit-exact | bit-exact |"
        )
        for qk in ("w4_g128", "w4_g32"):
            if qk in st:
                qd = st[qk]
                qi = qd["quant"]
                lines.append(
                    f"| `{tag}` | `{qk}` (BF16 emb) | {qi['packed_w4_mb']} | {qi['ratio_vs_baseline_bf16']}x | "
                    f"{qd['tier1']['mean_kl']:.4f} | {100*qd['tier1']['hiconf_top1_agree']:.2f}% | "
                    f"{100*qd['niah_fast']['single_2048']:.0f}%/{100*qd['niah_fast']['single_8192']:.0f}% | "
                    f"{100*qd['niah_fast']['multikey_4_2048']:.0f}%/{100*qd['niah_fast']['multikey_4_8192']:.0f}% |"
                )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(SRC_DIR)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default=DEFAULT_MODEL)
    parser.add_argument("--champion", default=os.path.join(PROJ_DIR, "models", "lfm3-1.37b-champion"))
    parser.add_argument("--conservative", default=os.path.join(PROJ_DIR, "models", "lfm3-1.49b-conservative"))
    parser.add_argument("--refs", default=os.path.join(PROJ_DIR, "results", "phase1_fixed", "baseline_greedy_refs.json"))
    parser.add_argument("--out-dir", default=os.path.join(PROJ_DIR, "results", "phase4"))
    parser.add_argument("--corpus-cache", default=os.path.join(PROJ_DIR, "cache", "corpus_cache.pt"))
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    res_path = os.path.join(args.out_dir, "09_phase4_results.json")
    t_all = time.time()
    set_seed(42)

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"[phase4] GPU={gpu_name} ({vram_gb:.1f} GB VRAM)", flush=True)

    b04 = _load_module("b04", os.path.join(SRC_DIR, "04_baseline_capabilities.py"))
    b05 = _load_module("b05", os.path.join(SRC_DIR, "05_baseline_speed_concurrency.py"))

    results: Dict[str, Any] = {
        "gpu_name": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "models": {
            "baseline": args.baseline,
            "conservative_20": args.conservative,
            "champion_30": args.champion,
        },
        "lm_eval": {},
        "niah_and_greedy": {},
        "speed_pareto": {},
        "multiplicative_stacking": {},
    }

    # ---------------- PART A: FULL PAIRED LM-EVAL ----------------
    print("\n================ PART A: PAIRED LM-EVAL SUITE ================", flush=True)
    _free_gpu()
    for tag, mpath in [("champion_30", args.champion), ("conservative_20", args.conservative)]:
        print(f"\n[phase4:A] Running lm-eval for {tag} ({mpath})...", flush=True)
        sub_out = os.path.join(args.out_dir, "lm_eval", tag)
        rel_mpath = os.path.relpath(mpath, PROJ_DIR).replace("\\", "/") if os.path.exists(mpath) else mpath
        results["lm_eval"][tag] = b04.run_lm_eval_subprocess(rel_mpath, sub_out, cwd=PROJ_DIR)
        save_json(results, res_path)
        _free_gpu()

    # ---------------- PART B: FULL NIAH + 100-PROMPT GREEDY ----------------
    print("\n================ PART B: FULL NIAH + 100-PROMPT GREEDY ================", flush=True)
    niah_lengths = [1024, 2048, 4096, 8192, 16384] if vram_gb >= 22.0 else [1024, 2048, 4096, 8192]
    niah_depths = [0.1, 0.3, 0.5, 0.7, 0.9]
    for tag, mpath in [("champion_30", args.champion), ("conservative_20", args.conservative)]:
        print(f"\n[phase4:B] Evaluating NIAH ({niah_lengths}) & 100-prompt greedy for {tag}...", flush=True)
        m, tok = _load_bf16(mpath)
        ni_raw = b04.run_niah_suite(m, tok, lengths=niah_lengths, depths=niah_depths, trials=2)
        ni = _summarize_1k_8k(ni_raw)
        gr = eval_greedy_full(m, tok, args.refs, max_new_tokens=64) if os.path.exists(args.refs) else {}
        results["niah_and_greedy"][tag] = {"niah": ni, "greedy_100": gr}
        del m, tok
        _free_gpu()
        save_json(results, res_path)

    # ---------------- PART C: HEAD-TO-HEAD SPEED / VRAM / CONCURRENCY PARETO ----------------
    print("\n================ PART C: SPEED / VRAM / CONCURRENCY PARETO ================", flush=True)
    lengths = [512, 2048, 8192]
    batches = [1, 4, 8, 16, 32, 64, 128]
    for tag, mpath in [
        ("baseline", args.baseline),
        ("conservative_20", args.conservative),
        ("champion_30", args.champion),
    ]:
        print(f"\n[phase4:C] Benchmarking {tag} ({mpath}) on {gpu_name}...", flush=True)
        if hasattr(torch, "_dynamo"):
            torch._dynamo.reset()
        m, _tok = _load_bf16(mpath)
        w_mb = torch.cuda.memory_allocated() / (1024**2)
        eager_cells = []
        b_max_by_L = {}
        for L in lengths:
            b_max = 0
            for B in batches:
                cell = b05.measure_cell(m, B=B, L=L, T_gen=64, warmup=1, iters=3)
                eager_cells.append(cell)
                if cell["oom"]:
                    print(f"  [eager:{tag}] L={L:4d} B={B:3d} -> OOM", flush=True)
                    break
                b_max = B
                print(
                    f"  [eager:{tag}] L={L:4d} B={B:3d} | TTFT={cell['ttft_ms']:7.1f}ms | "
                    f"TPOT={cell['median_tpot_ms']:6.2f}ms | agg={cell['agg_decode_tok_s']:7.1f} tok/s | "
                    f"peakVRAM={cell['peak_alloc_mb']:7.1f}MB",
                    flush=True,
                )
            b_max_by_L[str(L)] = b_max
        comp = b05.test_torch_compile_decode(m, B_list=[1, 8, 32], L=512, T_gen=32)
        results["speed_pareto"][tag] = {
            "gpu_name": gpu_name,
            "weights_vram_mb": round(w_mb, 1),
            "b_max_by_L": b_max_by_L,
            "eager_sdpa": eager_cells,
            "torch_compile_decode": comp,
        }
        del m
        _free_gpu()
        save_json(results, res_path)

    # ---------------- PART D: MULTIPLICATIVE STACKING (DFloat11 + W4A16) ----------------
    print("\n================ PART D: MULTIPLICATIVE STACKING (DFloat11 + W4A16) ================", flush=True)
    m_base, tok_base = _load_bf16(args.baseline)
    corpus = build_or_load_corpus(tok_base, cache_path=args.corpus_cache, cal_seqs=128, eval_seqs=48)
    eval_ids = corpus["probe_eval"][:16]
    tcache_eval = precompute_teacher_targets(m_base, eval_ids, batch_size=4 if vram_gb >= 22.0 else 2, topk=128)
    base_df11 = compute_dfloat11_stats(m_base)
    base_bf16_mb = float(base_df11["raw_bf16_mb"])
    print(f"  [DF11:baseline] exp_H={base_df11['exp_entropy_bits_all']:.4f} bits -> {base_df11['dfloat11_bpw_all']:.4f} bpw | {base_df11['dfloat11_total_mb']:.1f} MB ({base_df11['compression_ratio_vs_baseline_bf16']:.3f}x)", flush=True)
    base_niah_fast = eval_niah_fast(m_base, tok_base)
    del m_base, tok_base
    _free_gpu()

    stack_specs = [
        ("baseline", args.baseline, [128, 32], True),
        ("conservative_20", args.conservative, [128], False),
        ("champion_30", args.champion, [128, 32], True),
    ]
    for tag, mpath, groups, do_bf16_niah in stack_specs:
        print(f"\n[phase4:D] Stacking validation for {tag}...", flush=True)
        entry: Dict[str, Any] = {}
        m, tok = _load_bf16(mpath)
        if tag == "baseline":
            entry["dfloat11"] = base_df11
            entry["bf16_tier1"] = {"nan": False, "mean_kl": 0.0, "p99_kl": 0.0, "hiconf_top1_agree": 1.0, "top1_agree": 1.0}
            entry["bf16_niah_fast"] = base_niah_fast
        else:
            df11 = compute_dfloat11_stats(m, baseline_bf16_mb=base_bf16_mb)
            entry["dfloat11"] = df11
            entry["bf16_tier1"] = eval_tier1_kl(m, tcache_eval)
            print(
                f"  [DF11:{tag}] exp_H={df11['exp_entropy_bits_all']:.4f} bits -> {df11['dfloat11_bpw_all']:.4f} bpw | "
                f"{df11['dfloat11_total_mb']:.1f} MB ({df11['compression_ratio_vs_baseline_bf16']:.3f}x vs base BF16) | "
                f"BF16 KL={entry['bf16_tier1']['mean_kl']:.4f}",
                flush=True,
            )
            if do_bf16_niah:
                entry["bf16_niah_fast"] = eval_niah_fast(m, tok)
        del m, tok
        _free_gpu()

        for g in groups:
            print(f"  [W4_g{g}:{tag}] Quantizing linear layers in-place (group_size={g})...", flush=True)
            mq, tokq = _load_bf16(mpath)
            q_stats = quantize_linear_w4_inplace(mq, group_size=g, baseline_bf16_mb=base_bf16_mb)
            t1_q = eval_tier1_kl(mq, tcache_eval)
            ni_q = eval_niah_fast(mq, tokq)
            entry[f"w4_g{g}"] = {"quant": q_stats, "tier1": t1_q, "niah_fast": ni_q}
            print(
                f"  [W4_g{g}:{tag}] {q_stats['packed_w4_mb']:.1f} MB ({q_stats['ratio_vs_baseline_bf16']:.3f}x) | "
                f"KL={t1_q['mean_kl']:.4f} hcTop1={100*t1_q['hiconf_top1_agree']:.2f}% | "
                f"NIAH s={100*ni_q['single_2048']:.0f}%/{100*ni_q['single_8192']:.0f}% "
                f"4k={100*ni_q['multikey_4_2048']:.0f}%/{100*ni_q['multikey_4_8192']:.0f}%",
                flush=True,
            )
            del mq, tokq
            _free_gpu()

        results["multiplicative_stacking"][tag] = entry
        save_json(results, res_path)

    results["elapsed_sec"] = round(time.time() - t_all, 1)
    save_json(results, res_path)
    md_path = os.path.join(args.out_dir, "phase4_summary.md")
    _write_markdown_summary(results, md_path)
    print(f"\n[phase4] ALL DONE in {results['elapsed_sec']}s -> {res_path}", flush=True)


if __name__ == "__main__":
    main()
