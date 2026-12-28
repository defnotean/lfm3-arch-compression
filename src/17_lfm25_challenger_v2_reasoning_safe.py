"""Challenger-v2 Reasoning-Safe Ablation on LiquidAI/LFM2.5-8B-A1B (Equal <=2.3324 GiB Budget).

Diagnoses and fixes the gsm8k_flexible CoT collapse observed in Challenger-v1 (28.33% -> 1.67%):
  - Stage 1 (v2-preheal, 0 healing steps): REAP-25% (528 experts) + Hadamard+2D-VQ/LDLQ (avg_vq=2.208)
    + AW-CALDERA r=8 + Q8 spine/embeddings. Tests whether REAP-25% itself pruned math experts.
    Decision Gate: stops cleanly before healing if gsm8k_flexible < 15.0%.
  - Stage 2 (v2-purekl, exact 1.0 epoch = 64 steps, ce_weight = 0.0): Pure teacher-KL healing on
    lfm25_generic_heal_1024.pt (1,024 pure-generic seqs, zero gsm8k/passkeys/WT2).
    Freezes ALL RMSNorms (operator_norm, ffn_norm, embedding_norm) + Q8 spine/embeddings.
    Group A (lr=1.5e-4, wd=0): HVQ codebook, scales, caldera_L, caldera_R (FP32 master weights).
    Group B (lr=3.0e-5, wd=0): MoE router gate.weight (5x lower LR to prevent routing drift).
"""
import argparse
import gc
import importlib.util
import json
import math
import os
import sys
import time
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(SRC_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from common import save_json, set_seed
from hadamard_trellis import PackedHadamardVQExperts
from moe_caldera import PackedQ8Embedding, PackedQ8LMHead
from moe_utils import MOE_MODEL_ID, apply_reap_pruning, load_lfm25_hybrid, materialize_all_on_cuda

# Reuse exact helpers from src/16_lfm25_beat_exl3_showdown.py (zero duplication)
_spec16 = importlib.util.spec_from_file_location("s16", os.path.join(SRC_DIR, "16_lfm25_beat_exl3_showdown.py"))
s16 = importlib.util.module_from_spec(_spec16)
_spec16.loader.exec_module(s16)

BASELINE_BF16_GB = s16.BASELINE_BF16_GB
EXPERT_TARGET_BYTES = s16.EXPERT_TARGET_BYTES


def _free() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _run_gsm8k_only(model, tok, tag: str, gsm_bs: int = 30) -> Tuple[Dict[str, Any], Dict[str, Dict[Any, int]]]:
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    s16._patch_chat_template_nothink()
    orig_tie = None
    if isinstance(model.model.embed_tokens, PackedQ8Embedding):
        orig_tie = model.tie_weights
        model.tie_weights = lambda *a, **k: None  # type: ignore[method-assign]
    t0 = time.time()
    try:
        lm_gs = HFLM(pretrained=model, tokenizer=tok, batch_size=gsm_bs, max_length=2048)
        out_gs = lm_eval.simple_evaluate(
            model=lm_gs,
            tasks=["gsm8k"],
            limit=60,
            num_fewshot=0,
            apply_chat_template=True,
            batch_size=gsm_bs,
            gen_kwargs={"max_gen_toks": 256},
            random_seed=42,
            numpy_random_seed=42,
            torch_random_seed=42,
            log_samples=True,
        )
    finally:
        if orig_tie is not None:
            model.tie_weights = orig_tie  # type: ignore[method-assign]

    summary: Dict[str, Any] = {"elapsed_sec": round(time.time() - t0, 1)}
    outcomes: Dict[str, Dict[Any, int]] = {}
    samples = out_gs.get("samples", {}).get("gsm8k", [])
    gs, gf = {}, {}
    for r in samples:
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
    print(f"  [gsm8k:{tag}] SUMMARY: {summary}", flush=True)
    return summary, outcomes


def _write_md(res: Dict[str, Any], s16_data: Dict[str, Any], path: str) -> None:
    bf = s16_data["bf16_baseline"]
    ct = s16_data["control"]
    v1 = s16_data["challenger"]
    vp = res.get("v2_preheal", {})
    v2 = res.get("v2_purekl", {})
    lines = [
        "# Challenger-v2 Reasoning-Safe Ablation (`LiquidAI/LFM2.5-8B-A1B`, Equal <=2.3324 GiB Budget)",
        "",
        "> **Zero-Leakage & Causal Isolation:** Pure-generic text only (`60% FineWeb-Edu`, `25%` Python code, `15% UltraChat SFT`; zero `WikiText-2`, zero `gsm8k`, zero passkeys). All checkpoints strictly reloaded from disk and evaluated identically on BOS-prepended `WikiText-2` raw test (`143 × 2048` chunks, exact `128,000`-logit FP32 KLD) and seeded `lm-eval` (`0-shot GSM8K, N=60, max_gen_toks=256`).",
        "",
        "## 1. 4-Way Equal-GB Causal Comparison",
        "",
        "| Model | Disk (GiB) | Healing | Test PPL (Ret %) | Exact KLD | hcTop1 | `gsm8k_flex` | `arc_easy` | `piqa` | `hellaswag` | NIAH 1K/4K | Unseen Log |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| BF16 Baseline | `15.773` | - | `{bf['wt2_ppl']:.2f} (100.0%)` | `0.0000` | `100.00%` | `{100*bf['lmeval']['gsm8k_flexible']:.2f}%` | `{100*bf['lmeval']['arc_easy']:.2f}%` | `{100*bf['lmeval']['piqa_norm']:.2f}%` | `{100*bf['lmeval']['hellaswag_norm']:.2f}%` | `83.3%/0.0%` | `5/6` |",
        f"| Control (`EXL3`-style, 32/32e) | `{ct['export']['safetensors_gib']:.3f}` | `0 steps` | `{ct['wt2_test']['base']['ppl']:.2f} ({ct['wt2_test']['base']['ppl_retention_pct']:.1f}%)` | `{ct['wt2_test']['base']['mean_kl']:.4f}` | `{100*ct['wt2_test']['base']['hiconf_top1_agree']:.2f}%` | **`{100*ct['lmeval']['gsm8k_flexible']:.2f}%`** | `{100*ct['lmeval']['arc_easy']:.2f}%` | `{100*ct['lmeval']['piqa_norm']:.2f}%` | `{100*ct['lmeval']['hellaswag_norm']:.2f}%` | `33.3%/0.0%` | `0/6` |",
        f"| Challenger-v1 (`REAP-25%`, KL+CE) | `{v1['export']['safetensors_gib']:.3f}` | `250 st (3.91 ep)` | `{v1['wt2_test']['base']['ppl']:.2f} ({v1['wt2_test']['base']['ppl_retention_pct']:.1f}%)` | `{v1['wt2_test']['base']['mean_kl']:.4f}` | `{100*v1['wt2_test']['base']['hiconf_top1_agree']:.2f}%` | `{100*v1['lmeval']['gsm8k_flexible']:.2f}%` | `{100*v1['lmeval']['arc_easy']:.2f}%` | `{100*v1['lmeval']['piqa_norm']:.2f}%` | `{100*v1['lmeval']['hellaswag_norm']:.2f}%` | `33.3%/0.0%` | `0/6` |",
    ]
    if vp:
        wp = vp["wt2_test"]["base"]
        lp = vp["live_suite"]
        lines.append(
            f"| **v2-preheal (`REAP-25%`, 0 heal)** | `{vp['export']['safetensors_gib']:.3f}` | `0 steps` | "
            f"`{wp['ppl']:.2f} ({wp['ppl_retention_pct']:.1f}%)` | `{wp['mean_kl']:.4f}` | `{100*wp['hiconf_top1_agree']:.2f}%` | "
            f"**`{100*vp['gsm8k'].get('gsm8k_flexible', 0.0):.2f}%`** | - | - | - | "
            f"`{100*lp['niah_2k']['single_2048']:.1f}%/{100*lp['niah_2k']['multikey_4_2048']:.1f}%` | `{lp['unseen_incident_log_2k']['hits']}/6` |"
        )
    if v2:
        w2 = v2["wt2_test"]["base"]
        l2 = v2["live_suite"]
        m2 = v2["lmeval"]
        lines.append(
            f"| **v2-purekl (`REAP-25%`, Pure-KL)** | **`{v2['export']['safetensors_gib']:.3f}`** | `64 st (1.0 ep, ce=0)` | "
            f"**`{w2['ppl']:.2f} ({w2['ppl_retention_pct']:.1f}%)`** | **`{w2['mean_kl']:.4f}`** | **`{100*w2['hiconf_top1_agree']:.2f}%`** | "
            f"**`{100*m2['gsm8k_flexible']:.2f}%`** | **`{100*m2['arc_easy']:.2f}%`** | **`{100*m2['piqa_norm']:.2f}%`** | **`{100*m2['hellaswag_norm']:.2f}%`** | "
            f"`{100*l2['niah_2k']['single_2048']:.1f}%/{100*l2['niah_2k']['multikey_4_2048']:.1f}%` | `{l2['unseen_incident_log_2k']['hits']}/6` |"
        )

    if res.get("status"):
        lines += ["", f"**Run Status:** `{res['status']}`"]

    pm = res.get("paired_mcnemar", {})
    for lbl, key in [
        ("v2-purekl vs Control (EXL3-style)", "v2_vs_control"),
        ("v2-purekl vs Challenger-v1 (4-ep KL+CE)", "v2_vs_v1"),
        ("v2-purekl vs BF16 Baseline", "v2_vs_bf16"),
    ]:
        pd = pm.get(key)
        if not pd:
            continue
        lines += [
            "",
            f"## Paired McNemar: {lbl}",
            "",
            "| Task | N | Base | Comp | Delta (pp) | 95% CI | McNemar p |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for tk in ("arc_easy", "arc_challenge_norm", "piqa_norm", "winogrande", "hellaswag_norm", "mmlu", "gsm8k_strict", "gsm8k_flexible"):
            pt = pd.get(tk)
            if not pt:
                continue
            st = "*" if pt["mcnemar_p"] < 0.05 else ""
            lines.append(
                f"| `{tk}` | {pt['n']} | {100*pt['base_acc']:.2f}% | **{100*pt['comp_acc']:.2f}%** | "
                f"**{100*pt['delta']:+.2f}** | [{100*pt['ci95_lo']:+.2f}, {100*pt['ci95_hi']:+.2f}] | {pt['mcnemar_p']:.3g}{st} |"
            )

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[saved] {path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default=os.path.join(PROJ_DIR, "cache"))
    parser.add_argument("--out-dir", default=os.path.join(PROJ_DIR, "results", "phase5_moe"))
    parser.add_argument("--preheal-dir", default=os.path.join(PROJ_DIR, "models", "lfm25-beat-exl3-v2-preheal"))
    parser.add_argument("--purekl-dir", default=os.path.join(PROJ_DIR, "models", "lfm25-beat-exl3-v2-purekl"))
    parser.add_argument("--heal-steps", type=int, default=64)
    parser.add_argument("--force-heal", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(42)
    t_all = time.time()

    s16_p = os.path.join(args.out_dir, "16_beat_exl3_showdown.json")
    s16_data = json.load(open(s16_p, encoding="utf-8"))
    control_disk_bytes = int(s16_data["control"]["export"]["safetensors_bytes"])
    bf_ppl = float(s16_data["bf16_baseline"]["wt2_ppl"])

    bf_outcomes = s16._load_outcomes(os.path.join(args.cache_dir, "f2_lmeval_outcomes_bf16.json"))
    ctrl_outcomes = s16._load_outcomes(os.path.join(args.cache_dir, "showdown_outcomes_control.json"))
    v1_outcomes = s16._load_outcomes(os.path.join(args.cache_dir, "showdown_outcomes_challenger.json"))

    json_p = os.path.join(args.out_dir, "17_challenger_v2_reasoning_safe.json")
    md_p = os.path.join(args.out_dir, "17_challenger_v2_report.md")
    v2_oc_p = os.path.join(args.cache_dir, "showdown_outcomes_challenger_v2.json")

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
            "control_disk_bytes": control_disk_bytes,
            "status": "RUNNING",
            "paired_mcnemar": {},
        }

    # ---------------- STAGE 1: PACK & EVAL v2-preheal (0 HEALING STEPS) ----------------
    if "v2_preheal" not in res:
        print("\n================ STAGE 1: v2-preheal (REAP-25% + HVQ + CALDERA r=8, 0 HEALING STEPS) ================", flush=True)
        if not os.path.exists(os.path.join(args.preheal_dir, "model.safetensors")):
            m_p, tok_p = load_lfm25_hybrid(MOE_MODEL_ID, gpu_layers=0)
            reap_info = apply_reap_pruning(m_p, reap_stats, keep_k_experts=24)
            moe_layers = list(reap_stats["moe_layers"])
            reap_sum = np.asarray(reap_stats["reap_sum"], dtype=np.float64)
            keep_24 = {li: np.sort(np.argsort(reap_sum[ri])[::-1][:24]).tolist() for ri, li in enumerate(moe_layers)}
            materialize_all_on_cuda(m_p)

            chal_exp_budget = EXPERT_TARGET_BYTES - 15_000_000
            pk_p = s16.pack_model_experts_hvq(
                m_p, cal_ids, reap_stats, keep_24,
                expert_target_bytes=chal_exp_budget, caldera_r=8, param_dtype=torch.bfloat16,
            )
            spine_specs = s16._pack_q8_spine_only(m_p)
            q8_emb = PackedQ8Embedding.from_embedding(m_p.model.embed_tokens, group_size=128)
            m_p.model.embed_tokens = q8_emb
            m_p.lm_head = PackedQ8LMHead(q8_emb)
            _free()

            rec_p = {
                "base_model": MOE_MODEL_ID,
                "variant": "beat_exl3_challenger_v2_preheal",
                "zero_leakage_generic_corpus": True,
                "reap_info": reap_info,
                "expert_specs": pk_p["expert_specs"],
                "spine_linears": spine_specs,
                "q8_embeddings": True,
                "avg_vq_bits": pk_p["avg_vq_bits"],
            }
            exp_p = s16.save_hvq_lfm25(m_p, tok_p, args.preheal_dir, rec_p)
            print(f"[v2-preheal Saved] {exp_p['safetensors_gib']:.4f} GiB ({exp_p['safetensors_bytes']:,} B) vs Control {control_disk_bytes:,} B | diff={exp_p['safetensors_bytes'] - control_disk_bytes:+,} B", flush=True)
            assert exp_p["safetensors_bytes"] <= control_disk_bytes, f"BUDGET VIOLATION: {exp_p['safetensors_bytes']} > {control_disk_bytes}"
            del m_p, tok_p
            _free()
        else:
            print(f"[v2-preheal] Reusing existing {args.preheal_dir}", flush=True)
            st_p = os.path.join(args.preheal_dir, "model.safetensors")
            sz = os.path.getsize(st_p)
            assert sz <= control_disk_bytes, f"BUDGET VIOLATION: {sz} > {control_disk_bytes}"
            rec_existing = json.load(open(os.path.join(args.preheal_dir, "compression_recipe.json"), encoding="utf-8"))
            reap_info = rec_existing["reap_info"]
            pk_p = {"avg_vq_bits": rec_existing["avg_vq_bits"], "reused": True}
            exp_p = {"save_dir": args.preheal_dir, "safetensors_bytes": sz, "safetensors_gb": round(sz / 1e9, 4), "safetensors_gib": round(sz / (1024**3), 4)}

        mr_p, tokr_p, _ = s16.load_hvq_lfm25(args.preheal_dir, device="cuda")
        fresh_vram_p = round(torch.cuda.memory_allocated() / (1024**2), 1)
        print(f"[v2-preheal] Fresh-load VRAM = {fresh_vram_p:.1f} MB", flush=True)

        wt2_p = s16._eval_wt2_exact_suite(mr_p, chunks, bf_ppl, "v2_preheal", eval_teal_adatk=False, ref_gpu_layers=12)
        live_p = s16._run_live_suite(mr_p, tokr_p, "v2_preheal")
        gsm_p, _ = _run_gsm8k_only(mr_p, tokr_p, "v2_preheal", gsm_bs=30)

        res["v2_preheal"] = {
            "export": exp_p,
            "fresh_load_vram_mb": fresh_vram_p,
            "reap_info": reap_info,
            "pack": {k: v for k, v in pk_p.items() if k != "expert_specs"},
            "wt2_test": wt2_p,
            "live_suite": live_p,
            "gsm8k": gsm_p,
        }
        save_json(res, json_p)
        del mr_p, tokr_p
        _free()

    # Decision Gate
    pre_gsm_flex = float(res["v2_preheal"]["gsm8k"].get("gsm8k_flexible", 0.0))
    print(f"\n[GATE] v2-preheal gsm8k_flexible = {100*pre_gsm_flex:.2f}% (threshold = 15.00%)", flush=True)
    if pre_gsm_flex < 0.15 and not args.force_heal:
        res["status"] = "GATE_STOP_REAP25_PRUNED_MATH"
        res["total_elapsed_sec"] = round(time.time() - t_all, 1)
        save_json(res, json_p)
        _write_md(res, s16_data, md_p)
        print("[GATE STOP] v2-preheal gsm8k_flexible < 15%. Stopping cleanly without wasting healing compute!", flush=True)
        return

    # ---------------- STAGE 2: REASONING-SAFE PURE-KL HEALING (64 STEPS = 1.0 EPOCH, CE=0.0) ----------------
    if "v2_purekl" not in res:
        print("\n================ STAGE 2: v2-purekl (64 STEPS = 1.0 EPOCH, PURE KL ce=0.0, FROZEN RMSNorms) ================", flush=True)
        m_h, tok_h, rec_h = s16.load_hvq_lfm25(args.preheal_dir, device="cuda")

        # Freeze ALL parameters (including ALL RMSNorms + Q8 spine + Q8 embeddings)
        for p in m_h.parameters():
            p.requires_grad_(False)

        hvq_params = []
        router_params = []
        for ly in m_h.model.layers:
            if hasattr(ly.feed_forward, "experts") and isinstance(ly.feed_forward.experts, PackedHadamardVQExperts):
                exp = ly.feed_forward.experts
                for lst in (exp.gu_projs, exp.dn_projs):
                    for mod in lst:
                        for pn in ("codebook", "scales", "caldera_L", "caldera_R"):
                            param = getattr(mod, pn, None)
                            if param is not None:
                                param.data = param.data.float()
                                param.requires_grad_(True)
                                hvq_params.append(param)
                gw = ly.feed_forward.gate.weight
                gw.data = gw.data.float()
                gw.requires_grad_(True)
                router_params.append(gw)

        # Double-check ALL RMSNorms are frozen
        norm_trainable = [n for n, p in m_h.named_parameters() if p.requires_grad and "norm" in n.lower()]
        assert not norm_trainable, f"Unexpected trainable norms: {norm_trainable}"

        all_trainable = hvq_params + router_params
        n_hvq = sum(p.numel() for p in hvq_params)
        n_rtr = sum(p.numel() for p in router_params)
        print(f"[v2:Heal] HVQ params={n_hvq:,} (lr=1.5e-4) | Router params={n_rtr:,} (lr=3.0e-5) | RMSNorms FROZEN | VRAM={torch.cuda.memory_allocated()/1024**2:.0f} MB", flush=True)

        # Ensure gradients flow cleanly through frozen PackedQ8Embedding under gradient checkpointing
        emb_hook = m_h.model.embed_tokens.register_forward_hook(
            lambda _m, _i, o: o.requires_grad_(True) if (isinstance(o, torch.Tensor) and not o.requires_grad) else o
        )
        m_h.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        m_h.config.use_cache = False
        m_h.train()

        htc = torch.load(os.path.join(args.cache_dir, "lfm25_generic_teacher_1024.pt"), weights_only=False)
        tv_all, ti_all, pt_all = htc["tk_vals"], htc["tk_idxs"], htc["p_tail"]

        lr_hvq_max = 1.5e-4
        lr_rtr_max = 3.0e-5
        opt = torch.optim.AdamW(
            [
                {"params": hvq_params, "lr": lr_hvq_max, "weight_decay": 0.0},
                {"params": router_params, "lr": lr_rtr_max, "weight_decay": 0.0},
            ],
            betas=(0.9, 0.95),
            weight_decay=0.0,
        )

        mbs, acc, warmup = 4, 4, 8
        rng = np.random.default_rng(42)
        order = rng.permutation(heal_ids.shape[0])
        ptr = 0
        t_h = time.time()
        curve = []

        for step in range(1, args.heal_steps + 1):
            mult = (step / warmup) if step <= warmup else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(args.heal_steps - warmup, 1))))
            opt.param_groups[0]["lr"] = lr_hvq_max * mult
            opt.param_groups[1]["lr"] = lr_rtr_max * mult
            opt.zero_grad(set_to_none=True)
            sl = skl = sce_ro = 0.0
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
                logits = m_h(input_ids=x, use_cache=False).logits[:, :-1, :].float()
                lp_s = F.log_softmax(logits, dim=-1)
                lp_g = lp_s.gather(-1, ti)
                p_st = (1.0 - lp_g.exp().sum(-1)).clamp(min=1e-6)
                l_kl = ((tv.exp() * (tv - lp_g)).sum(-1) + pt * (pt.clamp(min=1e-6).log() - p_st.log())).clamp(min=0.0).mean()
                with torch.no_grad():
                    l_ce_ro = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
                loss = l_kl / acc  # PURE KL (ce_weight = 0.0)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite pure-KL loss at step {step}: {loss.item()}")
                loss.backward()
                sl += float(loss.item())
                skl += float(l_kl.item()) / acc
                sce_ro += float(l_ce_ro.item()) / acc

            gn = float(torch.nn.utils.clip_grad_norm_(all_trainable, 1.0).item())
            if step == 1:
                assert gn > 0.0 and math.isfinite(gn), f"Bad step-1 grad norm: {gn} (check embed_tokens hook!)"
            opt.step()
            if step in (1, 8, 16, 32, 48, 64) or step == args.heal_steps:
                curve.append({
                    "step": step,
                    "loss": round(sl, 5),
                    "kl": round(skl, 5),
                    "ce_readonly": round(sce_ro, 5),
                    "gn": round(gn, 4),
                    "lr_hvq": opt.param_groups[0]["lr"],
                    "lr_router": opt.param_groups[1]["lr"],
                })
                print(f"  [v2:Heal] step {step:2d}/{args.heal_steps} | kl={skl:.4f} (ce_ro={sce_ro:.4f}) gn={gn:.3f} ({time.time()-t_h:.0f}s)", flush=True)

        emb_hook.remove()
        m_h.gradient_checkpointing_disable()
        m_h.config.use_cache = True
        m_h.eval()

        rec_v2 = dict(rec_h)
        rec_v2["variant"] = "beat_exl3_challenger_v2_purekl"
        rec_v2["heal_config"] = {"steps": args.heal_steps, "epochs": round(args.heal_steps * mbs * acc / heal_ids.shape[0], 3), "ce_weight": 0.0, "lr_hvq": lr_hvq_max, "lr_router": lr_rtr_max, "rmsnorms_frozen": True}
        exp_v2 = s16.save_hvq_lfm25(m_h, tok_h, args.purekl_dir, rec_v2)
        print(f"[v2-purekl Saved] {exp_v2['safetensors_gib']:.4f} GiB ({exp_v2['safetensors_bytes']:,} B) vs Control {control_disk_bytes:,} B | diff={exp_v2['safetensors_bytes'] - control_disk_bytes:+,} B", flush=True)
        assert exp_v2["safetensors_bytes"] <= control_disk_bytes, f"BUDGET VIOLATION: {exp_v2['safetensors_bytes']} > {control_disk_bytes}"
        heal_elapsed = round(time.time() - t_h, 1)
        del m_h, tok_h, opt, hvq_params, router_params, all_trainable
        _free()

        # Reload fresh to measure true fresh-load VRAM, speed, WT2 exact KLD, live suite & full lm-eval
        mr_v2, tokr_v2, _ = s16.load_hvq_lfm25(args.purekl_dir, device="cuda")
        fresh_vram_v2 = round(torch.cuda.memory_allocated() / (1024**2), 1)
        print(f"[v2-purekl] Fresh-load VRAM = {fresh_vram_v2:.1f} MB", flush=True)
        spd_v2 = s16._bench_speed(mr_v2)
        wt2_v2 = s16._eval_wt2_exact_suite(mr_v2, chunks, bf_ppl, "v2_purekl", eval_teal_adatk=False, ref_gpu_layers=12)
        live_v2 = s16._run_live_suite(mr_v2, tokr_v2, "v2_purekl")
        lm_v2, oc_v2 = s16._run_lmeval_inprocess(mr_v2, tokr_v2, "v2_purekl", mc_bs=32, gsm_bs=30)
        s16._save_outcomes(v2_oc_p, oc_v2)

        res["v2_purekl"] = {
            "export": exp_v2,
            "fresh_load_vram_mb": fresh_vram_v2,
            "heal": {"steps": args.heal_steps, "ce_weight": 0.0, "rmsnorms_frozen": True, "hvq_params": n_hvq, "router_params": n_rtr, "elapsed_sec": heal_elapsed, "curve": curve},
            "wt2_test": wt2_v2,
            "live_suite": live_v2,
            "speed": spd_v2,
            "lmeval": lm_v2,
        }
        res["paired_mcnemar"] = {
            "v2_vs_bf16": s16._paired_dict(bf_outcomes, oc_v2),
            "v2_vs_control": s16._paired_dict(ctrl_outcomes, oc_v2),
            "v2_vs_v1": s16._paired_dict(v1_outcomes, oc_v2),
        }
        res["status"] = "COMPLETE"
        res["total_elapsed_sec"] = round(time.time() - t_all, 1)
        save_json(res, json_p)
        del mr_v2, tokr_v2
        _free()

    _write_md(res, s16_data, md_p)
    print(f"\n[DONE] Challenger-v2 Reasoning-Safe Ablation complete! -> {json_p}", flush=True)


if __name__ == "__main__":
    main()
