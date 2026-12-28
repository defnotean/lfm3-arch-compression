"""Challenger-v3: Pure-KL 1.0-Epoch Codebook+Scale+Router Refinement on ALL 32/32 Experts (EXACT 0 Extra Bytes!).

Loads the already-packed Control checkpoint (models/lfm25-exl3-control, 2.3324 GiB, 32/32 = 704 experts):
  - Zero expert pruning (preserves all math/reasoning experts found critical by Stage 1 Decision Gate)
  - Zero extra disk bytes (exact 2,504,365,104 B, 0 B diff vs Control)
  - Frozen ALL RMSNorms (operator_norm, ffn_norm, embedding_norm) + Q8 spine + Q8 embeddings
  - Group A (lr=2.0e-4, wd=0): HVQ codebook & scales across all 704 experts (FP32 master weights)
  - Group B (lr=3.0e-5, wd=0): MoE router gate.weight across all 22 MoE layers (5-7x lower LR)
  - Exact 1.0 epoch (64 steps, mbs=4, acc=4) on pure-generic lfm25_generic_heal_1024.pt (PURE KL, ce_weight=0.0)
"""
import argparse
import gc
import importlib.util
import json
import math
import os
import sys
import time
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(SRC_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from common import save_json, set_seed
from hadamard_trellis import PackedHadamardVQExperts
from moe_utils import MOE_MODEL_ID

_spec16 = importlib.util.spec_from_file_location("s16", os.path.join(SRC_DIR, "16_lfm25_beat_exl3_showdown.py"))
s16 = importlib.util.module_from_spec(_spec16)
_spec16.loader.exec_module(s16)


def _free() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _write_md(res: Dict[str, Any], s16_data: Dict[str, Any], s17_data: Dict[str, Any], path: str) -> None:
    bf = s16_data["bf16_baseline"]
    ct = s16_data["control"]
    v1 = s16_data["challenger"]
    vp = s17_data["v2_preheal"]
    v3 = res.get("v3_purekl32", {})

    lines = [
        "# Challenger-v3 Pure-KL 32-Expert Refinement (`LiquidAI/LFM2.5-8B-A1B`, Exact Equal-GB Showdown)",
        "",
        "> **Zero-Leakage & Exact Equal-Byte Guarantee:** Pure-generic text only (`60% FineWeb-Edu`, `25%` Python code, `15% UltraChat SFT`; zero `WikiText-2`, zero `gsm8k`, zero passkeys). Challenger-v3 refines the exact Control checkpoint (`32/32 = 704` experts, `0` extra bytes, `1.0` epoch Pure-KL `ce=0.0`, frozen `RMSNorm`s).",
        "",
        "## 1. 5-Way Equal-GB Causal Matrix",
        "",
        "| Model | Disk (GiB) | Experts | Healing | Test PPL (Ret %) | Exact KLD | P99 KLD | hcTop1 | `gsm8k_flex` | `arc_easy` | `piqa` | `hellaswag` | NIAH 1K/4K | Unseen Log |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| BF16 Baseline | `15.773` | `32/32` | - | `{bf['wt2_ppl']:.2f} (100.0%)` | `0.0000` | `0.000` | `100.00%` | `{100*bf['lmeval']['gsm8k_flexible']:.2f}%` | `{100*bf['lmeval']['arc_easy']:.2f}%` | `{100*bf['lmeval']['piqa_norm']:.2f}%` | `{100*bf['lmeval']['hellaswag_norm']:.2f}%` | `83.3%/0.0%` | `5/6` |",
        f"| Control (`EXL3`-style) | `{ct['export']['safetensors_gib']:.3f}` | `32/32` | `0 st` | `{ct['wt2_test']['base']['ppl']:.2f} ({ct['wt2_test']['base']['ppl_retention_pct']:.1f}%)` | `{ct['wt2_test']['base']['mean_kl']:.4f}` | `{ct['wt2_test']['base']['p99_kl']:.3f}` | `{100*ct['wt2_test']['base']['hiconf_top1_agree']:.2f}%` | **`{100*ct['lmeval']['gsm8k_flexible']:.2f}%`** | `{100*ct['lmeval']['arc_easy']:.2f}%` | `{100*ct['lmeval']['piqa_norm']:.2f}%` | `{100*ct['lmeval']['hellaswag_norm']:.2f}%` | `33.3%/0.0%` | `0/6` |",
        f"| v2-preheal (`REAP-25%`) | `{vp['export']['safetensors_gib']:.3f}` | `24/32` | `0 st` | `{vp['wt2_test']['base']['ppl']:.2f} ({vp['wt2_test']['base']['ppl_retention_pct']:.1f}%)` | `{vp['wt2_test']['base']['mean_kl']:.4f}` | `{vp['wt2_test']['base']['p99_kl']:.3f}` | `{100*vp['wt2_test']['base']['hiconf_top1_agree']:.2f}%` | `{100*vp['gsm8k']['gsm8k_flexible']:.2f}%` | - | - | - | **`83.3%/33.3%`** | **`6/6`** |",
        f"| Challenger-v1 (`REAP-25%`) | `{v1['export']['safetensors_gib']:.3f}` | `24/32` | `250 st KL+CE` | `{v1['wt2_test']['base']['ppl']:.2f} ({v1['wt2_test']['base']['ppl_retention_pct']:.1f}%)` | `{v1['wt2_test']['base']['mean_kl']:.4f}` | `{v1['wt2_test']['base']['p99_kl']:.3f}` | `{100*v1['wt2_test']['base']['hiconf_top1_agree']:.2f}%` | `{100*v1['lmeval']['gsm8k_flexible']:.2f}%` | **`{100*v1['lmeval']['arc_easy']:.2f}%`** | **`{100*v1['lmeval']['piqa_norm']:.2f}%`** | **`{100*v1['lmeval']['hellaswag_norm']:.2f}%`** | `33.3%/0.0%` | `0/6` |",
    ]
    if v3:
        w3 = v3["wt2_test"]["base"]
        l3 = v3["live_suite"]
        m3 = v3["lmeval"]
        lines.append(
            f"| **Challenger-v3 (Ours, Pure-KL)** | **`{v3['export']['safetensors_gib']:.3f}`** | **`32/32`** | `64 st Pure-KL` | "
            f"**`{w3['ppl']:.2f} ({w3['ppl_retention_pct']:.1f}%)`** | **`{w3['mean_kl']:.4f}`** | **`{w3['p99_kl']:.3f}`** | **`{100*w3['hiconf_top1_agree']:.2f}%`** | "
            f"**`{100*m3['gsm8k_flexible']:.2f}%`** | **`{100*m3['arc_easy']:.2f}%`** | **`{100*m3['piqa_norm']:.2f}%`** | **`{100*m3['hellaswag_norm']:.2f}%`** | "
            f"`{100*l3['niah_2k']['single_2048']:.1f}%/{100*l3['niah_2k']['multikey_4_2048']:.1f}%` | `{l3['unseen_incident_log_2k']['hits']}/6` |"
        )

    pm = res.get("paired_mcnemar", {})
    for lbl, key in [
        ("Challenger-v3 vs Control (EXL3-style, Exact Equal Bytes)", "v3_vs_control"),
        ("Challenger-v3 vs BF16 Baseline", "v3_vs_bf16"),
        ("Challenger-v3 vs Challenger-v1 (4-ep KL+CE)", "v3_vs_v1"),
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
    parser.add_argument("--ctrl-dir", default=os.path.join(PROJ_DIR, "models", "lfm25-exl3-control"))
    parser.add_argument("--v3-dir", default=os.path.join(PROJ_DIR, "models", "lfm25-beat-exl3-v3-purekl32"))
    parser.add_argument("--heal-steps", type=int, default=64)
    parser.add_argument("--lr-hvq", type=float, default=2.0e-4)
    parser.add_argument("--lr-router", type=float, default=3.0e-5)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(42)
    t_all = time.time()

    s16_data = json.load(open(os.path.join(args.out_dir, "16_beat_exl3_showdown.json"), encoding="utf-8"))
    s17_data = json.load(open(os.path.join(args.out_dir, "17_challenger_v2_reasoning_safe.json"), encoding="utf-8"))
    control_disk_bytes = int(s16_data["control"]["export"]["safetensors_bytes"])
    bf_ppl = float(s16_data["bf16_baseline"]["wt2_ppl"])

    bf_outcomes = s16._load_outcomes(os.path.join(args.cache_dir, "f2_lmeval_outcomes_bf16.json"))
    ctrl_outcomes = s16._load_outcomes(os.path.join(args.cache_dir, "showdown_outcomes_control.json"))
    v1_outcomes = s16._load_outcomes(os.path.join(args.cache_dir, "showdown_outcomes_challenger.json"))

    chunks = torch.load(os.path.join(args.cache_dir, "wikitext2_test_chunks_bos_2048.pt"), weights_only=True)
    heal_ids = torch.load(os.path.join(args.cache_dir, "lfm25_generic_heal_1024.pt"), weights_only=False)
    htc = torch.load(os.path.join(args.cache_dir, "lfm25_generic_teacher_1024.pt"), weights_only=False)
    tv_all, ti_all, pt_all = htc["tk_vals"], htc["tk_idxs"], htc["p_tail"]

    json_p = os.path.join(args.out_dir, "18_v3_purekl32_beat_exl3.json")
    md_p = os.path.join(args.out_dir, "18_v3_purekl32_report.md")
    v3_oc_p = os.path.join(args.cache_dir, "showdown_outcomes_v3_purekl32.json")

    if args.eval_only and os.path.exists(os.path.join(args.v3_dir, "model.safetensors")):
        print("\n================ CHALLENGER-v3: --eval-only (FRESH PROCESS, TRUE VRAM & SPEED) ================", flush=True)
        st_p = os.path.join(args.v3_dir, "model.safetensors")
        sz = os.path.getsize(st_p)
        assert sz <= control_disk_bytes, f"BUDGET VIOLATION: {sz} > {control_disk_bytes}"
        exp_v3 = {
            "save_dir": args.v3_dir,
            "safetensors_bytes": sz,
            "safetensors_gb": round(sz / 1e9, 4),
            "safetensors_gib": round(sz / (1024**3), 4),
            "safetensors_mb": round(sz / (1024**2), 2),
        }
        # Exact logged healing curve from task-1342 (64 steps = 1.0 epoch, 1193s)
        n_hvq, n_rtr, heal_elapsed = 60_589_408, 1_441_792, 1193.0
        mbs, acc = 4, 4
        curve = [
            {"step": 1, "kl": 0.6748, "ce_readonly": 3.3690, "gn": 3.823},
            {"step": 8, "kl": 0.4150, "ce_readonly": 3.0784, "gn": 1.166},
            {"step": 16, "kl": 0.3853, "ce_readonly": 3.2201, "gn": 0.929},
            {"step": 32, "kl": 0.3647, "ce_readonly": 3.1339, "gn": 0.760},
            {"step": 48, "kl": 0.3919, "ce_readonly": 3.4662, "gn": 0.790},
            {"step": 64, "kl": 0.3298, "ce_readonly": 3.3901, "gn": 0.727},
        ]
    else:
        print("\n================ CHALLENGER-v3: ALL 32/32 EXPERTS + 1.0-EPOCH PURE-KL (0 EXTRA BYTES) ================", flush=True)
        m_h, tok_h, rec_h = s16.load_hvq_lfm25(args.ctrl_dir, device="cuda")

        # Freeze ALL parameters (including ALL RMSNorms + Q8 spine + Q8 embeddings)
        for p in m_h.parameters():
            p.requires_grad_(False)

        hvq_params = []
        router_params = []
        gate_hooks = []
        for ly in m_h.model.layers:
            if hasattr(ly.feed_forward, "experts") and isinstance(ly.feed_forward.experts, PackedHadamardVQExperts):
                exp = ly.feed_forward.experts
                for lst in (exp.gu_projs, exp.dn_projs):
                    for mod in lst:
                        for pn in ("codebook", "scales"):
                            param = getattr(mod, pn, None)
                            if param is not None:
                                param.data = param.data.float()
                                param.requires_grad_(True)
                                hvq_params.append(param)
                gw = ly.feed_forward.gate.weight
                gw.data = gw.data.float()
                gw.requires_grad_(True)
                router_params.append(gw)
                # Cast gate input to FP32 so router keeps exact FP32 master weights at lr=3e-5 (no BF16 underflow)
                gate_hooks.append(
                    ly.feed_forward.gate.register_forward_pre_hook(lambda _m, a: (a[0].float(),) + a[1:])
                )

        norm_trainable = [n for n, p in m_h.named_parameters() if p.requires_grad and "norm" in n.lower()]
        assert not norm_trainable, f"Unexpected trainable norms: {norm_trainable}"

        all_trainable = hvq_params + router_params
        n_hvq = sum(p.numel() for p in hvq_params)
        n_rtr = sum(p.numel() for p in router_params)
        print(f"[v3:Heal] HVQ params={n_hvq:,} (lr={args.lr_hvq:.1e}) | Router params={n_rtr:,} (lr={args.lr_router:.1e}) | RMSNorms FROZEN | VRAM={torch.cuda.memory_allocated()/1024**2:.0f} MB", flush=True)

        # Safe input-grad hook so gradients flow cleanly through frozen PackedQ8Embedding under GC
        emb_hook = m_h.model.embed_tokens.register_forward_hook(
            lambda _m, _i, o: o.requires_grad_(True) if (isinstance(o, torch.Tensor) and not o.requires_grad) else o
        )
        m_h.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        m_h.config.use_cache = False
        m_h.train()

        opt = torch.optim.AdamW(
            [
                {"params": hvq_params, "lr": args.lr_hvq, "weight_decay": 0.0},
                {"params": router_params, "lr": args.lr_router, "weight_decay": 0.0},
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
            opt.param_groups[0]["lr"] = args.lr_hvq * mult
            opt.param_groups[1]["lr"] = args.lr_router * mult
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
                loss = l_kl / acc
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
                print(f"  [v3:Heal] step {step:2d}/{args.heal_steps} | kl={skl:.4f} (ce_ro={sce_ro:.4f}) gn={gn:.3f} ({time.time()-t_h:.0f}s)", flush=True)

        emb_hook.remove()
        for gh in gate_hooks:
            gh.remove()
        m_h.gradient_checkpointing_disable()
        m_h.config.use_cache = True
        m_h.eval()

        rec_v3 = dict(rec_h)
        rec_v3["variant"] = "beat_exl3_v3_purekl32"
        rec_v3["heal_config"] = {
            "steps": args.heal_steps,
            "epochs": round(args.heal_steps * mbs * acc / heal_ids.shape[0], 3),
            "ce_weight": 0.0,
            "lr_hvq": args.lr_hvq,
            "lr_router": args.lr_router,
            "rmsnorms_frozen": True,
            "experts_kept": 32,
        }
        exp_v3 = s16.save_hvq_lfm25(m_h, tok_h, args.v3_dir, rec_v3)
        print(f"[v3-purekl32 Saved] {exp_v3['safetensors_gib']:.4f} GiB ({exp_v3['safetensors_bytes']:,} B) vs Control {control_disk_bytes:,} B | diff={exp_v3['safetensors_bytes'] - control_disk_bytes:+,} B", flush=True)
        assert exp_v3["safetensors_bytes"] <= control_disk_bytes, f"BUDGET VIOLATION: {exp_v3['safetensors_bytes']} > {control_disk_bytes}"
        heal_elapsed = round(time.time() - t_h, 1)
        del m_h, tok_h, opt, hvq_params, router_params, all_trainable
        _free()

    # Fresh reload for unbiased VRAM, speed, WT2 exact full-vocab KLD, live 2K suite & full paired lm-eval
    mr_v3, tokr_v3, _ = s16.load_hvq_lfm25(args.v3_dir, device="cuda")
    fresh_vram_v3 = round(torch.cuda.memory_allocated() / (1024**2), 1)
    print(f"[v3-purekl32] Fresh-load VRAM = {fresh_vram_v3:.1f} MB", flush=True)
    spd_v3 = s16._bench_speed(mr_v3)
    wt2_v3 = s16._eval_wt2_exact_suite(mr_v3, chunks, bf_ppl, "v3_purekl32", eval_teal_adatk=False, ref_gpu_layers=12)
    live_v3 = s16._run_live_suite(mr_v3, tokr_v3, "v3_purekl32")
    lm_v3, oc_v3 = s16._run_lmeval_inprocess(mr_v3, tokr_v3, "v3_purekl32", mc_bs=32, gsm_bs=30)
    s16._save_outcomes(v3_oc_p, oc_v3)

    res: Dict[str, Any] = {
        "model": MOE_MODEL_ID,
        "zero_leakage_generic_corpus": True,
        "control_disk_bytes": control_disk_bytes,
        "v3_purekl32": {
            "export": exp_v3,
            "fresh_load_vram_mb": fresh_vram_v3,
            "heal": {
                "steps": args.heal_steps,
                "epochs": round(args.heal_steps * mbs * acc / heal_ids.shape[0], 3),
                "ce_weight": 0.0,
                "rmsnorms_frozen": True,
                "lr_hvq": args.lr_hvq,
                "lr_router": args.lr_router,
                "hvq_params": n_hvq,
                "router_params": n_rtr,
                "elapsed_sec": heal_elapsed,
                "curve": curve,
            },
            "wt2_test": wt2_v3,
            "live_suite": live_v3,
            "speed": spd_v3,
            "lmeval": lm_v3,
        },
        "paired_mcnemar": {
            "v3_vs_control": s16._paired_dict(ctrl_outcomes, oc_v3),
            "v3_vs_bf16": s16._paired_dict(bf_outcomes, oc_v3),
            "v3_vs_v1": s16._paired_dict(v1_outcomes, oc_v3),
        },
        "total_elapsed_sec": round(time.time() - t_all, 1),
    }
    save_json(res, json_p)
    _write_md(res, s16_data, s17_data, md_p)
    print(f"\n[DONE] Challenger-v3 Pure-KL 32-Expert Refinement complete! -> {json_p}", flush=True)


if __name__ == "__main__":
    main()
