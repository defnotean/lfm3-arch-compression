"""Clean-Room +0 B Pure-KL Hadamard-Channel (suh/svh) Healing for Upstream ExLlamaV3 (EXL3) Checkpoints.

Strictly trains ONLY FP32 multiplicative scales (scale_in, scale_out) folding algebraically into the
existing float16 `suh`/`svh` vectors stored inside `model.safetensors` for the 2,178 transformer
LinearEXL3 modules (`lm_head`, `embed_tokens`, `trellis`, `mul1`, all `RMSNorm`s, all `ShortConv`
1D kernels, and all MoE routers `gate.weight` + `expert_bias` remain strictly FROZEN).

Guarantees:
  - Clean-room SHA-256 verification of `cache/lfm25_generic_heal_1024.pt` before any training.
  - Pure-KL distillation (ce=0.0) using precomputed BF16 teacher top-64 + tail-mass cache.
  - Best-checkpoint selection strictly on held-out generic `cache/lfm25_generic_teacher_eval.pt`
    (never WikiText-2, GSM8K, lm-eval, or NIAH).
  - Exact +0 bytes on disk (`os.path.getsize(out_st) == os.path.getsize(src_st)`), bitwise-identical
    non-suh/svh tensors, and unmodified native upstream ExLlamaV3 v1.7.6 reload parity.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import shutil
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file as st_load_file
from safetensors.torch import save_file as st_save_file
from transformers import AutoConfig, AutoModelForCausalLM

from exllamav3 import Config as Exl3Config
from exllamav3 import Model as Exl3Model
from exllamav3.ext import exllamav3_ext as ext
from exllamav3.integration.transformers import EXPERT_PROJ_NAMES, Exl3HfExperts, Exl3HfLinear
from exllamav3.loader import SafetensorsCollection
from exllamav3.modules.quant.exl3_lib.ngram_codec import GROUP_DIM

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(SRC_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from cleanroom_audit import _tensor_sha256
from common import save_json, set_seed

EXPECTED_HEAL_SHA256 = "490713cbb5ab8d47c763edb2831bb132b26c86dea5456afbbc12b6f503381d7a"


def _free() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


class Exl3ScaleWrap(nn.Module):
    """Wraps an Exl3HfLinear with FP16-STE multiplicative (scale_in, scale_out) for exact suh/svh folding."""

    def __init__(self, base: Exl3HfLinear):
        super().__init__()
        self.base = base
        self.key = base.key
        dev = base.trellis.device

        orig_suh = base.suh.detach().float()
        orig_svh = base.svh.detach().float()
        self.register_buffer("orig_suh", orig_suh)
        self.register_buffer("orig_svh", orig_svh)
        self.register_buffer("orig_suh_nz", orig_suh.abs() > 1e-6)
        self.register_buffer("orig_svh_nz", orig_svh.abs() > 1e-6)
        self.register_buffer("orig_suh_safe", torch.where(self.orig_suh_nz, orig_suh, torch.ones_like(orig_suh)))
        self.register_buffer("orig_svh_safe", torch.where(self.orig_svh_nz, orig_svh, torch.ones_like(orig_svh)))

        self.scale_in = nn.Parameter(torch.ones(base.in_features, device=dev, dtype=torch.float32))
        self.scale_out = nn.Parameter(torch.ones(base.out_features, device=dev, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        q_in = torch.where(
            self.orig_suh_nz,
            (self.orig_suh * self.scale_in).half().float() / self.orig_suh_safe,
            self.scale_in,
        )
        d_in = self.scale_in + (q_in - self.scale_in).detach()
        q_out = torch.where(
            self.orig_svh_nz,
            (self.orig_svh * self.scale_out).half().float() / self.orig_svh_safe,
            self.scale_out,
        )
        d_out = self.scale_out + (q_out - self.scale_out).detach()
        y = self.base((x.float() * d_in).to(dt))
        return (y.float() * d_out).to(dt)


def _load_hf_exl3_bf16(src_dir: str) -> nn.Module:
    cfg = AutoConfig.from_pretrained(src_dir)
    if hasattr(cfg, "quantization_config"):
        delattr(cfg, "quantization_config")
    cfg.tie_word_embeddings = False

    with torch.device("meta"):
        m_hf = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)

    stc = SafetensorsCollection(src_dir)
    linears = {n: mod for n, mod in m_hf.named_modules() if isinstance(mod, nn.Linear)}
    all_mods = dict(m_hf.named_modules())
    expert_re = re.compile(r"^(.*)\.(\d+)\.(" + "|".join(n for names in EXPERT_PROJ_NAMES for n in names) + r")$")

    to_replace: Dict[str, nn.Module] = {}
    experts_map: Dict[str, set[str]] = {}
    for k in stc.tensor_file_map:
        if not k.endswith(".trellis"):
            continue
        ck = k[: -len(".trellis")]
        if ck == "model.embed_tokens":
            continue
        if ck in linears:
            mod = linears[ck]
            to_replace[ck] = Exl3HfLinear(mod.in_features, mod.out_features, stc.list_tensors(ck))
        else:
            mm = expert_re.match(ck)
            assert mm is not None, f"Unmatched trellis key: {ck}"
            experts_map.setdefault(mm.group(1), set()).add(mm.group(3))

    for exp_k, found in experts_map.items():
        names = next((n for n in EXPERT_PROJ_NAMES if set(n) <= found), None)
        assert names is not None, f"Incomplete expert group at {exp_k}: {sorted(found)}"
        to_replace[exp_k] = Exl3HfExperts(all_mods[exp_k], exp_k, stc.list_tensors(exp_k), names)

    for name, new_mod in to_replace.items():
        parent_name, _, child = name.rpartition(".")
        parent = m_hf.get_submodule(parent_name) if parent_name else m_hf
        setattr(parent, child, new_mod)

    sd: Dict[str, torch.Tensor] = {}
    st_path = os.path.join(src_dir, "model.safetensors")
    with safe_open(st_path, framework="pt", device="cuda:0") as f:
        for k in f.keys():
            if k.startswith("model.embed_tokens."):
                continue
            t = f.get_tensor(k)
            # Cast ONLY the 22 *.gate.weight tensors from fp16 -> bf16 in memory to match Lfm2Moe compute dtype.
            if k.endswith(".gate.weight") and t.dtype == torch.float16:
                t = t.to(torch.bfloat16)
            sd[k] = t
        emb_trellis = f.get_tensor("model.embed_tokens.trellis")
        emb_signs = f.get_tensor("model.embed_tokens.signs")

    V, row_words = emb_trellis.shape
    groups = emb_signs.shape[0]
    K = (row_words // groups - 1) // 16
    H = cfg.hidden_size
    emb_w = torch.empty((V, H), dtype=torch.bfloat16, device="cuda:0")
    for s in range(0, V, 8192):
        e = min(V, s + 8192)
        U = e - s
        rings = emb_trellis[s:e].contiguous().view(U * groups, -1)
        out_f = torch.empty((U * groups, GROUP_DIM), dtype=torch.float32, device="cuda:0")
        ext.ngram_dequant(rings, K, None, emb_signs, out_f, True)
        emb_w[s:e] = out_f.view(U, -1)[:, :H].to(torch.bfloat16)
    del emb_trellis, emb_signs
    sd["model.embed_tokens.weight"] = emb_w

    m_hf.to_empty(device="cuda:0")
    rot_cls = type(m_hf.model.rotary_emb)
    m_hf.model.rotary_emb = rot_cls(config=cfg).to("cuda:0")
    missing, unexpected = m_hf.load_state_dict(sd, strict=False, assign=True)
    assert not missing and not unexpected, f"State dict mismatch: missing={missing} unexpected={unexpected}"
    del sd
    stc.close()

    fin_count = 0
    for mod in m_hf.modules():
        if isinstance(mod, Exl3HfLinear):
            mod.finalize()
            fin_count += 1
    assert fin_count == 2179, f"Expected 2179 finalized Exl3HfLinear modules, got {fin_count}"
    print(f"[Loader] Loaded HF-EXL3 BF16 skeleton | finalized={fin_count} | VRAM={torch.cuda.memory_allocated() / 1024**2:.1f} MB", flush=True)
    return m_hf


def _topk_tail_kl(logits_f32: torch.Tensor, tv: torch.Tensor, ti: torch.Tensor, pt: torch.Tensor) -> torch.Tensor:
    lp_s = F.log_softmax(logits_f32, dim=-1)
    lp_g = lp_s.gather(-1, ti)
    p_st = (1.0 - lp_g.exp().sum(-1)).clamp(min=1e-6)
    return ((tv.exp() * (tv - lp_g)).sum(-1) + pt * (pt.clamp(min=1e-6).log() - p_st.log())).clamp(min=0.0).mean()


@torch.no_grad()
def _eval_generic_val_kl_hf(m_hf: nn.Module, tev: Dict[str, Any]) -> float:
    was_training = m_hf.training
    m_hf.eval()
    bs = int(tev["batch_size"])
    ids_all = tev["eval_ids"]
    kls: List[float] = []
    for bi in range(len(tev["tk_vals"])):
        x = ids_all[bi * bs : (bi + 1) * bs].to("cuda:0")
        tv = tev["tk_vals"][bi].to("cuda:0", dtype=torch.float32)
        ti = tev["tk_idxs"][bi].to("cuda:0", dtype=torch.long)
        pt = tev["p_tails"][bi].to("cuda:0", dtype=torch.float32)
        logits = m_hf(input_ids=x, use_cache=False).logits[:, :-1, :].float()
        kls.append(float(_topk_tail_kl(logits, tv, ti, pt).item()))
    if was_training:
        m_hf.train()
    return float(np.mean(kls))


@torch.no_grad()
def _eval_generic_val_kl_native_exl3(model_dir: str, tev: Dict[str, Any]) -> float:
    cfg = Exl3Config.from_directory(model_dir)
    model = Exl3Model.from_config(cfg)
    model.load(device="cuda:0", progressbar=False)
    bs = int(tev["batch_size"])
    ids_all = tev["eval_ids"]
    kls: List[float] = []
    for bi in range(len(tev["tk_vals"])):
        x_cpu = ids_all[bi * bs : (bi + 1) * bs].detach().to(device="cpu", dtype=torch.long)
        tv = tev["tk_vals"][bi].to("cuda:0", dtype=torch.float32)
        ti = tev["tk_idxs"][bi].to("cuda:0", dtype=torch.long)
        pt = tev["p_tails"][bi].to("cuda:0", dtype=torch.float32)
        # Run single sequence at a time if batch forward isn't supported; try batched, fall back to B=1
        logits_list = []
        for r in range(x_cpu.shape[0]):
            lr = model.forward(input_ids=x_cpu[r : r + 1], params={"attn_mode": "flash_attn_nc"})[:, :-1, :].to("cuda:0", dtype=torch.float32)
            logits_list.append(lr)
        logits = torch.cat(logits_list, dim=0)
        kls.append(float(_topk_tail_kl(logits, tv, ti, pt).item()))
    del model
    _free()
    return float(np.mean(kls))


def _export_and_verify_zero_byte(
    src_dir: str,
    out_dir: str,
    best_scales: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
) -> Dict[str, Any]:
    src_st = os.path.join(src_dir, "model.safetensors")
    out_st = os.path.join(out_dir, "model.safetensors")
    src_bytes = os.path.getsize(src_st)

    os.makedirs(out_dir, exist_ok=True)
    for fn in os.listdir(src_dir):
        if fn.endswith(".safetensors"):
            continue
        sp = os.path.join(src_dir, fn)
        dp = os.path.join(out_dir, fn)
        if os.path.isfile(sp):
            shutil.copy2(sp, dp)

    with safe_open(src_st, framework="pt", device="cpu") as f:
        orig_meta = f.metadata()
    orig_sd = st_load_file(src_st, device="cpu")
    new_sd: Dict[str, torch.Tensor] = dict(orig_sd)

    modified_keys: set[str] = set()
    all_scale_vals: List[torch.Tensor] = []
    for key, (s_in, s_out) in best_scales.items():
        ku = f"{key}.suh"
        kv = f"{key}.svh"
        assert ku in orig_sd and kv in orig_sd, f"Missing suh/svh key in safetensors: {ku} / {kv}"
        suh_orig = orig_sd[ku]
        svh_orig = orig_sd[kv]
        suh_new = (suh_orig.float() * s_in.float()).half().contiguous()
        svh_new = (svh_orig.float() * s_out.float()).half().contiguous()
        assert torch.isfinite(suh_new).all(), f"Non-finite folded suh: {ku}"
        assert torch.isfinite(svh_new).all(), f"Non-finite folded svh: {kv}"
        assert suh_new.shape == suh_orig.shape and suh_new.dtype == torch.float16
        assert svh_new.shape == svh_orig.shape and svh_new.dtype == torch.float16
        new_sd[ku] = suh_new
        new_sd[kv] = svh_new
        modified_keys.add(ku)
        modified_keys.add(kv)
        all_scale_vals.append(s_in.detach().float().view(-1))
        all_scale_vals.append(s_out.detach().float().view(-1))

    st_save_file(new_sd, out_st, metadata=orig_meta)
    out_bytes = os.path.getsize(out_st)
    assert out_bytes == src_bytes, f"BYTE-EQUALITY FAILED: src={src_bytes} vs out={out_bytes} (delta={out_bytes - src_bytes:+d} B)"

    # Re-open saved safetensors and confirm every non-suh/svh tensor is bitwise identical
    reloaded = st_load_file(out_st, device="cpu")
    assert set(reloaded.keys()) == set(orig_sd.keys()), "Key set mismatch after reload!"
    untouched = 0
    for k in orig_sd.keys():
        if k in modified_keys:
            assert reloaded[k].shape == orig_sd[k].shape and reloaded[k].dtype == orig_sd[k].dtype
        else:
            assert torch.equal(reloaded[k], orig_sd[k]), f"Untouched tensor mutated: {k}"
            untouched += 1

    flat_s = torch.cat(all_scale_vals, dim=0).numpy()
    stats = {
        "src_bytes": int(src_bytes),
        "out_bytes": int(out_bytes),
        "delta_bytes": int(out_bytes - src_bytes),
        "modified_tensors": int(len(modified_keys)),
        "untouched_bitwise_equal": int(untouched),
        "scale_min": round(float(np.min(flat_s)), 5),
        "scale_p01": round(float(np.percentile(flat_s, 1)), 5),
        "scale_mean": round(float(np.mean(flat_s)), 5),
        "scale_p99": round(float(np.percentile(flat_s, 99)), 5),
        "scale_max": round(float(np.max(flat_s)), 5),
    }
    del orig_sd, new_sd, reloaded
    gc.collect()
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--log-json", default=os.path.join(PROJ_DIR, "results", "phase5_moe", "21_exl3_purekl_heal_logs.json"))
    ap.add_argument("--cache-dir", default=os.path.join(PROJ_DIR, "cache"))
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--mbs", type=int, default=4)
    ap.add_argument("--acc", type=int, default=2)
    ap.add_argument("--anchor-lambda", type=float, default=1.0e-3)
    ap.add_argument("--clamp-lo", type=float, default=0.75)
    ap.add_argument("--clamp-hi", type=float, default=1.35)
    ap.add_argument("--eval-every", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    t_start = time.time()
    print(f"=== EXL3 +0 B Pure-KL Heal: {args.tag} ===", flush=True)
    print(f"  src={args.src_dir} -> out={args.out_dir}", flush=True)
    print(f"  steps={args.steps} warmup={args.warmup} lr={args.lr} mbs={args.mbs} acc={args.acc} anchor={args.anchor_lambda} clamp=[{args.clamp_lo},{args.clamp_hi}] eval_every={args.eval_every}", flush=True)

    # 1. Clean-Room SHA-256 Gate
    heal_ids = torch.load(os.path.join(args.cache_dir, "lfm25_generic_heal_1024.pt"), weights_only=False)
    heal_sha = _tensor_sha256(heal_ids)
    assert heal_sha == EXPECTED_HEAL_SHA256, f"CLEAN-ROOM SHA-256 MISMATCH: {heal_sha} != {EXPECTED_HEAL_SHA256}"
    print(f"[Clean-Room Gate] heal_ids shape={tuple(heal_ids.shape)} sha256={heal_sha} (VERIFIED)", flush=True)
    assert args.steps * args.mbs * args.acc <= heal_ids.shape[0], (
        f"Requested {args.steps * args.mbs * args.acc} sequences exceeds unique pool {heal_ids.shape[0]}"
    )

    htc = torch.load(os.path.join(args.cache_dir, "lfm25_generic_teacher_1024.pt"), weights_only=False)
    tev = torch.load(os.path.join(args.cache_dir, "lfm25_generic_teacher_eval.pt"), weights_only=False)
    tv_all, ti_all, pt_all = htc["tk_vals"], htc["tk_idxs"], htc["p_tail"]

    # 2. Load HF-EXL3 BF16 Model
    m_hf = _load_hf_exl3_bf16(args.src_dir)

    # 3. Wrap 2,178 transformer Exl3HfLinear modules (freeze lm_head + everything else!)
    for p in m_hf.parameters():
        p.requires_grad_(False)

    wraps: List[Exl3ScaleWrap] = []
    params: List[nn.Parameter] = []
    for name, mod in list(m_hf.named_modules()):
        if isinstance(mod, Exl3HfLinear) and name != "lm_head":
            parent_name, _, child = name.rpartition(".")
            parent = m_hf.get_submodule(parent_name) if parent_name else m_hf
            w = Exl3ScaleWrap(mod)
            setattr(parent, child, w)
            wraps.append(w)
            params.extend([w.scale_in, w.scale_out])

    assert len(wraps) == 2178, f"Expected 2178 wrapped transformer linears, got {len(wraps)}"
    forbidden_substrings = ("norm", "gate", "expert_bias", "conv.conv", "embed_tokens", "lm_head")
    bad_train = [
        n for n, p in m_hf.named_parameters()
        if p.requires_grad and any(s in n.lower() for s in forbidden_substrings)
    ]
    assert not bad_train, f"Forbidden trainable parameters detected: {bad_train[:10]}"
    n_train = sum(p.numel() for p in params)
    print(f"[Trainable] {len(wraps)} wrapped linears ({len(params)} FP32 vectors, {n_train:,} params); lm_head/norms/conv/routers/embed FROZEN", flush=True)

    # 4. Step-0 held-out generic Val KL
    val_kl_0 = _eval_generic_val_kl_hf(m_hf, tev)
    print(f"[Val KL step 0] {val_kl_0:.5f}", flush=True)

    best_val_kl = val_kl_0
    best_step = 0
    best_scales: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {
        w.key: (torch.ones(w.scale_in.shape, dtype=torch.float32), torch.ones(w.scale_out.shape, dtype=torch.float32))
        for w in wraps
    }
    val_curve: List[Dict[str, Any]] = [{"step": 0, "val_kl": round(val_kl_0, 5)}]
    train_curve: List[Dict[str, Any]] = []

    emb_hook = m_hf.model.embed_tokens.register_forward_hook(
        lambda _m, _i, o: o.requires_grad_(True) if (isinstance(o, torch.Tensor) and not o.requires_grad) else o
    )
    m_hf.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m_hf.config.use_cache = False
    m_hf.train()

    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(heal_ids.shape[0])
    ptr = 0
    peak_vram_mb = 0.0
    t_train = time.time()
    torch.cuda.reset_peak_memory_stats()

    for step in range(1, args.steps + 1):
        if step <= args.warmup:
            mult = step / max(args.warmup, 1)
        else:
            prog = (step - args.warmup) / max(args.steps - args.warmup, 1)
            mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        cur_lr = args.lr * mult
        opt.param_groups[0]["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)

        skl = 0.0
        for _ in range(args.acc):
            idx = order[ptr : ptr + args.mbs]
            ptr += args.mbs
            x = heal_ids[idx].to("cuda:0")
            tv = tv_all[idx].to("cuda:0", dtype=torch.float32)
            ti = ti_all[idx].to("cuda:0", dtype=torch.long)
            pt = pt_all[idx].to("cuda:0", dtype=torch.float32)
            logits = m_hf(input_ids=x, use_cache=False).logits[:, :-1, :].float()
            l_kl = _topk_tail_kl(logits, tv, ti, pt)
            if not torch.isfinite(l_kl):
                raise RuntimeError(f"Non-finite KL loss at step {step}: {l_kl.item()}")
            (l_kl / args.acc).backward()
            skl += float(l_kl.item()) / args.acc

        # Exact L2 anchor toward 1.0 over all trainable scale parameters once per step
        anchor_val = 0.0
        if args.anchor_lambda > 0.0:
            anc_sum = sum(((p - 1.0) ** 2).sum() for p in params)
            l_anc = args.anchor_lambda * (anc_sum / float(n_train))
            l_anc.backward()
            anchor_val = float(l_anc.item())

        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0).item())
        if not math.isfinite(gn):
            raise RuntimeError(f"Non-finite grad norm at step {step}: {gn}")
        if step == 1:
            assert gn > 0.0, "Zero gradient norm at step 1!"
        opt.step()
        with torch.no_grad():
            for p in params:
                p.clamp_(args.clamp_lo, args.clamp_hi)

        peak_vram_mb = max(peak_vram_mb, torch.cuda.max_memory_allocated() / (1024**2))
        if step in (1, 2, 4) or step % 4 == 0 or step == args.steps:
            train_curve.append({
                "step": step,
                "train_kl": round(skl, 5),
                "anchor": round(anchor_val, 7),
                "gn": round(gn, 4),
                "lr": round(cur_lr, 7),
                "elapsed_sec": round(time.time() - t_train, 1),
            })
            print(
                f"  [{args.tag}] step {step:2d}/{args.steps} | kl={skl:.5f} anc={anchor_val:.2e} gn={gn:.4f} lr={cur_lr:.2e} ({time.time() - t_train:.1f}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            vkl = _eval_generic_val_kl_hf(m_hf, tev)
            improved = vkl < best_val_kl
            val_curve.append({"step": step, "val_kl": round(vkl, 5), "improved": bool(improved)})
            mark = " *BEST*" if improved else ""
            print(f"  [Val KL step {step:2d}] {vkl:.5f} (delta={vkl - val_kl_0:+.5f}){mark}", flush=True)
            if improved:
                best_val_kl = vkl
                best_step = step
                best_scales = {
                    w.key: (w.scale_in.detach().cpu().clone(), w.scale_out.detach().cpu().clone())
                    for w in wraps
                }

    train_elapsed = round(time.time() - t_train, 1)
    if best_step == 0 or best_val_kl >= val_kl_0:
        print(f"[WARNING] No Val KL improvement found (val_kl_0={val_kl_0:.5f}, best={best_val_kl:.5f} at step {best_step}).", flush=True)

    # Free training graph & model BEFORE export + native reload check
    emb_hook.remove()
    m_hf.gradient_checkpointing_disable()
    del opt, wraps, params, m_hf
    _free()

    # 5. Export + Exact +0 B & Bitwise Verification
    print(f"\n[Export] Folding best_step={best_step} (val_kl={best_val_kl:.5f}) into FP16 suh/svh -> {args.out_dir}", flush=True)
    export_stats = _export_and_verify_zero_byte(args.src_dir, args.out_dir, best_scales)
    print(
        f"[Export Verified] src={export_stats['src_bytes']:,} B | out={export_stats['out_bytes']:,} B | delta={export_stats['delta_bytes']:+d} B | "
        f"modified={export_stats['modified_tensors']} | untouched_eq={export_stats['untouched_bitwise_equal']} | "
        f"scale=[{export_stats['scale_min']:.4f}, p01={export_stats['scale_p01']:.4f}, mean={export_stats['scale_mean']:.4f}, p99={export_stats['scale_p99']:.4f}, {export_stats['scale_max']:.4f}]",
        flush=True,
    )

    # 6. Unmodified Native ExLlamaV3 Reload Parity Smoke Check on held-out generic Val KL
    print("[Native Reload Check] Measuring unmodified ExLlamaV3 generic Val KL on src and healed...", flush=True)
    native_src_kl = _eval_generic_val_kl_native_exl3(args.src_dir, tev)
    native_out_kl = _eval_generic_val_kl_native_exl3(args.out_dir, tev)
    native_diff_vs_hf = abs(native_out_kl - best_val_kl)
    print(
        f"[Native EXL3 Val KL] src={native_src_kl:.5f} -> healed={native_out_kl:.5f} (delta={native_out_kl - native_src_kl:+.5f}) | "
        f"|native_healed - hf_best|={native_diff_vs_hf:.5f}",
        flush=True,
    )
    assert native_diff_vs_hf <= 0.03, f"Native EXL3 Val KL diverges from HF-EXL3 best by {native_diff_vs_hf:.5f} > 0.03!"

    record = {
        "tag": args.tag,
        "src_dir": args.src_dir,
        "out_dir": args.out_dir,
        "cleanroom_heal_sha256": heal_sha,
        "cleanroom_verified": True,
        "config": {
            "steps": args.steps,
            "warmup": args.warmup,
            "lr": args.lr,
            "mbs": args.mbs,
            "acc": args.acc,
            "anchor_lambda": args.anchor_lambda,
            "clamp_lo": args.clamp_lo,
            "clamp_hi": args.clamp_hi,
            "eval_every": args.eval_every,
            "seed": args.seed,
            "lm_head_frozen": True,
            "rmsnorms_frozen": True,
            "routers_frozen": True,
            "shortconv_kernels_frozen": True,
            "trellis_frozen": True,
            "embed_tokens_frozen": True,
            "trainable_params": int(n_train),
        },
        "hf_val_kl_0": round(val_kl_0, 5),
        "hf_best_val_kl": round(best_val_kl, 5),
        "hf_val_kl_delta": round(best_val_kl - val_kl_0, 5),
        "best_step": int(best_step),
        "native_exl3_val_kl_src": round(native_src_kl, 5),
        "native_exl3_val_kl_healed": round(native_out_kl, 5),
        "native_exl3_val_kl_delta": round(native_out_kl - native_src_kl, 5),
        "native_vs_hf_abs_diff": round(native_diff_vs_hf, 5),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "train_elapsed_sec": train_elapsed,
        "total_elapsed_sec": round(time.time() - t_start, 1),
        "export_stats": export_stats,
        "train_curve": train_curve,
        "val_curve": val_curve,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.log_json)), exist_ok=True)
    logs = json.load(open(args.log_json, encoding="utf-8")) if os.path.exists(args.log_json) else {}
    logs[args.tag] = record
    save_json(logs, args.log_json)
    print(f"[DONE] Saved heal log -> {args.log_json} (total {record['total_elapsed_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
