"""Collect clean-room YAQA-style Fisher output-Hessian diagonals (hout_diag) for ALL 2,178 linears.

Uses lfm25-exl3-3p53g-healed (99.69% hcTop1, 3.5 GB VRAM) loaded via _load_hf_exl3_bf16 so every
single routed MoE expert linear (w1, w2, w3) is exposed as an individual Exl3HfLinear module with
exact checkpoint keys. Runs 128 clean-room generic sequences (65,536 tokens), sampling targets from
the model's own softmax (exact Fisher estimator, YAQA arXiv:2505.22988) and accumulating
grad_output^2 per output channel in FP32.
"""
from __future__ import annotations

import gc
import importlib.util
import os
import sys
import time
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(SRC_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from cleanroom_audit import _tensor_sha256
from common import set_seed

from exllamav3.integration.transformers import Exl3HfLinear

EXPECTED_HEAL_SHA256 = "490713cbb5ab8d47c763edb2831bb132b26c86dea5456afbbc12b6f503381d7a"
MODEL_DIR = r"D:\lfm3-upstream\models\lfm25-exl3-3p53g-healed"
OUT_DIR = r"D:\lfm3-upstream\tmp\yaqa_diag"


def main() -> None:
    set_seed(42)
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    heal_ids = torch.load(os.path.join(PROJ_DIR, "cache", "lfm25_generic_heal_1024.pt"), weights_only=False)
    sha = _tensor_sha256(heal_ids)
    assert sha == EXPECTED_HEAL_SHA256, f"CLEAN-ROOM SHA-256 mismatch: {sha}"
    print(f"[YAQA Clean-Room] heal_ids={tuple(heal_ids.shape)} sha256={sha} (VERIFIED)", flush=True)

    spec = importlib.util.spec_from_file_location("h21", os.path.join(SRC_DIR, "21_heal_upstream_exl3_purekl.py"))
    h21 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h21)
    m_hf = h21._load_hf_exl3_bf16(MODEL_DIR)

    for p in m_hf.parameters():
        p.requires_grad_(False)

    # Accumulate FP32 sum of squared output gradients per output channel
    hout_acc: Dict[str, torch.Tensor] = {}
    handles = []
    n_targets = 0
    for name, mod in m_hf.named_modules():
        if isinstance(mod, Exl3HfLinear) and name != "lm_head":
            hout_acc[mod.key] = torch.zeros(mod.out_features, dtype=torch.float32, device="cpu")
            n_targets += 1

            def _make_hook(k: str, out_f: int):
                def _hook(_m, _gi, go):
                    g = go[0]
                    if g is not None:
                        s = g.detach().float().reshape(-1, out_f).pow(2).sum(dim=0).cpu()
                        hout_acc[k].add_(s)
                return _hook

            handles.append(mod.register_full_backward_hook(_make_hook(mod.key, mod.out_features)))

    assert n_targets == 2178, f"Expected 2178 target Exl3HfLinear modules, got {n_targets}"
    print(f"[YAQA] Registered full backward hooks on {n_targets} linears (incl. 2,112 MoE expert matrices)", flush=True)

    emb_hook = m_hf.model.embed_tokens.register_forward_hook(
        lambda _m, _i, o: o.requires_grad_(True) if (isinstance(o, torch.Tensor) and not o.requires_grad) else o
    )
    m_hf.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m_hf.config.use_cache = False
    m_hf.train()

    n_seqs = 128
    mbs = 2
    rng = np.random.default_rng(42)
    order = rng.permutation(heal_ids.shape[0])[:n_seqs]
    n_batches = n_seqs // mbs
    for bi in range(n_batches):
        idx = order[bi * mbs : (bi + 1) * mbs]
        x = heal_ids[idx].to("cuda:0")
        logits = m_hf(input_ids=x, use_cache=False).logits[:, :-1, :].float()
        B, T, V = logits.shape
        with torch.no_grad():
            probs = F.softmax(logits.reshape(-1, V), dim=-1)
            tgt = torch.multinomial(probs, num_samples=1).squeeze(-1)
        loss = F.cross_entropy(logits.reshape(-1, V), tgt)
        loss.backward()
        if (bi + 1) % 16 == 0 or (bi + 1) == n_batches:
            print(f"  [YAQA] batch {bi+1:2d}/{n_batches} | loss={loss.item():.4f} ({time.time()-t0:.1f}s)", flush=True)

    for h in handles:
        h.remove()
    emb_hook.remove()
    m_hf.gradient_checkpointing_disable()
    del m_hf
    gc.collect()
    torch.cuda.empty_cache()

    # Validate, normalize by mean (scale-invariant in YAQA), and save per-tensor safetensors
    zero_fallback = 0
    for key, vec in hout_acc.items():
        if not torch.isfinite(vec).all():
            raise RuntimeError(f"Non-finite hout_diag for {key}!")
        vec = vec.clamp(min=0.0)
        mean_v = float(vec.mean().item())
        if mean_v <= 0.0:
            vec = torch.ones_like(vec)
            zero_fallback += 1
        else:
            vec = vec / mean_v
        save_file({"hout_diag": vec.contiguous()}, os.path.join(OUT_DIR, f"{key}.safetensors"))

    print(f"[DONE] Saved {len(hout_acc)} YAQA hout_diag files -> {OUT_DIR} | zero_fallback={zero_fallback} | elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
