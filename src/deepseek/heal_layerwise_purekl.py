"""Multi-shard single-GPU (<20 GB VRAM) layer-wise cosine-safe +0 B suh/svh healer for DeepSeek EXL3.

Provides two production-ready primitives:
  1. `optimize_linear_scales_cosine_safe`: optimizes FP32 multiplicative scales (scale_in, scale_out)
     folded into FP16 suh/svh with anchored weight decay (anchor_wd=5.0) and tight clamps ([0.80, 1.25]),
     accepting updates ONLY when held-out generic validation loss strictly improves.
  2. `patch_exl3_shards_zero_byte`: patches single-shard OR sharded `model.safetensors.index.json`
     checkpoints atomically on disk, asserting EXACT +0 byte delta on every shard AND bitwise SHA-256
     identity of every untouched tensor (trellis, mul1, RMSNorm, routers, embeddings, lm_head).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from .spark_memory_guard import assert_headroom, smooth_unload

# Exact 46 tensors modified by DealignAI UNCENSORED abliteration (layers 12-34):
# strictly frozen during +0 B Pure-KL healing so refusal removal stays bitwise intact.
DEALIGNAI_ABLITERATION_KEYS_RE = re.compile(
    r"^(?:model\.)?layers\.(1[2-9]|2[0-9]|3[0-4])\.(attn\.wo_b|ffn\.shared_experts\.w2)$"
)

FORBIDDEN_CLEANROOM_MARKERS = (
    "####",
    "secret passkey",
    "magic number is",
    "critical outage detected on service",
)


def _tensor_sha256(t: torch.Tensor) -> str:
    raw = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def verify_cleanroom_texts(texts: List[str]) -> Dict[str, Any]:
    hits = 0
    for txt in texts:
        low = txt.lower()
        if any(m in low for m in FORBIDDEN_CLEANROOM_MARKERS):
            hits += 1
    if hits > 0:
        raise ValueError(f"Clean-room violation: detected {hits} forbidden benchmark/passkey markers!")
    return {"cleanroom_verified": True, "num_texts": len(texts), "forbidden_hits": 0}


def optimize_linear_scales_cosine_safe(
    w_deq: torch.Tensor,
    x_train: torch.Tensor,
    y_train_ref: torch.Tensor,
    x_val: torch.Tensor,
    y_val_ref: torch.Tensor,
    steps: int = 32,
    lr: float = 8e-3,
    anchor_wd: float = 5.0,
    clamp_lo: float = 0.80,
    clamp_hi: float = 1.25,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Optimize FP32 (scale_in, scale_out) for a quantized linear layer against teacher outputs.

    Linear math:
        y_hat = ((x * scale_in) @ w_deq.T) * scale_out
    where `scale_in` folds algebraically into `suh` and `scale_out` folds into `svh` (+0 bytes!).
    """
    dev = w_deq.device
    w = w_deq.detach().float()
    xt, yt = x_train.detach().float().to(dev), y_train_ref.detach().float().to(dev)
    xv, yv = x_val.detach().float().to(dev), y_val_ref.detach().float().to(dev)

    out_f, in_f = w.shape
    scale_in = nn.Parameter(torch.ones(in_f, device=dev, dtype=torch.float32))
    scale_out = nn.Parameter(torch.ones(out_f, device=dev, dtype=torch.float32))
    opt = torch.optim.Adam([scale_in, scale_out], lr=lr)

    with torch.no_grad():
        y0 = xv @ w.T
        val_mse_0 = float(F.mse_loss(y0, yv).item())
        cos_0 = float(F.cosine_similarity(y0.reshape(-1), yv.reshape(-1), dim=0).item())

    best_val_mse = val_mse_0
    best_cos = cos_0
    best_in = torch.ones(in_f, dtype=torch.float32)
    best_out = torch.ones(out_f, dtype=torch.float32)
    best_step = 0

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        yh = ((xt * scale_in) @ w.T) * scale_out
        rec_loss = F.mse_loss(yh, yt)
        anchor_loss = anchor_wd * 0.5 * (((scale_in - 1.0) ** 2).mean() + ((scale_out - 1.0) ** 2).mean())
        loss = rec_loss + anchor_loss
        loss.backward()
        opt.step()
        with torch.no_grad():
            scale_in.clamp_(clamp_lo, clamp_hi)
            scale_out.clamp_(clamp_lo, clamp_hi)
            yv_hat = ((xv * scale_in) @ w.T) * scale_out
            vmse = float(F.mse_loss(yv_hat, yv).item())
            if vmse < best_val_mse:
                best_val_mse = vmse
                best_cos = float(F.cosine_similarity(yv_hat.reshape(-1), yv.reshape(-1), dim=0).item())
                best_in = scale_in.detach().cpu().clone()
                best_out = scale_out.detach().cpu().clone()
                best_step = step

    stats = {
        "best_step": int(best_step),
        "val_mse_0": round(val_mse_0, 7),
        "val_mse_best": round(best_val_mse, 7),
        "val_mse_drop_pct": round(100.0 * (val_mse_0 - best_val_mse) / max(val_mse_0, 1e-12), 3),
        "val_cos_0": round(cos_0, 6),
        "val_cos_best": round(best_cos, 6),
        "scale_in_min": round(float(best_in.min().item()), 5),
        "scale_in_max": round(float(best_in.max().item()), 5),
        "scale_out_min": round(float(best_out.min().item()), 5),
        "scale_out_max": round(float(best_out.max().item()), 5),
    }
    return best_in, best_out, stats


def _resolve_shard_map(model_dir: str) -> Tuple[List[str], Dict[str, str]]:
    """Return ordered shard filenames and tensor_key -> shard_filename map."""
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    single_path = os.path.join(model_dir, "model.safetensors")
    if os.path.isfile(idx_path):
        idx = json.load(open(idx_path, encoding="utf-8"))
        wmap = idx["weight_map"]
        shards = sorted(set(wmap.values()))
        return shards, wmap
    if os.path.isfile(single_path):
        with safe_open(single_path, framework="pt", device="cpu") as f:
            wmap = {k: "model.safetensors" for k in f.keys()}
        return ["model.safetensors"], wmap
    raise FileNotFoundError(f"Neither model.safetensors.index.json nor model.safetensors found in {model_dir}")


def patch_exl3_shards_zero_byte(
    model_dir: str,
    scale_updates: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    verify_bitwise: bool = True,
) -> Dict[str, Any]:
    """Fold FP32 (scale_in, scale_out) into FP16 suh/svh in-place across 1 or N safetensors shards.

    Asserts:
      - Exact +0 byte delta on every modified shard file.
      - Bitwise SHA-256 equality on every untouched tensor inside every modified shard.
    """
    shards, wmap = _resolve_shard_map(model_dir)
    touched_by_shard: Dict[str, List[str]] = {}
    for base_key in scale_updates:
        for suffix in (".suh", ".svh"):
            tk = f"{base_key}{suffix}"
            if tk in wmap:
                touched_by_shard.setdefault(wmap[tk], []).append(tk)

    modified_tensors = 0
    untouched_checked = 0
    shard_reports: List[Dict[str, Any]] = []

    for shard_name in shards:
        shard_keys = touched_by_shard.get(shard_name)
        if not shard_keys:
            continue
        shard_path = os.path.join(model_dir, shard_name)
        src_bytes = os.path.getsize(shard_path)
        tensors: Dict[str, torch.Tensor] = {}
        untouched_hashes: Dict[str, str] = {}
        metadata: Dict[str, str] = {}

        with safe_open(shard_path, framework="pt", device="cpu") as f:
            md = f.metadata()
            if md:
                metadata = dict(md)
            for k in f.keys():
                t = f.get_tensor(k)
                if k in shard_keys:
                    if k.endswith(".suh"):
                        base_key = k[: -len(".suh")]
                        s_vec = scale_updates[base_key][0].detach().cpu().float()
                    else:
                        base_key = k[: -len(".svh")]
                        s_vec = scale_updates[base_key][1].detach().cpu().float()
                    assert t.numel() == s_vec.numel(), f"Shape mismatch for {k}: {t.shape} vs {s_vec.shape}"
                    new_t = (t.float() * s_vec.reshape(t.shape)).to(t.dtype).contiguous()
                    tensors[k] = new_t
                    modified_tensors += 1
                else:
                    tensors[k] = t
                    if verify_bitwise:
                        untouched_hashes[k] = _tensor_sha256(t)

        tmp_path = shard_path + ".tmp_patch"
        save_file(tensors, tmp_path, metadata=metadata or None)
        out_bytes = os.path.getsize(tmp_path)
        delta_bytes = out_bytes - src_bytes
        if delta_bytes != 0:
            os.remove(tmp_path)
            raise RuntimeError(f"Non-zero byte delta on {shard_name}: {src_bytes} -> {out_bytes} ({delta_bytes:+d} B)")

        if verify_bitwise:
            with safe_open(tmp_path, framework="pt", device="cpu") as f:
                for k, old_hash in untouched_hashes.items():
                    new_hash = _tensor_sha256(f.get_tensor(k))
                    if new_hash != old_hash:
                        os.remove(tmp_path)
                        raise RuntimeError(f"Untouched tensor mutated in {shard_name}: {k}")
                    untouched_checked += 1

        os.replace(tmp_path, shard_path)
        shard_reports.append({
            "shard": shard_name,
            "src_bytes": int(src_bytes),
            "out_bytes": int(out_bytes),
            "delta_bytes": int(delta_bytes),
            "modified_tensors": len(shard_keys),
            "untouched_bitwise_equal": len(untouched_hashes) if verify_bitwise else None,
        })

    return {
        "total_shards": len(shards),
        "modified_shards": len(shard_reports),
        "modified_tensors": int(modified_tensors),
        "untouched_bitwise_equal": int(untouched_checked),
        "all_delta_bytes_zero": all(r["delta_bytes"] == 0 for r in shard_reports),
        "shards": shard_reports,
    }


def _load_heal_state(path: str) -> Dict[str, Any]:
    if os.path.isfile(path):
        return json.load(open(path, encoding="utf-8"))
    return {"completed_layers": [], "layer_reports": {}}


def _save_heal_state(path: str, state: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def heal_checkpoint_layerwise(
    quant_dir: str,
    state_path: str,
    start_layer: int = 0,
    end_layer: Optional[int] = None,
    resume: bool = True,
    steps: int = 32,
    lr: float = 8e-3,
    anchor_wd: float = 5.0,
    clamp_lo: float = 0.80,
    clamp_hi: float = 1.25,
    activations_dir: Optional[str] = None,
    dry_run: bool = False,
    preserve_abliteration: bool = True,
    min_free_ram_gb: float = 20.0,
    skip_headroom_check: bool = False,
) -> Dict[str, Any]:
    """Stream-heal EXL3 suh/svh scales one transformer layer at a time with +0 B shard patching.

    When `activations_dir` contains per-layer calibration tensors (`layer_<N>.pt` mapping
    `module_key -> {w_deq, x_train, y_train_ref, x_val, y_val_ref}`), runs cosine-safe optimization
    on each module, skips all 46 DealignAI abliteration tensors when `preserve_abliteration=True`,
    checks RAM/disk headroom before each layer, smoothly unloads after every layer, and checkpoints
    `heal_state.json` so disconnects never lose progress.
    """
    shards, wmap = _resolve_shard_map(quant_dir)
    layer_re = re.compile(r"(?:model\.)?layers\.(\d+)\.")
    discovered_layers = sorted({int(m.group(1)) for k in wmap if (m := layer_re.search(k))})
    if end_layer is not None:
        discovered_layers = [l for l in discovered_layers if start_layer <= l <= end_layer]
    else:
        discovered_layers = [l for l in discovered_layers if l >= start_layer]

    state = _load_heal_state(state_path) if resume else {"completed_layers": [], "layer_reports": {}}
    done_set = set(state.get("completed_layers", []))

    if dry_run or activations_dir is None:
        plan_info = {
            "mode": "dry_run" if dry_run else "awaiting_activations_dir",
            "quant_dir": quant_dir,
            "total_shards": len(shards),
            "layers_scheduled": discovered_layers,
            "already_completed": sorted(done_set),
            "preserve_abliteration": bool(preserve_abliteration),
            "min_free_ram_gb": float(min_free_ram_gb),
            "hyperparams": {
                "steps": steps,
                "lr": lr,
                "anchor_wd": anchor_wd,
                "clamp": [clamp_lo, clamp_hi],
            },
        }
        state["last_plan"] = plan_info
        _save_heal_state(state_path, state)
        return plan_info

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    for l_idx in discovered_layers:
        if resume and l_idx in done_set:
            print(f"  [SKIP] layer {l_idx} already healed", flush=True)
            continue
        act_file = os.path.join(activations_dir, f"layer_{l_idx}.pt")
        if not os.path.isfile(act_file):
            print(f"  [SKIP] missing activation pack {act_file}", flush=True)
            continue
        if not skip_headroom_check:
            assert_headroom(min_free_ram_gb=min_free_ram_gb, min_free_disk_gb=10.0, disk_path=quant_dir)

        pack = torch.load(act_file, weights_only=False)
        updates: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        mod_stats: Dict[str, Any] = {}
        skipped_abliteration: List[str] = []
        for mod_key, rec in pack.items():
            if preserve_abliteration and DEALIGNAI_ABLITERATION_KEYS_RE.match(mod_key):
                skipped_abliteration.append(mod_key)
                continue
            s_in, s_out, st = optimize_linear_scales_cosine_safe(
                w_deq=rec["w_deq"].to(device),
                x_train=rec["x_train"],
                y_train_ref=rec["y_train_ref"],
                x_val=rec["x_val"],
                y_val_ref=rec["y_val_ref"],
                steps=steps,
                lr=lr,
                anchor_wd=anchor_wd,
                clamp_lo=clamp_lo,
                clamp_hi=clamp_hi,
            )
            mod_stats[mod_key] = st
            if st["best_step"] > 0:
                updates[mod_key] = (s_in, s_out)

        patch_rep = patch_exl3_shards_zero_byte(quant_dir, updates, verify_bitwise=True) if updates else {"modified_tensors": 0, "all_delta_bytes_zero": True}
        state.setdefault("completed_layers", []).append(int(l_idx))
        state.setdefault("layer_reports", {})[str(l_idx)] = {
            "updated_modules": len(updates),
            "skipped_abliteration_keys": skipped_abliteration,
            "patch_report": patch_rep,
            "module_stats": mod_stats,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        _save_heal_state(state_path, state)
        del pack, updates
        smooth_unload(disk_path=quant_dir)
        print(
            f"  [DONE] layer {l_idx}: patched={state['layer_reports'][str(l_idx)]['updated_modules']} | "
            f"frozen_ablit={len(skipped_abliteration)} | +0B={patch_rep['all_delta_bytes_zero']}",
            flush=True,
        )

    return state


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-shard single-GPU layer-wise cosine-safe +0 B EXL3 healer")
    ap.add_argument("--quant-dir", required=True)
    ap.add_argument("--state-json", default=None)
    ap.add_argument("--activations-dir", default=None)
    ap.add_argument("--start-layer", type=int, default=0)
    ap.add_argument("--end-layer", type=int, default=None)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--lr", type=float, default=8e-3)
    ap.add_argument("--anchor-wd", type=float, default=5.0)
    ap.add_argument("--clamp-lo", type=float, default=0.80)
    ap.add_argument("--clamp-hi", type=float, default=1.25)
    ap.add_argument("--no-preserve-abliteration", action="store_true")
    ap.add_argument("--min-free-ram-gb", type=float, default=20.0)
    ap.add_argument("--skip-headroom-check", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    st_path = args.state_json or os.path.join(args.quant_dir, "heal_state.json")
    rep = heal_checkpoint_layerwise(
        quant_dir=args.quant_dir,
        state_path=st_path,
        start_layer=args.start_layer,
        end_layer=args.end_layer,
        resume=args.resume,
        steps=args.steps,
        lr=args.lr,
        anchor_wd=args.anchor_wd,
        clamp_lo=args.clamp_lo,
        clamp_hi=args.clamp_hi,
        activations_dir=args.activations_dir,
        dry_run=args.dry_run,
        preserve_abliteration=not args.no_preserve_abliteration,
        min_free_ram_gb=args.min_free_ram_gb,
        skip_headroom_check=args.skip_headroom_check,
    )
    print(json.dumps(rep if args.dry_run or args.activations_dir is None else {"completed_layers": rep["completed_layers"]}, indent=2))


if __name__ == "__main__":
    main()
