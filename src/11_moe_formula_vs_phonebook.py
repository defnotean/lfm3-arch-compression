"""Stage E2: 'Weight-Generating Formula vs. Phonebook Residual' on LiquidAI/LFM2.5-8B-A1B MoE layers.

Loads ONLY one MoE layer at a time via safetensors.safe_open (<5 GB VRAM on RTX 5080).
Compares:
  1. Linear MoBE (mean + rank-r expert basis) & D2-MoE (Tucker/HOSVD shared subspace)
  2. Nonlinear Hyper-MoE G_phi(z_e) (factored modulation + low-rank delta generator)
  3. Ultra-compact L2-resident Tile Implicit Formula f_theta(z_e, r_i, c_j)
  4. Formula + 1-bit / 2-bit Quantized Phonebook Residual
  5. Pure CALDERA (Q2 group-64 + per-expert rank-32 BF16 SVD residual) & Pure W2/W4 RTN
  6. Real RTX 5080 Blackwell compute-for-bandwidth latency microbenchmark + DGX Spark roofline
"""
import argparse
import gc
import math
import os
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from common import save_json, set_seed

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(SRC_DIR)
MOE_MODEL_ID = "LiquidAI/LFM2.5-8B-A1B"


def _quantize_groupwise_rtn(W: torch.Tensor, bits: int = 2, group_size: int = 128) -> Tuple[torch.Tensor, float]:
    """Symmetric (for >=2b) or binary sign-abs (1b) groupwise RTN returning (W_deq, eff_bpw)."""
    orig_shape = W.shape
    wf = W.reshape(-1, orig_shape[-1]).float()
    M, N = wf.shape
    pad = (group_size - (N % group_size)) % group_size
    wp = F.pad(wf, (0, pad)) if pad > 0 else wf
    g = wp.view(M, -1, group_size)

    if bits == 1:
        alpha = g.abs().mean(dim=-1, keepdim=True).clamp(min=1e-8)
        q = torch.where(g >= 0, torch.ones_like(g), -torch.ones_like(g))
        deq = (q * alpha).view(M, -1)[:, :N]
        eff_bpw = 1.0 + 16.0 / group_size
    elif bits == 2:
        # 4-level asymmetric uniform min-max quantization (optimal simple 2-bit RTN)
        mn = g.amin(dim=-1, keepdim=True)
        mx = g.amax(dim=-1, keepdim=True)
        scale = ((mx - mn) / 3.0).clamp(min=1e-8)
        q = torch.clamp(torch.round((g - mn) / scale), 0.0, 3.0)
        deq = (q * scale + mn).view(M, -1)[:, :N]
        eff_bpw = 2.0 + 32.0 / group_size
    else:
        qmax = (1 << (bits - 1)) - 1
        max_abs = g.abs().amax(dim=-1, keepdim=True)
        scale = (max_abs / qmax).clamp(min=1e-8)
        q = torch.clamp(torch.round(g / scale), -float(qmax), float(qmax))
        deq = (q * scale).view(M, -1)[:, :N]
        eff_bpw = float(bits) + 16.0 / group_size
    return deq.view(orig_shape), eff_bpw


@torch.no_grad()
def _compute_metrics(W: torch.Tensor, W_hat: torch.Tensor, X_val_list: List[torch.Tensor]) -> Dict[str, float]:
    # Weight Frobenius R^2
    w_norm2 = float((W * W).sum().item())
    err_norm2 = float(((W - W_hat) ** 2).sum().item())
    weight_r2 = 1.0 - err_norm2 / max(w_norm2, 1e-18)

    # Held-out activation-weighted output R^2
    y_norm2 = 0.0
    y_err2 = 0.0
    for e, xv in enumerate(X_val_list):
        if xv.numel() == 0:
            continue
        x = xv.to(W.device, dtype=torch.float32)
        y_true = F.linear(x, W[e])
        y_pred = F.linear(x, W_hat[e])
        y_norm2 += float((y_true * y_true).sum().item())
        y_err2 += float(((y_true - y_pred) ** 2).sum().item())
    act_r2 = 1.0 - y_err2 / max(y_norm2, 1e-18) if y_norm2 > 0 else 0.0
    return {
        "weight_r2": round(weight_r2, 5),
        "val_act_r2": round(act_r2, 5),
    }


@torch.no_grad()
def eval_linear_mobe(W: torch.Tensor, X_val: List[torch.Tensor], rank: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """W_hat_e = W_mean + sum_{k=1..rank} alpha_{e,k} B_k."""
    E, M, N = W.shape
    V = W.reshape(E, -1)
    w_mean = V.mean(dim=0, keepdim=True)
    Vc = V - w_mean
    G = (Vc @ Vc.T).double()
    evals, evecs = torch.linalg.eigh(G)
    top_u = evecs[:, -rank:].flip(1).float()  # [E, r]
    # Orthonormal basis in weight space: B = top_u^T @ Vc -> [r, M*N], coeffs = top_u * ||...||
    proj = top_u.T @ Vc                       # [r, M*N]
    Vc_hat = top_u @ proj                     # [E, M*N]
    W_hat = (w_mean + Vc_hat).view(E, M, N)
    stored_params = (1 + rank) * (M * N) + E * rank
    ratio = (E * M * N) / max(stored_params, 1)
    met = _compute_metrics(W, W_hat, X_val)
    met.update({"ratio_vs_bf16": round(ratio, 3), "eff_bpw": round(16.0 / ratio, 3), "rank": rank})
    return W_hat, met


@torch.no_grad()
def eval_tucker_d2moe(W: torch.Tensor, X_val: List[torch.Tensor], target_ratio: float) -> Dict[str, Any]:
    """D2-MoE / HOSVD shared row/col subspace: W_hat_e = W_mean + U @ C_e @ V^T."""
    E, M, N = W.shape
    w_mean = W.mean(dim=0, keepdim=True)
    Wc = W - w_mean
    # Choose balanced subspace ranks (r_m, r_n) matching target_ratio storage
    # Storage = M*N (mean) + M*r_m + N*r_n + E*r_m*r_n
    budget = (E * M * N) / target_ratio - M * N
    r_frac = 0.25
    for _ in range(12):
        rm = max(32, min(M, int(M * r_frac)))
        rn = max(32, min(N, int(N * r_frac)))
        used = M * rm + N * rn + E * rm * rn
        if used < budget:
            r_frac *= 1.15
        else:
            r_frac *= 0.88
    rm = max(32, min(M, int(M * r_frac)))
    rn = max(32, min(N, int(N * r_frac)))
    while M * rm + N * rn + E * rm * rn > budget and rm > 32 and rn > 32:
        rm = max(32, rm - 16)
        rn = max(32, rn - 16)

    # Row/col covariance modes (fast exact HOSVD!)
    G_row = torch.zeros((M, M), device=W.device, dtype=torch.float32)
    G_col = torch.zeros((N, N), device=W.device, dtype=torch.float32)
    for e in range(E):
        we = Wc[e]
        G_row.add_(we @ we.T)
        G_col.add_(we.T @ we)
    U = torch.linalg.eigh(G_row).eigenvectors[:, -rm:].flip(1)  # [M, rm]
    V = torch.linalg.eigh(G_col).eigenvectors[:, -rn:].flip(1)  # [N, rn]

    W_hat = torch.empty_like(W)
    for e in range(E):
        core = U.T @ Wc[e] @ V
        W_hat[e] = w_mean[0] + U @ core @ V.T
    stored = M * N + M * rm + N * rn + E * rm * rn
    ratio = (E * M * N) / max(stored, 1)
    met = _compute_metrics(W, W_hat, X_val)
    met.update({"ratio_vs_bf16": round(ratio, 3), "eff_bpw": round(16.0 / ratio, 3), "rm": rm, "rn": rn})
    return met


class FactoredHyperMoE(nn.Module):
    """Nonlinear Hypernetwork G_phi(z_e) generating FiLM modulation + low-rank delta on shared W_mean."""

    def __init__(self, E: int, M: int, N: int, rank: int, w_mean: torch.Tensor, z_dim: int = 64, h_dim: int = 128):
        super().__init__()
        self.E, self.M, self.N, self.rank = E, M, N, rank
        self.w_mean = nn.Parameter(w_mean.clone())
        self.z = nn.Parameter(torch.randn(E, z_dim) * 0.05)
        self.net_film = nn.Sequential(
            nn.Linear(z_dim, h_dim),
            nn.SiLU(),
            nn.Linear(h_dim, M + N),
        )
        # Learnable global delta bases mixed nonlinearly per expert!
        self.basis_A = nn.Parameter(torch.randn(M, rank) * (1.0 / math.sqrt(rank)))
        self.basis_B = nn.Parameter(torch.randn(N, rank) * (1.0 / math.sqrt(rank)))
        # Per-expert nonlinear mixing vector g_e in R^rank + optional small low-rank residual
        self.net_mix = nn.Sequential(
            nn.Linear(z_dim, h_dim),
            nn.SiLU(),
            nn.Linear(h_dim, rank),
        )

    def synthesize_expert(self, e: int) -> torch.Tensor:
        ze = self.z[e]
        film = self.net_film(ze)
        gm = 1.0 + 0.25 * torch.tanh(film[: self.M])
        gn = 1.0 + 0.25 * torch.tanh(film[self.M :])
        mix = self.net_mix(ze)
        delta = (self.basis_A * mix.unsqueeze(0)) @ self.basis_B.T
        return self.w_mean * gm.unsqueeze(1) * gn.unsqueeze(0) + delta

    def forward_expert(self, e: int, x: torch.Tensor) -> torch.Tensor:
        ze = self.z[e]
        film = self.net_film(ze)
        gm = 1.0 + 0.25 * torch.tanh(film[: self.M])
        gn = 1.0 + 0.25 * torch.tanh(film[self.M :])
        mix = self.net_mix(ze)
        y_base = F.linear(x * gn.unsqueeze(0), self.w_mean) * gm.unsqueeze(0)
        y_delta = ((x @ self.basis_B) * mix.unsqueeze(0)) @ self.basis_A.T
        return y_base + y_delta


def eval_hyper_moe(
    W: torch.Tensor,
    X_train: List[torch.Tensor],
    X_val: List[torch.Tensor],
    rank: int,
    steps: int = 350,
    lr: float = 3e-3,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    E, M, N = W.shape
    w_mean = W.mean(dim=0)
    gen = FactoredHyperMoE(E, M, N, rank=rank, w_mean=w_mean).to(W.device)
    # Precompute target outputs on train activations (fast!)
    y_train = []
    x_tr_dev = []
    with torch.no_grad():
        for e in range(E):
            if X_train[e].numel() == 0:
                x_tr_dev.append(None)
                y_train.append(None)
            else:
                xt = X_train[e].to(W.device, dtype=torch.float32)
                x_tr_dev.append(xt)
                y_train.append(F.linear(xt, W[e]))

    opt = torch.optim.AdamW(gen.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    rng = np.random.default_rng(42)
    valid_e = [e for e in range(E) if x_tr_dev[e] is not None]

    for _st in range(steps):
        opt.zero_grad(set_to_none=True)
        # Mini-batch 8 experts per step for fast smooth convergence
        chosen = rng.choice(valid_e, size=min(8, len(valid_e)), replace=False)
        loss = 0.0
        for e in chosen:
            xe = x_tr_dev[e]
            ye = y_train[e]
            yp = gen.forward_expert(int(e), xe)
            loss = loss + ((yp - ye) ** 2).mean()
        loss = loss / len(chosen)
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        W_hat = torch.stack([gen.synthesize_expert(e) for e in range(E)], dim=0)
    n_params = sum(p.numel() for p in gen.parameters())
    ratio = (E * M * N) / max(n_params, 1)
    met = _compute_metrics(W, W_hat, X_val)
    met.update({"ratio_vs_bf16": round(ratio, 3), "eff_bpw": round(16.0 / ratio, 3), "rank": rank, "gen_params": int(n_params)})
    del gen, x_tr_dev, y_train, opt
    torch.cuda.empty_cache()
    return W_hat, met


class TileImplicitFormula(nn.Module):
    """Ultra-compact L2-resident coordinate/tile MLP f_theta(z_e, row_tile, col_tile) -> (ts x ts) weights."""

    def __init__(self, E: int, n_row_tiles: int, n_col_tiles: int, tile_size: int = 64, z_dim: int = 32, c_dim: int = 16, h_dim: int = 256):
        super().__init__()
        self.tile_size = tile_size
        self.z_emb = nn.Embedding(E, z_dim)
        self.r_emb = nn.Embedding(n_row_tiles, c_dim)
        self.c_emb = nn.Embedding(n_col_tiles, c_dim)
        self.mlp = nn.Sequential(
            nn.Linear(z_dim + 2 * c_dim, h_dim),
            nn.GELU(),
            nn.Linear(h_dim, h_dim),
            nn.GELU(),
            nn.Linear(h_dim, tile_size * tile_size),
        )

    def forward(self, e_idx: torch.Tensor, r_idx: torch.Tensor, c_idx: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.z_emb(e_idx), self.r_emb(r_idx), self.c_emb(c_idx)], dim=-1)
        return self.mlp(h)


def eval_tile_implicit_formula(W: torch.Tensor, X_val: List[torch.Tensor], tile_size: int = 64, steps: int = 400) -> Dict[str, Any]:
    E, M, N = W.shape
    nr, nc = M // tile_size, N // tile_size
    # Tile W into [E, nr, nc, ts*ts]
    W_t = W[:, : nr * tile_size, : nc * tile_size].view(E, nr, tile_size, nc, tile_size).permute(0, 1, 3, 2, 4).reshape(E, nr, nc, tile_size * tile_size)
    scale = float(W_t.std().item()) + 1e-8
    net = TileImplicitFormula(E, nr, nc, tile_size=tile_size, z_dim=32, c_dim=16, h_dim=256).to(W.device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-4)

    for _st in range(steps):
        opt.zero_grad(set_to_none=True)
        be = torch.randint(0, E, (512,), device=W.device)
        br = torch.randint(0, nr, (512,), device=W.device)
        bc = torch.randint(0, nc, (512,), device=W.device)
        pred = net(be, br, bc) * scale
        tgt = W_t[be, br, bc]
        loss = ((pred - tgt) ** 2).mean()
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        W_hat = torch.zeros_like(W)
        r_grid, c_grid = torch.meshgrid(torch.arange(nr, device=W.device), torch.arange(nc, device=W.device), indexing="ij")
        rf, cf = r_grid.reshape(-1), c_grid.reshape(-1)
        for e in range(E):
            ef = torch.full_like(rf, e)
            tiles = (net(ef, rf, cf) * scale).view(nr, nc, tile_size, tile_size).permute(0, 2, 1, 3).reshape(nr * tile_size, nc * tile_size)
            W_hat[e, : nr * tile_size, : nc * tile_size] = tiles

    n_params = sum(p.numel() for p in net.parameters())
    ratio = (E * M * N) / max(n_params, 1)
    met = _compute_metrics(W, W_hat, X_val)
    met.update({"ratio_vs_bf16": round(ratio, 2), "eff_bpw": round(16.0 / ratio, 4), "gen_params": int(n_params), "gen_mb_bf16": round(n_params * 2 / 1024**2, 2)})
    del net, W_t, opt
    torch.cuda.empty_cache()
    return met


@torch.no_grad()
def eval_caldera_2b(W: torch.Tensor, X_val: List[torch.Tensor], rank: int = 32, group_size: int = 64) -> Dict[str, Any]:
    """Pure CALDERA-style: 2-bit group-64 RTN + per-expert rank-r BF16 SVD residual."""
    E, M, N = W.shape
    W_q, bpw_q = _quantize_groupwise_rtn(W, bits=2, group_size=group_size)
    R = W - W_q
    W_hat = torch.empty_like(W)
    for e in range(E):
        U, S, Vh = torch.linalg.svd(R[e], full_matrices=False)
        W_hat[e] = W_q[e] + (U[:, :rank] * S[:rank].unsqueeze(0)) @ Vh[:rank, :]
    extra_bpw = (rank * (M + N) * 16.0) / (M * N)
    eff_bpw = bpw_q + extra_bpw
    met = _compute_metrics(W, W_hat, X_val)
    met.update({"ratio_vs_bf16": round(16.0 / eff_bpw, 3), "eff_bpw": round(eff_bpw, 3), "q_bpw": round(bpw_q, 3), "svd_rank": rank})
    return met


def benchmark_blackwell_synthesis(M: int = 2048, N: int = 1792, rank: int = 64) -> Dict[str, Any]:
    """Real RTX 5080 CUDA-event latency microbenchmark comparing decode memory-read vs on-the-fly synthesis."""
    print("[E2:Bench] Running RTX 5080 Blackwell compute-for-bandwidth synthesis benchmark...", flush=True)
    device = "cuda"
    W = torch.randn(M, N, device=device, dtype=torch.bfloat16)
    W_mean = torch.randn(M, N, device=device, dtype=torch.bfloat16)
    A = torch.randn(M, rank, device=device, dtype=torch.bfloat16)
    B = torch.randn(N, rank, device=device, dtype=torch.bfloat16)
    gm = torch.ones(M, device=device, dtype=torch.bfloat16)
    gn = torch.ones(N, device=device, dtype=torch.bfloat16)
    mix = torch.randn(rank, device=device, dtype=torch.bfloat16)
    # Tiny L2-resident tile formula (64x64 tiles: 56 x 28? Use 1.2M param generator for realism)
    tile_net = TileImplicitFormula(32, M // 64, N // 64, tile_size=64, z_dim=32, c_dim=16, h_dim=256).to(device, dtype=torch.bfloat16)
    r_g, c_g = torch.meshgrid(torch.arange(M // 64, device=device), torch.arange(N // 64, device=device), indexing="ij")
    rf, cf = r_g.reshape(-1), c_g.reshape(-1)
    ef = torch.zeros_like(rf)

    def _time_fn(fn, warmup: int = 50, iters: int = 300) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(iters):
            fn()
        e1.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1) * 1000.0 / iters  # microseconds per call

    res = {}
    for B_sz in (1, 8):
        x = torch.randn(B_sz, N, device=device, dtype=torch.bfloat16)
        us_dense = _time_fn(lambda: F.linear(x, W))
        us_factored_hyper = _time_fn(lambda: F.linear(x * gn, W_mean) * gm + ((x @ B) * mix) @ A.T)
        us_materialize_hyper = _time_fn(lambda: F.linear(x, W_mean * gm.unsqueeze(1) * gn.unsqueeze(0) + (A * mix.unsqueeze(0)) @ B.T))
        us_tile_synth = _time_fn(lambda: F.linear(x, tile_net(ef, rf, cf).view(M // 64, N // 64, 64, 64).permute(0, 2, 1, 3).reshape(M, N)), warmup=20, iters=120)

        # Effective bytes read from DRAM for 1 expert (assuming W_mean stays DRAM or L2-shared across active experts)
        bytes_dense_bf16_mb = (M * N * 2) / 1e6
        bytes_w4_mb = (M * N * 0.53125) / 1e6
        bytes_hyper_delta_only_mb = ((M * rank + N * rank) * 2) / 1e6  # if W_mean shared across all 4 active experts!
        # DGX Spark sustained 220 GB/s roofline (us = MB / 220 * 1e6 -> MB * 4.545 us)
        spark_us_bf16 = bytes_dense_bf16_mb / 220_000.0 * 1e6
        spark_us_w4 = bytes_w4_mb / 220_000.0 * 1e6
        res[f"B={B_sz}"] = {
            "rtx5080_dense_bf16_us": round(us_dense, 2),
            "rtx5080_factored_hyper_us": round(us_factored_hyper, 2),
            "rtx5080_materialized_hyper_us": round(us_materialize_hyper, 2),
            "rtx5080_tile_synth_us": round(us_tile_synth, 2),
            "spark_220gbps_bf16_read_us": round(spark_us_bf16, 2),
            "spark_220gbps_w4_read_us": round(spark_us_w4, 2),
            "bytes_dense_bf16_mb": round(bytes_dense_bf16_mb, 3),
            "bytes_w4_mb": round(bytes_w4_mb, 3),
            "bytes_hyper_delta_only_mb": round(bytes_hyper_delta_only_mb, 3),
        }
        print(
            f"  [B={B_sz}] RTX5080: dense={us_dense:.1f}us | factored_hyper={us_factored_hyper:.1f}us | "
            f"mat_hyper={us_materialize_hyper:.1f}us | tile_synth={us_tile_synth:.1f}us || "
            f"Spark(220GB/s) read: BF16={spark_us_bf16:.1f}us, W4={spark_us_w4:.1f}us",
            flush=True,
        )
    return res


def analyze_layer_matrix(W_cpu: torch.Tensor, acts_list: List[torch.Tensor], tag: str) -> Dict[str, Any]:
    W = W_cpu.to("cuda", dtype=torch.float32)
    E, M, N = W.shape
    # Split each expert's captured routed tokens 75% train / 25% held-out val
    X_train, X_val = [], []
    for e in range(E):
        a = acts_list[e]
        if a.shape[0] < 8:
            X_train.append(a)
            X_val.append(a)
        else:
            split = max(4, int(a.shape[0] * 0.75))
            X_train.append(a[:split])
            X_val.append(a[split:])

    out: Dict[str, Any] = {"shape": [E, M, N]}
    print(f"\n--- [{tag}] shape={tuple(W.shape)} (val_experts={sum(1 for x in X_val if x.numel()>0)}/{E}) ---", flush=True)

    # 1. Pure quantization baselines
    for bits, gs in [(4, 128), (2, 128), (2, 64), (1, 128)]:
        Wq, bpw = _quantize_groupwise_rtn(W, bits=bits, group_size=gs)
        m = _compute_metrics(W, Wq, X_val)
        m.update({"eff_bpw": round(bpw, 3), "ratio_vs_bf16": round(16.0 / bpw, 3)})
        out[f"pure_w{bits}_g{gs}"] = m
        print(f"  pure_w{bits}_g{gs:3d} ({bpw:5.2f} bpw) | weight_R2={m['weight_r2']:+.4f} val_act_R2={m['val_act_r2']:+.4f}", flush=True)

    # 2. Pure CALDERA (Q2 g64 + per-expert rank-32 BF16 SVD)
    out["caldera_2b_r32"] = eval_caldera_2b(W, X_val, rank=32, group_size=64)
    c = out["caldera_2b_r32"]
    print(f"  caldera_2b_r32 ({c['eff_bpw']:5.2f} bpw) | weight_R2={c['weight_r2']:+.4f} val_act_R2={c['val_act_r2']:+.4f}", flush=True)

    # 3. Linear MoBE (mean + rank-r shared basis) at 2x, 3x, 4x, 8x
    mobe_4x_hat = None
    for r_label, rank in [("2x", 15), ("3x", 10), ("4x", 7), ("8x", 3)]:
        W_hat, m = eval_linear_mobe(W, X_val, rank=rank)
        out[f"mobe_{r_label}"] = m
        print(f"  mobe_{r_label} (r={rank:2d}, {m['eff_bpw']:5.2f} bpw) | weight_R2={m['weight_r2']:+.4f} val_act_R2={m['val_act_r2']:+.4f}", flush=True)
        if r_label == "4x":
            mobe_4x_hat = W_hat

    # 4. Shared-Subspace Tucker D2-MoE at 2x, 3x, 4x
    for r_label, tr in [("2x", 2.0), ("3x", 3.0), ("4x", 4.0)]:
        m = eval_tucker_d2moe(W, X_val, target_ratio=tr)
        out[f"d2moe_{r_label}"] = m
        print(f"  d2moe_{r_label} ({m['rm']}x{m['rn']}, {m['eff_bpw']:5.2f} bpw) | weight_R2={m['weight_r2']:+.4f} val_act_R2={m['val_act_r2']:+.4f}", flush=True)

    # 5. Nonlinear Factored Hyper-MoE G_phi(z_e) — pure formula (tiny storage!)
    hyper_best_hat = None
    for h_label, h_rank in [("r128", 128), ("r256", 256)]:
        W_h, mh = eval_hyper_moe(W, X_train, X_val, rank=h_rank, steps=350, lr=3e-3)
        out[f"hyper_moe_{h_label}"] = mh
        print(f"  hyper_moe_{h_label} ({mh['ratio_vs_bf16']:5.1f}x, {mh['eff_bpw']:5.3f} bpw) | weight_R2={mh['weight_r2']:+.4f} val_act_R2={mh['val_act_r2']:+.4f}", flush=True)
        hyper_best_hat = W_h

    # 6. Ultra-compact L2-resident Tile Implicit Formula f_theta(z_e, r_i, c_j)
    mt = eval_tile_implicit_formula(W, X_val, tile_size=64, steps=400)
    out["tile_implicit_formula"] = mt
    print(f"  tile_formula ({mt['ratio_vs_bf16']:5.1f}x, {mt['gen_mb_bf16']:.2f} MB) | weight_R2={mt['weight_r2']:+.4f} val_act_R2={mt['val_act_r2']:+.4f}", flush=True)

    # 7. Formula + 1-bit / 2-bit Quantized Phonebook Residual
    for fname, base_hat, base_bpw in [
        ("mobe_4x", mobe_4x_hat, out["mobe_4x"]["eff_bpw"]),
        ("hyper_r256", hyper_best_hat, out["hyper_moe_r256"]["eff_bpw"]),
    ]:
        R = W - base_hat
        for bits in (1, 2):
            Rq, r_bpw = _quantize_groupwise_rtn(R, bits=bits, group_size=128)
            m = _compute_metrics(W, base_hat + Rq, X_val)
            tot_bpw = base_bpw + r_bpw
            m.update({"formula_bpw": round(base_bpw, 3), "residual_bpw": round(r_bpw, 3), "total_bpw": round(tot_bpw, 3), "ratio_vs_bf16": round(16.0 / tot_bpw, 3)})
            out[f"{fname}_plus_res_{bits}b"] = m
            print(f"  {fname}+res{bits}b ({tot_bpw:5.2f} bpw) | weight_R2={m['weight_r2']:+.4f} val_act_R2={m['val_act_r2']:+.4f}", flush=True)

    del W
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MOE_MODEL_ID)
    parser.add_argument("--acts", default=os.path.join(PROJ_DIR, "cache", "moe_layer_acts.pt"))
    parser.add_argument("--out-dir", default=os.path.join(PROJ_DIR, "results", "phase5_moe"))
    parser.add_argument("--only-layers", default="", help="Comma-separated layer indices to refresh and merge.")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(42)
    t_all = time.time()

    st_path = hf_hub_download(args.model, "model.safetensors")
    acts = torch.load(args.acts, weights_only=False)
    out_json = os.path.join(args.out_dir, "11_formula_vs_phonebook.json")
    if args.only_layers.strip() and os.path.exists(out_json):
        import json
        results: Dict[str, Any] = json.load(open(out_json, "r", encoding="utf-8"))
        want = {int(x) for x in args.only_layers.split(",") if x.strip()}
        target_layers = [l for l in sorted(acts.keys()) if l in want]
        print(f"[E2] Refreshing layers {target_layers} and merging into existing {out_json}", flush=True)
    else:
        target_layers = sorted(acts.keys())
        results = {"model": args.model, "layers": {}, "blackwell_synthesis_bench": {}}
        print(f"[E2] Analyzing Formula vs Phonebook on layers {target_layers} (single-layer safe_open)...", flush=True)
    with safe_open(st_path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for li in target_layers:
            gu_probe = f"model.layers.{li}.feed_forward.experts.0.w1.weight"
            dn_probe = f"model.layers.{li}.feed_forward.experts.0.w2.weight"
            assert gu_probe in keys and dn_probe in keys, f"Missing expert keys for layer {li}"
            dn_w = torch.stack(
                [f.get_tensor(f"model.layers.{li}.feed_forward.experts.{e}.w2.weight") for e in range(32)],
                dim=0,
            )
            gu_w = torch.stack(
                [
                    torch.cat(
                        [
                            f.get_tensor(f"model.layers.{li}.feed_forward.experts.{e}.w1.weight"),
                            f.get_tensor(f"model.layers.{li}.feed_forward.experts.{e}.w3.weight"),
                        ],
                        dim=0,
                    )
                    for e in range(32)
                ],
                dim=0,
            )
            results["layers"][f"L{li:02d}"] = {
                "down_proj": analyze_layer_matrix(dn_w, acts[li]["h"], f"L{li:02d}.down_proj"),
                "gate_up_proj": analyze_layer_matrix(gu_w, acts[li]["x"], f"L{li:02d}.gate_up_proj"),
            }
            del dn_w, gu_w
            save_json(results, os.path.join(args.out_dir, "11_formula_vs_phonebook.json"))

    if not args.only_layers.strip() or not results.get("blackwell_synthesis_bench"):
        results["blackwell_synthesis_bench"] = benchmark_blackwell_synthesis(M=2048, N=1792, rank=64)
    results["elapsed_sec"] = round(time.time() - t_all, 1)
    save_json(results, out_json)

    # Write markdown summary
    lines = [
        "# Stage E2: Weight-Generating Formula vs. Phonebook Residual (`LiquidAI/LFM2.5-8B-A1B`)",
        "",
        "| Layer / Matrix | Method | Eff bpw | Ratio vs BF16 | Weight R² | Held-Out Val Act R² |",
        "|---|---|---:|---:|---:|---:|",
    ]
    key_order = [
        "pure_w4_g128", "pure_w2_g64", "caldera_2b_r32",
        "mobe_2x", "mobe_4x", "d2moe_4x",
        "hyper_moe_r256", "tile_implicit_formula",
        "mobe_4x_plus_res_1b", "mobe_4x_plus_res_2b",
        "hyper_r256_plus_res_1b", "hyper_r256_plus_res_2b",
    ]
    for lk, ld in results["layers"].items():
        for mk in ("down_proj", "gate_up_proj"):
            md = ld[mk]
            for meth in key_order:
                if meth not in md:
                    continue
                d = md[meth]
                bpw = d.get("total_bpw", d.get("eff_bpw", 0))
                lines.append(
                    f"| `{lk}.{mk}` | `{meth}` | {bpw:.3f} | {d.get('ratio_vs_bf16','-')}x | {d['weight_r2']:+.4f} | {d['val_act_r2']:+.4f} |"
                )
    md_path = os.path.join(args.out_dir, "11_formula_vs_phonebook_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[saved] {md_path} | Total elapsed={results['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
