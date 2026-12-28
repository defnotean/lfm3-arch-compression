"""Hadamard Incoherence Rotation + 2D Vector/Trellis-style Quantization (EXL3/FITQ-grade) & Knapsack Allocator."""
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

BIT_SPECS: Dict[float, Tuple[int, int, int]] = {
    # bits_per_weight: (vec_dim d, nbits_per_index, codebook_size K)
    1.5: (2, 3, 8),
    2.0: (2, 4, 16),
    2.04: (4, 8, 256),  # 4D-VQ exact 2.00 bpw (1 uint8 byte per 4 weights, +0.5 dB vs 2D-VQ)
    2.5: (2, 5, 32),
    3.0: (2, 6, 64),
    4.0: (1, 4, 16),
    4.02: (2, 8, 256),  # 2D-VQ exact 4.00 bpw (1 uint8 byte per 2 weights, +2.38 dB vs 1D 4-bit)
}

_HADAMARD_CACHE: Dict[Tuple[int, str, torch.dtype], torch.Tensor] = {}
_CODEBOOK_CACHE: Dict[float, torch.Tensor] = {}


def make_hadamard_matrix(block_size: int = 128, device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Exact orthonormal Sylvester Hadamard matrix H_n (H @ H.T == I)."""
    assert block_size > 0 and (block_size & (block_size - 1)) == 0, f"block_size must be power of 2, got {block_size}"
    key = (block_size, str(device), dtype)
    if key in _HADAMARD_CACHE:
        return _HADAMARD_CACHE[key]
    H = torch.tensor([[1.0]], dtype=torch.float32)
    while H.shape[0] < block_size:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    H = (H / math.sqrt(block_size)).to(device=device, dtype=dtype).contiguous()
    _HADAMARD_CACHE[key] = H
    return H


def make_sign_flip(dim: int, seed: int = 42, device: str | torch.device = "cpu") -> torch.Tensor:
    """Deterministic per-layer random sign flip vector in {-1, +1} (int8)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    bits = torch.randint(0, 2, (dim,), generator=g, dtype=torch.int8)
    s = (bits * 2 - 1).to(device=device)
    return s.contiguous()


def fwht_block(x: torch.Tensor, H_blk: torch.Tensor) -> torch.Tensor:
    """Apply block-diagonal orthonormal Hadamard transform along the last dim."""
    orig_shape = x.shape
    N = orig_shape[-1]
    bs = H_blk.shape[0]
    assert N % bs == 0, f"Last dim {N} must be divisible by Hadamard block_size {bs}"
    xb = x.reshape(*orig_shape[:-1], N // bs, bs)
    out = xb @ H_blk.to(device=x.device, dtype=x.dtype)
    return out.reshape(orig_shape)


def _kmeans_lloyd(pts: torch.Tensor, K: int, iters: int = 60, seed: int = 42) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    N, d = pts.shape
    # k-means++ initialization on CPU FP32 for reproducibility
    centers = torch.empty((K, d), dtype=torch.float32)
    idx0 = int(torch.randint(0, N, (1,), generator=g).item())
    centers[0] = pts[idx0]
    min_d2 = ((pts - centers[0]) ** 2).sum(dim=-1)
    for k in range(1, K):
        probs = min_d2.clamp(min=1e-12)
        probs = probs / probs.sum()
        nxt = int(torch.multinomial(probs, 1, generator=g).item())
        centers[k] = pts[nxt]
        d2 = ((pts - centers[k]) ** 2).sum(dim=-1)
        min_d2 = torch.minimum(min_d2, d2)

    pts_dev = "cuda" if (K >= 64 and torch.cuda.is_available()) else "cpu"
    pts_w = pts.to(pts_dev)
    ctr_w = centers.to(pts_dev)
    n_iters = min(iters, 35) if K >= 128 else iters
    for _ in range(n_iters):
        # [N, K] squared Euclidean distance
        d2 = torch.cdist(pts_w, ctr_w, p=2.0).pow(2)
        assign = d2.argmin(dim=-1)
        new_c = ctr_w.clone()
        for k in range(K):
            mask = assign == k
            if bool(mask.any()):
                new_c[k] = pts_w[mask].mean(dim=0)
        shift = float((new_c - ctr_w).norm().item())
        ctr_w = new_c
        if shift < 1e-6:
            break
    centers = ctr_w.cpu()
    # Normalize so mean per-coordinate variance == 1.0 (matches RMS group scaling)
    rms = float(centers.pow(2).mean().sqrt().item())
    if rms > 1e-8:
        centers = centers / rms
    return centers.contiguous()


def get_gaussian_codebook(bits: float, device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Deterministic unit-RMS Lloyd-Max / k-means++ Gaussian codebook [K, d] for N(0, I_d)."""
    assert bits in BIT_SPECS, f"Unsupported bits={bits}; expected one of {sorted(BIT_SPECS.keys())}"
    if bits not in _CODEBOOK_CACHE:
        d, _nb, K = BIT_SPECS[bits]
        g = torch.Generator(device="cpu").manual_seed(42 + int(bits * 100))
        # Large antithetic sample guarantees near-exact symmetry around 0
        half = torch.randn((32768, d), generator=g, dtype=torch.float32)
        pts = torch.cat([half, -half], dim=0)
        cb = _kmeans_lloyd(pts, K=K, iters=50, seed=42 + int(bits * 100))
        _CODEBOOK_CACHE[bits] = cb
    return _CODEBOOK_CACHE[bits].to(device=device, dtype=dtype).clone()


def pack_nbits(idx: torch.Tensor, nbits: int) -> Tuple[torch.Tensor, int]:
    """Pack integer indices in [0, 2^nbits - 1] tightly into contiguous uint8 (8 indices -> nbits bytes)."""
    assert 1 <= nbits <= 8, f"nbits must be in [1, 8], got {nbits}"
    flat = idx.reshape(-1).to(torch.int64)
    orig_len = int(flat.numel())
    if nbits == 8:
        return flat.to(torch.uint8).contiguous(), orig_len
    rem = orig_len % 8
    if rem != 0:
        flat = F.pad(flat, (0, 8 - rem))
    n_blk = flat.numel() // 8
    g = flat.view(n_blk, 8)
    word = torch.zeros((n_blk,), dtype=torch.int64, device=flat.device)
    for k in range(8):
        word = word | ((g[:, k] & ((1 << nbits) - 1)) << (k * nbits))
    out = torch.empty((n_blk, nbits), dtype=torch.uint8, device=flat.device)
    for b in range(nbits):
        out[:, b] = ((word >> (8 * b)) & 0xFF).to(torch.uint8)
    return out.reshape(-1).contiguous(), orig_len


def unpack_nbits(packed: torch.Tensor, orig_len: int, nbits: int) -> torch.Tensor:
    """Exact inverse of pack_nbits returning int64 tensor of shape [orig_len]."""
    assert 1 <= nbits <= 8
    if nbits == 8:
        return packed[:orig_len].to(torch.int64)
    if nbits == 4:
        pb = packed.to(torch.int64)
        return torch.stack([pb & 0x0F, (pb >> 4) & 0x0F], dim=-1).reshape(-1)[:orig_len]
    n_blk = packed.numel() // nbits
    pb = packed.view(n_blk, nbits).to(torch.int64)
    word = torch.zeros((n_blk,), dtype=torch.int64, device=packed.device)
    for b in range(nbits):
        word = word | (pb[:, b] << (8 * b))
    mask = (1 << nbits) - 1
    out = torch.empty((n_blk, 8), dtype=torch.int64, device=packed.device)
    for k in range(8):
        out[:, k] = (word >> (k * nbits)) & mask
    return out.reshape(-1)[:orig_len]


def _safe_cholesky_h_inv(H: torch.Tensor, damp_frac: float = 0.05) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (L_H, H_inv_upper) for damped symmetric Hessian H."""
    N = H.shape[0]
    H_sym = 0.5 * (H.float() + H.float().T)
    diag = torch.diag(H_sym)
    mean_d = float(diag.clamp(min=0.0).mean().item())
    if not math.isfinite(mean_d) or mean_d <= 1e-12:
        mean_d = 1.0
        H_sym = torch.eye(N, device=H.device, dtype=torch.float32)

    eye = torch.eye(N, device=H.device, dtype=torch.float32)
    for mult in (1.0, 2.5, 6.0, 16.0):
        damp = max(damp_frac * mult * mean_d, 1e-5)
        H_reg = H_sym + damp * eye
        try:
            L_H = torch.linalg.cholesky(H_reg)
            H_inv = torch.cholesky_inverse(L_H)
            H_inv_u = torch.linalg.cholesky(0.5 * (H_inv + H_inv.T) + 1e-6 * eye, upper=True)
            if torch.isfinite(L_H).all() and torch.isfinite(H_inv_u).all():
                return L_H, H_inv_u
        except RuntimeError:
            continue
    return eye * math.sqrt(mean_d), eye / math.sqrt(mean_d)


@torch.no_grad()
def _vq_nearest(vecs: torch.Tensor, cb: torch.Tensor, cb_norm2: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Find nearest codebook vector for vecs [M, d] against cb [K, d]. Returns (idx [M], quant [M, d])."""
    if cb_norm2 is None:
        cb_norm2 = cb.pow(2).sum(dim=-1)
    # ||v||^2 cancels across codebook entries k
    d2 = cb_norm2.unsqueeze(0) - 2.0 * (vecs @ cb.T)
    idx = d2.argmin(dim=-1)
    return idx, cb[idx]


@torch.no_grad()
def hadamard_vq_quantize(
    W_in: torch.Tensor,
    H_rot_in: Optional[torch.Tensor],
    bits: float,
    s_r: torch.Tensor,
    H_blk: torch.Tensor,
    group_size: int = 128,
    damp_frac: float = 0.05,
    block_size: int = 128,
    Hinv_precomputed: Optional[torch.Tensor] = None,
    compute_rel_err: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Hadamard-rotated Block-128 LDLQ/GPTQ 2D Vector (or 4-bit 1D) Quantization.

    Returns:
      (W_rot_deq [M, N], packed_u8, scales_f16 [M, N//group_size], codebook_f16 [K, d], rel_h_err)
    """
    dev = W_in.device
    d, nbits, _K = BIT_SPECS[bits]
    W_orig = W_in.float()
    M, N = W_orig.shape
    assert N % group_size == 0 and N % H_blk.shape[0] == 0 and N % d == 0

    W_r = fwht_block(W_orig * s_r.to(dev, dtype=torch.float32), H_blk.to(dev, dtype=torch.float32))
    W_r_ref = W_r.clone() if compute_rel_err else None
    cb = get_gaussian_codebook(bits, device=dev, dtype=torch.float32)
    cb_norm2 = cb.pow(2).sum(dim=-1)
    cb_T = cb.T.contiguous()

    if Hinv_precomputed is not None:
        H_use = H_rot_in.to(dev, dtype=torch.float32) if (H_rot_in is not None and compute_rel_err) else None
        Hinv = Hinv_precomputed.to(dev, dtype=torch.float32)
        use_gptq = True
    elif H_rot_in is not None:
        H_use = H_rot_in.to(dev, dtype=torch.float32)
        _L_H, Hinv = _safe_cholesky_h_inv(H_use, damp_frac=damp_frac)
        use_gptq = True
    else:
        H_use = None
        Hinv = None
        use_gptq = False

    n_groups = N // group_size
    scales = torch.empty((M, n_groups), dtype=torch.float32, device=dev)
    idx_all = torch.empty((M, N // d), dtype=torch.int64, device=dev)
    W_deq = torch.empty((M, N), dtype=torch.float32, device=dev)

    for i1 in range(0, N, block_size):
        i2 = min(i1 + block_size, N)
        cnt = i2 - i1
        W1 = W_r[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1) if use_gptq else None
        Hinv1 = Hinv[i1:i2, i1:i2] if use_gptq else None

        for j in range(0, cnt, d):
            col = i1 + j
            if col % group_size == 0:
                g_id = col // group_size
                g_end = min(col + group_size, N)
                sl = W1[:, j : j + (g_end - col)] if g_end <= i2 else W_r[:, col:g_end]
                sc = sl.pow(2).mean(dim=1).sqrt().clamp(min=1e-7)
                scales[:, g_id] = sc
            else:
                sc = scales[:, col // group_size]

            w_blk = W1[:, j : j + d]  # [M, d]
            inv_sc = (1.0 / sc).unsqueeze(-1)
            q_idx = (cb_norm2.unsqueeze(0) - 2.0 * ((w_blk * inv_sc) @ cb_T)).argmin(dim=-1)
            dq_blk = cb[q_idx] * sc.unsqueeze(-1)
            idx_all[:, col // d] = q_idx
            W_deq[:, col : col + d] = dq_blk

            if use_gptq:
                diff = w_blk - dq_blk  # [M, d]
                if d == 1:
                    err = diff / Hinv1[j, j].clamp(min=1e-8)
                elif d == 2:
                    a = Hinv1[j, j].clamp(min=1e-8)
                    b = Hinv1[j, j + 1]
                    c = Hinv1[j + 1, j + 1].clamp(min=1e-8)
                    e0 = diff[:, 0] / a
                    e1 = (diff[:, 1] - b * e0) / c
                    err = torch.stack([e0, e1], dim=1)
                else:
                    H_sub = Hinv1[j : j + d, j : j + d].clone()
                    H_sub.diagonal().clamp_(min=1e-8)
                    err = torch.linalg.solve_triangular(H_sub.T, diff.T, upper=False).T
                Err1[:, j : j + d] = err
                if j + d < cnt:
                    W1[:, j + d :] -= err @ Hinv1[j : j + d, j + d :]

        if use_gptq and i2 < N:
            W_r[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]

    assert torch.isfinite(W_deq).all(), "Non-finite output in hadamard_vq_quantize!"
    rel_h_err = 0.0
    if compute_rel_err and W_r_ref is not None:
        delta = W_deq - W_r_ref
        if H_use is not None:
            num = float((delta @ H_use * delta).sum().item())
            den = float((W_r_ref @ H_use * W_r_ref).sum().item()) + 1e-12
            rel_h_err = max(num, 0.0) / den
        else:
            rel_h_err = float(delta.pow(2).sum().item()) / (float(W_r_ref.pow(2).sum().item()) + 1e-12)

    packed_u8, _ = pack_nbits(idx_all, nbits)
    return W_deq, packed_u8, scales.to(torch.float16).contiguous(), cb.to(torch.float16).contiguous(), rel_h_err


@torch.no_grad()
def _caldera_aw_svd_from_L(R_in: torch.Tensor, L_H: torch.Tensor, rank: int = 16) -> Tuple[torch.Tensor, torch.Tensor]:
    R = R_in.float()
    r_norm = float(R.norm().item()) + 1e-12
    L = L_H.to(R.device, dtype=torch.float32)
    try:
        U, S, Vh = torch.linalg.svd(R @ L, full_matrices=False)
        r = min(rank, U.shape[1])
        sq = torch.sqrt(S[:r].clamp(min=0.0))
        L_fac = U[:, :r] * sq.unsqueeze(0)
        rhs = (sq.unsqueeze(1) * Vh[:r, :]).T
        R_fac = torch.linalg.solve_triangular(L.T, rhs, upper=True).T
        if torch.isfinite(L_fac).all() and torch.isfinite(R_fac).all() and float((L_fac @ R_fac).norm().item()) <= 1.5 * r_norm:
            return L_fac.contiguous(), R_fac.contiguous()
    except RuntimeError:
        pass
    U, S, Vh = torch.linalg.svd(R, full_matrices=False)
    r = min(rank, U.shape[1])
    sq = torch.sqrt(S[:r].clamp(min=0.0))
    return (U[:, :r] * sq.unsqueeze(0)).contiguous(), (sq.unsqueeze(1) * Vh[:r, :]).contiguous()


@torch.no_grad()
def caldera_aw_svd_safe(R_in: torch.Tensor, H_in: Optional[torch.Tensor], rank: int = 16, damp_frac: float = 0.05) -> Tuple[torch.Tensor, torch.Tensor]:
    """Norm-guarded activation-weighted rank-r SVD of residual R (rec_norm <= 1.5 * r_norm)."""
    R = R_in.float()
    r_norm = float(R.norm().item()) + 1e-12
    if H_in is not None:
        try:
            L_H, _ = _safe_cholesky_h_inv(H_in.to(R.device), damp_frac=damp_frac)
            U, S, Vh = torch.linalg.svd(R @ L_H, full_matrices=False)
            r = min(rank, U.shape[1])
            sq = torch.sqrt(S[:r].clamp(min=0.0))
            L_fac = U[:, :r] * sq.unsqueeze(0)
            rhs = (sq.unsqueeze(1) * Vh[:r, :]).T
            R_fac = torch.linalg.solve_triangular(L_H.T, rhs, upper=True).T
            if torch.isfinite(L_fac).all() and torch.isfinite(R_fac).all():
                if float((L_fac @ R_fac).norm().item()) <= 1.5 * r_norm:
                    return L_fac.contiguous(), R_fac.contiguous()
        except RuntimeError:
            pass
    U, S, Vh = torch.linalg.svd(R, full_matrices=False)
    r = min(rank, U.shape[1])
    sq = torch.sqrt(S[:r].clamp(min=0.0))
    return (U[:, :r] * sq.unsqueeze(0)).contiguous(), (sq.unsqueeze(1) * Vh[:r, :]).contiguous()


class _FastHVQMatmul(torch.autograd.Function):
    """Exact Hadamard-VQ linear matmul avoiding PyTorch's slow BF16 IndexBackward0 atomics."""

    @staticmethod
    def forward(
        ctx,
        x_r: torch.Tensor,
        w_packed: torch.Tensor,
        orig_idx_len: int,
        nbits: int,
        cb: torch.Tensor,
        sc: torch.Tensor,
        group_size: int,
        out_features: int,
        in_features: int,
    ) -> torch.Tensor:
        ctx.save_for_backward(x_r, w_packed, cb, sc)
        ctx.orig_idx_len = orig_idx_len
        ctx.nbits = nbits
        ctx.group_size = group_size
        ctx.out_features = out_features
        ctx.in_features = in_features
        dt = x_r.dtype
        with torch.no_grad():
            idx = unpack_nbits(w_packed, orig_idx_len, nbits)
            vals = cb.to(dt)[idx].view(out_features, in_features)
            sc_full = sc.to(dt).repeat_interleave(group_size, dim=1)
            w = vals * sc_full
            out = F.linear(x_r, w)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_r, w_packed, cb, sc = ctx.saved_tensors
        M = ctx.out_features
        N = ctx.in_features
        gs = ctx.group_size
        dt = x_r.dtype
        grad_out_dt = grad_out.to(dt)
        x_2d = x_r.reshape(-1, N)
        dy_2d = grad_out_dt.reshape(-1, M)

        with torch.no_grad():
            idx = unpack_nbits(w_packed, ctx.orig_idx_len, ctx.nbits)
            vals = cb.to(dt)[idx].view(M, N)
            sc_full = sc.to(dt).repeat_interleave(gs, dim=1)
            dx_r = None
            if ctx.needs_input_grad[0]:
                w = vals * sc_full
                dx_r = (dy_2d @ w).reshape(x_r.shape)
            d_cb = None
            d_sc = None
            if ctx.needs_input_grad[4] or ctx.needs_input_grad[5]:
                dW = dy_2d.T @ x_2d
                if ctx.needs_input_grad[5]:
                    d_sc = (dW * vals).view(M, N // gs, gs).sum(dim=-1, dtype=torch.float32).to(sc.dtype)
                if ctx.needs_input_grad[4]:
                    # FP32 index_add_ avoids ~42x slower BF16 IndexBackward0 atomic contention
                    d_vals = (dW * sc_full).reshape(-1, cb.shape[1]).float()
                    d_cb = torch.zeros_like(cb, dtype=torch.float32)
                    d_cb.index_add_(0, idx, d_vals)
                    d_cb = d_cb.to(cb.dtype)
        return dx_r, None, None, None, d_cb, d_sc, None, None, None


class HadamardVQLinear(nn.Module):
    """Real bit-packed Hadamard-rotated VQ linear with trainable codebook, scales & optional CALDERA residual."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bits: float = 2.0,
        group_size: int = 128,
        hadamard_block: int = 128,
        seed: int = 42,
        caldera_r: int = 0,
        bias: bool = False,
        param_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        assert bits in BIT_SPECS
        d, nbits, K = BIT_SPECS[bits]
        assert in_features % group_size == 0 and in_features % hadamard_block == 0 and in_features % d == 0

        self.in_features = in_features
        self.out_features = out_features
        self.bits = float(bits)
        self.vec_dim = d
        self.nbits = nbits
        self.codebook_size = K
        self.group_size = group_size
        self.hadamard_block = hadamard_block
        self.caldera_r = caldera_r
        self.orig_idx_len = out_features * (in_features // d)

        if nbits == 8:
            self.register_buffer("w_packed", torch.zeros((self.orig_idx_len,), dtype=torch.uint8))
        else:
            n_pad_blk = (self.orig_idx_len + 7) // 8
            self.register_buffer("w_packed", torch.zeros((n_pad_blk * nbits,), dtype=torch.uint8))
        self.register_buffer("s_r", make_sign_flip(in_features, seed=seed))
        self.register_buffer("H_blk", make_hadamard_matrix(hadamard_block, dtype=torch.float32), persistent=False)

        self.codebook = nn.Parameter(get_gaussian_codebook(bits, dtype=param_dtype))
        self.scales = nn.Parameter(torch.ones((out_features, in_features // group_size), dtype=param_dtype))

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=param_dtype))
        else:
            self.register_parameter("bias", None)

        if caldera_r > 0:
            self.caldera_L = nn.Parameter(torch.zeros((out_features, caldera_r), dtype=param_dtype))
            self.caldera_R = nn.Parameter(torch.zeros((caldera_r, in_features), dtype=param_dtype))
        else:
            self.register_parameter("caldera_L", None)
            self.register_parameter("caldera_R", None)

    @classmethod
    @torch.no_grad()
    def from_linear(
        cls,
        lin: nn.Linear,
        H_rot: Optional[torch.Tensor] = None,
        bits: float = 2.0,
        group_size: int = 128,
        hadamard_block: int = 128,
        seed: int = 42,
        caldera_r: int = 0,
        damp_frac: float = 0.05,
        param_dtype: torch.dtype = torch.bfloat16,
        Hinv_precomputed: Optional[torch.Tensor] = None,
        L_H_precomputed: Optional[torch.Tensor] = None,
        compute_rel_err: bool = True,
    ) -> Tuple["HadamardVQLinear", float]:
        dev = lin.weight.device
        mod = cls(
            in_features=lin.in_features,
            out_features=lin.out_features,
            bits=bits,
            group_size=group_size,
            hadamard_block=hadamard_block,
            seed=seed,
            caldera_r=caldera_r,
            bias=(lin.bias is not None),
            param_dtype=param_dtype,
        ).to(dev)
        W_deq, pk, sc_f16, cb_f16, rel_err = hadamard_vq_quantize(
            lin.weight.detach(), H_rot, bits=bits, s_r=mod.s_r, H_blk=mod.H_blk,
            group_size=group_size, damp_frac=damp_frac, block_size=hadamard_block,
            Hinv_precomputed=Hinv_precomputed, compute_rel_err=compute_rel_err,
        )
        mod.w_packed.copy_(pk)
        mod.scales.data.copy_(sc_f16.to(param_dtype))
        mod.codebook.data.copy_(cb_f16.to(param_dtype))
        if lin.bias is not None:
            mod.bias.data.copy_(lin.bias.detach().to(param_dtype))

        if caldera_r > 0:
            W_rot_orig = fwht_block(lin.weight.detach().float() * mod.s_r.float(), mod.H_blk.float())
            R_rot = W_rot_orig - W_deq
            if L_H_precomputed is not None:
                L_fac, R_fac = _caldera_aw_svd_from_L(R_rot, L_H_precomputed, rank=caldera_r)
            else:
                L_fac, R_fac = caldera_aw_svd_safe(R_rot, H_rot, rank=caldera_r, damp_frac=damp_frac)
            mod.caldera_L.data.copy_(L_fac.to(param_dtype))
            mod.caldera_R.data.copy_(R_fac.to(param_dtype))
        return mod, rel_err

    def exact_packed_bytes(self) -> int:
        """Exact serialized byte count (packed indices + FP16 scales + FP16 codebook + sign bits + BF16 CALDERA)."""
        b_idx = int(self.w_packed.numel())
        b_sc = int(self.scales.numel() * 2)
        b_cb = int(self.codebook.numel() * 2)
        b_sr = (self.in_features + 7) // 8
        b_bias = int(self.bias.numel() * 2) if self.bias is not None else 0
        b_cal = int((self.caldera_L.numel() + self.caldera_R.numel()) * 2) if self.caldera_r > 0 else 0
        return b_idx + b_sc + b_cb + b_sr + b_bias + b_cal

    def effective_bpw(self) -> float:
        return (self.exact_packed_bytes() * 8.0) / max(self.in_features * self.out_features, 1)

    @torch.no_grad()
    def pv_reassign_step(self, W_rot_orig: torch.Tensor) -> None:
        """Discrete PV-Tuning index refresh holding updated codebook & scales fixed."""
        M, N = W_rot_orig.shape
        d = self.vec_dim
        sc_full = self.scales.float().repeat_interleave(self.group_size, dim=1)
        normed = (W_rot_orig.float() / sc_full.clamp(min=1e-7)).reshape(-1, d)
        idx, _ = _vq_nearest(normed, self.codebook.float())
        pk, _ = pack_nbits(idx, self.nbits)
        self.w_packed.copy_(pk.to(self.w_packed.device))

    def _unpack_rotated_weight(self, dtype: torch.dtype) -> torch.Tensor:
        idx = unpack_nbits(self.w_packed, self.orig_idx_len, self.nbits)
        vals = self.codebook.to(dtype)[idx].view(self.out_features, self.in_features)
        sc = self.scales.to(dtype).repeat_interleave(self.group_size, dim=1)
        return vals * sc

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_dt = x.dtype
        x_r = fwht_block(x * self.s_r.to(device=x.device, dtype=x_dt), self.H_blk.to(device=x.device, dtype=x_dt))
        if torch.is_grad_enabled() and (x_r.requires_grad or self.codebook.requires_grad or self.scales.requires_grad):
            out = _FastHVQMatmul.apply(
                x_r, self.w_packed, self.orig_idx_len, self.nbits,
                self.codebook, self.scales, self.group_size, self.out_features, self.in_features,
            )
            if self.bias is not None:
                out = out + self.bias.to(x_dt)
        else:
            w_hat = self._unpack_rotated_weight(dtype=x_dt)
            out = F.linear(x_r, w_hat, self.bias.to(x_dt) if self.bias is not None else None)
        if self.caldera_r > 0 and self.caldera_L is not None:
            cal_delta = F.linear(F.linear(x_r.to(self.caldera_R.dtype), self.caldera_R), self.caldera_L).to(x_dt)
            out = out + cal_delta
        return out


def estimate_vq_bytes(in_features: int, out_features: int, bits: float, group_size: int = 128, caldera_r: int = 0) -> int:
    d, nbits, K = BIT_SPECS[bits]
    orig_idx_len = out_features * (in_features // d)
    b_idx = orig_idx_len if nbits == 8 else (((orig_idx_len + 7) // 8) * nbits)
    b_sc = out_features * (in_features // group_size) * 2
    b_cb = K * d * 2
    b_sr = (in_features + 7) // 8
    b_cal = caldera_r * (in_features + out_features) * 2 if caldera_r > 0 else 0
    return b_idx + b_sc + b_cb + b_sr + b_cal


def solve_bit_allocation(
    candidates: List[Dict[str, Any]],
    target_bytes: int,
    bit_choices: Tuple[float, ...] = (1.5, 2.0, 2.5, 3.0, 4.0),
) -> Tuple[Dict[str, float], int]:
    """Greedy marginal distortion-reduction-per-byte multiple-choice knapsack.

    Each candidate dict requires:
      - "name": str
      - "in_features": int
      - "out_features": int
      - "distortions": Dict[float, float] (weighted distortion at each bit choice, lower = better)
      - optional "caldera_r": int (default 0)
    Returns (allocation {name: bits}, total_bytes) with total_bytes <= target_bytes.
    """
    sorted_bits = sorted(bit_choices)
    alloc: Dict[str, float] = {}
    byte_map: Dict[str, Dict[float, int]] = {}
    total_bytes = 0

    for c in candidates:
        nm = c["name"]
        cr = int(c.get("caldera_r", 0))
        bmap = {b: estimate_vq_bytes(c["in_features"], c["out_features"], b, caldera_r=cr) for b in sorted_bits}
        byte_map[nm] = bmap
        alloc[nm] = sorted_bits[0]
        total_bytes += bmap[sorted_bits[0]]

    if total_bytes > target_bytes:
        return alloc, total_bytes

    cand_by_name = {c["name"]: c for c in candidates}
    while True:
        best_gain = 0.0
        best_move: Optional[Tuple[str, float, int]] = None
        for nm, cur_b in alloc.items():
            idx = sorted_bits.index(cur_b)
            if idx + 1 >= len(sorted_bits):
                continue
            cur_d = float(cand_by_name[nm]["distortions"][cur_b])
            cur_by = byte_map[nm][cur_b]
            for nxt_b in sorted_bits[idx + 1 :]:
                d_by = byte_map[nm][nxt_b] - cur_by
                if d_by <= 0 or total_bytes + d_by > target_bytes:
                    continue
                d_dist = cur_d - float(cand_by_name[nm]["distortions"][nxt_b])
                if d_dist <= 0:
                    continue
                gain = d_dist / d_by
                if gain > best_gain:
                    best_gain = gain
                    best_move = (nm, nxt_b, d_by)
        if best_move is None:
            break
        nm, nxt_b, d_by = best_move
        alloc[nm] = nxt_b
        total_bytes += d_by

    return alloc, total_bytes


class PackedHadamardVQExperts(nn.Module):
    """MoE expert bank storing per-expert HadamardVQLinear (mixed-precision + optional CALDERA) projections.

    Uses an exact hit-expert loop with optional TEAL contextual sparsity and out-of-place index_add
    so autograd and gradient checkpointing work safely on GPU.
    """

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        gu_projs: List[HadamardVQLinear],
        dn_projs: List[HadamardVQLinear],
        act_fn=F.silu,
    ):
        super().__init__()
        assert len(gu_projs) == num_experts and len(dn_projs) == num_experts
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.act_fn = act_fn
        self.teal_sparsity = 0.0
        self.gu_projs = nn.ModuleList(gu_projs)
        self.dn_projs = nn.ModuleList(dn_projs)

    def exact_packed_bytes(self) -> int:
        return sum(m.exact_packed_bytes() for m in self.gu_projs) + sum(m.exact_packed_bytes() for m in self.dn_projs)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        out_dt = hidden_states.dtype
        final_hidden_states = torch.zeros_like(hidden_states)

        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for e_t in expert_hit:
            e = int(e_t[0].item())
            if e == self.num_experts:
                continue
            with torch.no_grad():
                top_k_pos, token_idx = torch.where(expert_mask[e])
            cur_x = hidden_states[token_idx]
            tw = top_k_weights[token_idx, top_k_pos, None]

            gate, up = self.gu_projs[e](cur_x).chunk(2, dim=-1)
            cur_h = self.act_fn(gate) * up

            if self.teal_sparsity > 0.0:
                d_h = cur_h.shape[-1]
                k_drop = max(1, int(round(d_h * self.teal_sparsity)))
                if k_drop < d_h:
                    with torch.no_grad():
                        thr = torch.kthvalue(cur_h.abs().float(), k_drop, dim=-1, keepdim=True).values
                        mask = cur_h.abs().float() > thr
                    cur_h = torch.where(mask, cur_h, torch.zeros_like(cur_h))

            cur_y = self.dn_projs[e](cur_h) * tw
            final_hidden_states = final_hidden_states.index_add(0, token_idx, cur_y.to(out_dt))

        return final_hidden_states

