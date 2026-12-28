"""Real bit-packed GPTQ-2bit, Activation-Weighted CALDERA, and trainable packed MoE modules."""
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from moe_utils import unwrap_layer


# ---------------------------------------------------------------------------
# 1. Exact Real Bit-Packing / Unpacking (uint8 2b, uint8 4b, int8 8b)
# ---------------------------------------------------------------------------

def _pad_to_mult(x: torch.Tensor, mult: int) -> Tuple[torch.Tensor, int]:
    orig_n = x.shape[-1]
    rem = orig_n % mult
    if rem == 0:
        return x, orig_n
    return F.pad(x, (0, mult - rem)), orig_n


def pack_2bit_from_q(q_u8: torch.Tensor, scales_f16: torch.Tensor, zeros_f16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack integer tensor [M, N_pad] in {0,1,2,3} into [M, N_pad//4] uint8."""
    M, Np = q_u8.shape
    assert Np % 4 == 0
    q4 = q_u8.view(M, Np // 4, 4).to(torch.uint8)
    packed = q4[..., 0] | (q4[..., 1] << 2) | (q4[..., 2] << 4) | (q4[..., 3] << 6)
    return packed.contiguous(), scales_f16.contiguous(), zeros_f16.contiguous()


def pack_2bit_group(W_f32: torch.Tensor, group_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric 2-bit RTN packing [M, N] -> (packed_u8, scales_f16, zeros_f16)."""
    Wp, _ = _pad_to_mult(W_f32.float(), group_size)
    M, Np = Wp.shape
    g = Wp.view(M, -1, group_size)
    mn = g.amin(dim=-1, keepdim=True)
    mx = g.amax(dim=-1, keepdim=True)
    scale = ((mx - mn) / 3.0).clamp(min=1e-8)
    q = torch.clamp(torch.round((g - mn) / scale), 0.0, 3.0).to(torch.uint8).view(M, Np)
    return pack_2bit_from_q(q, scale.squeeze(-1).to(torch.float16), mn.squeeze(-1).to(torch.float16))


def unpack_2bit_group(
    packed_u8: torch.Tensor,
    scales_f16: torch.Tensor,
    zeros_f16: torch.Tensor,
    orig_n: int,
    group_size: int = 128,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    M = packed_u8.shape[0]
    q0 = packed_u8 & 0x03
    q1 = (packed_u8 >> 2) & 0x03
    q2 = (packed_u8 >> 4) & 0x03
    q3 = (packed_u8 >> 6) & 0x03
    q = torch.stack((q0, q1, q2, q3), dim=-1).view(M, -1, group_size).to(dtype)
    sc = scales_f16.to(dtype).unsqueeze(-1)
    zr = zeros_f16.to(dtype).unsqueeze(-1)
    return (q * sc + zr).view(M, -1)[:, :orig_n]


def pack_4bit_group(W_f32: torch.Tensor, group_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric 4-bit offset packing [M, N] -> (packed_u8, scales_f16) storing values in [-7..7] + 8."""
    Wp, _ = _pad_to_mult(W_f32.float(), group_size)
    M, Np = Wp.shape
    g = Wp.view(M, -1, group_size)
    max_abs = g.abs().amax(dim=-1, keepdim=True)
    scale = (max_abs / 7.0).clamp(min=1e-8)
    q = (torch.clamp(torch.round(g / scale), -7.0, 7.0) + 8.0).to(torch.uint8).view(M, Np // 2, 2)
    packed = (q[..., 0] | (q[..., 1] << 4)).contiguous()
    return packed, scale.squeeze(-1).to(torch.float16).contiguous()


def unpack_4bit_group(
    packed_u8: torch.Tensor,
    scales_f16: torch.Tensor,
    orig_n: int,
    group_size: int = 128,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    M = packed_u8.shape[0]
    q0 = packed_u8 & 0x0F
    q1 = (packed_u8 >> 4) & 0x0F
    q = (torch.stack((q0, q1), dim=-1).view(M, -1, group_size).to(dtype) - 8.0)
    sc = scales_f16.to(dtype).unsqueeze(-1)
    return (q * sc).view(M, -1)[:, :orig_n]


def pack_8bit_group(W_f32: torch.Tensor, group_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric 8-bit group packing [M, N] -> (q_i8, scales_f16)."""
    Wp, _ = _pad_to_mult(W_f32.float(), group_size)
    M, Np = Wp.shape
    g = Wp.view(M, -1, group_size)
    max_abs = g.abs().amax(dim=-1, keepdim=True)
    scale = (max_abs / 127.0).clamp(min=1e-8)
    q = torch.clamp(torch.round(g / scale), -127.0, 127.0).to(torch.int8).view(M, Np).contiguous()
    return q, scale.squeeze(-1).to(torch.float16).contiguous()


def unpack_8bit_rows(q_i8: torch.Tensor, scales_f16: torch.Tensor, row_ids: torch.Tensor, orig_n: int, group_size: int = 128, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    q = q_i8[row_ids].view(*row_ids.shape, -1, group_size).to(dtype)
    sc = scales_f16[row_ids].to(dtype).unsqueeze(-1)
    return (q * sc).view(*row_ids.shape, -1)[..., :orig_n]


def unpack_8bit_full(q_i8: torch.Tensor, scales_f16: torch.Tensor, orig_n: int, group_size: int = 128, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    M = q_i8.shape[0]
    q = q_i8.view(M, -1, group_size).to(dtype)
    sc = scales_f16.to(dtype).unsqueeze(-1)
    return (q * sc).view(M, -1)[:, :orig_n]


# ---------------------------------------------------------------------------
# 2. Exact Block-128 Cholesky GPTQ-2bit & Activation-Weighted CALDERA SVD
# ---------------------------------------------------------------------------

def _safe_cholesky_h_inv(H: torch.Tensor, damp_frac: float = 0.10) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (H_reg, L_H, H_inv_chol_upper) with automatic damping fallback."""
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
            # Upper Cholesky of H_inv used by GPTQ error propagation
            H_inv_u = torch.linalg.cholesky(0.5 * (H_inv + H_inv.T) + 1e-6 * eye, upper=True)
            if torch.isfinite(L_H).all() and torch.isfinite(H_inv_u).all():
                return H_reg, L_H, H_inv_u
        except RuntimeError:
            continue
    # Ultimate identity fallback (RTN)
    return eye * mean_d, eye * math.sqrt(mean_d), eye / math.sqrt(mean_d)


@torch.no_grad()
def gptq_quantize_2bit(
    W_in: torch.Tensor,
    H_in: torch.Tensor,
    group_size: int = 64,
    block_size: int = 128,
    damp_frac: float = 0.10,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Block-128 Cholesky GPTQ asymmetric 2-bit quantizer.

    Returns (W_q_deq, packed_u8, scales_f16, zeros_f16, L_H).
    """
    dev = W_in.device
    W = W_in.float().clone()
    M, N = W.shape
    H_reg, L_H, Hinv = _safe_cholesky_h_inv(H_in.to(dev), damp_frac=damp_frac)

    # Zero-activity dead columns handled cleanly by diagonal damping
    n_groups = (N + group_size - 1) // group_size
    pad_n = n_groups * group_size
    Q_int = torch.zeros((M, pad_n), dtype=torch.uint8, device=dev)
    scales = torch.empty((M, n_groups), dtype=torch.float32, device=dev)
    zeros = torch.empty((M, n_groups), dtype=torch.float32, device=dev)
    W_deq = torch.empty((M, N), dtype=torch.float32, device=dev)

    for i1 in range(0, N, block_size):
        i2 = min(i1 + block_size, N)
        cnt = i2 - i1
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]

        for j in range(cnt):
            col_idx = i1 + j
            if col_idx % group_size == 0:
                g_id = col_idx // group_size
                g_end = min(col_idx + group_size, N)
                # Compute group min/scale from current error-compensated block view
                if g_end <= i2:
                    slice_g = W1[:, j : j + (g_end - col_idx)]
                else:
                    slice_g = W[:, col_idx:g_end]
                mn = slice_g.amin(dim=1)
                mx = slice_g.amax(dim=1)
                sc = ((mx - mn) / 3.0).clamp(min=1e-8)
                scales[:, g_id] = sc
                zeros[:, g_id] = mn
            else:
                g_id = col_idx // group_size
                sc = scales[:, g_id]
                mn = zeros[:, g_id]

            w_col = W1[:, j]
            q_val = torch.clamp(torch.round((w_col - mn) / sc), 0.0, 3.0)
            dq_val = q_val * sc + mn
            Q_int[:, col_idx] = q_val.to(torch.uint8)
            W_deq[:, col_idx] = dq_val

            d = Hinv1[j, j].clamp(min=1e-8)
            err = (w_col - dq_val) / d
            if j + 1 < cnt:
                W1[:, j + 1 :] -= err.unsqueeze(1) * Hinv1[j, j + 1 :].unsqueeze(0)
            Err1[:, j] = err

        if i2 < N:
            W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]

    assert torch.isfinite(W_deq).all(), "Non-finite weight produced in gptq_quantize_2bit!"
    packed_u8, sc_f16, zr_f16 = pack_2bit_from_q(Q_int, scales.to(torch.float16), zeros.to(torch.float16))
    return W_deq, packed_u8, sc_f16, zr_f16, L_H


@torch.no_grad()
def caldera_aw_svd(R_in: torch.Tensor, L_H: torch.Tensor, rank: int = 24) -> Tuple[torch.Tensor, torch.Tensor]:
    """Activation-weighted low-rank factorization minimizing ||(R - L @ R_fac) L_H||_F^2.

    Includes a norm-explosion guard: if ill-conditioned L_H^-T inflates ||L @ R||_F > 1.5 * ||R||_F,
    falls back cleanly to exact unweighted rank-r SVD of R.
    """
    M, N = R_in.shape
    R = R_in.float()
    L = L_H.float()
    r_norm = float(R.norm().item()) + 1e-12
    try:
        M_w = R @ L
        U, S, Vh = torch.linalg.svd(M_w, full_matrices=False)
        r = min(rank, U.shape[1])
        sq = torch.sqrt(S[:r].clamp(min=0.0))
        L_fac = U[:, :r] * sq.unsqueeze(0)  # [M, r]
        rhs = (sq.unsqueeze(1) * Vh[:r, :]).T  # [N, r]
        R_fac = torch.linalg.solve_triangular(L.T, rhs, upper=True).T  # [r, N]
        ok = torch.isfinite(L_fac).all() and torch.isfinite(R_fac).all()
        if ok:
            rec_norm = float((L_fac @ R_fac).norm().item())
            if rec_norm <= 1.5 * r_norm:
                return L_fac.contiguous(), R_fac.contiguous()
    except RuntimeError:
        pass
    # Safe fallback: exact unweighted rank-r SVD of R
    U, S, Vh = torch.linalg.svd(R, full_matrices=False)
    r = min(rank, U.shape[1])
    sq = torch.sqrt(S[:r].clamp(min=0.0))
    L_fac = (U[:, :r] * sq.unsqueeze(0)).contiguous()
    R_fac = (sq.unsqueeze(1) * Vh[:r, :]).contiguous()
    return L_fac, R_fac


# ---------------------------------------------------------------------------
# 3. Trainable Real Packed Modules
# ---------------------------------------------------------------------------

class PackedCalderaExperts(nn.Module):
    """Stores frozen real uint8 2-bit GPTQ expert weights + trainable BF16/FP32 CALDERA L, R factors."""

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        rank: int = 16,
        group_size: int = 128,
        factor_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.rank = rank
        self.group_size = group_size
        self.act_fn = F.silu
        self.teal_sparsity = 0.0

        n_g_gu = (hidden_dim + group_size - 1) // group_size
        n_g_dn = (intermediate_dim + group_size - 1) // group_size
        b_gu = (n_g_gu * group_size) // 4
        b_dn = (n_g_dn * group_size) // 4

        self.register_buffer("gu_packed", torch.zeros((num_experts, 2 * intermediate_dim, b_gu), dtype=torch.uint8))
        self.register_buffer("gu_scales", torch.zeros((num_experts, 2 * intermediate_dim, n_g_gu), dtype=torch.float16))
        self.register_buffer("gu_zeros", torch.zeros((num_experts, 2 * intermediate_dim, n_g_gu), dtype=torch.float16))

        self.register_buffer("dn_packed", torch.zeros((num_experts, hidden_dim, b_dn), dtype=torch.uint8))
        self.register_buffer("dn_scales", torch.zeros((num_experts, hidden_dim, n_g_dn), dtype=torch.float16))
        self.register_buffer("dn_zeros", torch.zeros((num_experts, hidden_dim, n_g_dn), dtype=torch.float16))

        self.gu_L = nn.Parameter(torch.zeros((num_experts, 2 * intermediate_dim, rank), dtype=factor_dtype))
        self.gu_R = nn.Parameter(torch.zeros((num_experts, rank, hidden_dim), dtype=factor_dtype))
        self.dn_L = nn.Parameter(torch.zeros((num_experts, hidden_dim, rank), dtype=factor_dtype))
        self.dn_R = nn.Parameter(torch.zeros((num_experts, rank, intermediate_dim), dtype=factor_dtype))

    def exact_packed_bytes(self, factor_bytes_per_elem: int = 2) -> int:
        buf_bytes = sum(b.numel() * b.element_size() for b in self.buffers())
        fac_elems = self.gu_L.numel() + self.gu_R.numel() + self.dn_L.numel() + self.dn_R.numel()
        return int(buf_bytes + fac_elems * factor_bytes_per_elem)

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

            # Unpack ONLY this hit expert's 2-bit base weight on the fly
            q_gu = unpack_2bit_group(self.gu_packed[e], self.gu_scales[e], self.gu_zeros[e], self.hidden_dim, self.group_size, dtype=out_dt)
            gu_base = F.linear(cur_x, q_gu)
            gu_lr = F.linear(F.linear(cur_x.to(self.gu_R.dtype), self.gu_R[e]), self.gu_L[e]).to(out_dt)
            gate, up = (gu_base + gu_lr).chunk(2, dim=-1)
            cur_h = self.act_fn(gate) * up

            if self.teal_sparsity > 0.0:
                d_h = cur_h.shape[-1]
                k_drop = max(1, int(round(d_h * self.teal_sparsity)))
                if k_drop < d_h:
                    with torch.no_grad():
                        thr = torch.kthvalue(cur_h.abs().float(), k_drop, dim=-1, keepdim=True).values
                        mask = cur_h.abs().float() > thr
                    cur_h = torch.where(mask, cur_h, torch.zeros_like(cur_h))

            q_dn = unpack_2bit_group(self.dn_packed[e], self.dn_scales[e], self.dn_zeros[e], self.intermediate_dim, self.group_size, dtype=out_dt)
            dn_base = F.linear(cur_h, q_dn)
            dn_lr = F.linear(F.linear(cur_h.to(self.dn_R.dtype), self.dn_R[e]), self.dn_L[e]).to(out_dt)
            cur_y = (dn_base + dn_lr) * tw
            # Out-of-place index_add for safe autograd + gradient checkpointing!
            final_hidden_states = final_hidden_states.index_add(0, token_idx, cur_y.to(out_dt))

        return final_hidden_states


class PackedW4Linear(nn.Module):
    """Frozen packed 4-bit groupwise Linear with optional tiny trainable LoRA (r=16)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        group_size: int = 128,
        bias: bool = False,
        lora_r: int = 0,
        lora_alpha: float = 32.0,
        lora_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.lora_r = lora_r
        self.scaling = lora_alpha / max(lora_r, 1)

        n_g = (in_features + group_size - 1) // group_size
        b_n = (n_g * group_size) // 2
        self.register_buffer("w_packed", torch.zeros((out_features, b_n), dtype=torch.uint8))
        self.register_buffer("w_scales", torch.zeros((out_features, n_g), dtype=torch.float16))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.bfloat16))
        else:
            self.register_parameter("bias", None)

        if lora_r > 0:
            self.lora_A = nn.Parameter(torch.empty((lora_r, in_features), dtype=lora_dtype))
            self.lora_B = nn.Parameter(torch.zeros((out_features, lora_r), dtype=lora_dtype))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

    @classmethod
    def from_linear(cls, lin: nn.Linear, group_size: int = 128, lora_r: int = 0, lora_alpha: float = 32.0, lora_dtype: torch.dtype = torch.float32) -> "PackedW4Linear":
        m = cls(
            lin.in_features,
            lin.out_features,
            group_size=group_size,
            bias=(lin.bias is not None),
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dtype=lora_dtype,
        ).to(lin.weight.device)
        with torch.no_grad():
            pk, sc = pack_4bit_group(lin.weight.detach().float(), group_size=group_size)
            m.w_packed.copy_(pk.to(lin.weight.device))
            m.w_scales.copy_(sc.to(lin.weight.device))
            if lin.bias is not None:
                m.bias.copy_(lin.bias.detach().to(torch.bfloat16))
        return m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = unpack_4bit_group(self.w_packed, self.w_scales, self.in_features, self.group_size, dtype=x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        out = F.linear(x, w, b)
        if self.lora_r > 0 and self.lora_A is not None:
            delta = F.linear(F.linear(x.to(self.lora_A.dtype), self.lora_A), self.lora_B)
            out = out + (self.scaling * delta).to(x.dtype)
        return out


class PackedQ8Linear(nn.Module):
    """Near-lossless frozen Q8-packed Linear (8.125 bpw, cos=0.99998) with optional trainable LoRA."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        group_size: int = 128,
        bias: bool = False,
        lora_r: int = 0,
        lora_alpha: float = 32.0,
        lora_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.lora_r = lora_r
        self.scaling = lora_alpha / max(lora_r, 1)

        n_g = (in_features + group_size - 1) // group_size
        self.register_buffer("w_q8", torch.zeros((out_features, n_g * group_size), dtype=torch.int8))
        self.register_buffer("w_scales", torch.zeros((out_features, n_g), dtype=torch.float16))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.bfloat16))
        else:
            self.register_parameter("bias", None)

        if lora_r > 0:
            self.lora_A = nn.Parameter(torch.empty((lora_r, in_features), dtype=lora_dtype))
            self.lora_B = nn.Parameter(torch.zeros((out_features, lora_r), dtype=lora_dtype))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

    @classmethod
    def from_linear(cls, lin: nn.Linear, group_size: int = 128, lora_r: int = 0, lora_alpha: float = 32.0, lora_dtype: torch.dtype = torch.float32) -> "PackedQ8Linear":
        m = cls(
            lin.in_features,
            lin.out_features,
            group_size=group_size,
            bias=(lin.bias is not None),
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dtype=lora_dtype,
        ).to(lin.weight.device)
        with torch.no_grad():
            q, sc = pack_8bit_group(lin.weight.detach().float(), group_size=group_size)
            m.w_q8.copy_(q.to(lin.weight.device))
            m.w_scales.copy_(sc.to(lin.weight.device))
            if lin.bias is not None:
                m.bias.copy_(lin.bias.detach().to(torch.bfloat16))
        return m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = unpack_8bit_full(self.w_q8, self.w_scales, self.in_features, self.group_size, dtype=x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        out = F.linear(x, w, b)
        if self.lora_r > 0 and self.lora_A is not None:
            delta = F.linear(F.linear(x.to(self.lora_A.dtype), self.lora_A), self.lora_B)
            out = out + (self.scaling * delta).to(x.dtype)
        return out


class PackedQ8Embedding(nn.Module):
    """Q8-packed tied embedding table (8.125 bpw vs 16 bpw BF16)."""

    def __init__(self, num_embeddings: int, embedding_dim: int, group_size: int = 128):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.group_size = group_size
        n_g = (embedding_dim + group_size - 1) // group_size
        self.register_buffer("q_weight", torch.zeros((num_embeddings, n_g * group_size), dtype=torch.int8))
        self.register_buffer("scales", torch.zeros((num_embeddings, n_g), dtype=torch.float16))

    @classmethod
    def from_embedding(cls, emb: nn.Embedding, group_size: int = 128) -> "PackedQ8Embedding":
        m = cls(emb.num_embeddings, emb.embedding_dim, group_size=group_size).to(emb.weight.device)
        with torch.no_grad():
            q, sc = pack_8bit_group(emb.weight.detach().float(), group_size=group_size)
            m.q_weight.copy_(q.to(emb.weight.device))
            m.scales.copy_(sc.to(emb.weight.device))
        return m

    @property
    def weight(self):
        # Lightweight pseudo-reference for HF helpers checking .device / .dtype
        return self.q_weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return unpack_8bit_rows(self.q_weight, self.scales, input_ids, self.embedding_dim, self.group_size, dtype=torch.bfloat16)

    def unpack_full(self, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return unpack_8bit_full(self.q_weight, self.scales, self.embedding_dim, self.group_size, dtype=dtype)


class PackedQ8LMHead(nn.Module):
    """Tied LM head referencing a PackedQ8Embedding without duplicating storage."""

    def __init__(self, emb: PackedQ8Embedding):
        super().__init__()
        # Store as non-registered reference list to avoid duplicate state_dict entries
        object.__setattr__(self, "_emb_ref", emb)

    @property
    def weight(self):
        return object.__getattribute__(self, "_emb_ref").q_weight

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        emb = object.__getattribute__(self, "_emb_ref")
        w = emb.unpack_full(dtype=hidden_states.dtype)
        return F.linear(hidden_states, w)


# ---------------------------------------------------------------------------
# 4. Standalone Packed Checkpoint Save & Strict Reload
# ---------------------------------------------------------------------------

def _spine_linear_specs(model) -> List[Tuple[str, int]]:
    """Return list of (dotted_path, lora_r) for dense spine linears replaced by PackedW4Linear."""
    specs = []
    for i, ly in enumerate(model.model.layers):
        inner = unwrap_layer(ly)
        if hasattr(inner, "self_attn"):
            for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
                if hasattr(inner.self_attn, name):
                    specs.append((f"model.layers.{i}.self_attn.{name}", 16))
        if hasattr(inner, "conv"):
            for name in ("in_proj", "out_proj"):
                if hasattr(inner.conv, name):
                    specs.append((f"model.layers.{i}.conv.{name}", 16))
        if not hasattr(inner.feed_forward, "experts"):
            for name in ("w1", "w2", "w3"):
                if hasattr(inner.feed_forward, name):
                    specs.append((f"model.layers.{i}.feed_forward.{name}", 0))
    return specs


def _get_mod(root, path: str):
    cur = root
    for p in path.split("."):
        cur = cur[int(p)] if p.isdigit() else getattr(cur, p)
    return cur


def _set_mod(root, path: str, mod: nn.Module):
    parts = path.split(".")
    cur = root
    for p in parts[:-1]:
        cur = cur[int(p)] if p.isdigit() else getattr(cur, p)
    setattr(cur, parts[-1], mod)


def save_packed_lfm25(
    model,
    tokenizer,
    save_dir: str,
    recipe: Dict[str, Any],
) -> Dict[str, Any]:
    os.makedirs(save_dir, exist_ok=True)
    sd: Dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if v.is_floating_point() and v.dtype == torch.float32:
            # Cast float32 trainable CALDERA/LoRA factors cleanly to BF16 for real compact storage
            if "expert_bias" in k:
                sd[k] = v.detach().cpu().contiguous()
            else:
                sd[k] = v.detach().to(torch.bfloat16).cpu().contiguous()
        else:
            sd[k] = v.detach().cpu().contiguous()

    # Remove tied duplicate lm_head.weight if present (when embed is BF16)
    if getattr(model.config, "tie_word_embeddings", False) and "lm_head.weight" in sd and "model.embed_tokens.weight" in sd:
        sd.pop("lm_head.weight")

    st_path = os.path.join(save_dir, "model.safetensors")
    save_file(sd, st_path, metadata={"format": "pt"})
    model.config.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    with open(os.path.join(save_dir, "compression_recipe.json"), "w", encoding="utf-8") as f:
        json.dump(recipe, f, indent=2)

    size_bytes = os.path.getsize(st_path)
    return {
        "save_dir": save_dir,
        "safetensors_bytes": size_bytes,
        "safetensors_gb": round(size_bytes / (1024**3), 3),
        "safetensors_mb": round(size_bytes / (1024**2), 2),
        "num_tensors": len(sd),
    }


def load_packed_lfm25(ckpt_dir: str, device: str = "cuda"):
    """Reload standalone real bit-packed LFM2.5-8B-A1B checkpoint strictly from disk."""
    with open(os.path.join(ckpt_dir, "compression_recipe.json"), "r", encoding="utf-8") as f:
        recipe = json.load(f)

    cfg = AutoConfig.from_pretrained(ckpt_dir)
    tok = AutoTokenizer.from_pretrained(ckpt_dir)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    # Build empty meta shell on CPU first for instant zero-waste allocation
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)

    # Materialize standard small buffers/norms on CPU before loading packed weights
    model = model.to_empty(device="cpu")

    # Replace MoE experts with exact PackedCalderaExperts shapes
    rank = int(recipe["caldera_rank"])
    gs_exp = int(recipe["expert_group_size"])
    gs_spine = int(recipe["spine_group_size"])
    kept_counts: Dict[str, int] = recipe["kept_experts_per_layer"]
    for li_str, keep_e in kept_counts.items():
        li = int(li_str)
        blk = model.model.layers[li].feed_forward
        blk.experts = PackedCalderaExperts(
            num_experts=keep_e,
            hidden_dim=cfg.hidden_size,
            intermediate_dim=cfg.moe_intermediate_size,
            rank=rank,
            group_size=gs_exp,
            factor_dtype=torch.bfloat16,
        )
        blk.gate.weight = nn.Parameter(torch.empty((keep_e, cfg.hidden_size), dtype=torch.bfloat16))
        blk.gate.num_experts = keep_e
        if getattr(blk, "use_expert_bias", False):
            blk.expert_bias = nn.Buffer(torch.empty((keep_e,), dtype=torch.float32))

    # Replace dense spine linears with exact PackedW4Linear or PackedQ8Linear shapes
    spine_mode = recipe.get("spine_mode", "w4")
    spine_cls = PackedQ8Linear if spine_mode == "q8" else PackedW4Linear
    for path, lora_r in recipe["spine_linears"]:
        old = _get_mod(model, path)
        _set_mod(
            model,
            path,
            spine_cls(
                in_features=old.in_features,
                out_features=old.out_features,
                group_size=gs_spine,
                bias=(old.bias is not None),
                lora_r=lora_r,
                lora_alpha=32.0,
                lora_dtype=torch.bfloat16,
            ),
        )

    # Replace tied embedding with PackedQ8Embedding if enabled
    if recipe.get("q8_embeddings", False):
        q8_emb = PackedQ8Embedding(cfg.vocab_size, cfg.hidden_size, group_size=int(recipe.get("embed_group_size", 128)))
        model.model.embed_tokens = q8_emb
        model.lm_head = PackedQ8LMHead(q8_emb)

    sd = load_file(os.path.join(ckpt_dir, "model.safetensors"), device="cpu")
    if not recipe.get("q8_embeddings", False) and getattr(cfg, "tie_word_embeddings", False):
        if "lm_head.weight" not in sd and "model.embed_tokens.weight" in sd:
            sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    model.load_state_dict(sd, strict=True)
    if not recipe.get("q8_embeddings", False) and getattr(cfg, "tie_word_embeddings", False):
        model.tie_weights()

    # Recompute rotary position embedding buffers (Lfm2MoeModel stores this on `pos_emb`, not `rotary_emb`!)
    if hasattr(model.model, "pos_emb"):
        model.model.pos_emb = type(model.model.pos_emb)(cfg)
    elif hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb = type(model.model.rotary_emb)(cfg)

    model.to(device)
    model.eval()
    return model, tok, recipe
