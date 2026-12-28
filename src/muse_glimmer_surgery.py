"""Muse-Glimmer-1.5-30B surgery, real-packed Q6/Q8/HadamardVQ modules, Track B Dense->MoE, and eval helpers."""
import math
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hadamard_trellis import HadamardVQLinear, make_hadamard_matrix

VISION_PREFIXES = ("model.vision_tower", "model.vision_adapter", "model.vision_projection", "model.perception_emb_norm")


# ---------------------------------------------------------------------------
# 1. Exact Real-Packed Q6_g128 & Q8_g128 Modules (preserving NormedEmbedding)
# ---------------------------------------------------------------------------

def pack_q6_group(W_f32: torch.Tensor, group_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric 6-bit group packing (values in [-31..31] + 32) -> (packed_u8, scales_f16)."""
    M, N = W_f32.shape
    assert N % group_size == 0 and N % 4 == 0
    g = W_f32.float().view(M, -1, group_size)
    max_abs = g.abs().amax(dim=-1, keepdim=True)
    sc = (max_abs / 31.0).clamp(min=1e-8)
    q = (torch.clamp(torch.round(g / sc), -31.0, 31.0) + 32.0).to(torch.int64).view(M, N // 4, 4)
    # 4 x 6-bit values = 24 bits = 3 bytes
    word = q[..., 0] | (q[..., 1] << 6) | (q[..., 2] << 12) | (q[..., 3] << 18)
    b0 = (word & 0xFF).to(torch.uint8)
    b1 = ((word >> 8) & 0xFF).to(torch.uint8)
    b2 = ((word >> 16) & 0xFF).to(torch.uint8)
    packed = torch.stack((b0, b1, b2), dim=-1).view(M, (N // 4) * 3).contiguous()
    return packed, sc.squeeze(-1).to(torch.float16).contiguous()


def unpack_q6_full(packed: torch.Tensor, scales_f16: torch.Tensor, in_features: int, group_size: int = 128, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    M = packed.shape[0]
    p3 = packed.view(M, in_features // 4, 3).to(torch.int64)
    word = p3[..., 0] | (p3[..., 1] << 8) | (p3[..., 2] << 16)
    q0 = word & 0x3F
    q1 = (word >> 6) & 0x3F
    q2 = (word >> 12) & 0x3F
    q3 = (word >> 18) & 0x3F
    q = torch.stack((q0, q1, q2, q3), dim=-1).view(M, -1, group_size).to(dtype) - 32.0
    sc = scales_f16.to(dtype).unsqueeze(-1)
    return (q * sc).view(M, in_features)


def unpack_q6_rows(packed: torch.Tensor, scales_f16: torch.Tensor, row_ids: torch.Tensor, in_features: int, group_size: int = 128, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    p3 = packed[row_ids].view(*row_ids.shape, in_features // 4, 3).to(torch.int64)
    word = p3[..., 0] | (p3[..., 1] << 8) | (p3[..., 2] << 16)
    q0 = word & 0x3F
    q1 = (word >> 6) & 0x3F
    q2 = (word >> 12) & 0x3F
    q3 = (word >> 18) & 0x3F
    q = torch.stack((q0, q1, q2, q3), dim=-1).view(*row_ids.shape, -1, group_size).to(dtype) - 32.0
    sc = scales_f16[row_ids].to(dtype).unsqueeze(-1)
    return (q * sc).view(*row_ids.shape, in_features)


def pack_q8_group(W_f32: torch.Tensor, group_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    M, N = W_f32.shape
    assert N % group_size == 0
    g = W_f32.float().view(M, -1, group_size)
    sc = (g.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8)
    q = torch.clamp(torch.round(g / sc), -127.0, 127.0).to(torch.int8).view(M, N).contiguous()
    return q, sc.squeeze(-1).to(torch.float16).contiguous()


def unpack_q8_full(q_i8: torch.Tensor, scales_f16: torch.Tensor, in_features: int, group_size: int = 128, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    M = q_i8.shape[0]
    q = q_i8.view(M, -1, group_size).to(dtype)
    sc = scales_f16.to(dtype).unsqueeze(-1)
    return (q * sc).view(M, in_features)


class PackedQ6Linear(nn.Module):
    """Real bit-packed Q6_g128 linear (6.125 bpw) for untied lm_head."""

    def __init__(self, in_features: int, out_features: int, group_size: int = 128):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.register_buffer("w_packed", torch.zeros((out_features, (in_features // 4) * 3), dtype=torch.uint8))
        self.register_buffer("w_scales", torch.zeros((out_features, in_features // group_size), dtype=torch.float16))

    @classmethod
    @torch.no_grad()
    def from_linear(cls, lin: nn.Linear, group_size: int = 128) -> "PackedQ6Linear":
        m = cls(lin.in_features, lin.out_features, group_size=group_size).to(lin.weight.device)
        pk, sc = pack_q6_group(lin.weight.detach().float(), group_size=group_size)
        m.w_packed.copy_(pk)
        m.w_scales.copy_(sc)
        return m

    def exact_packed_bytes(self) -> int:
        return int(self.w_packed.numel() + self.w_scales.numel() * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = unpack_q6_full(self.w_packed, self.w_scales, self.in_features, self.group_size, dtype=x.dtype)
        return F.linear(x, w)


class PackedQ8Linear(nn.Module):
    """Real bit-packed Q8_g128 linear (8.125 bpw) for tiny k_proj/v_proj."""

    def __init__(self, in_features: int, out_features: int, group_size: int = 128, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.register_buffer("w_q8", torch.zeros((out_features, in_features), dtype=torch.int8))
        self.register_buffer("w_scales", torch.zeros((out_features, in_features // group_size), dtype=torch.float16))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.bfloat16))
        else:
            self.register_parameter("bias", None)

    @classmethod
    @torch.no_grad()
    def from_linear(cls, lin: nn.Linear, group_size: int = 128) -> "PackedQ8Linear":
        m = cls(lin.in_features, lin.out_features, group_size=group_size, bias=(lin.bias is not None)).to(lin.weight.device)
        q, sc = pack_q8_group(lin.weight.detach().float(), group_size=group_size)
        m.w_q8.copy_(q)
        m.w_scales.copy_(sc)
        if lin.bias is not None:
            m.bias.data.copy_(lin.bias.detach().to(torch.bfloat16))
        return m

    def exact_packed_bytes(self) -> int:
        b = int(self.w_q8.numel() + self.w_scales.numel() * 2)
        return b + (int(self.bias.numel() * 2) if self.bias is not None else 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = unpack_q8_full(self.w_q8, self.w_scales, self.in_features, self.group_size, dtype=x.dtype)
        return F.linear(x, w, self.bias.to(x.dtype) if self.bias is not None else None)


class PackedQ6NormedEmbedding(nn.Module):
    """Real bit-packed Q6_g128 embedding preserving MuseGlimmerTextNormedEmbedding's weightless RMSNorm."""

    def __init__(self, num_embeddings: int, embedding_dim: int, embed_norm: nn.Module, group_size: int = 128):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.group_size = group_size
        self.embed_norm = embed_norm
        self.register_buffer("w_packed", torch.zeros((num_embeddings, (embedding_dim // 4) * 3), dtype=torch.uint8))
        self.register_buffer("w_scales", torch.zeros((num_embeddings, embedding_dim // group_size), dtype=torch.float16))

    @classmethod
    @torch.no_grad()
    def from_normed_embedding(cls, emb: nn.Module, group_size: int = 128) -> "PackedQ6NormedEmbedding":
        m = cls(emb.num_embeddings, emb.embedding_dim, emb.embed_norm, group_size=group_size).to(emb.weight.device)
        pk, sc = pack_q6_group(emb.weight.detach().float(), group_size=group_size)
        m.w_packed.copy_(pk)
        m.w_scales.copy_(sc)
        return m

    @property
    def weight(self):
        return self.w_packed

    def exact_packed_bytes(self) -> int:
        return int(self.w_packed.numel() + self.w_scales.numel() * 2)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        emb = unpack_q6_rows(self.w_packed, self.w_scales, input_ids, self.embedding_dim, self.group_size, dtype=torch.bfloat16)
        return self.embed_norm(emb)


# ---------------------------------------------------------------------------
# 2. Surgical Dead-Weight Modules & Track B Dense -> Sparse MoE
# ---------------------------------------------------------------------------

class LowRankGateProj(nn.Module):
    """Activation-weighted low-rank factorization of MuseGlimmer self_attn.gate_proj."""

    def __init__(self, in_features: int, out_features: int, rank: int, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.v_proj = nn.Linear(in_features, rank, bias=False, dtype=dtype)
        self.u_proj = nn.Linear(rank, out_features, bias=False, dtype=dtype)

    @classmethod
    @torch.no_grad()
    def from_linear(cls, lin: nn.Linear, H_in: Optional[torch.Tensor], rank: int) -> Tuple["LowRankGateProj", float]:
        W = lin.weight.detach().float()
        M, N = W.shape
        r = min(rank, M, N)
        dt = lin.weight.dtype
        if H_in is not None:
            H = 0.5 * (H_in.to(W.device).float() + H_in.to(W.device).float().T)
            mean_d = float(torch.diag(H).clamp(min=0.0).mean().item()) or 1.0
            try:
                L_H = torch.linalg.cholesky(H + max(0.05 * mean_d, 1e-5) * torch.eye(N, device=W.device))
                U, S, Vh = torch.linalg.svd(W @ L_H, full_matrices=False)
                sq = torch.sqrt(S[:r].clamp(min=0.0))
                U_f = U[:, :r] * sq.unsqueeze(0)
                rhs = (sq.unsqueeze(1) * Vh[:r, :]).T
                V_f = torch.linalg.solve_triangular(L_H.T, rhs, upper=True).T
                if torch.isfinite(U_f).all() and torch.isfinite(V_f).all() and float((U_f @ V_f).norm().item()) <= 1.5 * float(W.norm().item()):
                    err = float(((W - U_f @ V_f) @ L_H).pow(2).sum().item()) / (float((W @ L_H).pow(2).sum().item()) + 1e-12)
                    mod = cls(N, M, r, dtype=dt).to(W.device)
                    mod.u_proj.weight.data.copy_(U_f.to(dt))
                    mod.v_proj.weight.data.copy_(V_f.to(dt))
                    return mod, 1.0 - err
            except RuntimeError:
                pass
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        sq = torch.sqrt(S[:r].clamp(min=0.0))
        U_f = U[:, :r] * sq.unsqueeze(0)
        V_f = sq.unsqueeze(1) * Vh[:r, :]
        r2 = 1.0 - float((W - U_f @ V_f).pow(2).sum().item()) / (float(W.pow(2).sum().item()) + 1e-12)
        mod = cls(N, M, r, dtype=dt).to(W.device)
        mod.u_proj.weight.data.copy_(U_f.to(dt))
        mod.v_proj.weight.data.copy_(V_f.to(dt))
        return mod, r2

    def exact_packed_bytes(self) -> int:
        if isinstance(self.v_proj, (HadamardVQLinear, PackedQ8Linear, PackedQ6Linear)):
            b_v = self.v_proj.exact_packed_bytes()
        else:
            b_v = int(self.v_proj.weight.numel() * 2)
        if isinstance(self.u_proj, (HadamardVQLinear, PackedQ8Linear, PackedQ6Linear)):
            b_u = self.u_proj.exact_packed_bytes()
        else:
            b_u = int(self.u_proj.weight.numel() * 2)
        return b_v + b_u

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.u_proj(self.v_proj(x))


class MuseBypassAttn(nn.Module):
    """Attention bypass returning zeros without appending to past_key_values (cuts KV cache bytes/tok)."""

    def __init__(self, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_bypassed = True

    def forward(self, hidden_states: torch.Tensor, **kwargs):
        return torch.zeros_like(hidden_states), None


class MuseBypassDecoderLayer(nn.Module):
    """Identity pass-through for a verified dead decoder block."""

    def __init__(self, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_bypassed = True

    def forward(self, hidden_states: torch.Tensor, **kwargs):
        return hidden_states


@torch.no_grad()
def trim_muse_mlp_obs(
    mlp: nn.Module,
    H_down_in: Optional[torch.Tensor],
    act_rms: torch.Tensor,
    keep_frac: float,
    multiple: int = 128,
) -> Dict[str, Any]:
    """Wanda-sp + closed-form Ridge OBS structured SwiGLU channel trim (snapped to multiple of 128)."""
    orig_ff = int(mlp.intermediate_size)
    raw_k = int(round(orig_ff * keep_frac))
    new_ff = max(multiple, (raw_k // multiple) * multiple)
    if new_ff >= orig_ff:
        return {"orig_ff": orig_ff, "new_ff": orig_ff, "trimmed": False}

    dev = mlp.down_proj.weight.device
    dt = mlp.down_proj.weight.dtype
    w_dn = mlp.down_proj.weight.detach().float()
    score = w_dn.norm(dim=0) * act_rms.to(dev, dtype=torch.float32).clamp(min=1e-8)
    keep_idx = torch.sort(torch.topk(score, k=new_ff).indices).values
    keep_mask = torch.ones(orig_ff, dtype=torch.bool, device=dev)
    keep_mask[keep_idx] = False
    drop_idx = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)

    W_K = w_dn[:, keep_idx]
    if H_down_in is not None and drop_idx.numel() > 0:
        H = 0.5 * (H_down_in.to(dev).float() + H_down_in.to(dev).float().T)
        H_KK = H[keep_idx][:, keep_idx]
        H_DK = H[drop_idx][:, keep_idx]
        lam = max(0.05 * float(torch.diag(H_KK).clamp(min=0.0).mean().item()), 1e-5)
        try:
            dW = w_dn[:, drop_idx] @ H_DK @ torch.linalg.inv(H_KK + lam * torch.eye(new_ff, device=dev))
            if torch.isfinite(dW).all() and float(dW.norm().item()) <= 1.5 * float(W_K.norm().item()):
                W_K = W_K + dW
        except RuntimeError:
            pass

    d_h = int(mlp.gate_proj.in_features)
    new_gate = nn.Linear(d_h, new_ff, bias=False, device=dev, dtype=dt)
    new_up = nn.Linear(d_h, new_ff, bias=False, device=dev, dtype=dt)
    new_dn = nn.Linear(new_ff, d_h, bias=False, device=dev, dtype=dt)
    new_gate.weight.data.copy_(mlp.gate_proj.weight.detach()[keep_idx].contiguous())
    new_up.weight.data.copy_(mlp.up_proj.weight.detach()[keep_idx].contiguous())
    new_dn.weight.data.copy_(W_K.to(dt).contiguous())

    mlp.gate_proj = new_gate
    mlp.up_proj = new_up
    mlp.down_proj = new_dn
    mlp.intermediate_size = new_ff
    return {"orig_ff": orig_ff, "new_ff": new_ff, "trimmed": True, "cut_pct": round(100.0 * (1.0 - new_ff / orig_ff), 2)}


class TEALMuseMLPWrapper(nn.Module):
    """Training-free TEAL contextual magnitude sparsity on MuseGlimmerTextMLP SwiGLU hidden states."""

    def __init__(self, mlp: nn.Module, sparsity: float = 0.25):
        super().__init__()
        self.mlp = mlp
        self.sparsity = float(sparsity)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.mlp, name)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.mlp.act_fn(self.mlp.gate_proj(x)) * self.mlp.up_proj(x)
        if self.sparsity > 0.0:
            d_h = h.shape[-1]
            k_drop = max(1, int(round(d_h * self.sparsity)))
            if k_drop < d_h:
                with torch.no_grad():
                    thr = torch.kthvalue(h.abs().float(), k_drop, dim=-1, keepdim=True).values
                    mask = h.abs().float() > thr
                h = torch.where(mask, h, torch.zeros_like(h))
        return self.mlp.down_proj(h)


class SparseRoutedMuseMLP(nn.Module):
    """Track B: Partition a wide dense SwiGLU MLP (e.g. 19968 = 12 * 1664) into E sparse experts w/ top-K router.

    Every expert width is a multiple of 128 so exact H_128 HadamardVQLinear applies cleanly!
    """

    def __init__(self, hidden_size: int, expert_dim: int, num_experts: int = 12, top_k: int = 4, act_fn=F.silu, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.hidden_size = hidden_size
        self.expert_dim = expert_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.act_fn = act_fn
        self.teal_sparsity = 0.0
        self.router = nn.Linear(hidden_size, num_experts, bias=False, dtype=dtype)
        self.gate_projs = nn.ModuleList([nn.Linear(hidden_size, expert_dim, bias=False, dtype=dtype) for _ in range(num_experts)])
        self.up_projs = nn.ModuleList([nn.Linear(hidden_size, expert_dim, bias=False, dtype=dtype) for _ in range(num_experts)])
        self.down_projs = nn.ModuleList([nn.Linear(expert_dim, hidden_size, bias=False, dtype=dtype) for _ in range(num_experts)])

    @classmethod
    @torch.no_grad()
    def from_dense_mlp(
        cls,
        mlp: nn.Module,
        num_experts: int = 12,
        top_k: int = 4,
        X_in: Optional[torch.Tensor] = None,
        H_act: Optional[torch.Tensor] = None,
        neuron_perm: Optional[torch.Tensor] = None,
    ) -> "SparseRoutedMuseMLP":
        d_ff = int(mlp.intermediate_size)
        d_h = int(mlp.hidden_size)
        assert d_ff % num_experts == 0, f"intermediate_size {d_ff} must be divisible by num_experts {num_experts}"
        exp_dim = d_ff // num_experts
        dev = mlp.down_proj.weight.device
        dt = mlp.down_proj.weight.dtype

        if neuron_perm is None:
            if H_act is not None and H_act.shape[0] >= num_experts:
                # Balanced greedy magnitude-grouped assignment preserving co-activation proxy
                norms = H_act.float().pow(2).sum(dim=0).sqrt()
                order = torch.argsort(norms, descending=True)
                # Snake assign across experts so every expert receives balanced energy
                bins: List[List[int]] = [[] for _ in range(num_experts)]
                for i, nid in enumerate(order.tolist()):
                    blk = i // num_experts
                    pos = i % num_experts
                    e = pos if (blk % 2 == 0) else (num_experts - 1 - pos)
                    bins[e].append(nid)
                neuron_perm = torch.tensor([nid for b in bins for nid in sorted(b)], dtype=torch.long, device=dev)
            else:
                neuron_perm = torch.arange(d_ff, dtype=torch.long, device=dev)
        else:
            neuron_perm = neuron_perm.to(dev)

        moe = cls(d_h, exp_dim, num_experts=num_experts, top_k=top_k, act_fn=mlp.act_fn, dtype=dt).to(dev)
        Wg = mlp.gate_proj.weight.detach()[neuron_perm]
        Wu = mlp.up_proj.weight.detach()[neuron_perm]
        Wd = mlp.down_proj.weight.detach()[:, neuron_perm]

        for e in range(num_experts):
            s, t = e * exp_dim, (e + 1) * exp_dim
            moe.gate_projs[e].weight.data.copy_(Wg[s:t].contiguous())
            moe.up_projs[e].weight.data.copy_(Wu[s:t].contiguous())
            moe.down_projs[e].weight.data.copy_(Wd[:, s:t].contiguous())

        # Closed-form ridge router initialization predicting per-expert activation energy from X_in
        if X_in is not None and H_act is not None:
            Xf = X_in.to(dev).float()
            Hp = H_act.to(dev).float()[:, neuron_perm]
            E_eng = torch.stack([Hp[:, e * exp_dim : (e + 1) * exp_dim].norm(dim=-1) for e in range(num_experts)], dim=-1)
            E_eng = (E_eng - E_eng.mean(dim=0, keepdim=True)) / (E_eng.std(dim=0, keepdim=True).clamp(min=1e-6))
            G = Xf.T @ Xf
            lam = max(0.1 * float(torch.diag(G).mean().item()), 1e-3)
            try:
                W_r = torch.linalg.solve(G + lam * torch.eye(d_h, device=dev), Xf.T @ E_eng).T
                if torch.isfinite(W_r).all():
                    moe.router.weight.data.copy_(W_r.to(dt))
            except RuntimeError:
                pass
        return moe

    def exact_packed_bytes(self) -> int:
        total = int(self.router.weight.numel() * 2)
        for lst in (self.gate_projs, self.up_projs, self.down_projs):
            for mod in lst:
                total += mod.exact_packed_bytes() if isinstance(mod, (HadamardVQLinear, PackedQ8Linear, PackedQ6Linear)) else int(mod.weight.numel() * 2)
        return total

    def active_bytes_per_token(self) -> int:
        total = int(self.router.weight.numel() * 2)
        exp_bytes = 0
        for lst in (self.gate_projs, self.up_projs, self.down_projs):
            for mod in lst:
                exp_bytes += mod.exact_packed_bytes() if isinstance(mod, (HadamardVQLinear, PackedQ8Linear, PackedQ6Linear)) else int(mod.weight.numel() * 2)
        return total + int(exp_bytes * (self.top_k / max(self.num_experts, 1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        xf = x.reshape(-1, self.hidden_size)
        logits = self.router(xf)
        probs = F.softmax(logits.float(), dim=-1)
        topk_w, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        # Re-normalize top-k weights and scale by (E/K) or keep sum=1 (sum=1 with healing adjusts down_proj)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-8)).to(xf.dtype)

        out = torch.zeros_like(xf)
        for e in range(self.num_experts):
            mask = topk_idx == e
            if not bool(mask.any()):
                continue
            tok_idx, slot_idx = torch.where(mask)
            cx = xf[tok_idx]
            h = self.act_fn(self.gate_projs[e](cx)) * self.up_projs[e](cx)
            if self.teal_sparsity > 0.0:
                d_h = h.shape[-1]
                k_drop = max(1, int(round(d_h * self.teal_sparsity)))
                if k_drop < d_h:
                    with torch.no_grad():
                        thr = torch.kthvalue(h.abs().float(), k_drop, dim=-1, keepdim=True).values
                        mk = h.abs().float() > thr
                    h = torch.where(mk, h, torch.zeros_like(h))
            y = self.down_projs[e](h) * topk_w[tok_idx, slot_idx].unsqueeze(-1)
            out = out.index_add(0, tok_idx, y.to(out.dtype))
        return out.reshape(orig_shape)


# ---------------------------------------------------------------------------
# 3. Exact Storage Accounting (Total GB, Text bpw, KV bytes/tok, Active bytes)
# ---------------------------------------------------------------------------

def _module_bytes(mod: nn.Module) -> int:
    if hasattr(mod, "exact_packed_bytes"):
        return int(mod.exact_packed_bytes())
    return sum(int(p.numel() * p.element_size()) for p in mod.parameters(recurse=False)) + sum(
        int(b.numel() * b.element_size()) for b in mod.buffers(recurse=False)
    )


def model_exact_storage_bytes(model: nn.Module) -> Dict[str, Any]:
    """Compute exact real packed storage bytes broken down by vision, emb/lm_head, KV, text body."""
    vision_bytes = 0
    for nm, mod in model.named_modules():
        if any(nm == vp or nm.startswith(vp + ".") for vp in VISION_PREFIXES):
            for p in mod.parameters(recurse=False):
                vision_bytes += int(p.numel() * p.element_size())

    lm = model.model.language_model
    emb_bytes = _module_bytes(lm.embed_tokens) + _module_bytes(model.lm_head)
    text_body_bytes = 0
    active_text_bytes = 0
    active_attn_layers = 0
    full_attn_layers = 0
    norm_bytes = sum(int(p.numel() * p.element_size()) for p in lm.norm.parameters())
    cfg_t = model.config.text_config

    for li, ly in enumerate(lm.layers):
        if isinstance(ly, MuseBypassDecoderLayer):
            continue
        is_full = cfg_t.layer_types[li] == "full_attention"
        # Layer norms
        for nm in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            nmod = getattr(ly, nm, None)
            if nmod is not None:
                nb = sum(int(p.numel() * p.element_size()) for p in nmod.parameters())
                text_body_bytes += nb
                active_text_bytes += nb

        if not isinstance(ly.self_attn, MuseBypassAttn):
            active_attn_layers += 1
            if is_full:
                full_attn_layers += 1
            for pname in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"):
                pmod = getattr(ly.self_attn, pname, None)
                if pmod is not None:
                    pb = _module_bytes(pmod)
                    text_body_bytes += pb
                    active_text_bytes += pb

        mlp = ly.mlp
        if isinstance(mlp, SparseRoutedMuseMLP):
            text_body_bytes += mlp.exact_packed_bytes()
            active_text_bytes += mlp.active_bytes_per_token()
        else:
            inner_mlp = mlp.mlp if isinstance(mlp, TEALMuseMLPWrapper) else mlp
            for pname in ("gate_proj", "up_proj", "down_proj"):
                pmod = getattr(inner_mlp, pname, None)
                if pmod is not None:
                    pb = _module_bytes(pmod)
                    text_body_bytes += pb
                    if isinstance(mlp, TEALMuseMLPWrapper):
                        active_text_bytes += int(pb * (1.0 - mlp.sparsity))
                    else:
                        active_text_bytes += pb

    text_body_bytes += norm_bytes
    active_text_bytes += norm_bytes
    total_bytes = vision_bytes + emb_bytes + text_body_bytes
    kv_bytes_per_tok_bf16 = active_attn_layers * 2 * cfg_t.num_key_value_heads * cfg_t.head_dim * 2
    full_kv_bytes_per_tok_bf16 = full_attn_layers * 2 * cfg_t.num_key_value_heads * cfg_t.head_dim * 2
    return {
        "total_bytes": total_bytes,
        "total_gb": round(total_bytes / 1e9, 4),
        "total_gib": round(total_bytes / (1024**3), 4),
        "vision_frozen_gb": round(vision_bytes / 1e9, 4),
        "emb_lmhead_gb": round(emb_bytes / 1e9, 4),
        "text_body_gb": round(text_body_bytes / 1e9, 4),
        "active_text_gb_per_tok": round(active_text_bytes / 1e9, 4),
        "active_attn_layers": active_attn_layers,
        "full_attn_layers": full_attn_layers,
        "kv_bytes_per_tok_bf16_all": kv_bytes_per_tok_bf16,
        "kv_bytes_per_tok_bf16_full_only": full_kv_bytes_per_tok_bf16,
    }


def make_synthetic_test_image(width: int = 336, height: int = 336):
    """Create a deterministic high-contrast synthetic image (colored quadrants + clear digits) for multimodal sanity."""
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (width, height), (255, 255, 255))
    dr = ImageDraw.Draw(img)
    dr.rectangle([0, 0, width // 2, height // 2], fill=(220, 40, 40))      # top-left red
    dr.rectangle([width // 2, 0, width, height // 2], fill=(30, 100, 220)) # top-right blue
    dr.rectangle([0, height // 2, width // 2, height], fill=(40, 180, 70)) # bottom-left green
    dr.rectangle([width // 2, height // 2, width, height], fill=(240, 200, 30)) # bottom-right yellow
    dr.ellipse([width // 4, height // 4, 3 * width // 4, 3 * height // 4], fill=(255, 255, 255), outline=(0, 0, 0), width=6)
    return img


def eval_unseen_incident_log_generic(model, tok, target_tokens: int = 2048, n_trials: int = 6) -> Dict[str, Any]:
    """Unseen-format server outage incident log retrieval (works with any tokenizer w/ or w/o chat template)."""
    rng = random.Random(2026)
    services = ["billing-api", "auth-gw", "search-idx", "media-cdn", "queue-wrk", "ledger-db"]
    pad_events = [
        "[INFO] Health check passed for worker pool in us-east-1.",
        "[DEBUG] Cache hit ratio stabilized at 94.2% over the past minute.",
        "[INFO] Periodic TLS certificate check succeeded; expires in 64 days.",
        "[INFO] Snapshot backup job completed with zero warnings.",
        "[DEBUG] Read replica lag measured at 11 ms across standby nodes.",
    ]
    hits = 0
    for t in range(n_trials):
        svc = services[t % len(services)]
        ticket = f"INC-{rng.randint(1000, 9999)}-{rng.choice('ABCDEFGHJKLMNPQRSTVWXYZ')}{rng.randint(10, 99)}"
        n_lines = max(20, int(target_tokens / 13.5))
        lines = [rng.choice(pad_events) for _ in range(n_lines)]
        distractors = [s for s in services if s != svc][:3]
        ins_pos = min(max(int(len(lines) * (0.2 + 0.12 * t)), 4), len(lines) - 4)
        lines.insert(ins_pos, f"[ERROR] Critical outage detected on service `{svc}`. Escalated under ticket ID {ticket} to on-call SRE.")
        for di, ds in enumerate(distractors):
            dp = (ins_pos + 11 * (di + 1)) % (len(lines) - 2)
            dtk = f"INC-{rng.randint(1000, 9999)}-{rng.choice('ABCDEFGHJKLMNPQRSTVWXYZ')}{rng.randint(10, 99)}"
            lines.insert(dp, f"[WARN] Elevated retry rate on service `{ds}`. Tracking reference ticket ID {dtk}.")
        prompt = f"Review the operational log below and reply ONLY with the exact ticket ID escalated for the Critical outage on service `{svc}`.\n\n" + "\n".join(lines) + "\nTicket ID:"
        inp = tok(prompt, add_special_tokens=True, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id)
        ans = tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        if ticket in ans:
            hits += 1
    return {"hits": hits, "trials": n_trials, "acc": round(hits / max(n_trials, 1), 4)}
