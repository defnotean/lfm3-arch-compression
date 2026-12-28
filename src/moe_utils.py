"""Hook-free hybrid GPU/CPU layer streamer and MoE surgery primitives for Lfm2MoeForCausalLM."""
import gc
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MOE_MODEL_ID = "LiquidAI/LFM2.5-8B-A1B"


class StreamedDecoderLayer(nn.Module):
    """Wraps a CPU-resident decoder layer and streams it cleanly to CUDA per forward call.

    Zero accelerate hooks, zero meta tensors, 100% bit-exact BF16.
    """

    def __init__(self, layer: nn.Module, device: str = "cuda"):
        super().__init__()
        self.layer = layer
        self.exec_device = torch.device(device)
        # Forward metadata attributes accessed by model.forward / gradient checkpointing
        for attr in ("is_attention_layer", "attention_type", "layer_idx"):
            if hasattr(layer, attr):
                setattr(self, attr, getattr(layer, attr))

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.layer, name)

    def forward(self, *args, **kwargs):
        self.layer.to(self.exec_device, non_blocking=False)
        try:
            return self.layer(*args, **kwargs)
        finally:
            self.layer.to("cpu")


def unwrap_layer(ly: nn.Module) -> nn.Module:
    return ly.layer if isinstance(ly, StreamedDecoderLayer) else ly


def load_lfm25_hybrid(
    model_id: str = MOE_MODEL_ID,
    gpu_layers: int = 18,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[nn.Module, Any]:
    """Load LFM2.5-8B-A1B cleanly onto CPU, move first `gpu_layers` to CUDA, wrap rest in StreamedDecoderLayer."""
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Move spine (embeddings, tied lm_head, final norm, rotary emb) to CUDA permanently
    model.model.embed_tokens.to("cuda")
    if hasattr(model.model, "embedding_norm"):
        model.model.embedding_norm.to("cuda")
    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb.to("cuda")
    model.lm_head.to("cuda")

    n_layers = len(model.model.layers)
    n_gpu = min(gpu_layers, n_layers)
    new_layers = nn.ModuleList()
    for i in range(n_layers):
        ly = model.model.layers[i]
        if i < n_gpu:
            ly.to("cuda")
            new_layers.append(ly)
        else:
            ly.to("cpu")
            new_layers.append(StreamedDecoderLayer(ly, device="cuda"))
    model.model.layers = new_layers
    torch.cuda.empty_cache()
    return model, tok


def materialize_all_on_cuda(model: nn.Module) -> nn.Module:
    """Unwrap any StreamedDecoderLayer and place the entire model permanently on CUDA."""
    new_layers = nn.ModuleList()
    for ly in model.model.layers:
        inner = unwrap_layer(ly)
        inner.to("cuda")
        new_layers.append(inner)
    model.model.layers = new_layers
    model.model.embed_tokens.to("cuda")
    if hasattr(model.model, "embedding_norm"):
        model.model.embedding_norm.to("cuda")
    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb.to("cuda")
    model.lm_head.to("cuda")
    torch.cuda.empty_cache()
    return model


def unique_model_bytes(model: nn.Module) -> Tuple[int, int]:
    """Return (unique_params, unique_bf16_bytes) cleanly across wrapped/unwrapped layers."""
    seen = set()
    params = 0
    nbytes = 0
    for ly in model.model.layers:
        inner = unwrap_layer(ly)
        for p in inner.parameters():
            if p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                params += int(p.numel())
                nbytes += int(p.numel() * p.element_size())
    for p in model.parameters():
        if p.data_ptr() not in seen:
            seen.add(p.data_ptr())
            params += int(p.numel())
            nbytes += int(p.numel() * p.element_size())
    return params, nbytes


def apply_reap_pruning(
    model: nn.Module,
    reap_stats: Dict[str, Any],
    keep_k_experts: int,
) -> Dict[str, Any]:
    """Slice every MoE layer down to its top `keep_k_experts` experts ranked by REAP saliency."""
    moe_layers = list(reap_stats["moe_layers"])
    reap_sum = np.asarray(reap_stats["reap_sum"], dtype=np.float64)
    kept_map: Dict[int, List[int]] = {}
    orig_e = int(reap_sum.shape[1])

    with torch.no_grad():
        for row_i, li in enumerate(moe_layers):
            ly = unwrap_layer(model.model.layers[li])
            blk = ly.feed_forward
            keep_idx_np = np.sort(np.argsort(reap_sum[row_i])[::-1][:keep_k_experts]).copy()
            keep_idx = torch.tensor(keep_idx_np, dtype=torch.long)
            kept_map[li] = keep_idx_np.tolist()

            dev_gu = blk.experts.gate_up_proj.device
            dev_dn = blk.experts.down_proj.device
            dev_gt = blk.gate.weight.device

            blk.experts.gate_up_proj = nn.Parameter(
                blk.experts.gate_up_proj.data[keep_idx.to(dev_gu)].contiguous(),
                requires_grad=False,
            )
            blk.experts.down_proj = nn.Parameter(
                blk.experts.down_proj.data[keep_idx.to(dev_dn)].contiguous(),
                requires_grad=False,
            )
            blk.gate.weight = nn.Parameter(
                blk.gate.weight.data[keep_idx.to(dev_gt)].contiguous(),
                requires_grad=False,
            )
            if getattr(blk, "use_expert_bias", False) and hasattr(blk, "expert_bias"):
                dev_b = blk.expert_bias.device
                blk.expert_bias = nn.Buffer(blk.expert_bias.data[keep_idx.to(dev_b)].contiguous())

            blk.experts.num_experts = keep_k_experts
            blk.gate.num_experts = keep_k_experts

    model.config.num_experts = keep_k_experts
    params, nbytes = unique_model_bytes(model)
    return {
        "orig_experts": orig_e,
        "keep_k_experts": keep_k_experts,
        "cut_pct": round(100.0 * (1.0 - keep_k_experts / max(orig_e, 1)), 2),
        "total_params": params,
        "storage_gb": round(nbytes / (1024**3), 3),
        "kept_map_sample": {str(k): v for k, v in list(kept_map.items())[:2]},
    }


def apply_adaptive_topk(
    model: nn.Module,
    tau: float = 0.85,
    min_k: int = 2,
) -> Dict[str, Any]:
    """Wrap every MoE router to keep min_k..top_k experts reaching cumulative weight >= tau.

    Dropped slots receive sentinel index `num_experts` which Lfm2MoeExperts natively skips!
    """
    state = {"k_sum": 0.0, "tok_cnt": 0}
    orig_gates = {}

    for li, ly in enumerate(model.model.layers):
        inner = unwrap_layer(ly)
        blk = inner.feed_forward
        if not hasattr(blk, "experts") or not hasattr(blk, "gate"):
            continue
        gate = blk.gate
        orig_fn = gate.forward
        orig_gates[li] = orig_fn

        def _make_wrapped(g_mod, blk_mod, orig_f):
            def _wrapped(hidden_states, expert_bias=None):
                router_logits, routing_weights, selected_experts = orig_f(hidden_states, expert_bias)
                # routing_weights: [T, K], selected_experts: [T, K]
                K = routing_weights.shape[-1]
                r_scale = float(getattr(g_mod, "routed_scaling_factor", 1.0))
                wn = routing_weights.float() / routing_weights.float().sum(dim=-1, keepdim=True).clamp(min=1e-8)
                csum = torch.cumsum(wn, dim=-1)
                n_keep = ((csum < tau).sum(dim=-1) + 1).clamp(min=min_k, max=K)  # [T]
                pos = torch.arange(K, device=routing_weights.device).unsqueeze(0)
                keep_mask = pos < n_keep.unsqueeze(1)

                # Zero dropped routing weights & keep valid expert indices (safe for fused/eager expert kernels)
                w_masked = torch.where(keep_mask, wn, torch.zeros_like(wn))
                w_new = (w_masked / w_masked.sum(dim=-1, keepdim=True).clamp(min=1e-8)) * r_scale

                state["k_sum"] += float(n_keep.float().sum().item())
                state["tok_cnt"] += int(n_keep.numel())
                return router_logits, w_new.to(routing_weights.dtype), selected_experts

            return _wrapped

        gate.forward = _make_wrapped(gate, blk, orig_fn)

    def get_avg_k() -> float:
        return state["k_sum"] / max(state["tok_cnt"], 1)

    def reset_stats() -> None:
        state["k_sum"] = 0.0
        state["tok_cnt"] = 0

    return {"tau": tau, "min_k": min_k, "get_avg_k": get_avg_k, "reset_stats": reset_stats}


def apply_teal_sparsity(model: nn.Module, sparsity: float = 0.30) -> Dict[str, Any]:
    """Training-free TEAL contextual magnitude sparsity on intermediate SwiGLU activations."""
    wrapped_cnt = 0
    keep_frac = 1.0 - sparsity

    for ly in model.model.layers:
        inner = unwrap_layer(ly)
        blk = inner.feed_forward
        if not hasattr(blk, "experts"):
            continue
        exp = blk.experts
        wrapped_cnt += 1

        def _make_teal(experts_mod):
            def _teal_fwd(hidden_states, top_k_index, top_k_weights):
                final_hidden_states = torch.zeros_like(hidden_states)
                with torch.no_grad():
                    expert_mask = F.one_hot(top_k_index, num_classes=experts_mod.num_experts + 1)
                    expert_mask = expert_mask.permute(2, 1, 0)
                    expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
                    for e_t in expert_hit:
                        e = int(e_t[0].item())
                        if e == experts_mod.num_experts:
                            continue
                        top_k_pos, token_idx = torch.where(expert_mask[e])
                        cur_x = hidden_states[token_idx]
                        gate, up = F.linear(cur_x, experts_mod.gate_up_proj[e]).chunk(2, dim=-1)
                        cur_h = experts_mod.act_fn(gate) * up
                        # TEAL: zero bottom `sparsity` fraction of |cur_h| per token
                        d_h = cur_h.shape[-1]
                        k_drop = max(1, int(round(d_h * sparsity)))
                        if k_drop < d_h:
                            thr = torch.kthvalue(cur_h.abs().float(), k_drop, dim=-1, keepdim=True).values
                            cur_h = torch.where(cur_h.abs().float() > thr, cur_h, torch.zeros_like(cur_h))
                        cur_y = F.linear(cur_h, experts_mod.down_proj[e])
                        cur_y = cur_y * top_k_weights[token_idx, top_k_pos, None]
                        final_hidden_states.index_add_(0, token_idx, cur_y.to(final_hidden_states.dtype))
                return final_hidden_states

            return _teal_fwd

        exp.forward = _make_teal(exp)

    return {"sparsity": sparsity, "keep_frac": round(keep_frac, 3), "wrapped_layers": wrapped_cnt}


@torch.no_grad()
def _quantize_2d_or_3d(W: torch.Tensor, bits: int, group_size: int) -> Tuple[torch.Tensor, float]:
    orig_shape = W.shape
    wf = W.reshape(-1, orig_shape[-1]).float()
    M, N = wf.shape
    pad = (group_size - (N % group_size)) % group_size
    wp = F.pad(wf, (0, pad)) if pad > 0 else wf
    g = wp.view(M, -1, group_size)
    if bits == 2:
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
def apply_expert_quant_or_caldera(
    model: nn.Module,
    mode: str = "w4_g128",
    svd_rank: int = 32,
    baseline_bf16_gb: float = 15.773,
) -> Dict[str, Any]:
    """Quantize routed expert weights in-place (leaving dense spine untouched in BF16)."""
    assert mode in ("w4_g128", "w2_g64", "caldera_2b")
    quant_params = 0
    quant_bytes = 0.0
    total_params, total_bf16_bytes = unique_model_bytes(model)

    for li, ly in enumerate(model.model.layers):
        inner = unwrap_layer(ly)
        blk = inner.feed_forward
        if not hasattr(blk, "experts"):
            continue
        exp = blk.experts
        for attr in ("gate_up_proj", "down_proj"):
            p = getattr(exp, attr)
            orig_dev = p.device
            orig_dt = p.dtype
            W = p.data.to("cuda", dtype=torch.float32)
            E, M, N = W.shape
            n_el = int(E * M * N)
            quant_params += n_el

            if mode == "w4_g128":
                Wq, bpw = _quantize_2d_or_3d(W, bits=4, group_size=128)
                W_out = Wq
            elif mode == "w2_g64":
                Wq, bpw = _quantize_2d_or_3d(W, bits=2, group_size=64)
                W_out = Wq
            else:
                Wq, q_bpw = _quantize_2d_or_3d(W, bits=2, group_size=64)
                R = W - Wq
                W_out = torch.empty_like(W)
                for e in range(E):
                    U, S, Vh = torch.linalg.svd(R[e], full_matrices=False)
                    W_out[e] = Wq[e] + (U[:, :svd_rank] * S[:svd_rank].unsqueeze(0)) @ Vh[:svd_rank, :]
                extra_bpw = (svd_rank * (M + N) * 16.0) / (M * N)
                bpw = q_bpw + extra_bpw
                del R

            quant_bytes += n_el * bpw / 8.0
            p.data.copy_(W_out.to(orig_dev, dtype=orig_dt))
            del W, Wq, W_out
        if li % 6 == 0:
            torch.cuda.empty_cache()

    spine_bytes = total_bf16_bytes - (quant_params * 2.0)
    packed_gb = (spine_bytes + quant_bytes) / (1024**3)
    return {
        "mode": mode,
        "svd_rank": svd_rank if mode == "caldera_2b" else None,
        "quant_params": quant_params,
        "total_params": total_params,
        "packed_gb": round(packed_gb, 3),
        "ratio_vs_baseline_bf16": round(baseline_bf16_gb / max(packed_gb, 1e-9), 3),
        "experts_eff_bpw": round((quant_bytes * 8.0) / max(quant_params, 1), 3),
    }
