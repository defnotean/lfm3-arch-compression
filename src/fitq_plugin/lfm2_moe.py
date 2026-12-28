# SPDX-License-Identifier: Apache-2.0
"""Drop-in FITQ 2.0 family plugin for LiquidAI LFM2.5-8B-A1B (model_type = ``lfm2_moe``)."""
from __future__ import annotations

import importlib
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.families._common import (
    grouped_experts_forward,
    offloaded_experts_batch_forward,
    topk_lowest,
)
from fitq.convert.families.decoder import DecoderArch
from fitq.convert.families.registry import register_family, register_router

_LFM2_ROUTER_OK: set[tuple] = set()


@register_router("lfm2_sigmoid_bias_topk")
def _route_lfm2_sigmoid_bias(self, hidden_states, expert_bias=None):
    """Exact match for transformers Lfm2MoeTopKRouter.forward (sigmoid + sibling expert_bias + top-k)."""
    router_logits = F.linear(hidden_states, self.weight)
    routing_weights = router_logits.sigmoid()
    if expert_bias is None:
        expert_bias = getattr(self, "expert_bias", None)
    if self.use_expert_bias and expert_bias is not None:
        scores_for_routing = routing_weights + expert_bias
        _, selected_experts = topk_lowest(scores_for_routing, self.top_k)
        routing_weights = torch.gather(routing_weights, dim=1, index=selected_experts).type_as(router_logits)
    else:
        routing_weights, selected_experts = topk_lowest(routing_weights, self.top_k)

    if self.norm_topk_prob:
        routing_weights = routing_weights / (routing_weights.sum(dim=-1, keepdim=True) + 1e-6)
    routing_weights = routing_weights * self.routed_scaling_factor
    return router_logits, routing_weights, selected_experts


@torch.no_grad()
def _pin_lfm2_router(mod, expert_bias) -> None:
    """Verify exact 64-token parity against Lfm2MoeTopKRouter.forward(x, expert_bias) and pin."""
    cls = type(mod)
    key = (cls, bool(getattr(mod, "norm_topk_prob", False)), bool(getattr(mod, "use_expert_bias", False)))
    if key not in _LFM2_ROUTER_OK:
        g = torch.Generator().manual_seed(0)
        x = torch.randn(64, mod.weight.shape[1], generator=g).to(mod.weight.device, mod.weight.dtype)
        eb = expert_bias.to(mod.weight.device) if expert_bias is not None else None
        ref = cls.forward(mod, x, eb)
        own = _route_lfm2_sigmoid_bias(mod, x, eb)
        k = own[2].shape[-1]
        ok = (
            torch.equal(ref[0], own[0])
            and ref[1].dtype == own[1].dtype
            and torch.allclose(ref[1].float().sort(-1).values, own[1].float().sort(-1).values, rtol=1e-5, atol=1e-7)
        )
        scores = ref[0].sigmoid() + (eb if eb is not None else 0.0)
        v = torch.sort(scores, dim=-1, descending=True).values
        clear = v[..., k - 1] != v[..., k]
        same = (ref[2].sort(-1).values == own[2].sort(-1).values).all(-1)
        ok = ok and bool((same | ~clear).all())
        if not ok:
            raise RuntimeError(f"{cls.__name__}: pinned LFM2 router does not match class forward")
        _LFM2_ROUTER_OK.add(key)
    mod.expert_bias = expert_bias
    mod.forward = types.MethodType(_route_lfm2_sigmoid_bias, mod)


@register_family("lfm2_moe")
class Lfm2MoeArch(DecoderArch):
    """Hybrid ShortConv + GQA + per-expert w1/w2/w3 MoE adapter for ``Lfm2MoeForCausalLM``."""

    CODE_PATH = "lfm2_moe"

    def _load_ends(self) -> None:
        st = self.st
        self.embed_w = self.ck.get(st.embedding_name).to(self.dev, self.dtype)
        norm_eps = getattr(self.tc, "norm_eps", getattr(self.tc, "rms_norm_eps", 1e-5))
        with torch.device("meta"):
            norm = self.Norm(self.D, eps=norm_eps)
        norm = norm.to(self.dtype)
        norm.weight = nn.Parameter(self.ck.get(st.final_norm_name).to(self.dev, self.dtype), requires_grad=False)
        self.norm = norm.eval().requires_grad_(False)
        self.embed_norm = None
        self._nope = None

    def layer_kwargs(self, B: int, S: int) -> dict:
        key = (B, S)
        if key not in self._kw:
            x = torch.zeros(B, S, self.D, dtype=self.dtype, device=self.dev)
            pos = torch.arange(S, device=self.dev).view(1, -1).expand(B, -1)
            mask_fn = getattr(self.M, "create_causal_mask", None)
            if mask_fn is None:
                mask_fn = getattr(importlib.import_module("transformers.masking_utils"), "create_causal_mask")
            causal_mask = mask_fn(
                config=self.tc, inputs_embeds=x, attention_mask=None, past_key_values=None, position_ids=pos
            )
            pe = self.rotary(x, pos)
            self._kw = {
                key: {
                    "full_attention": dict(
                        position_embeddings=pe,
                        attention_mask=causal_mask,
                        position_ids=pos,
                        cache=None,
                        use_cache=False,
                    ),
                    "conv": dict(
                        position_embeddings=pe,
                        attention_mask=None,
                        position_ids=pos,
                        cache=None,
                        use_cache=False,
                    ),
                }
            }
        return self._kw[key]

    def _bind_experts(self, layer: nn.Module, l: int, offload_names: set[str], chunk_size: int | None) -> None:
        ex = self.experts(layer)
        if ex is None:
            return
        ex._experts_gated = True
        if not getattr(ex, "_custom_forward", False):
            ex.forward = grouped_experts_forward.__get__(ex)
            ex._fitq_eval_batch_fn = (
                lambda _s, calls, *, dev: offloaded_experts_batch_forward(_s, calls, dev=dev, variant="auto")
            )
            _base_fwd = ex.forward

            def _sb_dispatch(_s, hs, idx, wts, *_a, _f=_base_fwd, **_kw):
                ov = getattr(_s, "_fitq_superbatch_override", None)
                if ov is not None:
                    return ov(hs, idx, wts, *_a, **_kw)
                return _f(hs, idx, wts, *_a, **_kw)

            ex.forward = _sb_dispatch.__get__(ex)
            ex._fitq_superbatch_proxied = True
        if offload_names:
            self._mark_offloaded_experts(ex, chunk_size)
        ff = getattr(layer, "feed_forward", None)
        gate = self.router(layer)
        if gate is not None:
            eb = getattr(ff, "expert_bias", None) if (ff is not None and getattr(ff, "use_expert_bias", False)) else None
            _pin_lfm2_router(gate, eb)
        ex.fitq_blocks = self.expert_blocks(l)
