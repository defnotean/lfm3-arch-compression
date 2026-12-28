import gc
import os
import types
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ORIG_PARAMS = 1_728_801_536
ORIG_GLOBAL_KV_BYTES_PER_TOK = 2 * 6 * 4 * 128 * 2  # 12,288 bytes/tok in BF16


def snap_multiple(val: float, mult: int = 128, min_val: int = 256) -> int:
    return max(min_val, int(round(val / mult) * mult))


def model_stats(model) -> Dict[str, Any]:
    seen = set()
    total = 0
    for p in model.parameters():
        ptr = p.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        total += p.numel()

    lts = list(model.config.layer_types)
    n_kv = model.config.num_key_value_heads
    hd = model.config.head_dim
    kv_bytes = 0
    for i, lt in enumerate(lts):
        if lt != "full_attention":
            continue
        layer = model.model.layers[i]
        op = getattr(layer, "self_attn", None)
        if op is None or isinstance(op, BypassOperator):
            continue
        if isinstance(op, NoPELatentKVWrapper):
            # K_rope (256 elems) + latent c (rank elems) in BF16
            kv_bytes += (n_kv * 64 + op.rank) * 2
        else:
            kv_bytes += 2 * n_kv * hd * 2

    return {
        "total_unique_params": int(total),
        "param_reduction_pct": round(100.0 * (1.0 - total / ORIG_PARAMS), 3),
        "bf16_weights_mb": round(total * 2 / (1024**2), 2),
        "num_layers": len(lts),
        "global_kv_bytes_per_tok_bf16": int(kv_bytes),
        "kv_reduction_pct": round(100.0 * (1.0 - kv_bytes / ORIG_GLOBAL_KV_BYTES_PER_TOK), 2),
    }


def clone_state_to_cpu(model) -> Dict[str, torch.Tensor]:
    """Snapshot all weights once to CPU RAM for instant clean restores between ablations."""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def restore_fresh_model(model_cls_factory, cpu_sd: Dict[str, torch.Tensor]):
    """Constructs a fresh unmodified LFM3 model shell and loads cpu_sd (zero HF network hit)."""
    m = model_cls_factory()
    m.load_state_dict(cpu_sd, strict=True)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


# ---------------------------------------------------------------------------
# 1. SwiGLU Width Pruning + Exact Closed-Form Ridge OBS/LS + FLAP Bias
# ---------------------------------------------------------------------------

def _allocate_het_ks(
    flap_scores: List[np.ndarray],
    layer_e_fluct: List[float],
    target_total_k: int,
    d_ff: int,
    mult: int = 128,
    min_k: int = 256,
) -> List[int]:
    num_layers = len(flap_scores)
    keep_frac = target_total_k / float(num_layers * d_ff)
    all_norm = np.concatenate([f / max(e, 1e-12) for f, e in zip(flap_scores, layer_e_fluct)])
    thresh = float(np.quantile(all_norm, 1.0 - keep_frac))
    ks = [
        min(d_ff, snap_multiple(int((f / max(e, 1e-12) >= thresh).sum()), mult=mult, min_val=min_k))
        for f, e in zip(flap_scores, layer_e_fluct)
    ]
    # Snap total exactly to target_total_k using marginal normalized FLAP loss
    sorted_norms = [np.sort(f / max(e, 1e-12)) for f, e in zip(flap_scores, layer_e_fluct)]
    while sum(ks) > target_total_k:
        best_i, best_loss = 0, float("inf")
        for i in range(num_layers):
            if ks[i] - mult < min_k:
                continue
            start = d_ff - ks[i]
            loss = float(sorted_norms[i][start : start + mult].sum())
            if loss < best_loss:
                best_loss, best_i = loss, i
        ks[best_i] -= mult
    while sum(ks) < target_total_k:
        best_i, best_gain = 0, -1.0
        for i in range(num_layers):
            if ks[i] + mult > d_ff:
                continue
            end = d_ff - ks[i]
            gain = float(sorted_norms[i][end - mult : end].sum())
            if gain > best_gain:
                best_gain, best_i = gain, i
        ks[best_i] += mult
    return ks


def compute_swiglu_obs_solutions(
    model,
    cal_ids: torch.Tensor,
    cut_pcts: Sequence[int] = (10, 20, 30, 40),
    ridge_scale: float = 1e-4,
    batch_size: int = 4,
    chunk_layers: int = 4,
    cache_path: Optional[str] = "/content/runs/phase2/obs_solutions.pt",
) -> Dict[str, Any]:
    if cache_path and os.path.exists(cache_path):
        print(f"[obs] Loading cached OBS solutions from {cache_path}", flush=True)
        return torch.load(cache_path, weights_only=False)

    num_layers = len(model.model.layers)
    d_ff = model.config.intermediate_size
    d_model = model.config.hidden_size

    # Pass 1 (cheap): get global Wanda/FLAP/mean/var across all 24 layers to decide heterogeneous ks
    print(f"[obs] Pass 1: Collecting streaming SwiGLU stats ({len(cal_ids)} seqs)...", flush=True)
    sum_a = [torch.zeros(d_ff, dtype=torch.float64, device="cuda") for _ in range(num_layers)]
    sumsq_a = [torch.zeros(d_ff, dtype=torch.float64, device="cuda") for _ in range(num_layers)]
    tok_cnt = 0

    def make_stat_hook(lidx: int):
        def hook(_m, inp):
            a = inp[0].detach().reshape(-1, d_ff).float()
            sum_a[lidx].add_(a.sum(dim=0).double())
            sumsq_a[lidx].add_(a.pow(2).sum(dim=0).double())
            if lidx == 0:
                nonlocal tok_cnt
                tok_cnt += a.shape[0]
        return hook

    hs = [model.model.layers[i].feed_forward.w2.register_forward_pre_hook(make_stat_hook(i)) for i in range(num_layers)]
    try:
        with torch.no_grad():
            for s in range(0, len(cal_ids), batch_size):
                model(input_ids=cal_ids[s : s + batch_size].to("cuda"), use_cache=False)
    finally:
        for h in hs:
            h.remove()

    wanda_scores, flap_scores, layer_e_fluct, means_cpu = [], [], [], []
    for i in range(num_layers):
        mu = (sum_a[i] / tok_cnt).float()
        ex2 = (sumsq_a[i] / tok_cnt).float()
        var = (ex2 - mu.pow(2)).clamp(min=0.0)
        w2_nsq = model.model.layers[i].feed_forward.w2.weight.detach().float().pow(2).sum(dim=0)
        w_sc = (w2_nsq.sqrt() * ex2.sqrt()).cpu().numpy()
        f_sc = (w2_nsq * var).cpu().numpy()
        wanda_scores.append(w_sc)
        flap_scores.append(f_sc)
        layer_e_fluct.append(float(f_sc.sum()))
        means_cpu.append(mu.cpu())
    del sum_a, sumsq_a
    gc.collect()
    torch.cuda.empty_cache()

    # Pre-compute uniform & heterogeneous keep counts per cut_pct
    plans: Dict[int, Dict[str, Any]] = {}
    for pct in cut_pcts:
        k_unif = snap_multiple(d_ff * (1.0 - pct / 100.0), mult=128, min_val=256)
        het_ks = _allocate_het_ks(flap_scores, layer_e_fluct, num_layers * k_unif, d_ff, mult=128, min_k=256)
        plans[pct] = {"k_unif": k_unif, "het_ks": het_ks}
        print(f"  [obs] cut={pct}% | unif_k={k_unif} | het_k={min(het_ks)}..{max(het_ks)} (avg {np.mean(het_ks):.0f})", flush=True)

    # Pass 2: Chunked centered Gram covariance + exact closed-form Ridge OBS/LS w2 + bias
    print(f"[obs] Pass 2: Solving closed-form Ridge OBS in {chunk_layers}-layer chunks...", flush=True)
    solutions: Dict[int, Dict[str, List[Any]]] = {
        pct: {
            "unif_keep": [],
            "het_keep": [],
            "het_w2_obs": [],
            "het_b_obs": [],
            "het_b_flap": [],
        }
        for pct in cut_pcts
    }

    for c0 in range(0, num_layers, chunk_layers):
        c1 = min(c0 + chunk_layers, num_layers)
        grams: Dict[int, torch.Tensor] = {}
        cnts: Dict[int, int] = {}

        def make_gram_hook(lidx: int):
            def hook(_m, inp):
                a = inp[0].detach().reshape(-1, d_ff).float()
                g = a.T @ a
                if lidx not in grams:
                    grams[lidx] = g
                    cnts[lidx] = a.shape[0]
                else:
                    grams[lidx].add_(g)
                    cnts[lidx] += a.shape[0]
            return hook

        hs = [model.model.layers[i].feed_forward.w2.register_forward_pre_hook(make_gram_hook(i)) for i in range(c0, c1)]
        try:
            with torch.no_grad():
                for s in range(0, len(cal_ids), batch_size):
                    model(input_ids=cal_ids[s : s + batch_size].to("cuda"), use_cache=False)
        finally:
            for h in hs:
                h.remove()

        for i in range(c0, c1):
            G = grams.pop(i) / max(cnts[i], 1)
            mu = means_cpu[i].to("cuda")
            Sigma = G - torch.outer(mu, mu)
            Sigma = 0.5 * (Sigma + Sigma.T)
            W2 = model.model.layers[i].feed_forward.w2.weight.detach().float()  # [d_model, d_ff]

            for pct in cut_pcts:
                k_u = plans[pct]["k_unif"]
                k_h = plans[pct]["het_ks"][i]
                order_w = np.argsort(wanda_scores[i])[::-1]
                order_f = np.argsort(flap_scores[i])[::-1]
                keep_u = torch.tensor(np.sort(order_w[:k_u]).copy(), dtype=torch.long)
                keep_h = torch.tensor(np.sort(order_f[:k_h]).copy(), dtype=torch.long)
                solutions[pct]["unif_keep"].append(keep_u)
                solutions[pct]["het_keep"].append(keep_h)

                if k_h == d_ff:
                    solutions[pct]["het_w2_obs"].append(W2.to(torch.bfloat16).cpu())
                    solutions[pct]["het_b_obs"].append(torch.zeros(d_model, dtype=torch.bfloat16))
                    solutions[pct]["het_b_flap"].append(torch.zeros(d_model, dtype=torch.bfloat16))
                    continue

                drop_np = np.setdiff1d(np.arange(d_ff), keep_h.numpy(), assume_unique=True)
                K = keep_h.to("cuda")
                D = torch.tensor(drop_np, dtype=torch.long, device="cuda")

                S_kk = Sigma[K][:, K]
                tr = float(torch.trace(S_kk).item())
                lam = ridge_scale * (tr / max(k_h, 1)) if tr > 0 else 1e-4
                S_kk_reg = S_kk + lam * torch.eye(k_h, device="cuda", dtype=torch.float32)
                S_kd = Sigma[K][:, D]
                # Solve (S_kk + lam I) X = S_kd  => delta_W2 = W2_D @ X^T
                X = torch.linalg.solve(S_kk_reg, S_kd)  # [K, D]
                W2_D = W2[:, D]
                W2_K = W2[:, K]
                delta_W2 = W2_D @ X.T  # [d_model, K]
                W2_obs = W2_K + delta_W2
                b_flap = W2_D @ mu[D]
                b_obs = b_flap - delta_W2 @ mu[K]

                solutions[pct]["het_w2_obs"].append(W2_obs.to(torch.bfloat16).cpu())
                solutions[pct]["het_b_obs"].append(b_obs.to(torch.bfloat16).cpu())
                solutions[pct]["het_b_flap"].append(b_flap.to(torch.bfloat16).cpu())

            del G, Sigma, W2
        grams.clear()
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  [obs] solved layers {c0}..{c1-1}", flush=True)

    payload = {"plans": plans, "solutions": solutions, "ridge_scale": ridge_scale, "cal_tokens": int(tok_cnt)}
    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        torch.save(payload, cache_path)
        print(f"[obs] Saved {cache_path}", flush=True)
    return payload


def apply_swiglu_pruning(model, obs_payload: Dict[str, Any], cut_pct: int, mode: str = "het_obs") -> Dict[str, Any]:
    assert mode in ("unif_raw", "het_flap", "het_obs")
    sol = obs_payload["solutions"][cut_pct]
    d_model = model.config.hidden_size
    ks = []
    for i, layer in enumerate(model.model.layers):
        ff = layer.feed_forward
        keep = (sol["unif_keep"][i] if mode == "unif_raw" else sol["het_keep"][i]).to("cuda")
        k = int(keep.numel())
        ks.append(k)
        dev = ff.w1.weight.device
        dt = ff.w1.weight.dtype

        new_w1 = nn.Linear(d_model, k, bias=False, device=dev, dtype=dt)
        new_w3 = nn.Linear(d_model, k, bias=False, device=dev, dtype=dt)
        use_bias = mode in ("het_flap", "het_obs")
        new_w2 = nn.Linear(k, d_model, bias=use_bias, device=dev, dtype=dt)

        with torch.no_grad():
            new_w1.weight.copy_(ff.w1.weight[keep])
            new_w3.weight.copy_(ff.w3.weight[keep])
            if mode == "het_obs":
                new_w2.weight.copy_(sol["het_w2_obs"][i].to(dev, dtype=dt))
                new_w2.bias.copy_(sol["het_b_obs"][i].to(dev, dtype=dt))
            elif mode == "het_flap":
                new_w2.weight.copy_(ff.w2.weight[:, keep])
                new_w2.bias.copy_(sol["het_b_flap"][i].to(dev, dtype=dt))
            else:
                new_w2.weight.copy_(ff.w2.weight[:, keep])

        ff.w1 = new_w1
        ff.w3 = new_w3
        ff.w2 = new_w2
    return {"cut_pct": cut_pct, "mode": mode, "ks": ks, "avg_k": round(float(np.mean(ks)), 1)}


# ---------------------------------------------------------------------------
# 2. Operator Bypass & Full Block Removal
# ---------------------------------------------------------------------------

class BypassOperator(nn.Module):
    def __init__(self, is_attn: bool = False):
        super().__init__()
        self.is_attn = is_attn

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        z = torch.zeros_like(hidden_states)
        return (z, None) if self.is_attn else z


def apply_operator_bypass(model, layer_indices: Sequence[int]) -> Dict[str, Any]:
    lts = list(model.config.layer_types)
    bypassed = []
    for l in layer_indices:
        layer = model.model.layers[l]
        lt = lts[l]
        if lt == "conv":
            layer.conv = BypassOperator(is_attn=False)
        else:
            layer.self_attn = BypassOperator(is_attn=True)
        layer.operator_norm = nn.Identity()
        layer.post_operator_norm = nn.Identity()
        bypassed.append((l, lt))
    return {"bypassed": bypassed}


def apply_full_block_removal(model, layer_indices: Sequence[int]) -> Dict[str, Any]:
    drop_set = set(layer_indices)
    old_lts = list(model.config.layer_types)
    kept_layers = []
    new_lts = []
    for i, layer in enumerate(model.model.layers):
        if i in drop_set:
            continue
        new_idx = len(kept_layers)
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "layer_idx"):
            layer.self_attn.layer_idx = new_idx
        if hasattr(layer, "conv") and hasattr(layer.conv, "layer_idx"):
            layer.conv.layer_idx = new_idx
        kept_layers.append(layer)
        new_lts.append(old_lts[i])

    model.model.layers = nn.ModuleList(kept_layers)
    model.config.layer_types = new_lts
    model.config.num_hidden_layers = len(new_lts)
    return {"removed": sorted(drop_set), "new_num_layers": len(new_lts)}


# ---------------------------------------------------------------------------
# 3. SVD-LLM Whitened Low-Rank Factorization (Roofline Showdown — H3)
# ---------------------------------------------------------------------------

def _whiten_cholesky_or_eigh(G: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    G = 0.5 * (G.double() + G.double().T)
    d = G.shape[0]
    tr = float(torch.trace(G).item())
    ridge = 1e-4 * (tr / max(d, 1)) if tr > 0 else 1e-6
    eye = torch.eye(d, dtype=torch.float64, device=G.device)
    try:
        L = torch.linalg.cholesky(G + ridge * eye)
        L_inv = torch.linalg.solve_triangular(L, eye, upper=False)
        return L, L_inv
    except RuntimeError:
        evals, evecs = torch.linalg.eigh(G)
        max_e = float(evals.max().item())
        evals = evals.clamp(min=max(max_e * 1e-8, 1e-12))
        sq = torch.sqrt(evals)
        L = evecs * sq.unsqueeze(0)
        L_inv = (evecs / sq.unsqueeze(0)).T
        return L, L_inv


def _make_low_rank_pair(W: torch.Tensor, G: torch.Tensor, rank: int, bias: Optional[torch.Tensor] = None) -> nn.Sequential:
    dev = W.device
    dt = W.dtype
    m, n = W.shape
    L, L_inv = _whiten_cholesky_or_eigh(G)
    M = W.float() @ L.float()
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    U_r = U[:, :rank]
    S_r = S[:rank].clamp(min=0.0)
    Vh_r = Vh[:rank, :]
    sqrt_S = torch.sqrt(S_r)
    A = U_r * sqrt_S.unsqueeze(0)                 # [m, r]
    B = (sqrt_S.unsqueeze(1) * Vh_r) @ L_inv.float()  # [r, n]

    l1 = nn.Linear(n, rank, bias=False, device=dev, dtype=dt)
    l2 = nn.Linear(rank, m, bias=(bias is not None), device=dev, dtype=dt)
    with torch.no_grad():
        l1.weight.copy_(B.to(dt))
        l2.weight.copy_(A.to(dt))
        if bias is not None:
            l2.bias.copy_(bias.to(dt))
    return nn.Sequential(l1, l2)


def apply_whitened_svd(
    model,
    cal_ids: torch.Tensor,
    specs: List[Tuple[str, int]],
    batch_size: int = 4,
) -> Dict[str, Any]:
    """
    specs: list of (module_attr_path_from_model, rank), e.g.:
      ("model.layers.2.self_attn.q_proj", 640), ("lm_head", 1280)
    """
    grams: Dict[str, torch.Tensor] = {}
    cnts: Dict[str, int] = {}
    hooks = []

    def get_mod(path: str):
        cur = model
        for p in path.split("."):
            cur = cur[int(p)] if p.isdigit() else getattr(cur, p)
        return cur

    def set_mod(path: str, new_mod: nn.Module):
        parts = path.split(".")
        cur = model
        for p in parts[:-1]:
            cur = cur[int(p)] if p.isdigit() else getattr(cur, p)
        last = parts[-1]
        setattr(cur, last, new_mod)

    # Deduplicate shared inputs by input tensor id? Simple per-module works fast for small spec lists;
    # for large MLP lists, hook in chunks of 12 modules!
    chunk_size = 16
    applied = []
    for c0 in range(0, len(specs), chunk_size):
        chunk = specs[c0 : c0 + chunk_size]
        grams.clear()
        cnts.clear()
        hooks = []

        def make_hk(path: str):
            def hk(_m, inp):
                x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
                g = x.T @ x
                if path not in grams:
                    grams[path] = g
                    cnts[path] = x.shape[0]
                else:
                    grams[path].add_(g)
                    cnts[path] += x.shape[0]
            return hk

        for path, _r in chunk:
            mod = get_mod(path)
            hooks.append(mod.register_forward_pre_hook(make_hk(path)))
        try:
            with torch.no_grad():
                for s in range(0, len(cal_ids), batch_size):
                    model(input_ids=cal_ids[s : s + batch_size].to("cuda"), use_cache=False)
        finally:
            for h in hooks:
                h.remove()

        for path, r in chunk:
            mod = get_mod(path)
            G = grams.pop(path) / max(cnts[path], 1)
            # If tied lm_head, untying happens automatically when replacing lm_head!
            pair = _make_low_rank_pair(mod.weight.detach(), G, r, bias=mod.bias.detach() if mod.bias is not None else None)
            set_mod(path, pair)
            del G
            applied.append((path, r))
        gc.collect()
        torch.cuda.empty_cache()

    return {"svd_replaced": len(applied), "specs_sample": applied[:6]}


# ---------------------------------------------------------------------------
# 4. 50%-NoPE Joint Latent KV Compression (MLA-style, H2 & 1T Concurrency)
# ---------------------------------------------------------------------------

def _apply_rotary_pos_emb_compat(q, k, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    rot_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rot_dim], q[..., rot_dim:]
    k_rot, k_pass = k[..., :rot_dim], k[..., rot_dim:]

    def rotate_half(x):
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
    if q_pass.shape[-1] > 0:
        q_embed = torch.cat([q_embed, q_pass], dim=-1)
        k_embed = torch.cat([k_embed, k_pass], dim=-1)
    return q_embed, k_embed


class NoPELatentKVWrapper(nn.Module):
    """Compresses [K_nope (256), V (512)] (768 dims) into rank-r latent c (leaving K_rope untouched).
    Uses exact pre-attention projection/reconstruction to verify capability & NIAH losslessness;
    caches only K_rope + c conceptually (and reports exact latent KV bytes/token).
    """

    def __init__(self, attn: nn.Module, U_r: torch.Tensor, mu: torch.Tensor):
        super().__init__()
        self.attn = attn
        self.layer_idx = attn.layer_idx
        self.rank = int(U_r.shape[1])
        self.register_buffer("U_r", U_r.to(attn.q_proj.weight.dtype))
        self.register_buffer("mu", mu.to(attn.q_proj.weight.dtype))

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values=None,
        **kwargs,
    ):
        a = self.attn
        input_shape = hidden_states.shape[:-1]
        B, T = input_shape
        hidden_shape = (*input_shape, -1, a.head_dim)
        n_kv = a.config.num_key_value_heads
        n_q = a.config.num_attention_heads
        hd = a.head_dim

        q = a.q_norm(a.q_proj(hidden_states).view(*hidden_shape)).transpose(1, 2)
        k = a.k_norm(a.k_proj(hidden_states).view(*hidden_shape))  # [B, T, n_kv, hd]
        v = a.v_proj(hidden_states).view(*hidden_shape)            # [B, T, n_kv, hd]

        # Compress [K_nope, V] -> latent c of rank r -> reconstruct (MLA projection bottleneck)
        k_rope = k[..., :64]
        k_nope = k[..., 64:].reshape(B, T, n_kv * 64)
        v_flat = v.reshape(B, T, n_kv * hd)
        kv = torch.cat([k_nope, v_flat], dim=-1)  # [B, T, 768]
        c = (kv - self.mu) @ self.U_r             # [B, T, r]
        kv_hat = c @ self.U_r.T + self.mu         # [B, T, 768]
        k_nope_hat = kv_hat[..., : n_kv * 64].view(B, T, n_kv, 64)
        v_hat = kv_hat[..., n_kv * 64 :].view(B, T, n_kv, hd)

        k_comp = torch.cat([k_rope, k_nope_hat], dim=-1).transpose(1, 2)
        v_comp = v_hat.transpose(1, 2)

        cos, sin = position_embeddings
        q, k_comp = _apply_rotary_pos_emb_compat(q, k_comp, cos, sin)

        if past_key_values is not None:
            k_comp, v_comp = past_key_values.update(k_comp, v_comp, self.layer_idx)

        # GQA repeat
        n_rep = n_q // n_kv
        if n_rep > 1:
            k_exp = k_comp[:, :, None, :, :].expand(B, n_kv, n_rep, k_comp.shape[2], hd).reshape(B, n_q, k_comp.shape[2], hd)
            v_exp = v_comp[:, :, None, :, :].expand(B, n_kv, n_rep, v_comp.shape[2], hd).reshape(B, n_q, v_comp.shape[2], hd)
        else:
            k_exp, v_exp = k_comp, v_comp

        is_causal = attention_mask is None and T > 1
        attn_out = F.scaled_dot_product_attention(
            q,
            k_exp,
            v_exp,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=is_causal,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().reshape(*input_shape, n_q * hd)
        gate = torch.sigmoid(a.gate_proj(hidden_states)).unsqueeze(-1)
        attn_out = (attn_out.view(*input_shape, n_q, hd) * gate).reshape(*input_shape, n_q * hd)
        return a.o_proj(attn_out), None


def compute_nope_kv_bases(
    model,
    cal_ids: torch.Tensor,
    batch_size: int = 4,
    cache_path: Optional[str] = "/content/runs/phase2/nope_kv_bases.pt",
) -> Dict[int, Dict[str, torch.Tensor]]:
    if cache_path and os.path.exists(cache_path):
        print(f"[kv] Loading cached NoPE KV bases from {cache_path}", flush=True)
        return torch.load(cache_path, weights_only=False)

    print(f"[kv] Computing exact [K_nope, V] PCA bases for 6 full_attention layers...", flush=True)
    lts = list(model.config.layer_types)
    n_kv = model.config.num_key_value_heads
    hd = model.config.head_dim
    full_idxs = [i for i, lt in enumerate(lts) if lt == "full_attention"]
    dim = n_kv * (64 + hd)

    sums = {i: torch.zeros(dim, dtype=torch.float64, device="cuda") for i in full_idxs}
    grams = {i: torch.zeros((dim, dim), dtype=torch.float64, device="cuda") for i in full_idxs}
    cnts = {i: 0 for i in full_idxs}
    buf = {i: {} for i in full_idxs}
    hooks = []

    def make_k(li):
        def hk(_m, _inp, out):
            buf[li]["k"] = out.detach()[:, 1:, :, 64:].float()
        return hk

    def make_v(li):
        def hk(_m, _inp, out):
            B, T, _ = out.shape
            v = out.detach()[:, 1:, :].view(B, T - 1, n_kv, hd).float()
            k_nope = buf[li].pop("k").reshape(-1, n_kv * 64)
            v_flat = v.reshape(-1, n_kv * hd)
            kv = torch.cat([k_nope, v_flat], dim=-1)
            sums[li].add_(kv.sum(dim=0).double())
            grams[li].add_((kv.T @ kv).double())
            cnts[li] += kv.shape[0]
        return hk

    for li in full_idxs:
        attn = model.model.layers[li].self_attn
        hooks.append(attn.k_norm.register_forward_hook(make_k(li)))
        hooks.append(attn.v_proj.register_forward_hook(make_v(li)))

    try:
        with torch.no_grad():
            for s in range(0, len(cal_ids), batch_size):
                model(input_ids=cal_ids[s : s + batch_size].to("cuda"), use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    bases: Dict[int, Dict[str, torch.Tensor]] = {}
    for li in full_idxs:
        mu = (sums[li] / cnts[li]).float()
        G = (grams[li] / cnts[li]).float()
        Sigma = G - torch.outer(mu, mu)
        Sigma = 0.5 * (Sigma + Sigma.T)
        evals, evecs = torch.linalg.eigh(Sigma.double())
        idx = torch.flip(torch.arange(dim, device="cuda"), dims=[0])
        evecs = evecs[:, idx].float().cpu()
        bases[li] = {"U": evecs, "mu": mu.cpu()}
    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        torch.save(bases, cache_path)
    return bases


def apply_nope_kv_latent(model, bases: Dict[int, Dict[str, torch.Tensor]], layer_ranks: Dict[int, int]) -> Dict[str, Any]:
    applied = {}
    for li, r in layer_ranks.items():
        layer = model.model.layers[li]
        attn = layer.self_attn
        if isinstance(attn, BypassOperator):
            continue
        U_r = bases[li]["U"][:, :r].to(attn.q_proj.weight.device)
        mu = bases[li]["mu"].to(attn.q_proj.weight.device)
        layer.self_attn = NoPELatentKVWrapper(attn, U_r, mu)
        applied[li] = r
    return {"layer_ranks": applied}


# ---------------------------------------------------------------------------
# 5. Phase 3: Uniform-Wanda & Anchor-Protected Wanda + Closed-Form Ridge OBS
# ---------------------------------------------------------------------------

def compute_protected_obs_solutions(
    model,
    cal_ids: torch.Tensor,
    cut_pcts: Sequence[int] = (20, 30),
    protected_layers: Sequence[int] = (0, 1, 2, 22, 23),
    ridge_scale: float = 1e-4,
    batch_size: int = 4,
    chunk_layers: int = 2,
    cache_path: Optional[str] = "/content/runs/phase3/protected_obs.pt",
) -> Dict[str, Any]:
    if cache_path and os.path.exists(cache_path):
        print(f"[prot-obs] Loading cached solutions from {cache_path}", flush=True)
        return torch.load(cache_path, weights_only=False)

    num_layers = len(model.model.layers)
    d_ff = model.config.intermediate_size
    d_model = model.config.hidden_size
    prot_set = set(protected_layers)
    n_free = num_layers - len(prot_set)

    # Pass 1: streaming Wanda scores + means
    print(f"[prot-obs] Pass 1: Collecting streaming SwiGLU Wanda stats ({len(cal_ids)} seqs)...", flush=True)
    sum_a = [torch.zeros(d_ff, dtype=torch.float64, device="cuda") for _ in range(num_layers)]
    sumsq_a = [torch.zeros(d_ff, dtype=torch.float64, device="cuda") for _ in range(num_layers)]
    tok_cnt = 0

    def make_stat_hook(lidx: int):
        def hook(_m, inp):
            a = inp[0].detach().reshape(-1, d_ff).float()
            sum_a[lidx].add_(a.sum(dim=0).double())
            sumsq_a[lidx].add_(a.pow(2).sum(dim=0).double())
            if lidx == 0:
                nonlocal tok_cnt
                tok_cnt += a.shape[0]
        return hook

    hs = [model.model.layers[i].feed_forward.w2.register_forward_pre_hook(make_stat_hook(i)) for i in range(num_layers)]
    try:
        with torch.no_grad():
            for s in range(0, len(cal_ids), batch_size):
                model(input_ids=cal_ids[s : s + batch_size].to("cuda"), use_cache=False)
    finally:
        for h in hs:
            h.remove()

    wanda_scores, means_cpu = [], []
    for i in range(num_layers):
        mu = (sum_a[i] / tok_cnt).float()
        ex2 = (sumsq_a[i] / tok_cnt).float()
        w2_nsq = model.model.layers[i].feed_forward.w2.weight.detach().float().pow(2).sum(dim=0)
        w_sc = (w2_nsq.sqrt() * ex2.sqrt()).cpu().numpy()
        wanda_scores.append(w_sc)
        means_cpu.append(mu.cpu())
    del sum_a, sumsq_a
    gc.collect()
    torch.cuda.empty_cache()

    plans: Dict[int, Dict[str, List[int]]] = {}
    for pct in cut_pcts:
        k_unif = snap_multiple(d_ff * (1.0 - pct / 100.0), mult=128, min_val=256)
        total_k = num_layers * k_unif
        k_free = snap_multiple((total_k - len(prot_set) * d_ff) / max(n_free, 1), mult=128, min_val=256)
        prot_ks = [d_ff if i in prot_set else k_free for i in range(num_layers)]
        plans[pct] = {"unif_obs": [k_unif] * num_layers, "prot_obs": prot_ks}
        print(f"  [prot-obs] cut={pct}% | unif_k={k_unif} | prot_free_k={k_free} (protected={sorted(prot_set)})", flush=True)

    solutions: Dict[int, Dict[str, Dict[str, List[Any]]]] = {
        pct: {
            "unif_obs": {"keep": [], "w2": [], "b": []},
            "prot_obs": {"keep": [], "w2": [], "b": []},
        }
        for pct in cut_pcts
    }

    def solve_obs_for_k(Sigma: torch.Tensor, W2: torch.Tensor, mu: torch.Tensor, order: np.ndarray, k: int):
        keep_np = np.sort(order[:k]).copy()
        keep = torch.tensor(keep_np, dtype=torch.long)
        if k == d_ff:
            return keep, W2.to(torch.bfloat16).cpu(), torch.zeros(d_model, dtype=torch.bfloat16)
        drop_np = np.setdiff1d(np.arange(d_ff), keep_np, assume_unique=True)
        K = keep.to("cuda")
        D = torch.tensor(drop_np, dtype=torch.long, device="cuda")
        S_kk = Sigma[K][:, K]
        tr = float(torch.trace(S_kk).item())
        lam = ridge_scale * (tr / max(k, 1)) if tr > 0 else 1e-4
        S_kk_reg = S_kk + lam * torch.eye(k, device="cuda", dtype=torch.float32)
        S_kd = Sigma[K][:, D]
        X = torch.linalg.solve(S_kk_reg, S_kd)
        W2_D = W2[:, D]
        W2_K = W2[:, K]
        dW2 = W2_D @ X.T
        W2_obs = W2_K + dW2
        b_obs = (W2_D @ mu[D]) - (dW2 @ mu[K])
        return keep, W2_obs.to(torch.bfloat16).cpu(), b_obs.to(torch.bfloat16).cpu()

    print(f"[prot-obs] Pass 2: Solving closed-form Ridge OBS in {chunk_layers}-layer chunks...", flush=True)
    for c0 in range(0, num_layers, chunk_layers):
        c1 = min(c0 + chunk_layers, num_layers)
        grams: Dict[int, torch.Tensor] = {}
        cnts: Dict[int, int] = {}

        def make_gram_hook(lidx: int):
            def hook(_m, inp):
                a = inp[0].detach().reshape(-1, d_ff).float()
                g = a.T @ a
                if lidx not in grams:
                    grams[lidx] = g
                    cnts[lidx] = a.shape[0]
                else:
                    grams[lidx].add_(g)
                    cnts[lidx] += a.shape[0]
            return hook

        hs = [model.model.layers[i].feed_forward.w2.register_forward_pre_hook(make_gram_hook(i)) for i in range(c0, c1)]
        try:
            with torch.no_grad():
                for s in range(0, len(cal_ids), batch_size):
                    model(input_ids=cal_ids[s : s + batch_size].to("cuda"), use_cache=False)
        finally:
            for h in hs:
                h.remove()

        for i in range(c0, c1):
            G = grams.pop(i) / max(cnts[i], 1)
            mu = means_cpu[i].to("cuda")
            Sigma = G - torch.outer(mu, mu)
            Sigma = 0.5 * (Sigma + Sigma.T)
            W2 = model.model.layers[i].feed_forward.w2.weight.detach().float()
            order_w = np.argsort(wanda_scores[i])[::-1]

            for pct in cut_pcts:
                for variant in ("unif_obs", "prot_obs"):
                    k = plans[pct][variant][i]
                    keep, w2_obs, b_obs = solve_obs_for_k(Sigma, W2, mu, order_w, k)
                    solutions[pct][variant]["keep"].append(keep)
                    solutions[pct][variant]["w2"].append(w2_obs)
                    solutions[pct][variant]["b"].append(b_obs)
            del G, Sigma, W2
        grams.clear()
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  [prot-obs] solved layers {c0}..{c1-1}", flush=True)

    payload = {
        "plans": plans,
        "solutions": solutions,
        "protected_layers": list(protected_layers),
        "ridge_scale": ridge_scale,
        "cal_tokens": int(tok_cnt),
    }
    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        torch.save(payload, cache_path)
        print(f"[prot-obs] Saved {cache_path}", flush=True)
    return payload


def apply_protected_obs(model, payload: Dict[str, Any], cut_pct: int, variant: str = "unif_obs") -> Dict[str, Any]:
    assert variant in ("unif_obs", "prot_obs")
    sol = payload["solutions"][cut_pct][variant]
    d_model = model.config.hidden_size
    ks = []
    for i, layer in enumerate(model.model.layers):
        ff = layer.feed_forward
        keep = sol["keep"][i].to(ff.w1.weight.device)
        k = int(keep.numel())
        ks.append(k)
        dev = ff.w1.weight.device
        dt = ff.w1.weight.dtype
        new_w1 = nn.Linear(d_model, k, bias=False, device=dev, dtype=dt)
        new_w3 = nn.Linear(d_model, k, bias=False, device=dev, dtype=dt)
        new_w2 = nn.Linear(k, d_model, bias=True, device=dev, dtype=dt)
        with torch.no_grad():
            new_w1.weight.copy_(ff.w1.weight[keep])
            new_w3.weight.copy_(ff.w3.weight[keep])
            new_w2.weight.copy_(sol["w2"][i].to(dev, dtype=dt))
            new_w2.bias.copy_(sol["b"][i].to(dev, dtype=dt))
        ff.w1 = new_w1
        ff.w3 = new_w3
        ff.w2 = new_w2
    return {"variant": variant, "cut_pct": cut_pct, "intermediate_sizes": ks, "avg_k": round(float(np.mean(ks)), 1)}
