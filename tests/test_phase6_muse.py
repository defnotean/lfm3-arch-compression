"""CPU unit tests for Phase 6: Hadamard-VQ/LDLQ packer, knapsack allocator, and Muse-Glimmer-30B surgery."""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJ_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from hadamard_trellis import (
    HadamardVQLinear,
    fwht_block,
    get_gaussian_codebook,
    hadamard_vq_quantize,
    make_hadamard_matrix,
    make_sign_flip,
    pack_nbits,
    solve_bit_allocation,
    unpack_nbits,
)
from muse_glimmer_surgery import (
    LowRankGateProj,
    MuseBypassAttn,
    MuseBypassDecoderLayer,
    PackedQ6Linear,
    PackedQ6NormedEmbedding,
    PackedQ8Linear,
    SparseRoutedMuseMLP,
    TEALMuseMLPWrapper,
    model_exact_storage_bytes,
    trim_muse_mlp_obs,
)


def test_hadamard_orthogonality_and_fwht_energy():
    H = make_hadamard_matrix(128)
    assert H.shape == (128, 128)
    assert torch.allclose(H @ H.T, torch.eye(128), atol=1e-5)
    x = torch.randn(4, 384)
    xr = fwht_block(x, H)
    assert torch.allclose(xr.norm(dim=-1), x.norm(dim=-1), atol=1e-4)
    assert torch.allclose(fwht_block(xr, H), x, atol=1e-4)


def test_pack_unpack_nbits_exact_roundtrip():
    torch.manual_seed(0)
    for nb in (3, 4, 5, 6, 8):
        max_v = (1 << nb) - 1
        for orig_len in (100, 128, 1025):
            idx = torch.randint(0, max_v + 1, (orig_len,), dtype=torch.int64)
            pk, n = pack_nbits(idx, nb)
            assert pk.dtype == torch.uint8 and n == orig_len
            unp = unpack_nbits(pk, orig_len, nb)
            assert torch.equal(idx, unp), f"Roundtrip failed for nbits={nb}, len={orig_len}"


def test_hadamard_vq_beats_unrotated_rtn_on_outliers_and_has_grads():
    torch.manual_seed(123)
    M, N = 64, 256
    W = torch.randn(M, N) * 0.1
    # Inject extreme structured column outliers typical of LLM weight matrices
    W[:, [0, 7, 13, 64, 129, 200]] *= 18.0
    X = torch.randn(512, N)
    X[:, [0, 7, 13, 64, 129, 200]] *= 4.0
    H_blk = make_hadamard_matrix(128)
    s_r = make_sign_flip(N, seed=42)
    X_r = fwht_block(X * s_r.float(), H_blk)
    H_rot = (X_r.T @ X_r) / 512.0

    # Baseline: unrotated asymmetric scalar 2-bit group-128 RTN
    Wg = W.view(M, -1, 128)
    mn, mx = Wg.amin(-1, keepdim=True), Wg.amax(-1, keepdim=True)
    sc = ((mx - mn) / 3.0).clamp(min=1e-8)
    W_rtn = (torch.clamp(torch.round((Wg - mn) / sc), 0.0, 3.0) * sc + mn).view(M, N)
    y_true = X @ W.T
    sqnr_rtn = 10.0 * torch.log10(y_true.pow(2).sum() / (y_true - X @ W_rtn.T).pow(2).sum()).item()

    lin = nn.Linear(N, M, bias=False)
    lin.weight.data.copy_(W)
    vq, _err = HadamardVQLinear.from_linear(
        lin, H_rot=H_rot, bits=2.0, group_size=128, caldera_r=8, damp_frac=0.05, param_dtype=torch.float32
    )
    y_vq = vq(X)
    sqnr_vq = 10.0 * torch.log10(y_true.pow(2).sum() / (y_true - y_vq).pow(2).sum()).item()
    assert sqnr_vq >= sqnr_rtn + 1.5, f"Expected Hadamard-VQ to beat unrotated RTN by >=1.5 dB: VQ={sqnr_vq:.2f} vs RTN={sqnr_rtn:.2f}"

    # Verify finite non-zero gradients flow into codebook, scales, caldera_L, caldera_R
    loss = (y_vq - y_true).pow(2).mean()
    loss.backward()
    for pname in ("codebook", "scales", "caldera_L", "caldera_R"):
        g = getattr(vq, pname).grad
        assert g is not None and torch.isfinite(g).all() and float(g.abs().sum().item()) > 0.0, f"Bad grad on {pname}"


def test_solve_bit_allocation_respects_budget():
    cands = [
        {"name": f"L{i}.q", "in_features": 256, "out_features": 256, "distortions": {1.5: 1.0 * (i + 1), 2.0: 0.6 * (i + 1), 2.5: 0.35 * (i + 1), 3.0: 0.2 * (i + 1), 4.0: 0.08 * (i + 1)}}
        for i in range(6)
    ]
    target = 100_000
    alloc, used = solve_bit_allocation(cands, target_bytes=target)
    assert used <= target
    # Most sensitive layer (L5) must receive >= bits than least sensitive (L0)
    assert alloc["L5.q"] >= alloc["L0.q"]


def test_tiny_muse_glimmer_surgery_and_byte_accounting():
    from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

    cfg = MuseGlimmerConfig(
        text_config={
            "hidden_size": 256,
            "intermediate_size": 384,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": 1024,
            "layer_types": ["sliding_attention", "full_attention"],
            "layer_rope_theta": [500000.0, 0],
            "sliding_window": 128,
            "max_position_embeddings": 512,
        },
        vision_config={
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "layer_types": ["full_attention"],
        },
        out_hidden_size=512,
        projector_hidden_size=256,
    )
    model = MuseGlimmerForConditionalGeneration(cfg).to(torch.bfloat16)
    model.eval()
    base_bytes = model_exact_storage_bytes(model)
    x_ids = torch.randint(0, 1024, (1, 16))
    with torch.no_grad():
        out_base = model(input_ids=x_ids, use_cache=False).logits
    assert out_base.shape == (1, 16, 1024) and torch.isfinite(out_base).all()

    # Apply every Muse-Glimmer surgery module on tiny model
    lm = model.model.language_model
    lm.embed_tokens = PackedQ6NormedEmbedding.from_normed_embedding(lm.embed_tokens, group_size=128)
    model.lm_head = PackedQ6Linear.from_linear(model.lm_head, group_size=128)

    # Layer 0: LowRankGateProj + OBS MLP trim (384 -> 256) + HadamardVQLinear + TEAL
    l0 = lm.layers[0]
    l0.self_attn.gate_proj, _r2 = LowRankGateProj.from_linear(l0.self_attn.gate_proj, None, rank=64)
    l0.self_attn.k_proj = PackedQ8Linear.from_linear(l0.self_attn.k_proj, group_size=128)
    l0.self_attn.v_proj = PackedQ8Linear.from_linear(l0.self_attn.v_proj, group_size=128)
    trim_info = trim_muse_mlp_obs(l0.mlp, None, torch.ones(384), keep_frac=0.70, multiple=128)
    assert trim_info["new_ff"] == 256
    l0.mlp.gate_proj, _ = HadamardVQLinear.from_linear(l0.mlp.gate_proj, bits=2.0, group_size=128)
    l0.mlp.up_proj, _ = HadamardVQLinear.from_linear(l0.mlp.up_proj, bits=2.0, group_size=128)
    l0.mlp.down_proj, _ = HadamardVQLinear.from_linear(l0.mlp.down_proj, bits=2.0, group_size=128)
    l0.mlp = TEALMuseMLPWrapper(l0.mlp, sparsity=0.25)

    # Layer 1: Track B Dense->MoE (384 -> 3 x 128, top-2) + MuseBypassAttn
    l1 = lm.layers[1]
    l1.self_attn = MuseBypassAttn(layer_idx=1)
    l1.mlp = SparseRoutedMuseMLP.from_dense_mlp(l1.mlp, num_experts=3, top_k=2)

    comp_bytes = model_exact_storage_bytes(model)
    assert comp_bytes["total_bytes"] < base_bytes["total_bytes"]
    assert comp_bytes["active_attn_layers"] == 1
    assert comp_bytes["kv_bytes_per_tok_bf16_all"] < base_bytes["kv_bytes_per_tok_bf16_all"]

    with torch.no_grad():
        out_comp = model(input_ids=x_ids, use_cache=False).logits
    assert out_comp.shape == (1, 16, 1024) and torch.isfinite(out_comp).all()

    # Check dead block bypass as well
    lm.layers[1] = MuseBypassDecoderLayer(layer_idx=1)
    with torch.no_grad():
        out_bp = model(input_ids=x_ids, use_cache=False).logits
    assert torch.isfinite(out_bp).all()


def test_packed_hadamard_vq_experts_forward_and_grad():
    from hadamard_trellis import PackedHadamardVQExperts

    torch.manual_seed(99)
    E, d_h, d_ff = 3, 128, 128
    gu_list, dn_list = [], []
    bits_cycle = [1.5, 2.5, 2.0]
    for e in range(E):
        lg = nn.Linear(d_h, 2 * d_ff, bias=False)
        ld = nn.Linear(d_ff, d_h, bias=False)
        g_vq, _ = HadamardVQLinear.from_linear(lg, bits=bits_cycle[e], group_size=128, caldera_r=8, seed=10 + e, param_dtype=torch.float32)
        d_vq, _ = HadamardVQLinear.from_linear(ld, bits=bits_cycle[e], group_size=128, caldera_r=8, seed=20 + e, param_dtype=torch.float32)
        gu_list.append(g_vq)
        dn_list.append(d_vq)

    exp = PackedHadamardVQExperts(E, d_h, d_ff, gu_list, dn_list)
    exp.teal_sparsity = 0.25
    assert exp.exact_packed_bytes() > 0

    x = torch.randn(10, d_h)
    idx = torch.randint(0, E, (10, 2))
    w = torch.softmax(torch.randn(10, 2), dim=-1)
    y = exp(x, idx, w)
    assert y.shape == (10, d_h) and torch.isfinite(y).all()

    y.pow(2).mean().backward()
    hit_any = False
    for e in range(E):
        if bool((idx == e).any()):
            hit_any = True
            for pname in ("codebook", "scales", "caldera_L", "caldera_R"):
                g = getattr(exp.gu_projs[e], pname).grad
                assert g is not None and torch.isfinite(g).all() and float(g.abs().sum().item()) > 0.0
    assert hit_any


def test_fast_hvq_matmul_grad_equivalence():
    torch.manual_seed(77)
    M, N = 64, 256
    for bits in (1.5, 2.0, 2.04, 3.0, 4.0, 4.02):
        for caldera_r in (0, 8):
            lin = nn.Linear(N, M, bias=True)
            vq_fast, _ = HadamardVQLinear.from_linear(
                lin, bits=bits, group_size=128, caldera_r=caldera_r, seed=31, param_dtype=torch.float32, compute_rel_err=False
            )
            vq_ref = HadamardVQLinear(
                N, M, bits=bits, group_size=128, caldera_r=caldera_r, seed=31, bias=True, param_dtype=torch.float32
            )
            vq_ref.load_state_dict(vq_fast.state_dict())

            x_fast = torch.randn(3, 5, N, requires_grad=True)
            x_ref = x_fast.detach().clone().requires_grad_(True)
            dy = torch.randn(3, 5, M)

            # Fast path (uses _FastHVQMatmul)
            y_fast = vq_fast(x_fast)
            (y_fast * dy).sum().backward()

            # Explicit naive reference path
            xr_ref = fwht_block(x_ref * vq_ref.s_r.float(), vq_ref.H_blk.float())
            w_ref = vq_ref._unpack_rotated_weight(dtype=torch.float32)
            y_ref = F.linear(xr_ref, w_ref, vq_ref.bias)
            if caldera_r > 0:
                y_ref = y_ref + F.linear(F.linear(xr_ref, vq_ref.caldera_R), vq_ref.caldera_L)
            (y_ref * dy).sum().backward()

            assert torch.allclose(y_fast, y_ref, atol=1e-4, rtol=1e-4), f"Out mismatch bits={bits}, r={caldera_r}"
            assert torch.allclose(x_fast.grad, x_ref.grad, atol=1e-4, rtol=1e-4), f"x.grad mismatch bits={bits}, r={caldera_r}"
            for pname in ("codebook", "scales", "bias", "caldera_L", "caldera_R"):
                p_f = getattr(vq_fast, pname)
                p_r = getattr(vq_ref, pname)
                if p_f is None:
                    continue
                assert p_f.grad is not None and p_r.grad is not None
                assert torch.allclose(p_f.grad, p_r.grad, atol=1e-4, rtol=1e-4), (
                    f"{pname}.grad mismatch bits={bits}, r={caldera_r}: max_diff={(p_f.grad - p_r.grad).abs().max().item()}"
                )

    # Mixed BF16 activation + FP32 master params (exact healing setup)
    lin = nn.Linear(N, M, bias=False)
    vq_f, _ = HadamardVQLinear.from_linear(lin, bits=2.0, group_size=128, caldera_r=8, seed=17, param_dtype=torch.float32, compute_rel_err=False)
    vq_r = HadamardVQLinear(N, M, bits=2.0, group_size=128, caldera_r=8, seed=17, bias=False, param_dtype=torch.float32)
    vq_r.load_state_dict(vq_f.state_dict())
    xf = torch.randn(4, 8, N, dtype=torch.bfloat16, requires_grad=True)
    xr = xf.detach().float().clone().requires_grad_(True)
    dy = torch.randn(4, 8, M, dtype=torch.bfloat16)
    yf = vq_f(xf)
    (yf * dy).sum().backward()

    # Compare against FP32 exact reference (naive BF16 IndexBackward0 loses precision summing 1024+ terms)
    xrr = fwht_block(xr * vq_r.s_r.float(), vq_r.H_blk.float())
    wr = vq_r._unpack_rotated_weight(dtype=torch.float32)
    yr = F.linear(xrr, wr) + F.linear(F.linear(xrr, vq_r.caldera_R), vq_r.caldera_L)
    (yr * dy.float()).sum().backward()

    for nm, a, b in [
        ("y", yf.float(), yr),
        ("x", xf.grad.float(), xr.grad),
        ("cb", vq_f.codebook.grad, vq_r.codebook.grad),
        ("sc", vq_f.scales.grad, vq_r.scales.grad),
        ("L", vq_f.caldera_L.grad, vq_r.caldera_L.grad),
        ("R", vq_f.caldera_R.grad, vq_r.caldera_R.grad),
    ]:
        cos = F.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).item()
        rel = ((a - b).norm() / (b.norm() + 1e-12)).item()
        assert cos > 0.9999 and rel < 0.01, f"BF16 vs FP32 mismatch on {nm}: cos={cos:.6f}, rel={rel:.5f}"


def test_1byte_vq_4d_and_2d4b_sqnr_and_ldlq():
    torch.manual_seed(2026)
    M, N = 128, 256
    W = torch.randn(M, N) * 0.02
    X = torch.randn(512, N)
    H_blk = make_hadamard_matrix(128)
    s_r = make_sign_flip(N, seed=9)
    Xr = fwht_block(X * s_r.float(), H_blk)
    H_rot = (Xr.T @ Xr) / 512.0

    lin = nn.Linear(N, M, bias=False)
    lin.weight.data.copy_(W)
    vq1d, _ = HadamardVQLinear.from_linear(lin, H_rot=H_rot, bits=4.0, group_size=128, seed=9, param_dtype=torch.float32)
    vq2d, _ = HadamardVQLinear.from_linear(lin, H_rot=H_rot, bits=4.02, group_size=128, seed=9, param_dtype=torch.float32)
    vq4d, _ = HadamardVQLinear.from_linear(lin, H_rot=H_rot, bits=2.04, group_size=128, seed=9, param_dtype=torch.float32)

    y_true = X @ W.T
    sqnr_1d = 10.0 * torch.log10(y_true.pow(2).sum() / (y_true - vq1d(X)).pow(2).sum()).item()
    sqnr_2d = 10.0 * torch.log10(y_true.pow(2).sum() / (y_true - vq2d(X)).pow(2).sum()).item()
    sqnr_4d = 10.0 * torch.log10(y_true.pow(2).sum() / (y_true - vq4d(X)).pow(2).sum()).item()

    assert vq2d.w_packed.numel() == (M * N) // 2
    assert vq4d.w_packed.numel() == (M * N) // 4
    assert torch.isfinite(vq4d(X)).all() and sqnr_4d > 8.5
    assert sqnr_2d >= sqnr_1d + 1.5, f"Expected 2D-VQ 4.02 to beat 1D 4.0 by >=1.5 dB: {sqnr_2d:.2f} vs {sqnr_1d:.2f}"

