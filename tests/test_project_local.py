"""Local CPU pytest suite verifying surgery math, export patchers, stats, Spark planner, and artifacts."""
import json
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

PROJ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJ_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from export_checkpoint import _patch_config_py, _patch_modeling_py
from moe_utils import apply_adaptive_topk, apply_reap_pruning
from paired_stats import exact_mcnemar
from spark_1t_planner import plan_deepseek_v41_spark
from surgery import BypassOperator, NoPELatentKVWrapper, snap_multiple


def test_snap_multiple_invariants():
    assert snap_multiple(6144, 64) == 6144
    assert snap_multiple(5000, 64) == 4992
    assert snap_multiple(10, 64, min_val=128) == 128
    assert snap_multiple(1025, 128) == 1024
    for v in (100, 513, 2000, 7680):
        out = snap_multiple(v, 64, min_val=128)
        assert out % 64 == 0 and out >= 128


def test_closed_form_ridge_obs_optimality():
    torch.manual_seed(0)
    N, D_in, D_out = 1024, 64, 32
    # Correlated synthetic SwiGLU activations so dropped channels are predictable from kept ones
    base_sig = torch.randn(N, 32)
    noise = 0.05 * torch.randn(N, 32)
    X_keep = base_sig + 0.5
    X_drop = 0.8 * base_sig + noise - 0.3
    X = torch.cat([X_keep, X_drop], dim=1)
    W = torch.randn(D_out, D_in)
    Y_true = X @ W.T

    keep_idx = torch.arange(0, 32)
    drop_idx = torch.arange(32, 64)
    W_K, W_D = W[:, keep_idx], W[:, drop_idx]

    # Zero-compensation pruning MSE
    Y_zero = X_keep @ W_K.T
    mse_zero = float(((Y_true - Y_zero) ** 2).mean())

    # Exact closed-form Ridge OBS: dW = W_D Sigma_DK (Sigma_KK + lam I)^-1, b = W_D mu_D - dW mu_K
    mu_K = X_keep.mean(dim=0)
    mu_D = X_drop.mean(dim=0)
    Xc_K = X_keep - mu_K
    Xc_D = X_drop - mu_D
    Sigma_KK = (Xc_K.T @ Xc_K) / N
    Sigma_DK = (Xc_D.T @ Xc_K) / N
    lam = 1e-4 * float(torch.diag(Sigma_KK).mean())
    dW = W_D @ Sigma_DK @ torch.linalg.inv(Sigma_KK + lam * torch.eye(32))
    W_K_obs = W_K + dW
    b_obs = W_D @ mu_D - dW @ mu_K

    Y_obs = X_keep @ W_K_obs.T + b_obs
    mse_obs = float(((Y_true - Y_obs) ** 2).mean())
    reduction = 1.0 - mse_obs / mse_zero
    assert reduction > 0.95, f"Expected >95% MSE reduction, got {100*reduction:.2f}%"


def test_bypass_operator_signatures():
    x = torch.randn(2, 5, 16)
    attn_bp = BypassOperator(is_attn=True)
    out_a = attn_bp(x)
    assert isinstance(out_a, tuple) and len(out_a) == 2
    assert out_a[0].shape == x.shape and torch.all(out_a[0] == 0) and out_a[1] is None

    conv_bp = BypassOperator(is_attn=False)
    out_c = conv_bp(x)
    assert torch.is_tensor(out_c) and out_c.shape == x.shape and torch.all(out_c == 0)


def test_nope_latent_kv_wrapper_identity_full_rank():
    class _DummyAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer_idx = 0
            self.q_proj = nn.Linear(8, 8, bias=False)

    attn = _DummyAttn()
    eye = torch.eye(8)
    mu = torch.zeros(8)
    wrapper = NoPELatentKVWrapper(attn=attn, U_r=eye, mu=mu)
    z = torch.randn(2, 6, 8)
    c = (z - wrapper.mu) @ wrapper.U_r
    recon = c @ wrapper.U_r.T + wrapper.mu
    assert wrapper.rank == 8
    assert torch.allclose(recon, z, atol=1e-6)


def test_export_checkpoint_patchers():
    cfg_src = "class Lfm3Config:\n    use_sandwich_norm: bool = True\n"
    patched_cfg = _patch_config_py(cfg_src)
    assert "intermediate_sizes: list[int] | None = None" in patched_cfg
    assert "mlp_w2_bias: bool = False" in patched_cfg
    assert "bypass_operator_layers: list[int] | None = None" in patched_cfg

    mod_src = """class Lfm3MLP(nn.Module):
    def __init__(self, config: Lfm3Config):
        super().__init__()
        self.w1 = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.w3 = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.w2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

class Lfm3DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx):
        self.is_attention_layer = config.layer_types[layer_idx] in config._attention_layer_types
        self.use_sandwich_norm = config.use_sandwich_norm

        if self.is_attention_layer:
            self.self_attn = Lfm3Attention(config, layer_idx)
        else:
            self.conv = Lfm3ShortConv(config, layer_idx)
        self.feed_forward = Lfm3MLP(config)
        self.operator_norm = Lfm3RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.ffn_norm = Lfm3RMSNorm(config.hidden_size, eps=config.norm_eps)
        if self.use_sandwich_norm:
            self.post_operator_norm = Lfm3RMSNorm(config.hidden_size, eps=config.norm_eps)
            self.post_ffn_norm = Lfm3RMSNorm(config.hidden_size, eps=config.norm_eps)

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, position_ids=None, past_key_values=None, seq_idx=None, **kwargs):
        residual = hidden_states
        if self.is_attention_layer:
            hidden_states, _ = self.self_attn(
                hidden_states=self.operator_norm(hidden_states),
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                **kwargs,
            )
        else:
            hidden_states = self.conv(
                hidden_states=self.operator_norm(hidden_states),
                past_key_values=past_key_values,
                attention_mask=attention_mask,
                seq_idx=seq_idx,
            )
        if self.use_sandwich_norm:
            hidden_states = self.post_operator_norm(hidden_states)
        hidden_states = hidden_states + residual
"""
    patched_mod = _patch_modeling_py(mod_src)
    assert "self.bypass_operator = layer_idx in bypass_list" in patched_mod
    assert "layer_idx=layer_idx" in patched_mod
    assert 'if not getattr(self, "bypass_operator", False):' in patched_mod


def test_exact_mcnemar_math():
    # Equal discordant pairs -> p = 1.0
    r_sym = exact_mcnemar([1, 1, 0, 0, 1, 0], [1, 0, 1, 0, 1, 0])
    assert abs(r_sym["mcnemar_p"] - 1.0) < 1e-12
    assert r_sym["regressions_b"] == 1 and r_sym["improvements_c"] == 1

    # Zero discordant pairs -> p = 1.0
    r_zero = exact_mcnemar([1, 0, 1, 0], [1, 0, 1, 0])
    assert r_zero["mcnemar_p"] == 1.0 and r_zero["delta"] == 0.0

    # Extreme unilateral regression -> p < 1e-5
    r_ext = exact_mcnemar([1] * 20, [0] * 20)
    assert r_ext["mcnemar_p"] < 1e-5 and r_ext["regressions_b"] == 20 and r_ext["improvements_c"] == 0


def test_spark_planner_deepseek_v41_paths():
    bp = plan_deepseek_v41_spark()
    for key in ("path_a_pure_fp4", "path_b_caldera_2b"):
        p = bp["paths"][key]
        assert p["total_ram_gb"] <= 118.0, f"{key} exceeds Spark usable RAM: {p['total_ram_gb']}"
        assert p["eff_bytes_per_accepted_tok_gb"] <= 2.75, f"{key} exceeds 2.75 GB/tok budget"
        assert p["est_decode_tok_s"] >= 80.0, f"{key} below 80 tok/s: {p['est_decode_tok_s']}"


def test_project_artifacts_integrity():
    for rel in [
        "results/phase3/08_phase3_healing.json",
        "results/phase4/09_phase4_results.json",
        "results/phase4/paired_mcnemar.json",
        "results/phase4/spark_blueprint.json",
    ]:
        fp = os.path.join(PROJ_DIR, rel)
        assert os.path.isfile(fp), f"Missing artifact: {fp}"
        data = json.load(open(fp, encoding="utf-8"))
        assert isinstance(data, dict) and len(data) > 0

    for ch in [
        "01_lfm3_mri_l18_anomaly.png",
        "02_phase2_roofline_and_obs.png",
        "03_phase3_healing_curves.png",
        "04_phase4_pareto_and_stacking.png",
        "05_deepseek_v41_dgx_spark_blueprint.png",
        "06_lfm25_formula_vs_phonebook.png",
        "07_lfm25_moe_reap_adatk_caldera.png",
    ]:
        fp = os.path.join(PROJ_DIR, "results", "charts", ch)
        assert os.path.isfile(fp) and os.path.getsize(fp) > 20_000, f"Missing or tiny chart: {fp}"

    for rel in [
        "results/phase5_moe/10_moe_mri.json",
        "results/phase5_moe/11_formula_vs_phonebook.json",
        "results/phase5_moe/12_moe_ablations.json",
    ]:
        fp = os.path.join(PROJ_DIR, rel)
        assert os.path.isfile(fp), f"Missing MoE artifact: {fp}"
        data = json.load(open(fp, encoding="utf-8"))
        assert isinstance(data, dict) and len(data) > 0


def test_moe_reap_and_adaptive_topk():
    class _DummyExperts(nn.Module):
        def __init__(self, E=8, M=6, N=4):
            super().__init__()
            self.num_experts = E
            self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * M, N))
            self.down_proj = nn.Parameter(torch.randn(E, N, M))

    class _DummyGate(nn.Module):
        def __init__(self, E=8, N=4, top_k=4):
            super().__init__()
            self.num_experts = E
            self.top_k = top_k
            self.routed_scaling_factor = 1.0
            self.weight = nn.Parameter(torch.randn(E, N))

        def forward(self, x, expert_bias=None):
            logits = x @ self.weight.T
            probs = logits.sigmoid()
            w, idx = torch.topk(probs, k=self.top_k, dim=-1)
            w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            return logits, w, idx

    class _DummyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = _DummyExperts()
            self.gate = _DummyGate()
            self.use_expert_bias = True
            self.expert_bias = nn.Buffer(torch.zeros(8))

    class _DummyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.feed_forward = _DummyBlock()

    class _DummyConfig:
        num_experts = 8

    class _DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = _DummyConfig()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_DummyLayer()])

    m = _DummyModel()
    reap_stats = {"moe_layers": [0], "reap_sum": np.array([[1, 2, 3, 4, 10, 20, 30, 40]], dtype=np.float64)}
    info = apply_reap_pruning(m, reap_stats, keep_k_experts=5)
    assert info["keep_k_experts"] == 5
    blk = m.model.layers[0].feed_forward
    assert blk.experts.gate_up_proj.shape[0] == 5
    assert blk.experts.down_proj.shape[0] == 5
    assert blk.gate.weight.shape[0] == 5
    assert blk.expert_bias.shape[0] == 5
    assert m.config.num_experts == 5

    atk = apply_adaptive_topk(m, tau=0.80, min_k=2)
    x = torch.randn(6, 4)
    _lg, w_new, sel = blk.gate(x)
    assert sel.max().item() < 5 and sel.min().item() >= 0
    assert torch.allclose(w_new.sum(dim=-1), torch.ones(6), atol=1e-5)
    assert 2.0 <= atk["get_avg_k"]() <= 4.0


def test_moe_caldera_packing_gptq_and_q8():
    from moe_caldera import (
        PackedQ8Linear,
        caldera_aw_svd,
        gptq_quantize_2bit,
        pack_2bit_group,
        pack_4bit_group,
        pack_8bit_group,
        unpack_2bit_group,
        unpack_4bit_group,
        unpack_8bit_full,
    )

    torch.manual_seed(7)
    W = torch.randn(32, 128)

    # 2-bit roundtrip sanity
    p2, s2, z2 = pack_2bit_group(W, group_size=64)
    assert p2.dtype == torch.uint8 and p2.shape == (32, 32)
    W2 = unpack_2bit_group(p2, s2, z2, orig_n=128, group_size=64, dtype=torch.float32)
    assert torch.isfinite(W2).all() and float(torch.nn.functional.cosine_similarity(W.flatten(), W2.flatten(), dim=0)) > 0.88

    # 4-bit roundtrip sanity
    p4, s4 = pack_4bit_group(W, group_size=64)
    assert p4.dtype == torch.uint8 and p4.shape == (32, 64)
    W4 = unpack_4bit_group(p4, s4, orig_n=128, group_size=64, dtype=torch.float32)
    assert torch.isfinite(W4).all() and float(torch.nn.functional.cosine_similarity(W.flatten(), W4.flatten(), dim=0)) > 0.99

    # 8-bit roundtrip sanity
    p8, s8 = pack_8bit_group(W, group_size=64)
    assert p8.dtype == torch.int8 and p8.shape == (32, 128)
    W8 = unpack_8bit_full(p8, s8, orig_n=128, group_size=64, dtype=torch.float32)
    assert torch.isfinite(W8).all() and float(torch.nn.functional.cosine_similarity(W.flatten(), W8.flatten(), dim=0)) > 0.9999

    # Conditioned Block-128 Cholesky GPTQ-2bit + Norm-guarded AW-CALDERA SVD
    X = torch.randn(256, 128)
    H = (X.T @ X) / 256.0
    W_deq, gp2, gs2, gz2, L_H = gptq_quantize_2bit(W, H, group_size=64, block_size=128, damp_frac=0.10)
    assert torch.isfinite(W_deq).all() and gp2.shape == (32, 32)
    W_unp = unpack_2bit_group(gp2, gs2, gz2, orig_n=128, group_size=64, dtype=torch.float32)
    assert torch.allclose(W_deq, W_unp, atol=3e-3)

    R = W - W_deq
    L_fac, R_fac = caldera_aw_svd(R, L_H, rank=16)
    assert L_fac.shape == (32, 16) and R_fac.shape == (16, 128)
    assert torch.isfinite(L_fac).all() and torch.isfinite(R_fac).all()
    assert float((L_fac @ R_fac).norm()) <= 1.55 * float(R.norm()) + 1e-5

    # Verify PackedQ8Linear forward parity & LoRA
    lin = nn.Linear(128, 32, bias=False)
    pq8 = PackedQ8Linear.from_linear(lin, group_size=64, lora_r=0, lora_dtype=torch.float32)
    x_in = torch.randn(4, 128)
    y_ref = lin(x_in)
    y_q8 = pq8(x_in)
    assert float(torch.nn.functional.cosine_similarity(y_ref.detach().flatten(), y_q8.detach().flatten(), dim=0)) > 0.9999


def test_stage_f1_artifact_integrity():
    fp = os.path.join(PROJ_DIR, "results", "phase5_moe", "13_1t_equiv_healing.json")
    assert os.path.isfile(fp), f"Missing Stage F1 artifact: {fp}"
    d = json.load(open(fp, encoding="utf-8"))
    assert d["zero_leakage_generic_corpus"] is True
    assert d["reload_pos_emb_fix"] is True
    assert d["export"]["safetensors_gb"] > 1.5
    assert d["export"]["safetensors_gb"] <= 2.1
    assert d["pack_info"]["expert_ratio_vs_mxfp4"] >= 2.9
    ckpt = os.path.join(PROJ_DIR, "models", "lfm25-1t-equiv-clean", "model.safetensors")
    if os.path.isfile(ckpt):
        assert os.path.getsize(ckpt) > 1_500_000_000


def test_stage_f2_and_chart8_integrity():
    fp = os.path.join(PROJ_DIR, "results", "phase5_moe", "14_stage_f2_exl3_and_lmeval.json")
    assert os.path.isfile(fp), f"Missing Stage F2 artifact: {fp}"
    d = json.load(open(fp, encoding="utf-8"))
    assert d["zero_leakage_generic_corpus"] is True
    assert d["wt2_bos_prepended"] is True

    ppl_all = d["wt2_test"]["ppl_all"]
    for k in (
        "bf16_baseline",
        "pure_w4_g128",
        "pure_w2_g64",
        "lfm25_1t_equiv_preheal",
        "lfm25_1t_equiv_clean",
        "lfm25_1t_equiv_clean_teal30",
        "lfm25_1t_equiv_clean_adatk85",
    ):
        assert k in ppl_all and ppl_all[k]["ppl"] > 0.0

    kld_all = d["wt2_test"]["full_vocab_kld"]
    for k in (
        "lfm25_1t_equiv_preheal",
        "lfm25_1t_equiv_clean",
        "lfm25_1t_equiv_clean_teal30",
        "lfm25_1t_equiv_clean_adatk85",
    ):
        assert k in kld_all and kld_all[k]["kl_method"] == "exact_full_vocab_fp32"

    paired = d["lmeval"]["paired_mcnemar"]
    for tk in ("arc_easy", "arc_challenge_norm", "piqa_norm", "winogrande", "hellaswag_norm", "mmlu", "gsm8k_flexible"):
        assert tk in paired and paired[tk]["n"] > 0

    ch8 = os.path.join(PROJ_DIR, "results", "charts", "08_lfm25_1t_equiv_proof.png")
    assert os.path.isfile(ch8) and os.path.getsize(ch8) > 20_000, f"Missing or tiny chart: {ch8}"


def test_beat_exl3_showdown_integrity():
    fp = os.path.join(PROJ_DIR, "results", "phase5_moe", "16_beat_exl3_showdown.json")
    assert os.path.isfile(fp), f"Missing Beat-EXL3 showdown artifact: {fp}"
    d = json.load(open(fp, encoding="utf-8"))
    assert d["zero_leakage_generic_corpus"] is True

    ctrl = d["control"]
    chal = d["challenger"]
    assert chal["export"]["safetensors_bytes"] <= ctrl["export"]["safetensors_bytes"]
    assert ctrl["wt2_test"]["base"]["kl_method"] == "exact_full_vocab_fp32"
    assert chal["wt2_test"]["base"]["kl_method"] == "exact_full_vocab_fp32"

    p_vc = d["paired_mcnemar"]["challenger_vs_control"]
    for tk in ("arc_easy", "piqa_norm", "winogrande", "hellaswag_norm", "mmlu", "gsm8k_flexible"):
        assert tk in p_vc and p_vc[tk]["n"] > 0

    ch9 = os.path.join(PROJ_DIR, "results", "charts", "09_beat_exl3_equal_gb_showdown.png")
    assert os.path.isfile(ch9) and os.path.getsize(ch9) > 20_000, f"Missing or tiny chart: {ch9}"


def test_challenger_v3_and_v2_gate_integrity():
    fp17 = os.path.join(PROJ_DIR, "results", "phase5_moe", "17_challenger_v2_reasoning_safe.json")
    assert os.path.isfile(fp17), f"Missing v2 gate artifact: {fp17}"
    d17 = json.load(open(fp17, encoding="utf-8"))
    assert d17["zero_leakage_generic_corpus"] is True
    assert d17["status"] == "GATE_STOP_REAP25_PRUNED_MATH"
    assert d17["v2_preheal"]["wt2_test"]["base"]["kl_method"] == "exact_full_vocab_fp32"

    fp18 = os.path.join(PROJ_DIR, "results", "phase5_moe", "18_v3_purekl32_beat_exl3.json")
    assert os.path.isfile(fp18), f"Missing v3 artifact: {fp18}"
    d18 = json.load(open(fp18, encoding="utf-8"))
    assert d18["zero_leakage_generic_corpus"] is True
    v3 = d18["v3_purekl32"]
    assert v3["export"]["safetensors_bytes"] <= d18["control_disk_bytes"]
    assert v3["wt2_test"]["base"]["kl_method"] == "exact_full_vocab_fp32"
    p_v3c = d18["paired_mcnemar"]["v3_vs_control"]
    for tk in ("arc_easy", "piqa_norm", "winogrande", "hellaswag_norm", "mmlu", "gsm8k_flexible"):
        assert tk in p_v3c and p_v3c[tk]["n"] > 0

    ch9 = os.path.join(PROJ_DIR, "results", "charts", "09_beat_exl3_equal_gb_showdown.png")
    assert os.path.isfile(ch9) and os.path.getsize(ch9) > 20_000, f"Missing or tiny chart: {ch9}"


def test_cleanroom_audit_detects_contamination_and_passes_clean():
    from cleanroom_audit import run_cleanroom_audit

    class _DummyTok:
        def decode(self, ids, skip_special_tokens=False):
            return " ".join(self.vocab[i] for i in ids)

        def __init__(self, vocab):
            self.vocab = vocab

    clean_words = "the quick brown fox jumps over lazy dogs during morning rain while birds sing softly above green oak trees".split()
    passkey_words = "important note the secret verification passkey is 123456 remember this exact number".split()
    gsm_words = "natalia sold clips to forty eight of her friends in april and then half as many in may".split()

    vocab = list(dict.fromkeys(clean_words + passkey_words + gsm_words + ["####", "extra"]))
    w2i = {w: i for i, w in enumerate(vocab)}
    tok = _DummyTok(vocab)

    cal_clean = torch.tensor([[w2i[w] for w in clean_words[:16]]], dtype=torch.long)
    heal_clean = torch.tensor([[w2i[w] for w in clean_words[2:18]]], dtype=torch.long)
    wt2_ref = torch.tensor([[w2i[w] for w in gsm_words[:16]]], dtype=torch.long)
    gsm_ref = [" ".join(gsm_words)]

    cert_ok = run_cleanroom_audit(cal_clean, heal_clean, tok, wt2_ref, gsm8k_test_texts=gsm_ref, ngram_n=12)
    assert cert_ok["passed"] is True
    assert cert_ok["keyword_hits_total"] == 0
    assert cert_ok["wt2_12gram_overlaps"] == 0
    assert cert_ok["gsm8k_12gram_overlaps"] == 0
    assert len(cert_ok["sha256"]["cal_ids"]) == 64

    # Inject keyword + gsm8k + wt2 overlap + Python '######' banner (must NOT false-positive!)
    py_banner_words = "def foo return x ######################################## end of helper function for data cleaning pipeline".split()
    vocab_b = list(dict.fromkeys(vocab + py_banner_words + ["42"]))
    w2i_b = {w: i for i, w in enumerate(vocab_b)}
    tok_b = _DummyTok(vocab_b)
    cal_banner = torch.tensor([[w2i_b[w] for w in py_banner_words[:13]]], dtype=torch.long)
    assert run_cleanroom_audit(cal_banner, heal_clean, tok_b, wt2_ref, gsm8k_test_texts=gsm_ref, ngram_n=12)["passed"] is True

    cal_dirty = torch.tensor([[w2i_b[w] for w in (passkey_words[:11] + ["####", "42"])]], dtype=torch.long)
    heal_dirty = torch.tensor([[w2i_b[w] for w in gsm_words[:16]]], dtype=torch.long)
    cert_bad = run_cleanroom_audit(cal_dirty, heal_dirty, tok_b, wt2_ref, gsm8k_test_texts=gsm_ref, ngram_n=12)
    assert cert_bad["passed"] is False
    assert cert_bad["keyword_hits"]["secret verification passkey"] == 1
    assert cert_bad["keyword_hits"]["gsm8k_delim_####_num"] == 1
    assert cert_bad["wt2_12gram_overlaps"] == 1
    assert cert_bad["gsm8k_12gram_overlaps"] == 1


def test_cleanroom_zerodrop_integrity():
    fp = os.path.join(PROJ_DIR, "results", "phase5_moe", "19_cleanroom_zerodrop.json")
    assert os.path.isfile(fp), f"Missing clean-room zero-drop artifact: {fp}"
    d = json.load(open(fp, encoding="utf-8"))
    aud = d["cleanroom_audit"]
    assert aud["passed"] is True
    assert aud["keyword_hits_total"] == 0
    assert aud["wt2_12gram_overlaps"] == 0
    assert aud["gsm8k_12gram_overlaps"] == 0
    assert len(aud["sha256"]["cal_ids"]) == 64 and len(aud["sha256"]["heal_ids"]) == 64

    for key in ("zerodrop_zeroshot", "zerodrop_healed"):
        obj = d[key]
        assert obj["export"]["safetensors_gib"] <= 3.60
        assert obj["wt2_test"]["base"]["kl_method"] == "exact_full_vocab_fp32"
        assert obj["wt2_test"]["base"]["hiconf_top1_agree"] >= 0.98
        vs_bf = obj["paired_mcnemar"]["vs_bf16"]
        sig_drops = [k for k, v in vs_bf.items() if v["mcnemar_p"] < 0.05 and v["delta"] < 0.0]
        assert sig_drops == [], f"Unexpected significant McNemar drops in {key}: {sig_drops}"

    ch10 = os.path.join(PROJ_DIR, "results", "charts", "10_cleanroom_zerodrop_frontier.png")
    assert os.path.isfile(ch10) and os.path.getsize(ch10) > 20_000, f"Missing or tiny chart: {ch10}"


def test_upstream_exl3_fitq_showdown_integrity():
    fp = os.path.join(PROJ_DIR, "results", "phase5_moe", "20_upstream_exl3_fitq_showdown.json")
    assert os.path.isfile(fp), f"Missing upstream showdown artifact: {fp}"
    d = json.load(open(fp, encoding="utf-8"))

    # Verify ShortConv stateless isolation on both upstream EXL3 checkpoints
    assert d["upstream_exl3_sanity"]["2p33g"]["shortconv_isolation_max_abs_diff"] < 1e-4
    assert d["upstream_exl3_sanity"]["3p53g"]["shortconv_isolation_max_abs_diff"] < 1e-4

    by_name = {r["name"]: r for r in d["models"]}
    for k in ("Upstream EXL3-2.33G", "Upstream EXL3-3.53G", "Chal-v3 (Ours, +64 st)", "Clean-Room ZD (Ours, +32 st)"):
        r = by_name[k]
        assert np.isfinite(r["mean_kl"]) and r["mean_kl"] > 0.0
        assert np.isfinite(r["wt2_ppl"]) and r["wt2_ppl"] > 1.0
        assert np.isfinite(r["b1_tok_s"]) and r["b1_tok_s"] > 0.0

    # Equal-GB tolerances <= 0.06 GiB at both operating points
    assert abs(by_name["Upstream EXL3-2.33G"]["disk_gib"] - by_name["Chal-v3 (Ours, +64 st)"]["disk_gib"]) <= 0.06
    assert abs(by_name["Upstream EXL3-3.53G"]["disk_gib"] - by_name["Clean-Room ZD (Ours, +32 st)"]["disk_gib"]) <= 0.06

    # FITQ 2.0 drop-in plugin preserved and verified
    for rel in d["fitq_status"]["plugin_files"]:
        assert os.path.isfile(os.path.join(PROJ_DIR, rel)), f"Missing FITQ plugin file: {rel}"
    assert d["fitq_status"]["local_cpu_verification"]["tensors_unmatched"] == 0

    ch11 = os.path.join(PROJ_DIR, "results", "charts", "11_upstream_exl3_fitq_head_to_head.png")
    assert os.path.isfile(ch11) and os.path.getsize(ch11) > 20_000, f"Missing or tiny chart: {ch11}"


def test_exl3_purekl_zero_byte_integrity():
    fp = os.path.join(PROJ_DIR, "results", "phase5_moe", "21_exl3_purekl_healed_showdown.json")
    assert os.path.isfile(fp), f"Missing EXL3+Pure-KL showdown artifact: {fp}"
    d = json.load(open(fp, encoding="utf-8"))

    # Clean-room SHA-256 verification
    assert d["cleanroom_heal_sha256"] == "490713cbb5ab8d47c763edb2831bb132b26c86dea5456afbbc12b6f503381d7a"

    # Exact +0 B byte equality for both budgets
    for bk in ("2p33g", "3p53g"):
        bc = d["byte_equality_checks"][bk]
        assert bc["delta_bytes"] == 0, f"Non-zero byte delta for {bk}: {bc['delta_bytes']}"
        assert bc["healed_bytes"] == bc["vanilla_bytes"]
        assert d["healed_sanity"][bk]["shortconv_isolation_max_abs_diff"] < 1e-4

    # Both healed checkpoints beat vanilla EXL3 on exact 128k KLD and run native CUDA > 80 tok/s
    by_name = {r["name"]: r for r in d["models"]}
    for vn, hn in [
        ("Vanilla EXL3-2.33G", "EXL3-2.33G + Pure-KL (+0 B)"),
        ("Vanilla EXL3-3.53G", "EXL3-3.53G + Pure-KL (+0 B)"),
    ]:
        rv, rh = by_name[vn], by_name[hn]
        assert np.isfinite(rh["mean_kl"]) and 0.0 < rh["mean_kl"] < rv["mean_kl"]
        assert np.isfinite(rh["wt2_ppl"]) and rh["wt2_ppl"] > 1.0
        assert np.isfinite(rh["hc_top1"]) and rh["hc_top1"] > 0.95
        assert rh["b1_tok_s"] > 80.0
        assert rh["sig_drops_vs_bf16"] == []

    ch12 = os.path.join(PROJ_DIR, "results", "charts", "12_exl3_plus_purekl_zero_byte_win.png")
    assert os.path.isfile(ch12) and os.path.getsize(ch12) > 20_000, f"Missing or tiny chart: {ch12}"


def test_exl3_1t_equiv_scaling_integrity():
    fp = os.path.join(PROJ_DIR, "results", "phase5_moe", "22_exl3_1t_equiv_scaling_showdown.json")
    assert os.path.isfile(fp), f"Missing 1T-equiv scaling artifact: {fp}"
    d = json.load(open(fp, encoding="utf-8"))

    # Clean-room SHA-256 verification
    assert d["cleanroom_heal_sha256"] == "490713cbb5ab8d47c763edb2831bb132b26c86dea5456afbbc12b6f503381d7a"

    pts = d["scaling_points"]
    assert len(pts) == 3
    p_190 = pts[0]
    assert p_190["disk_gib"] < 2.00
    assert p_190["ratio_vs_bf16"] >= 8.0
    for r in pts:
        assert r["delta_bytes"] == 0, f"Non-zero byte delta for {r['name']}: {r['delta_bytes']}"
        assert r["shortconv_iso"] < 1e-4
        assert np.isfinite(r["healed_kl"]) and 0.0 < r["healed_kl"] < r["vanilla_kl"]
        assert r["healed_b1_tok_s"] > 80.0
        assert r["healed_sig_drops"] == [], f"Unexpected sig drops in {r['name']}: {r['healed_sig_drops']}"

    # Verify native concurrency benchmark artifact
    conc = d["concurrency"]
    assert len(conc["models"]) == 3
    for cm in conc["models"]:
        assert cm["batches"]["1"]["ok"] is True and cm["batches"]["16"]["ok"] is True
        assert cm["batches"]["16"]["agg_tok_s"] > cm["batches"]["1"]["agg_tok_s"]

    ch13 = os.path.join(PROJ_DIR, "results", "charts", "13_exl3_1t_equiv_scaling_and_concurrency.png")
    assert os.path.isfile(ch13) and os.path.getsize(ch13) > 20_000, f"Missing or tiny chart: {ch13}"


def test_exl3_1p90g_pro_integrity():
    fp = os.path.join(PROJ_DIR, "results", "phase5_moe", "23_exl3_1p90g_pro_summary.json")
    assert os.path.isfile(fp), f"Missing 1.90G-Pro summary artifact: {fp}"
    d = json.load(open(fp, encoding="utf-8"))

    assert d["cleanroom_heal_sha256"] == "490713cbb5ab8d47c763edb2831bb132b26c86dea5456afbbc12b6f503381d7a"
    bc = d["byte_equality_check"]
    assert bc["delta_bytes"] == 0
    assert bc["out_bytes"] <= 2_028_489_949  # strictly <= old EXL3-1.90G bytes

    nk = d["native_val_kl_check"]
    assert nk["healed_kl"] < nk["src_kl"]
    assert nk["native_vs_hf_abs_diff"] < 0.01

    by_name = {r["name"]: r for r in d["models"]}
    old_h = by_name["EXL3-1.90G + Pure-KL v1 (+0 B)"]
    pro_v = by_name["EXL3-1.90G-Pro (Vanilla)"]
    pro_h = by_name["EXL3-1.90G-Pro + Pure-KL v2 (+0 B)"]

    assert pro_h["shortconv_iso"] < 1e-4
    assert pro_h["mean_kl"] < pro_v["mean_kl"] < old_h["mean_kl"]
    assert pro_h["mc6_ret_pct"] >= 99.0
    assert pro_h["all7_ret_pct"] > old_h["all7_ret_pct"]
    assert pro_h["unseen_log_hits"] > old_h["unseen_log_hits"]
    assert pro_h["sig_drops_vs_bf16"] == []

    ch14 = os.path.join(PROJ_DIR, "results", "charts", "14_exl3_1p90g_pro_upgrade.png")
    assert os.path.isfile(ch14) and os.path.getsize(ch14) > 20_000, f"Missing or tiny chart: {ch14}"


def test_exl3_1p90g_ultra_integrity():
    fp = os.path.join(PROJ_DIR, "results", "phase5_moe", "24_exl3_1p90g_ultra_summary.json")
    assert os.path.isfile(fp), f"Missing 1.90G-Ultra summary artifact: {fp}"
    d = json.load(open(fp, encoding="utf-8"))

    assert d["cleanroom_heal_sha256"] == "490713cbb5ab8d47c763edb2831bb132b26c86dea5456afbbc12b6f503381d7a"
    bc = d["byte_equality_check"]
    assert bc["delta_bytes"] == 0
    nk = d["native_val_kl_check"]
    assert nk["healed_kl"] < nk["src_kl"]
    assert nk["native_vs_hf_abs_diff"] < 0.01

    by_name = {r["name"]: r for r in d["models"]}
    u_v = by_name["EXL3-1.90G-Ultra (Vanilla)"]
    u_h = by_name["EXL3-1.90G-Ultra + Pure-KL v3 (+0 B)"]
    assert u_h["disk_gib"] <= 1.905
    assert u_h["shortconv_iso"] < 1e-4
    assert u_h["mean_kl"] < u_v["mean_kl"] and u_h["mean_kl"] < 0.55
    assert u_h["all7_ret_pct"] >= 97.0
    assert u_h["b1_tok_s"] > 90.0
    assert u_h["sig_drops_vs_bf16"] == []

    ch15 = os.path.join(PROJ_DIR, "results", "charts", "15_exl3_1p90g_ultra_near100.png")
    assert os.path.isfile(ch15) and os.path.getsize(ch15) > 20_000, f"Missing or tiny chart: {ch15}"


def test_long_benchmark_integrity():
    fp = os.path.join(PROJ_DIR, "results", "phase5_moe", "25_long_benchmark_summary.json")
    assert os.path.isfile(fp), f"Missing long benchmark summary: {fp}"
    d = json.load(open(fp, encoding="utf-8"))

    assert d["total_paired_items"] >= 9000
    expected_n = {
        "arc_easy": 2376,
        "arc_challenge_norm": 1172,
        "piqa_norm": 1838,
        "winogrande": 1267,
        "hellaswag_norm": 1000,
        "mmlu": 1710,
        "gsm8k_flexible": 250,
    }
    for k, n_exp in expected_n.items():
        pt = d["paired"][k]
        assert pt["n"] == n_exp, f"Task {k} paired n={pt['n']} != {n_exp}"
        assert np.isfinite(pt["mcnemar_p"]) and 0.0 <= pt["mcnemar_p"] <= 1.0

    ch16 = os.path.join(PROJ_DIR, "results", "charts", "16_long_benchmark_bf16_vs_1p90g_ultra.png")
    assert os.path.isfile(ch16) and os.path.getsize(ch16) > 20_000, f"Missing or tiny chart: {ch16}"


def test_99pct_frontier_integrity():
    fp = os.path.join(PROJ_DIR, "results", "phase5_moe", "26_long_bench_99pct_frontier_summary.json")
    assert os.path.isfile(fp), f"Missing 99% frontier summary: {fp}"
    d = json.load(open(fp, encoding="utf-8"))

    assert d["total_paired_items"] == 9613
    assert d["bf16_correct"] == 4114
    assert len(d["models"]) == 6
    assert d["smallest_99pct_tag"] == "exl3_3p53g_healed"

    by_tag = {m["tag"]: m for m in d["models"]}
    for tag, m in by_tag.items():
        assert m["total_paired_n"] == 9613, f"{tag} paired n != 9613"
        assert 90.0 <= m["weighted_ret_pct"] <= 105.0
        for task_pt in m["paired"].values():
            assert np.isfinite(task_pt["mcnemar_p"]) and 0.0 <= task_pt["mcnemar_p"] <= 1.0

    assert by_tag["exl3_3p53g_healed"]["weighted_ret_pct"] >= 99.0
    assert by_tag["exl3_2p33g_healed"]["weighted_ret_pct"] >= 98.0
    assert by_tag["exl3_1p98g_attnmid_healed"]["logit_cosine"] >= 0.96
    assert by_tag["exl3_2p33g_ultra_healed"]["wt2_kl"] < by_tag["exl3_2p33g_healed"]["wt2_kl"]

    ch17 = os.path.join(PROJ_DIR, "results", "charts", "17_long_bench_99pct_frontier.png")
    assert os.path.isfile(ch17) and os.path.getsize(ch17) > 20_000, f"Missing or tiny chart: {ch17}"



