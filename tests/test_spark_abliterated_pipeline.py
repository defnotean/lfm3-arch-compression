"""Tests for zero-OOM 1x DGX Spark abliterated DeepSeek-V4.1-Flash pipeline and MemoryGuard."""
from __future__ import annotations

import hashlib
import json
import os
import sys

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

PROJ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJ_DIR not in sys.path:
    sys.path.insert(0, PROJ_DIR)

from src.deepseek.heal_layerwise_purekl import (
    DEALIGNAI_ABLITERATION_KEYS_RE,
    heal_checkpoint_layerwise,
)
from src.deepseek.spark_abliterated_pipeline import (
    ABLITERATED_REPO,
    compute_1tb_disk_plan,
    compute_80toks_roofline,
    hash_abliteration_tensors,
    verify_abliteration_preserved,
    write_speed_profile,
)
from src.deepseek.spark_memory_guard import (
    InsufficientHeadroomError,
    MemoryGuard,
    assert_headroom,
    get_memory_snapshot,
    smooth_unload,
)


def _sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def test_smooth_unload_and_memory_guard():
    snap = get_memory_snapshot(PROJ_DIR)
    assert snap["ram_total_gb"] > 0.0
    assert snap["ram_available_gb"] > 0.0
    assert snap["disk_free_gb"] > 0.0

    trash = [torch.zeros(1024), {"k": torch.ones(1024)}]
    post = smooth_unload(objs=trash)
    assert trash == []
    assert post["ram_available_gb"] > 0.0

    with MemoryGuard("unit_test", min_free_ram_gb=0.1, min_free_disk_gb=0.1, disk_path=PROJ_DIR) as mg:
        assert mg.before["ram_available_gb"] > 0.0
    assert mg.after["ram_available_gb"] > 0.0

    with pytest.raises(InsufficientHeadroomError):
        assert_headroom(min_free_ram_gb=1e9, min_free_disk_gb=0.1, disk_path=PROJ_DIR)


def test_abliteration_tensors_strictly_frozen_during_plus0b_heal(tmp_path):
    assert DEALIGNAI_ABLITERATION_KEYS_RE.match("layers.12.attn.wo_b")
    assert DEALIGNAI_ABLITERATION_KEYS_RE.match("layers.34.ffn.shared_experts.w2")
    assert not DEALIGNAI_ABLITERATION_KEYS_RE.match("layers.11.attn.wo_b")
    assert not DEALIGNAI_ABLITERATION_KEYS_RE.match("layers.12.ffn.experts.0.w1")

    torch.manual_seed(99)
    in_f, out_f = 64, 48
    w_true = torch.randn(out_f, in_f)
    drift_in = torch.linspace(0.90, 1.10, in_f)
    drift_out = torch.linspace(1.08, 0.92, out_f)
    w_deq = (w_true / drift_in.unsqueeze(0)) / drift_out.unsqueeze(1)
    x_tr = torch.randn(128, in_f)
    y_tr = x_tr @ w_true.T
    x_va = torch.randn(64, in_f)
    y_va = x_va @ w_true.T

    ckpt = tmp_path / "ablit_exl3"
    ckpt.mkdir()
    k_exp = "layers.12.ffn.experts.0.w1"
    k_ab1 = "layers.12.attn.wo_b"
    k_ab2 = "layers.12.ffn.shared_experts.w2"

    tensors = {
        f"{k_exp}.suh": torch.ones(in_f, dtype=torch.float16),
        f"{k_exp}.svh": torch.ones(out_f, dtype=torch.float16),
        f"{k_exp}.trellis": torch.randint(-50, 50, (4, 3, 32), dtype=torch.int16),
        f"{k_ab1}.suh": torch.ones(in_f, dtype=torch.float16),
        f"{k_ab1}.svh": torch.ones(out_f, dtype=torch.float16),
        f"{k_ab1}.trellis": torch.randint(-50, 50, (4, 3, 32), dtype=torch.int16),
        f"{k_ab2}.suh": torch.ones(in_f, dtype=torch.float16),
        f"{k_ab2}.svh": torch.ones(out_f, dtype=torch.float16),
        f"{k_ab2}.trellis": torch.randint(-50, 50, (4, 3, 32), dtype=torch.int16),
    }
    save_file(tensors, str(ckpt / "model.safetensors"))
    before_hashes = hash_abliteration_tensors(str(ckpt))
    assert len(before_hashes) == 6

    act_dir = tmp_path / "acts"
    act_dir.mkdir()
    sample = {"w_deq": w_deq, "x_train": x_tr, "y_train_ref": y_tr, "x_val": x_va, "y_val_ref": y_va}
    torch.save({k_exp: sample, k_ab1: sample, k_ab2: sample}, act_dir / "layer_12.pt")

    st = heal_checkpoint_layerwise(
        quant_dir=str(ckpt),
        state_path=str(ckpt / "heal_state.json"),
        activations_dir=str(act_dir),
        steps=32,
        lr=1e-2,
        anchor_wd=0.1,
        preserve_abliteration=True,
        skip_headroom_check=True,
    )
    rep12 = st["layer_reports"]["12"]
    assert rep12["updated_modules"] == 1
    assert set(rep12["skipped_abliteration_keys"]) == {k_ab1, k_ab2}
    assert rep12["patch_report"]["all_delta_bytes_zero"] is True
    assert rep12["module_stats"][k_exp]["val_mse_best"] < rep12["module_stats"][k_exp]["val_mse_0"]

    ver = verify_abliteration_preserved(str(ckpt), before_hashes)
    assert ver["ok"] is True and ver["preserved_tensors"] == 6 and ver["mismatches"] == 0


def test_1tb_disk_plan_and_80toks_roofline(tmp_path):
    dp = compute_1tb_disk_plan(free_disk_gb=900.0)
    assert dp["pack_repo"] == ABLITERATED_REPO
    assert dp["fits_1tb_direct_mmap_and_heal"] is True
    assert 300.0 <= dp["total_resting_gb"] <= 340.0

    rf = compute_80toks_roofline(sustained_bw_gbps=220.0)
    assert rf["baseline_measured_b1_tok_s"] == 34.9
    assert rf["stages"][-1]["est_b1_tok_s"] >= 80.0
    assert rf["stages"][-1]["meets_80_tok_s"] is True

    paths = write_speed_profile(str(tmp_path), "/models/ablit", "/models/engram")
    assert os.path.isfile(paths["profile_json"])
    assert os.path.isfile(paths["launch_sh"])
    prof = json.load(open(paths["profile_json"], encoding="utf-8"))
    assert prof["recommended_runtime_env"]["HF_HUB_DISABLE_XET"] == "1"


def test_spark_setup_script_integrity():
    sp = os.path.join(PROJ_DIR, "scripts", "spark_1tb_abliterated_setup.sh")
    assert os.path.isfile(sp)
    txt = open(sp, encoding="utf-8").read()
    assert txt.startswith("#!/usr/bin/env bash")
    for token in ("HF_HUB_DISABLE_XET=1", "vm.watermark_boost_factor=0", "drop_caches", ABLITERATED_REPO):
        assert token in txt, f"Missing {token} in setup script"
