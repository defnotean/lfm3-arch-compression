"""Unit & integration tests for the Path B DeepSeek EXL3 + Pure-KL pipeline and Colab notebook."""
from __future__ import annotations

import hashlib
import json
import os
import sys

import torch
import yaml
from safetensors import safe_open
from safetensors.torch import save_file

PROJ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJ_DIR not in sys.path:
    sys.path.insert(0, PROJ_DIR)

from src.deepseek.build_recipe import build_wildcard_recipe
from src.deepseek.cold_expert_tiering import build_tiering_manifest, compute_spark_tiering_budget
from src.deepseek.convert_pipeline import build_commands
from src.deepseek.heal_layerwise_purekl import (
    heal_checkpoint_layerwise,
    optimize_linear_scales_cosine_safe,
    patch_exl3_shards_zero_byte,
)
from src.deepseek.preflight import PRESET_SPECS, run_preflight
from src.deepseek.verify_and_bench import verify_checkpoint_structure


def _sha256_bytes(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def test_deepseek_preflight_and_spark_tiering():
    rep = run_preflight("spark-1x-fit", PROJ_DIR)
    assert rep["preset"] == "spark-1x-fit"
    assert rep["all_presets_spark"]["spark-2x-99pct"]["fits_2x_spark_230gb_no_tiering"] is True

    budget = compute_spark_tiering_budget("spark-1x-fit", usable_ram_gb=115.0, kv_reserve_gb=8.0)
    assert budget["fits_within_usable_ram"] is True
    assert budget["total_hot_ram_gb"] <= 115.0
    assert budget["cold_experts_nvme_gb"] > 0.0

    scores = {"0": [float(i) for i in range(64)], "1": [float(64 - i) for i in range(64)]}
    manifest = build_tiering_manifest("spark-1x-fit", num_layers=2, num_experts=64, routing_scores=scores)
    k_hot = manifest["keep_hot_per_layer"]
    assert len(manifest["layers"]["0"]["hot_experts"]) == k_hot
    assert len(manifest["layers"]["0"]["cold_nvme_experts"]) == 64 - k_hot
    # Highest-scored expert (63) must stay pinned in RAM for layer 0; expert 0 for layer 1
    assert 63 in manifest["layers"]["0"]["hot_experts"]
    assert 0 in manifest["layers"]["1"]["hot_experts"]


def test_deepseek_wildcard_recipes_valid(tmp_path):
    for preset in ("spark-1x-fit", "spark-2x-99pct", "lossless-anchor"):
        rec = build_wildcard_recipe(
            preset=preset,
            target_arch="deepseek_v41",
            num_layers=61,
            first_k_non_moe=0,
            kv_sources=[0, 20, 40],
            index_sources=[0, 20, 40, 50],
        )
        assert rec["embed_bits"] == 8 and rec["head_bits"] == 6
        assert rec["uniform_per_layer_moe"] is True
        assert rec["zero_1bpw_experts"] is True
        assert rec["moe_base_bpw"] >= 1.5
        for k, v in rec["tensors"].items():
            assert float(v) >= 1.5, f"Forbidden bitrate {v} for {k}"
            assert "engram" not in k, "PLELayer engram.wkv is unbudgeted in ExLlamaV3"
        assert 20 in rec["anchor_layers"] and 50 in rec["anchor_layers"]

        out_yaml = tmp_path / f"recipe_{preset}.yaml"
        out_yaml.write_text(yaml.safe_dump(rec, sort_keys=False), encoding="utf-8")
        reloaded = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
        assert reloaded["name"] == rec["name"]


def test_deepseek_multishard_zero_byte_patcher_and_heal(tmp_path):
    torch.manual_seed(123)
    in_f, out_f = 64, 48
    w_true = torch.randn(out_f, in_f)
    # Distort channels slightly to mimic quantization scale drift
    drift_in = torch.linspace(0.92, 1.08, in_f)
    drift_out = torch.linspace(1.06, 0.94, out_f)
    w_deq = (w_true / drift_in.unsqueeze(0)) / drift_out.unsqueeze(1)

    x_tr = torch.randn(128, in_f)
    y_tr = x_tr @ w_true.T
    x_va = torch.randn(64, in_f)
    y_va = x_va @ w_true.T

    s_in, s_out, stats = optimize_linear_scales_cosine_safe(
        w_deq=w_deq,
        x_train=x_tr,
        y_train_ref=y_tr,
        x_val=x_va,
        y_val_ref=y_va,
        steps=40,
        lr=1e-2,
        anchor_wd=0.1,
        clamp_lo=0.80,
        clamp_hi=1.25,
    )
    assert stats["best_step"] > 0
    assert stats["val_mse_best"] < stats["val_mse_0"]
    assert 0.80 <= stats["scale_in_min"] and stats["scale_in_max"] <= 1.25
    assert 0.80 <= stats["scale_out_min"] and stats["scale_out_max"] <= 1.25

    # Build a synthetic 2-shard EXL3 checkpoint
    ckpt_dir = tmp_path / "sharded_exl3"
    ckpt_dir.mkdir()
    k0 = "layers.0.ffn.experts.0.w1"
    k1 = "layers.1.ffn.experts.0.w1"
    shard1 = {
        f"{k0}.suh": torch.ones(in_f, dtype=torch.float16),
        f"{k0}.svh": torch.ones(out_f, dtype=torch.float16),
        f"{k0}.trellis": torch.randint(-100, 100, (4, 3, 32), dtype=torch.int16),
        f"{k0}.mul1": torch.tensor([1], dtype=torch.uint8),
        "layers.0.attn_norm.weight": torch.randn(in_f, dtype=torch.bfloat16),
    }
    shard2 = {
        f"{k1}.suh": torch.ones(in_f, dtype=torch.float16),
        f"{k1}.svh": torch.ones(out_f, dtype=torch.float16),
        f"{k1}.trellis": torch.randint(-100, 100, (4, 3, 32), dtype=torch.int16),
        "layers.1.ffn.gate.weight": torch.randn(8, in_f, dtype=torch.float16),
    }
    save_file(shard1, str(ckpt_dir / "model-00001-of-00002.safetensors"))
    save_file(shard2, str(ckpt_dir / "model-00002-of-00002.safetensors"))
    wmap = {k: "model-00001-of-00002.safetensors" for k in shard1}
    wmap.update({k: "model-00002-of-00002.safetensors" for k in shard2})
    (ckpt_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")

    # Save activation packs for layer 0 and layer 1
    act_dir = tmp_path / "acts"
    act_dir.mkdir()
    torch.save({k0: {"w_deq": w_deq, "x_train": x_tr, "y_train_ref": y_tr, "x_val": x_va, "y_val_ref": y_va}}, act_dir / "layer_0.pt")
    torch.save({k1: {"w_deq": w_deq, "x_train": x_tr, "y_train_ref": y_tr, "x_val": x_va, "y_val_ref": y_va}}, act_dir / "layer_1.pt")

    orig_hashes = {
        f"{k0}.trellis": _sha256_bytes(shard1[f"{k0}.trellis"]),
        f"{k0}.mul1": _sha256_bytes(shard1[f"{k0}.mul1"]),
        "layers.0.attn_norm.weight": _sha256_bytes(shard1["layers.0.attn_norm.weight"]),
        f"{k1}.trellis": _sha256_bytes(shard2[f"{k1}.trellis"]),
        "layers.1.ffn.gate.weight": _sha256_bytes(shard2["layers.1.ffn.gate.weight"]),
    }

    st_path = str(ckpt_dir / "heal_state.json")
    state1 = heal_checkpoint_layerwise(
        quant_dir=str(ckpt_dir),
        state_path=st_path,
        start_layer=0,
        end_layer=0,
        resume=True,
        steps=24,
        lr=1e-2,
        anchor_wd=0.1,
        activations_dir=str(act_dir),
        skip_headroom_check=True,
    )
    assert state1["completed_layers"] == [0]
    assert state1["layer_reports"]["0"]["patch_report"]["all_delta_bytes_zero"] is True

    # Resume should skip layer 0 and heal layer 1
    state2 = heal_checkpoint_layerwise(
        quant_dir=str(ckpt_dir),
        state_path=st_path,
        start_layer=0,
        end_layer=1,
        resume=True,
        steps=24,
        lr=1e-2,
        anchor_wd=0.1,
        activations_dir=str(act_dir),
        skip_headroom_check=True,
    )
    assert state2["completed_layers"] == [0, 1]
    assert state2["layer_reports"]["1"]["patch_report"]["all_delta_bytes_zero"] is True

    # Verify bitwise identity of every untouched tensor on disk
    for name, shard_fn in [("0", "model-00001-of-00002.safetensors"), ("1", "model-00002-of-00002.safetensors")]:
        with safe_open(str(ckpt_dir / shard_fn), framework="pt", device="cpu") as f:
            for tk, old_h in orig_hashes.items():
                if tk in f.keys():
                    assert _sha256_bytes(f.get_tensor(tk)) == old_h

    vrep = verify_checkpoint_structure(str(ckpt_dir))
    assert vrep["num_shards"] == 2
    assert vrep["heal_completed_layers"] == 2
    assert vrep["heal_all_delta_bytes_zero"] is True


def test_deepseek_convert_pipeline_dry_run(tmp_path):
    plan = build_commands(
        in_dir="/data/ds_v41",
        out_dir="/data/out",
        work_dir=str(tmp_path / "work"),
        recipe_yaml="/data/recipe.yaml",
        preset="spark-1x-fit",
        devices="0,1",
        no_swap=True,
        has_engram=True,
        force_resume=True,
    )
    assert plan["use_engram"] is True
    ng_cmd = " ".join(plan["ngram_cmd"])
    cv_cmd = " ".join(plan["convert_cmd"])
    assert "-ngb 2" in ng_cmd and "-r" in ng_cmd
    for tok in ("-eb 8", "-hb 6", "-mb 4", "-vb 6", "-mae 0.01", "-mar 262144", "-cr 250", "--out_scales auto", "-cpi 120", "--no_swap", "-ngf", "-r"):
        assert tok in cv_cmd, f"Missing flag {tok} in convert command: {cv_cmd}"


def test_colab_notebook_valid_nbformat_and_syntax():
    nb_path = os.path.join(PROJ_DIR, "notebooks", "deepseek_v41_exl3_purekl_colab.ipynb")
    assert os.path.isfile(nb_path), f"Missing Colab notebook: {nb_path}"
    nb = json.load(open(nb_path, encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 8

    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 7
    for idx, cell in enumerate(code_cells):
        src_lines = [ln for ln in cell["source"] if not ln.lstrip().startswith(("!", "%"))]
        src = "".join(src_lines)
        compile(src, f"colab_cell_{idx}", "exec")
