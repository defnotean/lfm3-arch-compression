"""Build a 100% uniform-per-layer attention-weighted EXL3 recipe for LFM2.5-8B-A1B (< 2.000 GiB).

Places uniform 2.0 bpw on ALL 6 full_attention MoE layers (L02, L06, L10, L14, L18, L21) plus
L03 and L23 (8 full uniform 2.0 bpw MoE layers, 256/704 experts) to recover middle-layer MMLU
factual recall and 2K/4K retrieval while preserving ExLlamaV3's fused uniform-bpw Blackwell MoE
kernel speed (ZERO mixed-bpw layers!):
  - -eb 4 -hb 5 (embed_tokens ~133.1 MB, lm_head ~164.1 MB)
  - self_attn (24 mods): 4 bpw
  - dense L00/L01 FFN (6 mods): 3 bpw
  - ALL ShortConv (36 mods): 3 bpw
  - 8 MoE layers (L02, L03, L06, L10, L14, L18, L21, L23): ALL 32/32 experts @ 2.0 bpw
  - Remaining 14 MoE layers: ALL 32/32 experts @ 1.5 bpw (ZERO 1.0 bpw experts!)
"""
from __future__ import annotations

import json
import os
import re
import shutil
from collections import Counter

import yaml
from exllamav3 import Config, Model
from exllamav3.conversion.allocation import create_q_strategy_from_recipe

SRC_MODEL_DIR = r"D:\DevCache\huggingface\hub\models--LiquidAI--LFM2.5-8B-A1B\snapshots\dd83f5cb02aa2938b66bba9a9998d38d0517c1f3"
REF_QCFG = r"D:\lfm3-upstream\models\lfm25-exl3-1p90g-healed\quantization_config.json"
OUT_TMP_YAML = r"D:\lfm3-upstream\tmp\recipe_1p98g_attnmid.yaml"
OUT_REPO_YAML = r"C:\Users\Eating\.gemini\antigravity\scratch\lfm3-arch-compression\results\phase5_moe\26_recipe_1p98g_attnmid.yaml"

OLD_1P90G_BYTES = 2_028_489_949
MAX_ALLOWED_BYTES = 2_147_483_648  # 2.0000 GiB exact ceiling
HIGH_BPW_MOE_LAYERS = {2, 3, 6, 10, 14, 18, 21, 23}  # All 6 full_attn MoE layers + L03 + L23 @ 2.0 bpw


def _trellis_bytes_for_numel(numel: int, bpw: float) -> int:
    return int(round(numel * bpw / 8.0))


def _meta_bytes(ts_entry: dict) -> int:
    return sum(v["n_bytes"] for k, v in ts_entry["stored_tensors"].items() if not k.endswith(".trellis"))


def main() -> None:
    qcfg = json.load(open(REF_QCFG, encoding="utf-8"))
    ts = qcfg["tensor_storage"]

    v_rows = ts["model.embed_tokens"]["stored_tensors"]["model.embed_tokens.trellis"]["shape"][0]
    n_groups = ts["model.embed_tokens"]["stored_tensors"]["model.embed_tokens.signs"]["shape"][0]
    embed_meta = ts["model.embed_tokens"]["stored_tensors"]["model.embed_tokens.signs"]["n_bytes"]
    new_embed_bytes = v_rows * n_groups * (1 + 16 * 4) * 2 + embed_meta

    head_meta = _meta_bytes(ts["lm_head"])
    new_head_bytes = _trellis_bytes_for_numel(128000 * 2048, 5.0) + head_meta

    non_exl3_bytes = 0
    for k, v in ts.items():
        if k in ("model.embed_tokens", "lm_head"):
            continue
        if v.get("quant_format") != "exl3":
            non_exl3_bytes += sum(x["n_bytes"] for x in v["stored_tensors"].values())

    header_overhead = OLD_1P90G_BYTES - sum(
        sum(x["n_bytes"] for x in v["stored_tensors"].values()) for v in ts.values()
    )

    cfg = Config.from_directory(SRC_MODEL_DIR)
    model = Model.from_config(cfg)
    key_numel = {}

    def _walk(mod):
        if getattr(mod, "qmap", None) is not None and getattr(mod, "qbits_key", None) == "bits":
            key_numel[mod.key] = int(mod.weights_numel())
        for sm in getattr(mod, "modules", []):
            _walk(sm)

    for m in model.modules:
        _walk(m)

    assert len(key_numel) == 2178, f"Expected 2178 budgeted linears, got {len(key_numel)}"

    exp_re = re.compile(r"^model\.layers\.(\d+)\.feed_forward\.experts\.(\d+)\.(w1|w2|w3)$")
    conv_re = re.compile(r"^model\.layers\.(\d+)\.conv\.(in_proj|out_proj)$")

    tensors = {}
    moe_layer_bpws: dict[int, set] = {}
    for k in sorted(key_numel.keys()):
        mm = exp_re.match(k)
        cm = conv_re.match(k)
        if mm:
            l_idx = int(mm.group(1))
            bpw = 2 if l_idx in HIGH_BPW_MOE_LAYERS else 1.5
            tensors[k] = bpw
            moe_layer_bpws.setdefault(l_idx, set()).add(bpw)
        elif ".self_attn." in k:
            tensors[k] = 4
        elif cm:
            tensors[k] = 3
        elif k.startswith("model.layers.0.feed_forward.") or k.startswith("model.layers.1.feed_forward."):
            tensors[k] = 3
        else:
            raise ValueError(f"Unexpected budgeted key: {k}")

    for l_idx, bset in sorted(moe_layer_bpws.items()):
        assert len(bset) == 1, f"Non-uniform expert bitrate at layer {l_idx}: {bset}"

    tot_bytes = new_embed_bytes + new_head_bytes + non_exl3_bytes + header_overhead
    for k, bpw in tensors.items():
        tot_bytes += _trellis_bytes_for_numel(key_numel[k], float(bpw)) + _meta_bytes(ts[k])

    dist = Counter()
    for k, b in tensors.items():
        if ".experts." in k:
            dist[f"experts@{b}"] += 1
        elif ".self_attn." in k:
            dist[f"attn@{b}"] += 1
        elif ".conv." in k:
            dist[f"conv@{b}"] += 1
        else:
            dist[f"dense@{b}"] += 1

    print(f"[Distribution] {dict(sorted(dist.items()))}", flush=True)
    print(f"[Uniformity] All {len(moe_layer_bpws)}/22 MoE layers 100% uniform-bpw! High-bpw (2.0): {sorted(HIGH_BPW_MOE_LAYERS)}", flush=True)
    print(
        f"[Budget] embed_eb4={new_embed_bytes:,} B | head_hb5={new_head_bytes:,} B | "
        f"total_est={tot_bytes:,} B ({tot_bytes/(1024**3):.4f} GiB, ceiling=2.0000 GiB)",
        flush=True,
    )
    assert tot_bytes <= MAX_ALLOWED_BYTES, f"Exceeded 2.000 GiB ceiling: {tot_bytes} > {MAX_ALLOWED_BYTES}"

    strategy, achieved_bpw = create_q_strategy_from_recipe(
        model, None, cfg, tensors, head_bpw=5, mtp_bpw=4, half_steps=True
    )
    assert all(v != 1 for k, v in strategy.items() if ".experts." in k), "Found 1.0 bpw expert!"
    print(f"[ExLlamaV3 Verified] strategy keys={len(strategy)} achieved_bpw={achieved_bpw:.4f} ZERO 1.0 bpw experts!", flush=True)

    recipe = {
        "name": "lfm25-exl3-1p98g-attnmid-uniform",
        "target_bpw": round(float(achieved_bpw), 4),
        "achieved_bpw": round(float(achieved_bpw), 4),
        "head_bits": 5,
        "embed_bits": 4,
        "estimated_safetensors_bytes": int(tot_bytes),
        "high_bpw_moe_layers": sorted(HIGH_BPW_MOE_LAYERS),
        "tensors": tensors,
    }
    os.makedirs(os.path.dirname(OUT_TMP_YAML), exist_ok=True)
    os.makedirs(os.path.dirname(OUT_REPO_YAML), exist_ok=True)
    with open(OUT_TMP_YAML, "w", encoding="utf-8") as f:
        yaml.safe_dump(recipe, f, sort_keys=False)
    shutil.copy2(OUT_TMP_YAML, OUT_REPO_YAML)
    print(f"[saved] {OUT_TMP_YAML}\n[saved] {OUT_REPO_YAML}", flush=True)


if __name__ == "__main__":
    main()
