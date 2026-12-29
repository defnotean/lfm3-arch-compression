"""Architecture-aware uniform-per-layer EXL3 YAML recipe builder for DeepSeek-V4.1 / V4 / V3.

Applies all empirically proven laws from Reports 22-26:
  1. 100% uniform bitrate inside every MoE layer (preserves fused Blackwell CUDA MoE kernels).
  2. High-precision vocabulary & head (-eb 8 -hb 6) to preserve rare-entity MMLU recall.
  3. High-precision attention + shared experts (4-5 bpw).
  4. +0.5 bpw boost on attention-anchor MoE layers (kv_source_layer_ids / index_source_layer_ids
     plus first/last MoE layers).
  5. ZERO 1.0 bpw experts.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml

from .preflight import PRESET_SPECS


def _pick_anchor_layers(
    num_layers: int,
    first_k_non_moe: int,
    kv_sources: Optional[List[int]] = None,
    index_sources: Optional[List[int]] = None,
    extra_anchors: Optional[List[int]] = None,
) -> List[int]:
    """Select attention-anchor + entry/exit MoE layers for +0.5 bpw uniform boost."""
    anchors: Set[int] = set()
    if num_layers > first_k_non_moe:
        anchors.add(first_k_non_moe)
        anchors.add(num_layers - 1)
    for src_list in (kv_sources or [], index_sources or [], extra_anchors or []):
        for idx in src_list:
            if first_k_non_moe <= int(idx) < num_layers:
                anchors.add(int(idx))
    # Fallback evenly spaced anchors if config provides no source lists
    if len(anchors) <= 2 and num_layers - first_k_non_moe >= 6:
        mid = first_k_non_moe + (num_layers - first_k_non_moe) // 2
        anchors.add(mid)
    return sorted(anchors)


def build_wildcard_recipe(
    preset: str,
    target_arch: str = "deepseek_v41",
    num_layers: int = 61,
    first_k_non_moe: int = 3,
    kv_sources: Optional[List[int]] = None,
    index_sources: Optional[List[int]] = None,
    extra_anchors: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Build a top-to-bottom fnmatch wildcard EXL3 recipe compatible with allocation.py."""
    spec = PRESET_SPECS[preset]
    moe_base = float(spec["moe_base_bpw"])
    moe_anchor = float(spec["moe_anchor_bpw"])
    attn_bpw = int(spec["attn_bpw"])
    shared_bpw = int(spec["shared_expert_bpw"])

    assert moe_base >= 1.5 and moe_anchor >= moe_base, "Refusing <= 1.0 bpw expert bitrate!"

    anchors = _pick_anchor_layers(
        num_layers=num_layers,
        first_k_non_moe=first_k_non_moe,
        kv_sources=kv_sources,
        index_sources=index_sources,
        extra_anchors=extra_anchors,
    )

    def _num(x: float):
        return int(x) if float(x).is_integer() else float(x)

    tensors: Dict[str, Any] = {}
    if target_arch in ("deepseek_v41", "deepseek_v4"):
        # DeepSeek-V4 / V4.1 native tensor keys in ExLlamaV3:
        #   layers.<N>.attn.*, layers.<N>.ffn.shared_experts.*, layers.<N>.ffn.experts.<E>.w{1,2,3}
        # NOTE: layers.<N>.engram.wkv has qmap=None in PLELayer (unbudgeted), so intentionally omitted.
        tensors["layers.*.ffn.experts.*"] = _num(moe_base)
        for idx in anchors:
            tensors[f"layers.{idx}.ffn.experts.*"] = _num(moe_anchor)
        tensors["layers.*.ffn.shared_experts.*"] = shared_bpw
        tensors["layers.*.attn.*"] = attn_bpw
    elif target_arch == "deepseek_v3":
        # DeepSeek-V3 / V2-Lite tensor keys in ExLlamaV3:
        #   model.layers.<N>.self_attn.*, model.layers.<N>.mlp.{gate,up,down}_proj,
        #   model.layers.<N>.mlp.shared_experts.*, model.layers.<N>.mlp.experts.<E>.{gate,up,down}_proj
        tensors["model.layers.*.mlp.experts.*"] = _num(moe_base)
        for idx in anchors:
            tensors[f"model.layers.{idx}.mlp.experts.*"] = _num(moe_anchor)
        tensors["model.layers.*.mlp.shared_experts.*"] = shared_bpw
        for idx in range(first_k_non_moe):
            tensors[f"model.layers.{idx}.mlp.gate_proj"] = shared_bpw
            tensors[f"model.layers.{idx}.mlp.up_proj"] = shared_bpw
            tensors[f"model.layers.{idx}.mlp.down_proj"] = shared_bpw
        tensors["model.layers.*.self_attn.*"] = attn_bpw
    else:
        raise ValueError(f"Unsupported target_arch: {target_arch}")

    return {
        "name": f"{target_arch}-exl3-{preset}",
        "target_arch": target_arch,
        "preset": preset,
        "uniform_per_layer_moe": True,
        "zero_1bpw_experts": True,
        "target_bpw": _num(round(0.85 * moe_base + 0.15 * moe_anchor, 3)),
        "embed_bits": int(spec["embed_bits"]),
        "head_bits": int(spec["head_bits"]),
        "mtp_bits": int(spec["mtp_bits"]),
        "vision_bits": int(spec["vision_bits"]),
        "ngram_bits": int(spec["ngram_bits"]),
        "moe_base_bpw": _num(moe_base),
        "moe_anchor_bpw": _num(moe_anchor),
        "anchor_layers": anchors,
        "num_layers": int(num_layers),
        "first_k_non_moe": int(first_k_non_moe),
        "tensors": tensors,
    }


def _extract_arch_meta_from_config(cfg_path: str) -> Tuple[str, int, int, List[int], List[int]]:
    raw = json.load(open(cfg_path, encoding="utf-8"))
    archs = raw.get("architectures", [])
    arch_str = archs[0] if archs else ""
    tc = raw.get("text_config", raw)
    num_layers = int(tc.get("num_hidden_layers", 61))
    if "DeepseekV41" in arch_str:
        target_arch = "deepseek_v41"
        first_k = int(tc.get("num_hash_layers", 0))
    elif "DeepseekV4" in arch_str:
        target_arch = "deepseek_v4"
        first_k = int(tc.get("num_hash_layers", 3))
    else:
        target_arch = "deepseek_v3"
        first_k = int(tc.get("first_k_dense_replace", 3))
    kv_sources = list(tc.get("kv_source_layer_ids", []))
    index_sources = list(tc.get("index_source_layer_ids", []))
    return target_arch, num_layers, first_k, kv_sources, index_sources


def verify_recipe_with_exllamav3(model_dir: str, recipe: Dict[str, Any]) -> Dict[str, Any]:
    """Validate recipe against real exllamav3 Config/Model/create_q_strategy_from_recipe."""
    from exllamav3 import Config, Model
    from exllamav3.conversion.allocation import create_q_strategy_from_recipe

    cfg = Config.from_directory(model_dir)
    model = Model.from_config(cfg)
    strategy, achieved_bpw = create_q_strategy_from_recipe(
        model,
        None,
        cfg,
        recipe["tensors"],
        head_bpw=int(recipe["head_bits"]),
        mtp_bpw=int(recipe["mtp_bits"]),
        half_steps=True,
    )

    exp_re = re.compile(r"layers\.(\d+)\.(?:ffn|mlp)\.experts\.")
    layer_bpws: Dict[int, Set[float]] = {}
    dist = Counter()
    for k, v in strategy.items():
        mm = exp_re.search(k)
        if mm:
            l_idx = int(mm.group(1))
            layer_bpws.setdefault(l_idx, set()).add(float(v))
            assert float(v) >= 1.5, f"Found forbidden <= 1.0 bpw expert: {k} -> {v}"
            dist[f"experts@{v}"] += 1
        elif ".shared_experts." in k:
            dist[f"shared_experts@{v}"] += 1
        elif ".attn." in k or ".self_attn." in k:
            dist[f"attn@{v}"] += 1
        elif k in ("lm_head", "head"):
            dist[f"head@{v}"] += 1
        else:
            dist[f"other@{v}"] += 1

    for l_idx, bset in sorted(layer_bpws.items()):
        assert len(bset) == 1, f"Non-uniform expert bitrate at layer {l_idx}: {bset}"

    return {
        "verified_with_exllamav3": True,
        "strategy_keys": len(strategy),
        "achieved_bpw": round(float(achieved_bpw), 4),
        "moe_layers_checked": len(layer_bpws),
        "all_moe_layers_uniform": True,
        "zero_1bpw_experts": True,
        "distribution": dict(sorted(dist.items())),
    }


def _download_config_only(repo_id: str, out_dir: str) -> str:
    from huggingface_hub import snapshot_download
    os.makedirs(out_dir, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        local_dir=out_dir,
        allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "model.safetensors.index.json"],
        token=os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None,
    )
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Build uniform-per-layer DeepSeek EXL3 YAML recipe")
    ap.add_argument("--preset", choices=sorted(PRESET_SPECS.keys()), default="spark-1x-fit")
    ap.add_argument("--target-arch", choices=["deepseek_v41", "deepseek_v4", "deepseek_v3"], default="deepseek_v41")
    ap.add_argument("--model-dir", default=None, help="Local model directory (reads config.json and verifies strategy)")
    ap.add_argument("--from-hf-config", default=None, help="Download config-only (~5 MB) from Hugging Face Hub")
    ap.add_argument("--config-cache-dir", default="./ds_config_cache")
    ap.add_argument("--num-layers", type=int, default=61)
    ap.add_argument("--first-k-non-moe", type=int, default=None)
    ap.add_argument("--kv-sources", default="", help="Comma-separated kv_source_layer_ids override")
    ap.add_argument("--index-sources", default="", help="Comma-separated index_source_layer_ids override")
    ap.add_argument("--extra-anchors", default="", help="Comma-separated extra anchor layer indices")
    ap.add_argument("--wildcard-only", action="store_true", help="Skip ExLlamaV3 Model verification")
    ap.add_argument("--out-yaml", required=True)
    args = ap.parse_args()

    model_dir = args.model_dir
    if args.from_hf_config and not model_dir:
        model_dir = _download_config_only(args.from_hf_config, args.config_cache_dir)

    target_arch = args.target_arch
    num_layers = args.num_layers
    first_k = args.first_k_non_moe if args.first_k_non_moe is not None else (0 if target_arch == "deepseek_v41" else 3)
    kv_sources = [int(x) for x in args.kv_sources.split(",") if x.strip()]
    index_sources = [int(x) for x in args.index_sources.split(",") if x.strip()]
    extra_anchors = [int(x) for x in args.extra_anchors.split(",") if x.strip()]

    if model_dir and os.path.isfile(os.path.join(model_dir, "config.json")):
        c_arch, c_nl, c_fk, c_kv, c_idx = _extract_arch_meta_from_config(os.path.join(model_dir, "config.json"))
        target_arch = c_arch
        num_layers = c_nl
        if args.first_k_non_moe is None:
            first_k = c_fk
        if not kv_sources:
            kv_sources = c_kv
        if not index_sources:
            index_sources = c_idx

    recipe = build_wildcard_recipe(
        preset=args.preset,
        target_arch=target_arch,
        num_layers=num_layers,
        first_k_non_moe=first_k,
        kv_sources=kv_sources,
        index_sources=index_sources,
        extra_anchors=extra_anchors,
    )

    if model_dir and not args.wildcard_only:
        check = verify_recipe_with_exllamav3(model_dir, recipe)
        recipe["verification"] = check
        print(f"[ExLlamaV3 Verified] {check}")
    else:
        print(f"[Wildcard Recipe] arch={target_arch} preset={args.preset} anchors={recipe['anchor_layers']}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out_yaml)), exist_ok=True)
    with open(args.out_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(recipe, f, sort_keys=False)
    print(f"[saved] {args.out_yaml}")


if __name__ == "__main__":
    main()
