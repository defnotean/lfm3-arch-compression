"""Clean-room cold-expert NVMe tiering manifest generator for 1x NVIDIA DGX Spark (128 GB)."""
from __future__ import annotations

import argparse
import json
import math
import os
from typing import Any, Dict, List, Optional

from .preflight import PRESET_SPECS


def compute_spark_tiering_budget(
    preset: str = "spark-1x-fit",
    usable_ram_gb: float = 115.0,
    kv_reserve_gb: float = 8.0,
    sustained_bw_gbps: float = 220.0,
) -> Dict[str, Any]:
    """Compute exact hot-RAM vs cold-NVMe expert split to guarantee fit on 1x DGX Spark."""
    spec = PRESET_SPECS[preset]
    fixed_gb = float(spec["spine_vision_gb"]) + float(spec["engram_hot_cache_gb"])
    base_bpw = 16.0 if preset == "v2-lite-smoke" else 4.0
    eff_exp_bpw = 0.85 * float(spec["moe_base_bpw"]) + 0.15 * float(spec["moe_anchor_bpw"])
    total_experts_gb = float(spec["raw_experts_gb"]) * (eff_exp_bpw / base_bpw)

    expert_ram_budget_gb = max(0.0, usable_ram_gb - fixed_gb - kv_reserve_gb)
    hot_fraction = min(1.0, expert_ram_budget_gb / max(total_experts_gb, 1e-9))
    cold_nvme_gb = max(0.0, total_experts_gb - expert_ram_budget_gb)
    hot_experts_gb = total_experts_gb * hot_fraction

    total_hot_ram_gb = fixed_gb + hot_experts_gb + kv_reserve_gb
    raw_active_gb = 0.9 if preset == "v2-lite-smoke" else 8.8
    active_gb = raw_active_gb * (eff_exp_bpw / base_bpw)

    return {
        "preset": preset,
        "usable_ram_gb": round(usable_ram_gb, 2),
        "kv_reserve_gb": round(kv_reserve_gb, 2),
        "fixed_spine_vision_engram_gb": round(fixed_gb, 2),
        "eff_expert_bpw": round(eff_exp_bpw, 3),
        "total_experts_gb": round(total_experts_gb, 2),
        "hot_experts_ram_gb": round(hot_experts_gb, 2),
        "cold_experts_nvme_gb": round(cold_nvme_gb, 2),
        "hot_expert_fraction": round(hot_fraction, 4),
        "cold_expert_fraction": round(1.0 - hot_fraction, 4),
        "total_hot_ram_gb": round(total_hot_ram_gb, 2),
        "fits_within_usable_ram": total_hot_ram_gb <= usable_ram_gb + 1e-6,
        "est_ram_hit_b1_tok_s": round(sustained_bw_gbps / max(active_gb, 1e-6), 1),
        "est_ram_hit_dspark_2p5x_tok_s": round(2.5 * sustained_bw_gbps / max(active_gb, 1e-6), 1),
    }


def build_tiering_manifest(
    preset: str = "spark-1x-fit",
    num_layers: int = 61,
    num_experts: int = 256,
    routing_scores: Optional[Dict[str, List[float]]] = None,
    usable_ram_gb: float = 115.0,
    kv_reserve_gb: float = 8.0,
) -> Dict[str, Any]:
    """Emit deterministic per-layer hot_experts (pinned in RAM) vs cold_nvme_experts lists."""
    budget = compute_spark_tiering_budget(preset=preset, usable_ram_gb=usable_ram_gb, kv_reserve_gb=kv_reserve_gb)
    keep_hot = max(1, min(num_experts, int(math.floor(num_experts * budget["hot_expert_fraction"]))))

    layers_out: Dict[str, Dict[str, Any]] = {}
    for l_idx in range(num_layers):
        key = str(l_idx)
        if routing_scores and key in routing_scores:
            sc = routing_scores[key]
            assert len(sc) == num_experts, f"Layer {l_idx} score len {len(sc)} != {num_experts}"
            ranked = sorted(range(num_experts), key=lambda e: (-float(sc[e]), e))
            score_source = "cleanroom_measured"
        else:
            ranked = list(range(num_experts))
            score_source = "placeholder_uniform_awaiting_calibration"
        hot = sorted(ranked[:keep_hot])
        cold = sorted(ranked[keep_hot:])
        layers_out[key] = {
            "score_source": score_source,
            "num_hot": len(hot),
            "num_cold_nvme": len(cold),
            "hot_experts": hot,
            "cold_nvme_experts": cold,
        }

    return {
        "budget": budget,
        "num_layers": int(num_layers),
        "num_experts_per_layer": int(num_experts),
        "keep_hot_per_layer": int(keep_hot),
        "layers": layers_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 1x DGX Spark cold-expert NVMe tiering manifest")
    ap.add_argument("--preset", choices=sorted(PRESET_SPECS.keys()), default="spark-1x-fit")
    ap.add_argument("--num-layers", type=int, default=61)
    ap.add_argument("--num-experts", type=int, default=256)
    ap.add_argument("--routing-scores-json", default=None)
    ap.add_argument("--usable-ram-gb", type=float, default=115.0)
    ap.add_argument("--kv-reserve-gb", type=float, default=8.0)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    scores = json.load(open(args.routing_scores_json, encoding="utf-8")) if args.routing_scores_json else None
    manifest = build_tiering_manifest(
        preset=args.preset,
        num_layers=args.num_layers,
        num_experts=args.num_experts,
        routing_scores=scores,
        usable_ram_gb=args.usable_ram_gb,
        kv_reserve_gb=args.kv_reserve_gb,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    b = manifest["budget"]
    print(
        f"[saved] {args.out_json} | hot={b['hot_experts_ram_gb']:.1f} GB ({manifest['keep_hot_per_layer']}/{args.num_experts}e) | "
        f"cold_NVMe={b['cold_experts_nvme_gb']:.1f} GB | total_hot_RAM={b['total_hot_ram_gb']:.1f}/{b['usable_ram_gb']:.1f} GB "
        f"(fits={b['fits_within_usable_ram']})"
    )


if __name__ == "__main__":
    main()
