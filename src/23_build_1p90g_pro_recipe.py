"""Build a clean-room REAP-guided per-expert EXL3 bitrate recipe for LFM2.5-8B-A1B <= 1.8892 GiB.

Reclaims 164.87 MB from (-eb 8 -hb 6) -> (-eb 4 -hb 5) and reinvests into:
  - self_attn (24 mods): 3 -> 4 bpw (+7.92 MB)
  - dense L00/L01 FFN (6 mods): 2 -> 3 bpw (+11.02 MB)
  - ALL 704 routed experts: floor 1.5 bpw (ZERO 1.0 bpw experts!)
  - Top-K REAP + end-layer experts promoted 1.5 -> 2.0 bpw, capped strictly <= 2,027,500,000 B total.
"""
from __future__ import annotations

import json
import os
import re
import shutil
from collections import Counter

import torch
import yaml
from exllamav3 import Config, Model
from exllamav3.conversion.allocation import create_q_strategy_from_recipe

SRC_MODEL_DIR = r"D:\DevCache\huggingface\hub\models--LiquidAI--LFM2.5-8B-A1B\snapshots\dd83f5cb02aa2938b66bba9a9998d38d0517c1f3"
REF_QCFG = r"D:\lfm3-upstream\models\lfm25-exl3-1p90g-healed\quantization_config.json"
REAP_PATH = r"C:\Users\Eating\.gemini\antigravity\scratch\lfm3-arch-compression\cache\lfm25_generic_reap.pt"
OUT_TMP_YAML = r"D:\lfm3-upstream\tmp\recipe_1p90g_pro.yaml"
OUT_REPO_YAML = r"C:\Users\Eating\.gemini\antigravity\scratch\lfm3-arch-compression\results\phase5_moe\23_recipe_1p90g_pro.yaml"

# Strict byte ceiling below old EXL3-1.90G (2,028,489,949 B = 1.8892 GiB)
OLD_1P90G_BYTES = 2_028_489_949
TARGET_MAX_BYTES = 2_027_500_000


def _trellis_bytes_for_numel(numel: int, bpw: float) -> int:
    """Exact EXL3 trellis payload bytes: numel * bpw / 8 (each 16x16 tile has 256 weights -> 16*bpw int16 words)."""
    return int(round(numel * bpw / 8.0))


def _meta_bytes(ts_entry: dict) -> int:
    """Non-trellis bytes (suh + svh + mul1) for an EXL3 quantized linear."""
    return sum(v["n_bytes"] for k, v in ts_entry["stored_tensors"].items() if not k.endswith(".trellis"))


def main() -> None:
    qcfg = json.load(open(REF_QCFG, encoding="utf-8"))
    ts = qcfg["tensor_storage"]

    reap = torch.load(REAP_PATH, weights_only=False)
    moe_layers = [int(x) for x in reap["moe_layers"]]
    reap_sum = torch.as_tensor(reap["reap_sum"], dtype=torch.float32)  # [22, 32]
    assert reap_sum.shape == (len(moe_layers), 32), f"Unexpected reap_sum shape: {reap_sum.shape}"
    layer_to_idx = {l: i for i, l in enumerate(moe_layers)}

    # Exact fixed bytes with -eb 4 -hb 5
    old_embed_trellis = ts["model.embed_tokens"]["stored_tensors"]["model.embed_tokens.trellis"]["n_bytes"]
    old_embed_meta = ts["model.embed_tokens"]["stored_tensors"]["model.embed_tokens.signs"]["n_bytes"]
    # Ngram embed_tokens trellis for eb=4 is ~half of eb=8 (exact: rows * groups * (1 + 16*4) * 2 bytes)
    # Use exact formula from ExLlamaV3 shape [128000, 1032] where 1032 = 8 * (1 + 16*8)
    v_rows = ts["model.embed_tokens"]["stored_tensors"]["model.embed_tokens.trellis"]["shape"][0]
    n_groups = ts["model.embed_tokens"]["stored_tensors"]["model.embed_tokens.signs"]["shape"][0]
    new_embed_bytes = v_rows * n_groups * (1 + 16 * 4) * 2 + old_embed_meta

    old_head_meta = _meta_bytes(ts["lm_head"])
    head_numel = 128000 * 2048
    new_head_bytes = _trellis_bytes_for_numel(head_numel, 5.0) + old_head_meta

    # Unquantized / norms / gates / biases / conv1d kernels
    non_exl3_bytes = 0
    quant_bits_keys = []
    for k, v in ts.items():
        if k in ("model.embed_tokens", "lm_head"):
            continue
        if v.get("quant_format") == "exl3":
            quant_bits_keys.append(k)
        else:
            non_exl3_bytes += sum(x["n_bytes"] for x in v["stored_tensors"].values())

    # JSON header overhead from old 1.90G safetensors (1,270 KB)
    header_overhead = OLD_1P90G_BYTES - sum(
        sum(x["n_bytes"] for x in v["stored_tensors"].values()) for v in ts.values()
    )
    print(
        f"[Budget] old_embed={old_embed_trellis + old_embed_meta:,} B -> new_eb4={new_embed_bytes:,} B | "
        f"new_hb5={new_head_bytes:,} B | non_exl3={non_exl3_bytes:,} B | hdr_overhead={header_overhead:,} B",
        flush=True,
    )

    # Exact numel per quantizable tensor from ExLlamaV3 model config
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

    # Assign spine & dense bitrates + base 1.5 bpw for all 704 experts
    tensors = {}
    exp_re = re.compile(r"^model\.layers\.(\d+)\.feed_forward\.experts\.(\d+)\.(w1|w2|w3)$")
    experts = {}  # (layer, exp_id) -> [keys]

    for k in sorted(key_numel.keys()):
        mm = exp_re.match(k)
        if mm:
            l_idx, e_id = int(mm.group(1)), int(mm.group(2))
            experts.setdefault((l_idx, e_id), []).append(k)
            tensors[k] = 1.5
        elif ".self_attn." in k:
            tensors[k] = 4
        elif ".conv." in k:
            tensors[k] = 3
        elif k.startswith("model.layers.0.feed_forward.") or k.startswith("model.layers.1.feed_forward."):
            tensors[k] = 3
        else:
            raise ValueError(f"Unexpected budgeted key: {k}")

    assert len(experts) == 704, f"Expected 704 experts, got {len(experts)}"

    def _estimate_total_bytes(tmap: dict) -> int:
        tot = new_embed_bytes + new_head_bytes + non_exl3_bytes + header_overhead
        for k, bpw in tmap.items():
            tot += _trellis_bytes_for_numel(key_numel[k], float(bpw)) + _meta_bytes(ts[k])
        return tot

    base_bytes = _estimate_total_bytes(tensors)
    print(f"[Floor Check] All experts @ 1.5 bpw, attn@4, conv@3, dense@3, eb4, hb5 -> {base_bytes:,} B ({base_bytes/(1024**3):.4f} GiB)", flush=True)
    assert base_bytes < TARGET_MAX_BYTES, f"Base floor already exceeds cap: {base_bytes} >= {TARGET_MAX_BYTES}"

    # Score each (layer, expert) by normalized per-layer REAP * end-layer sensitivity
    scored = []
    for (l_idx, e_id), ks in experts.items():
        ri = layer_to_idx[l_idx]
        row = reap_sum[ri]
        norm_reap = float(row[e_id].item() / max(float(row.mean().item()), 1e-9))
        if l_idx in (2, 3, 22, 23):
            w_layer = 1.25
        elif l_idx in (4, 21):
            w_layer = 1.10
        else:
            w_layer = 1.00
        score = norm_reap * w_layer
        cost_bytes = sum(
            _trellis_bytes_for_numel(key_numel[k], 2.0) - _trellis_bytes_for_numel(key_numel[k], 1.5)
            for k in ks
        )
        scored.append((score, l_idx, e_id, ks, cost_bytes, norm_reap))

    scored.sort(key=lambda x: x[0], reverse=True)
    cur_bytes = base_bytes
    promoted = []
    for score, l_idx, e_id, ks, cost_bytes, norm_reap in scored:
        if cur_bytes + cost_bytes <= TARGET_MAX_BYTES:
            for k in ks:
                tensors[k] = 2
            cur_bytes += cost_bytes
            promoted.append((l_idx, e_id, round(score, 4), round(norm_reap, 4)))

    sum_numel = sum(key_numel.values())
    sum_bits = sum(key_numel[k] * float(tensors[k]) for k in key_numel)
    target_bpw = sum_bits / sum_numel

    # Verify distribution
    dist = Counter()
    layer_prom = Counter(l for l, _, _, _ in promoted)
    for k, b in tensors.items():
        if ".experts." in k:
            dist[f"experts@{b}"] += 1
        elif ".self_attn." in k:
            dist[f"attn@{b}"] += 1
        elif ".conv." in k:
            dist[f"conv@{b}"] += 1
        else:
            dist[f"dense@{b}"] += 1

    print(f"[Promoted] {len(promoted)}/704 experts promoted 1.5 -> 2.0 bpw", flush=True)
    print(f"[Layer Prom] {dict(sorted(layer_prom.items()))}", flush=True)
    print(f"[Distribution] {dict(sorted(dist.items()))}", flush=True)
    print(f"[Final Est] {cur_bytes:,} B ({cur_bytes/(1024**3):.4f} GiB, delta vs old 1.90G = {cur_bytes - OLD_1P90G_BYTES:+,} B) | target_bpw={target_bpw:.4f}", flush=True)

    # Strict validation via official ExLlamaV3 recipe loader
    strategy, achieved_bpw = create_q_strategy_from_recipe(
        model, None, cfg, tensors, head_bpw=5, mtp_bpw=4, half_steps=True
    )
    assert all(v != 1 for k, v in strategy.items() if ".experts." in k), "Found 1.0 bpw expert!"
    assert cur_bytes <= OLD_1P90G_BYTES, f"Exceeded old 1.90G bytes: {cur_bytes} > {OLD_1P90G_BYTES}"
    print(f"[ExLlamaV3 Verified] strategy keys={len(strategy)} achieved_bpw={achieved_bpw:.4f} ZERO 1.0 bpw experts!", flush=True)

    recipe = {
        "name": "lfm25-exl3-1p90g-pro-reap-recipe",
        "target_bpw": round(float(achieved_bpw), 4),
        "achieved_bpw": round(float(achieved_bpw), 4),
        "head_bits": 5,
        "embed_bits": 4,
        "estimated_safetensors_bytes": int(cur_bytes),
        "promoted_experts_2bpw": int(len(promoted)),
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
