"""Post-conversion and post-healing integrity verifier + optional ExLlamaV3 throughput bench."""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter
from typing import Any, Dict, Set


def verify_checkpoint_structure(model_dir: str) -> Dict[str, Any]:
    """Audit safetensors byte totals and quantization_config.json uniformity without loading weights."""
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    single_path = os.path.join(model_dir, "model.safetensors")
    if os.path.isfile(idx_path):
        idx = json.load(open(idx_path, encoding="utf-8"))
        shards = sorted(set(idx["weight_map"].values()))
    elif os.path.isfile(single_path):
        shards = ["model.safetensors"]
    else:
        raise FileNotFoundError(f"No safetensors checkpoint found in {model_dir}")

    total_bytes = sum(os.path.getsize(os.path.join(model_dir, s)) for s in shards)
    rep: Dict[str, Any] = {
        "model_dir": model_dir,
        "num_shards": len(shards),
        "total_bytes": int(total_bytes),
        "total_gib": round(total_bytes / (1024**3), 4),
    }

    qcfg_path = os.path.join(model_dir, "quantization_config.json")
    if os.path.isfile(qcfg_path):
        qcfg = json.load(open(qcfg_path, encoding="utf-8"))
        ts = qcfg.get("tensor_storage", {})
        exp_re = re.compile(r"layers\.(\d+)\.(?:ffn|mlp)\.experts\.")
        layer_bpws: Dict[int, Set[float]] = {}
        formats = Counter()
        for k, v in ts.items():
            fmt = v.get("quant_format", "raw")
            formats[fmt] += 1
            mm = exp_re.search(k)
            if mm and fmt == "exl3" and (k + ".trellis") in v.get("stored_tensors", {}):
                tr = v["stored_tensors"][k + ".trellis"]
                shape = tr.get("shape", [])
                if len(shape) == 3:
                    # EXL3 stores K bits per 16 weights in the last trellis dimension
                    bpw = round(float(shape[-1]) / 16.0, 2)
                    layer_bpws.setdefault(int(mm.group(1)), set()).add(bpw)
        non_uniform = {l: sorted(bs) for l, bs in layer_bpws.items() if len(bs) > 1}
        rep["quant_formats"] = dict(formats)
        rep["moe_layers_audited"] = len(layer_bpws)
        rep["non_uniform_moe_layers"] = non_uniform
        rep["all_moe_layers_uniform"] = len(non_uniform) == 0

    heal_state_path = os.path.join(model_dir, "heal_state.json")
    if os.path.isfile(heal_state_path):
        hs = json.load(open(heal_state_path, encoding="utf-8"))
        all_zero = all(
            lr.get("patch_report", {}).get("all_delta_bytes_zero", True)
            for lr in hs.get("layer_reports", {}).values()
        )
        rep["heal_completed_layers"] = len(hs.get("completed_layers", []))
        rep["heal_all_delta_bytes_zero"] = bool(all_zero)

    return rep


def run_optional_exl3_bench(model_dir: str, prompt_toks: int = 128, gen_toks: int = 64) -> Dict[str, Any]:
    """Run a quick native ExLlamaV3 reload + B=1 decode speed sanity check when GPU is available."""
    import torch
    from exllamav3 import Cache, Config, Model, Tokenizer

    cfg = Config.from_directory(model_dir)
    model = Model.from_config(cfg)
    cache = Cache(model, max_num_tokens=prompt_toks + gen_toks + 64)
    model.load(autosplit=True, progressbar=False)
    tok = Tokenizer.from_config(cfg)
    bpw_l, bpw_h, _ = model.get_storage_info()

    ids = torch.randint(10, 1000, (1, prompt_toks), dtype=torch.long)
    t0 = time.perf_counter()
    logits = model.forward(ids, cache=cache, preprocess_only=False)
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t0
    nxt = logits[:, -1:, :].argmax(dim=-1)

    t1 = time.perf_counter()
    for _ in range(gen_toks):
        logits = model.forward(nxt, cache=cache)
        nxt = logits[:, -1:, :].argmax(dim=-1)
    torch.cuda.synchronize()
    gen_s = time.perf_counter() - t1

    _ = tok
    return {
        "bpw_layer": round(float(bpw_l), 4),
        "bpw_head": round(float(bpw_h), 4),
        "prefill_tok_s": round(prompt_toks / max(prefill_s, 1e-6), 1),
        "b1_decode_tok_s": round(gen_toks / max(gen_s, 1e-6), 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify DeepSeek EXL3 checkpoint structure and optional speed")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--run-bench", action="store_true")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    rep = verify_checkpoint_structure(args.model_dir)
    if args.run_bench:
        rep["bench"] = run_optional_exl3_bench(args.model_dir)
    print(json.dumps(rep, indent=2))
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)


if __name__ == "__main__":
    main()
