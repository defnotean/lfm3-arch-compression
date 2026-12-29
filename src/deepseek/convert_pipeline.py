"""Resilient Google Colab / Cloud / DGX Spark conversion orchestrator for DeepSeek EXL3.

Features:
  - Auto-locates ExLlamaV3 convert.py and util/convert_ngram.py.
  - Auto-detects all visible CUDA GPUs (-d 0,1,...) and unified-memory GB10 (--no_swap).
  - Stage 1: Engram n-gram pre-quantization with resumable chunk checkpointing (-r).
  - Stage 2: EXL3 conversion with -eb 8 -hb 6 -mb 4 -vb 6 -mae 0.01 -mar 262144 -cr 250
             --out_scales auto -cpi 120 and automatic -r resume across Colab disconnects.
  - Persists pipeline_state.json and supports --dry-run for safe inspection.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

from .preflight import PRESET_SPECS, detect_exllamav3, detect_gpus


def _save_state(path: str, state: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def _has_engram_config(in_dir: str) -> bool:
    cfg_path = os.path.join(in_dir, "config.json")
    if not os.path.isfile(cfg_path):
        return False
    raw = json.load(open(cfg_path, encoding="utf-8"))
    tc = raw.get("text_config", raw)
    return bool(tc.get("engram_layer_ids"))


def build_commands(
    in_dir: str,
    out_dir: str,
    work_dir: str,
    recipe_yaml: str,
    preset: str,
    devices: str,
    ngram_bits: Optional[int] = None,
    no_swap: bool = False,
    cal_rows: int = 250,
    checkpoint_interval: int = 120,
    moe_affinity_eps: float = 0.01,
    moe_affinity_rows: int = 262144,
    convert_py: Optional[str] = None,
    convert_ngram_py: Optional[str] = None,
    python_exe: Optional[str] = None,
    has_engram: Optional[bool] = None,
    force_resume: bool = False,
) -> Dict[str, Any]:
    spec = PRESET_SPECS[preset]
    py = python_exe or sys.executable
    c_py = convert_py or "convert.py"
    ng_py = convert_ngram_py or "util/convert_ngram.py"
    ngb = int(spec["ngram_bits"] if ngram_bits is None else ngram_bits)

    use_engram = _has_engram_config(in_dir) if has_engram is None else bool(has_engram)
    ngram_out = os.path.join(work_dir, f"ngram_embedding_k{ngb}.safetensors")
    exl3_work = os.path.join(work_dir, "exl3_work")

    ngram_cmd: Optional[List[str]] = None
    if use_engram and ngb > 0:
        ngram_cmd = [
            py, "-u", ng_py,
            "-i", in_dir,
            "-o", ngram_out,
            "-ngb", str(ngb),
            "-d", devices,
        ]
        if force_resume or os.path.isfile(ngram_out):
            ngram_cmd.append("-r")

    convert_cmd: List[str] = [
        py, "-u", c_py,
        "-i", in_dir,
        "-o", out_dir,
        "-w", exl3_work,
        "-rcp", recipe_yaml,
        "-eb", str(spec["embed_bits"]),
        "-hb", str(spec["head_bits"]),
        "-mb", str(spec["mtp_bits"]),
        "-vb", str(spec["vision_bits"]),
        "-mae", str(moe_affinity_eps),
        "-mar", str(moe_affinity_rows),
        "-cr", str(cal_rows),
        "-cpi", str(checkpoint_interval),
        "--out_scales", "auto",
        "-d", devices,
    ]
    if ngram_cmd is not None:
        convert_cmd.extend(["-ngf", ngram_out])
    if no_swap:
        convert_cmd.append("--no_swap")
    if force_resume or os.path.isfile(os.path.join(exl3_work, "job_new.json")):
        convert_cmd.append("-r")

    return {
        "preset": preset,
        "use_engram": bool(ngram_cmd is not None),
        "ngram_out": ngram_out if ngram_cmd is not None else None,
        "exl3_work": exl3_work,
        "ngram_cmd": ngram_cmd,
        "convert_cmd": convert_cmd,
    }


def _run_step(cmd: List[str], label: str) -> None:
    print(f"\n=== [{label}] ===\n  " + " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"{label} failed with exit code {proc.returncode}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Resilient DeepSeek EXL3 conversion pipeline")
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--recipe-yaml", required=True)
    ap.add_argument("--preset", choices=sorted(PRESET_SPECS.keys()), default="spark-1x-fit")
    ap.add_argument("--ngram-bits", type=int, default=None)
    ap.add_argument("--devices", default=None, help="Comma-separated GPU IDs (default: auto-detect all)")
    ap.add_argument("--no-swap", action="store_true", help="Force --no_swap (auto-enabled on unified memory GPUs)")
    ap.add_argument("--cal-rows", type=int, default=250)
    ap.add_argument("--checkpoint-interval", type=int, default=120)
    ap.add_argument("--assume-engram", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    gpus = detect_gpus()
    devices = args.devices if args.devices else (",".join(str(g["index"]) for g in gpus) if gpus else "0")
    auto_no_swap = args.no_swap or any(g["likely_unified_memory"] for g in gpus)
    exl = detect_exllamav3()

    plan = build_commands(
        in_dir=args.in_dir,
        out_dir=args.out_dir,
        work_dir=args.work_dir,
        recipe_yaml=args.recipe_yaml,
        preset=args.preset,
        devices=devices,
        ngram_bits=args.ngram_bits,
        no_swap=auto_no_swap,
        cal_rows=args.cal_rows,
        checkpoint_interval=args.checkpoint_interval,
        convert_py=exl.get("convert_py"),
        convert_ngram_py=exl.get("convert_ngram_py"),
        has_engram=True if args.assume_engram else None,
        force_resume=args.resume,
    )

    state_path = os.path.join(args.work_dir, "pipeline_state.json")
    state: Dict[str, Any] = {
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "dry_run" if args.dry_run else "running",
        "plan": plan,
    }
    _save_state(state_path, state)

    if args.dry_run:
        print("=== DRY RUN (no GPU work executed) ===")
        if plan["ngram_cmd"]:
            print("  Stage 1 (Engram):", " ".join(plan["ngram_cmd"]))
        else:
            print("  Stage 1 (Engram): skipped (no Engram tables detected / ngram_bits=0)")
        print("  Stage 2 (EXL3):  ", " ".join(plan["convert_cmd"]))
        print(f"[saved] {state_path}")
        return

    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    if plan["ngram_cmd"]:
        _run_step(plan["ngram_cmd"], "Stage 1: Engram N-gram Quantization")
        state["stage1_engram_done"] = True
        _save_state(state_path, state)

    _run_step(plan["convert_cmd"], "Stage 2: EXL3 Conversion")
    state["stage2_convert_done"] = True
    state["status"] = "completed"
    state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _save_state(state_path, state)
    print(f"\n[DONE] Conversion complete -> {args.out_dir} (state: {state_path})", flush=True)


if __name__ == "__main__":
    main()
