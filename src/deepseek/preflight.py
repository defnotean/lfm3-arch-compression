"""Hardware, Colab, disk, ExLlamaV3 support, and DGX Spark feasibility preflight checker."""
from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import shutil
import sys
from typing import Any, Dict, List

PRESET_SPECS: Dict[str, Dict[str, Any]] = {
    "spark-1x-fit": {
        "description": "1x DGX Spark (128 GB) target: uniform 1.5 bpw MoE + 2.0 bpw anchors + -ngb 2 Engram + cold-expert NVMe tiering",
        "moe_base_bpw": 1.5,
        "moe_anchor_bpw": 2.0,
        "attn_bpw": 4,
        "shared_expert_bpw": 4,
        "embed_bits": 8,
        "head_bits": 6,
        "mtp_bits": 4,
        "vision_bits": 6,
        "ngram_bits": 2,
        "raw_download_gb": 510.3,
        "est_output_gb": 135.0,
        "est_ngram_gb": 26.0,
        "est_work_gb": 80.0,
        "engram_hot_cache_gb": 5.0,
        "spine_vision_gb": 25.0,
        "raw_experts_gb": 288.0,
        "target_spark_ram_gb": 115.0,
    },
    "spark-2x-99pct": {
        "description": "2x DGX Spark (256 GB) / 4x H100 target: zero pruning, uniform 2.0 bpw MoE + 2.5 bpw anchors + -ngb 3 Engram",
        "moe_base_bpw": 2.0,
        "moe_anchor_bpw": 2.5,
        "attn_bpw": 4,
        "shared_expert_bpw": 4,
        "embed_bits": 8,
        "head_bits": 6,
        "mtp_bits": 4,
        "vision_bits": 6,
        "ngram_bits": 3,
        "raw_download_gb": 510.3,
        "est_output_gb": 173.0,
        "est_ngram_gb": 38.0,
        "est_work_gb": 85.0,
        "engram_hot_cache_gb": 5.0,
        "spine_vision_gb": 25.0,
        "raw_experts_gb": 288.0,
        "target_spark_ram_gb": 230.0,
    },
    "lossless-anchor": {
        "description": "Near-lossless anchor (matches 101.41% LFM2.5 EXL3-3.53G): uniform 3.0 bpw MoE + 3.5 bpw anchors + -ngb 4 Engram",
        "moe_base_bpw": 3.0,
        "moe_anchor_bpw": 3.5,
        "attn_bpw": 5,
        "shared_expert_bpw": 5,
        "embed_bits": 8,
        "head_bits": 6,
        "mtp_bits": 4,
        "vision_bits": 6,
        "ngram_bits": 4,
        "raw_download_gb": 510.3,
        "est_output_gb": 265.0,
        "est_ngram_gb": 50.0,
        "est_work_gb": 95.0,
        "engram_hot_cache_gb": 5.0,
        "spine_vision_gb": 25.0,
        "raw_experts_gb": 288.0,
        "target_spark_ram_gb": 345.0,
    },
    "v2-lite-smoke": {
        "description": "Fast smoke test on DeepSeek-V2-Lite (~15.7B MoE, single Colab L4/A100 or local GPU)",
        "moe_base_bpw": 2.0,
        "moe_anchor_bpw": 2.5,
        "attn_bpw": 4,
        "shared_expert_bpw": 4,
        "embed_bits": 8,
        "head_bits": 6,
        "mtp_bits": 4,
        "vision_bits": 6,
        "ngram_bits": 0,
        "raw_download_gb": 31.5,
        "est_output_gb": 5.5,
        "est_ngram_gb": 0.0,
        "est_work_gb": 10.0,
        "engram_hot_cache_gb": 0.0,
        "spine_vision_gb": 1.2,
        "raw_experts_gb": 26.0,
        "target_spark_ram_gb": 115.0,
    },
}


def detect_host_ram_gb() -> float:
    try:
        import psutil
        return round(psutil.virtual_memory().total / (1024**3), 2)
    except Exception:
        pass
    if os.path.exists("/proc/meminfo"):
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024**2), 2)
    if platform.system() == "Windows":
        try:
            import ctypes

            class _MEMSTAT(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMSTAT()
            stat.dwLength = ctypes.sizeof(_MEMSTAT)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return round(stat.ullTotalPhys / (1024**3), 2)
        except Exception:
            pass
    return 0.0


def detect_free_disk_gb(path: str) -> float:
    probe = os.path.abspath(path)
    while not os.path.exists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    try:
        usage = shutil.disk_usage(probe)
        return round(usage.free / (1024**3), 2)
    except Exception:
        return 0.0


def detect_gpus() -> List[Dict[str, Any]]:
    gpus: List[Dict[str, Any]] = []
    try:
        import torch
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                prop = torch.cuda.get_device_properties(i)
                name = str(prop.name)
                is_unified = any(k in name.upper() for k in ("GB10", "SPARK", "GRACE", "ORIN"))
                gpus.append({
                    "index": i,
                    "name": name,
                    "vram_gb": round(prop.total_memory / (1024**3), 2),
                    "cc": f"{prop.major}.{prop.minor}",
                    "likely_unified_memory": bool(is_unified),
                })
    except Exception:
        pass
    return gpus


def detect_exllamav3() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "installed": False,
        "version": None,
        "has_deepseek_v41": False,
        "has_deepseek_v3": False,
        "convert_py": None,
        "convert_ngram_py": None,
    }
    try:
        exl = importlib.import_module("exllamav3")
        info["installed"] = True
        info["version"] = getattr(exl, "__version__", "unknown")
        pkg_dir = os.path.dirname(os.path.abspath(exl.__file__))
        arch_dir = os.path.join(pkg_dir, "architecture")
        info["has_deepseek_v41"] = os.path.isfile(os.path.join(arch_dir, "deepseek_v41.py"))
        info["has_deepseek_v3"] = os.path.isfile(os.path.join(arch_dir, "deepseek_v3.py"))
        root_dir = os.path.dirname(pkg_dir)
        for cand in (os.path.join(root_dir, "convert.py"), os.path.join(pkg_dir, "conversion", "convert_model.py")):
            if os.path.isfile(cand):
                info["convert_py"] = cand
                break
        ngram_cand = os.path.join(root_dir, "util", "convert_ngram.py")
        if os.path.isfile(ngram_cand):
            info["convert_ngram_py"] = ngram_cand
    except Exception:
        pass
    return info


def estimate_spark_footprint(preset: str, sustained_bw_gbps: float = 220.0) -> Dict[str, Any]:
    spec = PRESET_SPECS[preset]
    raw_experts_gb = float(spec["raw_experts_gb"])
    # Reference baseline: 4.0 bpw MXFP4 experts for DS-V4.1-Flash (288 GB) or ~16 bpw BF16 for V2-Lite
    base_bpw = 16.0 if preset == "v2-lite-smoke" else 4.0
    eff_exp_bpw = 0.85 * float(spec["moe_base_bpw"]) + 0.15 * float(spec["moe_anchor_bpw"])
    experts_gb = raw_experts_gb * (eff_exp_bpw / base_bpw)
    total_ram_gb = experts_gb + float(spec["spine_vision_gb"]) + float(spec["engram_hot_cache_gb"])
    # Active decode bytes/tok scales proportionally with effective expert bpw (DS-V4.1 raw ~8.8 GB/tok @ FP4)
    raw_active_gb = 0.9 if preset == "v2-lite-smoke" else 8.8
    active_gb = raw_active_gb * (eff_exp_bpw / base_bpw)
    tok_s_b1 = sustained_bw_gbps / max(active_gb, 1e-6)
    tok_s_dspark_2p5 = tok_s_b1 * 2.5
    return {
        "preset": preset,
        "eff_expert_bpw": round(eff_exp_bpw, 3),
        "experts_gb": round(experts_gb, 2),
        "spine_vision_gb": spec["spine_vision_gb"],
        "engram_hot_cache_gb": spec["engram_hot_cache_gb"],
        "total_hot_ram_gb": round(total_ram_gb, 2),
        "fits_1x_spark_115gb_no_tiering": total_ram_gb <= 115.0,
        "fits_2x_spark_230gb_no_tiering": total_ram_gb <= 230.0,
        "nvme_tiering_gb_needed_for_1x_spark": round(max(0.0, total_ram_gb - 115.0), 2),
        "est_b1_tok_s": round(tok_s_b1, 1),
        "est_dspark_2p5x_tok_s": round(tok_s_dspark_2p5, 1),
    }


def run_preflight(preset: str, work_root: str) -> Dict[str, Any]:
    spec = PRESET_SPECS[preset]
    gpus = detect_gpus()
    ram_gb = detect_host_ram_gb()
    free_gb = detect_free_disk_gb(work_root)
    exl = detect_exllamav3()
    is_colab = ("google.colab" in sys.modules) or os.path.isdir("/content")
    has_hf_token = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    recommend_no_swap = any(g["likely_unified_memory"] for g in gpus)

    required_disk_gb = round(
        spec["raw_download_gb"] + spec["est_output_gb"] + spec["est_ngram_gb"] + spec["est_work_gb"],
        1,
    )
    disk_ok = free_gb >= required_disk_gb
    warnings: List[str] = []
    if not gpus:
        warnings.append("No CUDA GPU detected (OK for dry-run / recipe planning; GPU required for conversion).")
    if not exl["installed"]:
        warnings.append("exllamav3 is not installed in this Python environment.")
    elif preset != "v2-lite-smoke" and not exl["has_deepseek_v41"]:
        warnings.append("Installed exllamav3 lacks architecture/deepseek_v41.py; upgrade to >= 1.7.6.")
    if not disk_ok:
        warnings.append(
            f"Free disk at {work_root} is {free_gb:.1f} GB < recommended {required_disk_gb:.1f} GB "
            f"(raw {spec['raw_download_gb']} + out {spec['est_output_gb']} + ngram {spec['est_ngram_gb']} + work {spec['est_work_gb']} GB). "
            "Use --config-only dry-run, mount an external NVMe/GCS bucket, or select preset=v2-lite-smoke."
        )

    return {
        "preset": preset,
        "description": spec["description"],
        "is_colab": bool(is_colab),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "host_ram_gb": ram_gb,
        "work_root": os.path.abspath(work_root),
        "free_disk_gb": free_gb,
        "required_disk_gb": required_disk_gb,
        "disk_ok_for_full_run": bool(disk_ok),
        "recommend_no_swap": bool(recommend_no_swap),
        "has_hf_token": has_hf_token,
        "gpus": gpus,
        "exllamav3": exl,
        "spark_estimate": estimate_spark_footprint(preset),
        "all_presets_spark": {p: estimate_spark_footprint(p) for p in PRESET_SPECS},
        "warnings": warnings,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Preflight check for DeepSeek EXL3 + Pure-KL pipeline")
    ap.add_argument("--preset", choices=sorted(PRESET_SPECS.keys()), default="spark-1x-fit")
    ap.add_argument("--work-root", default=".")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    rep = run_preflight(args.preset, args.work_root)
    print(f"=== DeepSeek EXL3 Preflight ({rep['preset']}) ===")
    print(f"  Colab={rep['is_colab']} | Python={rep['python']} | RAM={rep['host_ram_gb']:.1f} GB | Free Disk={rep['free_disk_gb']:.1f} / {rep['required_disk_gb']:.1f} GB")
    print(f"  GPUs: {rep['gpus'] if rep['gpus'] else 'NONE'} | recommend_no_swap={rep['recommend_no_swap']}")
    print(f"  ExLlamaV3: installed={rep['exllamav3']['installed']} v={rep['exllamav3']['version']} deepseek_v41={rep['exllamav3']['has_deepseek_v41']}")
    print("\n  DGX Spark (220 GB/s sustained) Feasibility:")
    for p, est in rep["all_presets_spark"].items():
        print(
            f"    - {p:16s} | eff_exp={est['eff_expert_bpw']:.2f} bpw | hot_RAM={est['total_hot_ram_gb']:6.1f} GB | "
            f"1xSpark={est['fits_1x_spark_115gb_no_tiering']!s:5s} (tier {est['nvme_tiering_gb_needed_for_1x_spark']:4.1f} GB) | "
            f"2xSpark={est['fits_2x_spark_230gb_no_tiering']!s:5s} | B=1={est['est_b1_tok_s']:4.1f} / DSpark={est['est_dspark_2p5x_tok_s']:5.1f} tok/s"
        )
    if rep["warnings"]:
        print("\n  Warnings:")
        for w in rep["warnings"]:
            print(f"    [!] {w}")

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)
        print(f"\n[saved] {args.json_out}")


if __name__ == "__main__":
    main()
