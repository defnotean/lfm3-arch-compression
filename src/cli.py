"""Unified CLI entry point for LFM3 post-training architectural compression & DGX Spark planning."""
import argparse
import os
import subprocess
import sys

SRC_DIR = os.path.dirname(os.path.abspath(__file__))

COMMAND_MAP = {
    "probe-spectrum": "01_probe_spectrum_and_basis.py",
    "probe-layers": "02_probe_layers_and_gates.py",
    "probe-channels": "03_probe_channels_and_mlp.py",
    "baseline": "04_baseline_capabilities.py",
    "bench": "05_baseline_speed_concurrency.py",
    "ablate": "07_phase2_ablations.py",
    "heal": "08_phase3_heal_distill.py",
    "verify": "09_phase4_verify_and_stack.py",
    "stats": "paired_stats.py",
    "charts": "make_charts.py",
    "spark-plan": "spark_1t_planner.py",
    "moe-mri": "10_moe_mri_and_collision.py",
    "moe-formula": "11_moe_formula_vs_phonebook.py",
    "moe-ablate": "12_moe_ablations_reap_adatk_caldera.py",
    "moe-1t-compress": "13_moe_1t_equiv_compress_and_heal.py",
    "moe-1t-eval": "14_moe_stage_f2_exl3_and_lmeval.py",
    "moe-beat-exl3": "16_lfm25_beat_exl3_showdown.py",
    "muse-showdown": "15_phase6_muse_showdown.py",
}


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="lfm3-compress",
        description="Post-training architectural compression suite for LiquidAI hybrid LLMs & DGX Spark planning.",
    )
    parser.add_argument("command", choices=sorted(COMMAND_MAP.keys()), help="Subcommand to execute.")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="Arguments forwarded to the subcommand script.")
    ns = parser.parse_args()

    script_path = os.path.join(SRC_DIR, COMMAND_MAP[ns.command])
    extra = list(ns.args)
    if extra and extra[0] == "--":
        extra = extra[1:]
    proc = subprocess.run([sys.executable, script_path] + extra)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
