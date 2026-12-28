import os
import subprocess
import sys
import time


def run_stage(script: str, extra_args=None):
    cmd = [sys.executable, os.path.join("/content/src", script)] + (extra_args or [])
    print(f"\n================ RUNNING {script} ================", flush=True)
    t0 = time.time()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("HF_HOME", "/content/hf_cache")
    subprocess.run(cmd, check=True, env=env)
    print(f"================ FINISHED {script} ({time.time() - t0:.1f}s) ================\n", flush=True)


def main():
    stages = sys.argv[1:] if len(sys.argv) > 1 else [
        "01_probe_spectrum_and_basis.py",
        "02_probe_layers_and_gates.py",
        "03_probe_channels_and_mlp.py",
        "04_baseline_capabilities.py",
        "05_baseline_speed_concurrency.py",
        "06_summarize_phase1.py",
    ]
    for s in stages:
        run_stage(s)


if __name__ == "__main__":
    main()
