import os
import subprocess
import sys
import time

def run_stream(cmd):
    print(f"\n================ RUNNING {' '.join(cmd)} ================", flush=True)
    t0 = time.time()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("HF_HOME", "/content/hf_cache")
    p = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    print(f"================ EXIT {rc} ({time.time() - t0:.1f}s) ================\n", flush=True)
    if rc != 0:
        raise SystemExit(rc)

run_stream([sys.executable, "/content/src/01_probe_spectrum_and_basis.py", "--batch-size", "4"])
run_stream([sys.executable, "/content/src/02_probe_layers_and_gates.py", "--batch-size", "2"])
run_stream([sys.executable, "/content/src/03_probe_channels_and_mlp.py", "--batch-size", "4"])
print("[ALL PROBES 01-03 COMPLETE]", flush=True)
