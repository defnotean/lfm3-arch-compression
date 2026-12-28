import os
import subprocess
import sys
import zipfile

os.makedirs("/content/src", exist_ok=True)
with zipfile.ZipFile("/content/src.zip", "r") as zf:
    zf.extractall("/content/src")

def run_stream(cmd):
    print(f"\n[run] {' '.join(cmd)}", flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("HF_HOME", "/content/hf_cache")
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    print(f"[exit] {rc}", flush=True)
    return rc

# Check PyPI availability & install recommended transformers==5.23.0
rc = run_stream([
    "uv", "pip", "install", "--system",
    "transformers==5.23.0",
    "accelerate",
    "datasets",
    "safetensors",
    "scipy",
    "pandas",
    "matplotlib",
    "lm-eval[ifeval]",
])
if rc != 0:
    print("[setup] Falling back to transformers>=5.12.1 + lm-eval[ifeval]", flush=True)
    run_stream([
        "uv", "pip", "install", "--system", "-U",
        "transformers>=5.12.1", "accelerate", "datasets", "safetensors",
        "scipy", "pandas", "matplotlib", "lm-eval[ifeval]",
    ])
else:
    # Ensure lm-eval didn't override transformers away from 5.23.0
    import importlib.metadata
    tv = importlib.metadata.version("transformers")
    print(f"[setup] transformers after install: {tv}", flush=True)
    if tv != "5.23.0":
        run_stream(["uv", "pip", "install", "--system", "--no-deps", "transformers==5.23.0"])

rc2 = run_stream([sys.executable, "/content/src/00_diagnose_decode.py"])
if rc2 != 0:
    raise SystemExit(rc2)
