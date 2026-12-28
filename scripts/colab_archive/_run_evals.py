import os
import subprocess
import sys
import time
import zipfile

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

# 1. Fast 2-sample smoke check on lm_eval launcher + use_kernels=False patch
run_stream([
    sys.executable, "/content/src/_lm_eval_launch.py",
    "--model", "hf",
    "--model_args", "pretrained=LiquidAI/LFM3-1.7B,trust_remote_code=True,dtype=bfloat16",
    "--tasks", "arc_easy",
    "--limit", "2",
    "--batch_size", "2",
])

# 2. Full Stage 04, 05, 06
run_stream([sys.executable, "/content/src/04_baseline_capabilities.py"])
run_stream([sys.executable, "/content/src/05_baseline_speed_concurrency.py"])
run_stream([sys.executable, "/content/src/06_summarize_phase1.py"])

# 3. Bundle results excluding corpus_cache.pt
zip_path = "/content/phase1_results.zip"
run_dir = "/content/runs/phase1"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for root, _dirs, files in os.walk(run_dir):
        for fn in files:
            if fn == "corpus_cache.pt":
                continue
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, run_dir)
            zf.write(full, arcname=rel)
sz = os.path.getsize(zip_path) / (1024 * 1024)
print(f"[BUNDLE] Created {zip_path} ({sz:.2f} MB)", flush=True)
print("[ALL EVALS 04-06 + BUNDLE COMPLETE]", flush=True)
