import os, subprocess, sys, time, zipfile

def run_stream(cmd):
    print(f"\n================ RUNNING {' '.join(cmd)} ================", flush=True)
    t0 = time.time()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("HF_HOME", "/content/hf_cache")
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    print(f"================ EXIT {rc} ({time.time() - t0:.1f}s) ================\n", flush=True)
    if rc != 0:
        raise SystemExit(rc)

out_dir = "/content/runs/phase1_fixed"
os.makedirs(out_dir, exist_ok=True)
run_stream([
    sys.executable, "/content/src/04_baseline_capabilities.py",
    "--out", f"{out_dir}/04_baseline_capabilities.json",
    "--refs-out", f"{out_dir}/baseline_greedy_refs.json",
    "--lm-eval-dir", f"{out_dir}/lm_eval",
])
run_stream([
    sys.executable, "/content/src/05_baseline_speed_concurrency.py",
    "--out", f"{out_dir}/05_baseline_speed.json",
])

zip_path = "/content/phase1_fixed_results.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for root, _dirs, files in os.walk(out_dir):
        for fn in files:
            full = os.path.join(root, fn)
            zf.write(full, arcname=os.path.relpath(full, out_dir))
print(f"[BUNDLE] {zip_path} ({os.path.getsize(zip_path)/1024/1024:.2f} MB)", flush=True)
print("[STAGE A BASELINE COMPLETE]", flush=True)
