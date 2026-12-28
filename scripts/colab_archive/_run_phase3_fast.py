import os, subprocess, sys, time

env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env.setdefault("HF_HOME", "/content/hf_cache")
t0 = time.time()
p = subprocess.Popen(
    [sys.executable, "/content/src/08_phase3_heal_distill.py", "--skip-shootout", "--champ-steps", "100", "--cons-steps", "80"],
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env,
)
for line in p.stdout:
    print(line, end="", flush=True)
rc = p.wait()
print(f"\n[08 FAST EXIT] {rc} ({time.time() - t0:.1f}s)", flush=True)
if rc != 0:
    raise SystemExit(rc)
