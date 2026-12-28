import os, subprocess, sys
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env.setdefault("HF_HOME", "/content/hf_cache")
p = subprocess.Popen([sys.executable, "/content/src/00_diagnose_decode.py"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
for line in p.stdout:
    print(line, end="", flush=True)
rc = p.wait()
print(f"[exit] {rc}", flush=True)
if rc != 0:
    raise SystemExit(rc)
