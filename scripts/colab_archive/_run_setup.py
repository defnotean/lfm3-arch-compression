import os
import subprocess
import sys
import zipfile

os.makedirs("/content/src", exist_ok=True)
with zipfile.ZipFile("/content/src.zip", "r") as zf:
    zf.extractall("/content/src")

env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env.setdefault("HF_HOME", "/content/hf_cache")
p = subprocess.Popen(
    [sys.executable, "/content/src/setup_and_verify.py"],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
    env=env,
)
for line in p.stdout:
    print(line, end="", flush=True)
rc = p.wait()
print(f"\n[exit_code] {rc}", flush=True)
if rc != 0:
    raise SystemExit(rc)
