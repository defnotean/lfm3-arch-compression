import os
import subprocess
import sys
import zipfile

os.makedirs("/content/src", exist_ok=True)
with zipfile.ZipFile("/content/src.zip", "r") as zf:
    zf.extractall("/content/src")
print("[bootstrap] Extracted /content/src:", sorted(os.listdir("/content/src")), flush=True)

env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env.setdefault("HF_HOME", "/content/hf_cache")
subprocess.run([sys.executable, "/content/src/setup_and_verify.py"], check=True, env=env)
