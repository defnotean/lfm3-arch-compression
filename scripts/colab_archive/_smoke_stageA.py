import os, subprocess, sys, time

def run_stream(cmd):
    print(f"\n=== RUN {' '.join(cmd)} ===", flush=True)
    t0 = time.time()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("HF_HOME", "/content/hf_cache")
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    print(f"=== EXIT {rc} ({time.time() - t0:.1f}s) ===", flush=True)
    if rc != 0:
        raise SystemExit(rc)

# Quick NIAH smoke test (L=1024, 2048, 2 depths, 1 trial)
niah_smoke = r"""
import sys
sys.path.insert(0, '/content/src')
from common import load_model_and_tokenizer
import importlib.util
spec = importlib.util.spec_from_file_location('b04', '/content/src/04_baseline_capabilities.py')
b04 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b04)
m, tok = load_model_and_tokenizer()
res = b04.run_niah_suite(m, tok, lengths=[1024, 2048, 8192], depths=[0.2, 0.8], trials=1)
print('SMOKE NIAH:', res, flush=True)
"""
run_stream([sys.executable, "-c", niah_smoke])

# Quick GSM8K + IFEVAL smoke test (limit=10)
run_stream([
    sys.executable, "/content/src/_lm_eval_launch.py",
    "--model", "hf",
    "--model_args", "pretrained=LiquidAI/LFM3-1.7B,trust_remote_code=True,dtype=bfloat16",
    "--tasks", "gsm8k,ifeval",
    "--limit", "10",
    "--gen_kwargs", "max_gen_toks=512",
    "--apply_chat_template",
    "--fewshot_as_multiturn",
    "--batch_size", "4",
    "--seed", "42",
])
