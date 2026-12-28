import glob, importlib.util, json, os, subprocess, sys, time, zipfile

out_dir = "/content/runs/phase1_fixed"
os.makedirs(out_dir, exist_ok=True)

# 1. Parse already-completed lm_eval JSONs + run NIAH (1K..8K, T4-safe) + 100-prompt greedy refs
sys.path.insert(0, "/content/src")
spec = importlib.util.spec_from_file_location("b04", "/content/src/04_baseline_capabilities.py")
b04 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b04)
from common import load_model_and_tokenizer, save_json, set_seed

set_seed(42)
lm_eval_summary = {}
for suite in ("mc_suite", "hellaswag", "mmlu", "gsm8k_ifeval"):
    sub = os.path.join(out_dir, "lm_eval", suite)
    jf = sorted(glob.glob(os.path.join(sub, "**", "results_*.json"), recursive=True))
    res = {}
    if jf:
        with open(jf[-1], "r", encoding="utf-8") as f:
            data = json.load(f)
        res = data.get("results", {})
    lm_eval_summary[suite] = {"returncode": 0 if jf else -1, "results": res}
    print(f"[parsed] {suite}: {len(res)} tasks", flush=True)

model, tok = load_model_and_tokenizer()
print("[finish_stageA] Running NIAH (1K..8K, T4-safe)...", flush=True)
niah = b04.run_niah_suite(model, tok, lengths=[1024, 2048, 4096, 8192], depths=[0.1, 0.3, 0.5, 0.7, 0.9], trials=2)
print("[finish_stageA] Running 100-prompt greedy reference bank...", flush=True)
gmeta = b04.run_greedy_bank(model, tok, f"{out_dir}/baseline_greedy_refs.json")

save_json({
    "model": "LiquidAI/LFM3-1.7B",
    "lm_eval": lm_eval_summary,
    "niah": niah,
    "greedy_bank_meta": gmeta,
}, f"{out_dir}/04_baseline_capabilities.json")

del model
import torch, gc
gc.collect()
torch.cuda.empty_cache()

# 2. Run Stage 05 speed/VRAM/concurrency on T4 in clean subprocess
print("\n[finish_stageA] Running Stage 05 speed & concurrency on T4...", flush=True)
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env.setdefault("HF_HOME", "/content/hf_cache")
p = subprocess.Popen(
    [sys.executable, "/content/src/05_baseline_speed_concurrency.py", "--out", f"{out_dir}/05_baseline_speed.json"],
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env,
)
for line in p.stdout:
    print(line, end="", flush=True)
rc = p.wait()
print(f"[05 exit] {rc}", flush=True)
if rc != 0:
    raise SystemExit(rc)

# 3. Bundle
zip_path = "/content/phase1_fixed_results.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for root, _dirs, files in os.walk(out_dir):
        for fn in files:
            full = os.path.join(root, fn)
            zf.write(full, arcname=os.path.relpath(full, out_dir))
print(f"[BUNDLE] {zip_path} ({os.path.getsize(zip_path)/1024/1024:.2f} MB)", flush=True)
