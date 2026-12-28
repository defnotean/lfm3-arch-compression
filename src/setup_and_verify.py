import subprocess
import sys


def run(cmd):
    print(f"[setup] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main():
    import torch
    print(f"[setup] Python: {sys.version}", flush=True)
    print(f"[setup] Preinstalled PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}", flush=True)
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"[setup] GPU: {p.name} ({p.total_memory / 1024**3:.2f} GB, SM {p.multi_processor_count})", flush=True)

    run([
        "uv", "pip", "install", "--system", "-U",
        "transformers>=5.12.1",
        "accelerate",
        "datasets",
        "safetensors",
        "scipy",
        "pandas",
        "matplotlib",
        "lm-eval[ifeval]",
    ])

    # Ensure transformers stays >= 5.12.1 even if lm-eval had an older constraint
    import importlib.metadata
    tv = importlib.metadata.version("transformers")
    print(f"[setup] transformers version after install: {tv}", flush=True)
    parts = tv.split(".")
    major, minor = int(parts[0]), int(parts[1]) if len(parts) > 1 else 0
    if (major, minor) < (5, 12):
        print("[setup] Re-upgrading transformers>=5.12.1 --no-deps...", flush=True)
        run(["uv", "pip", "install", "--system", "-U", "--no-deps", "transformers>=5.12.1"])

    # Verify in a fresh subprocess so newly installed packages are loaded cleanly
    verify_code = r"""
import torch, transformers, lm_eval
print("VERIFIED imports:", "torch", torch.__version__, "transformers", transformers.__version__, "lm_eval", getattr(lm_eval, "__version__", "ok"), flush=True)
from transformers import AutoModelForCausalLM, AutoTokenizer
mid = "LiquidAI/LFM3-1.7B"
tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=True)
m = AutoModelForCausalLM.from_pretrained(mid, trust_remote_code=True, dtype=torch.bfloat16, device_map="cuda", use_kernels=False)
m.eval()
seen, total = set(), 0
for p in m.parameters():
    if p.data_ptr() not in seen:
        seen.add(p.data_ptr())
        total += p.numel()
print("VERIFIED model total unique params:", total, flush=True)
print("VERIFIED layer_types:", m.config.layer_types, flush=True)
inp = torch.tensor([[1, 2, 3, 4]], device="cuda")
with torch.no_grad():
    out = m(input_ids=inp, use_cache=False)
print("VERIFIED forward logits shape:", tuple(out.logits.shape), "finite:", bool(torch.isfinite(out.logits).all().item()), flush=True)
print("VERIFIED sample modules:", type(m.model.layers[0].conv).__name__, type(m.model.layers[2].self_attn).__name__, type(m.model.layers[0].feed_forward).__name__, flush=True)
assert total == 1_728_801_536, f"Unexpected param count: {total}"
print("ALL CHECKS PASSED!", flush=True)
"""
    run([sys.executable, "-c", verify_code])


if __name__ == "__main__":
    main()
