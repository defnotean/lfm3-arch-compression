import os, subprocess
print("=== GPU ===", flush=True)
print(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv"], text=True), flush=True)
print("=== CACHE ===", flush=True)
for p in ["/content/runs/phase3", "/content/models"]:
    if os.path.exists(p):
        print(p, sorted(os.listdir(p)), flush=True)
