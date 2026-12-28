import subprocess
print(subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv"], text=True), flush=True)
print(subprocess.check_output(["ps", "aux"], text=True)[:2000], flush=True)
