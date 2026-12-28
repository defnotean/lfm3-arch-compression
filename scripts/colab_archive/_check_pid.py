import subprocess
print(subprocess.check_output(["nvidia-smi"], text=True), flush=True)
print(subprocess.check_output(["ps", "aux"], text=True), flush=True)
