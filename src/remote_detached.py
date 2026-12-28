"""Helper snippets meant to run via `colab exec -s <session> -f ...` for detached VM jobs.

Edit or call `launch_detached(job_name, cmd)` / `check_job(job_name)` from a thin launcher script.
"""
import os
import subprocess


def launch_detached(job_name: str, cmd: str, log_dir: str = "/content/logs") -> int:
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"{job_name}.log")
    pid_path = os.path.join(log_dir, f"{job_name}.pid")
    rc_path = os.path.join(log_dir, f"{job_name}.rc")
    if os.path.exists(rc_path):
        os.remove(rc_path)
    wrapped = (
        f"export PYTHONUNBUFFERED=1 HF_HOME=/content/hf_cache PYTHONPATH=/content/src:$PYTHONPATH; "
        f"{cmd}; RC=$?; echo $RC > {rc_path}; echo \"[EXIT_CODE=$RC]\""
    )
    f = open(log_path, "w", encoding="utf-8", buffering=1)
    proc = subprocess.Popen(
        ["bash", "-lc", wrapped],
        stdin=subprocess.DEVNULL,
        stdout=f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
    )
    with open(pid_path, "w", encoding="utf-8") as pf:
        pf.write(str(proc.pid))
    print(f"LAUNCHED job={job_name} pid={proc.pid} log={log_path}", flush=True)
    return proc.pid


def check_job(job_name: str, tail_lines: int = 35, log_dir: str = "/content/logs") -> None:
    log_path = os.path.join(log_dir, f"{job_name}.log")
    pid_path = os.path.join(log_dir, f"{job_name}.pid")
    rc_path = os.path.join(log_dir, f"{job_name}.rc")
    pid = open(pid_path).read().strip() if os.path.exists(pid_path) else "?"
    alive = False
    if pid.isdigit():
        try:
            os.kill(int(pid), 0)
            alive = True
        except OSError:
            alive = False
    rc = open(rc_path).read().strip() if os.path.exists(rc_path) else None
    print(f"JOB={job_name} PID={pid} ALIVE={alive} RC={rc}", flush=True)
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    )
    print("GPU:", out.stdout.strip(), flush=True)
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        print(f"--- LAST {min(tail_lines, len(lines))}/{len(lines)} LINES OF {log_path} ---", flush=True)
        print("".join(lines[-tail_lines:]), flush=True)
    else:
        print(f"(log not found: {log_path})", flush=True)
