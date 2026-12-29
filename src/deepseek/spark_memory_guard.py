"""Cross-platform zero-OOM smooth memory unloader and headroom guard for DGX Spark (128 GB unified RAM)."""
from __future__ import annotations

import ctypes
import gc
import os
import platform
import shutil
from typing import Any, Dict, List, Optional


class InsufficientHeadroomError(RuntimeError):
    """Raised cleanly before loading a shard/layer when free RAM or disk is below safety margin."""


def get_memory_snapshot(disk_path: str = ".") -> Dict[str, float]:
    """Return live RAM, CUDA VRAM, and free disk headroom (GB)."""
    ram_total_gb = 0.0
    ram_avail_gb = 0.0

    if os.path.exists("/proc/meminfo"):
        vals: Dict[str, int] = {}
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2 and parts[0].rstrip(":") in ("MemTotal", "MemAvailable", "MemFree"):
                    vals[parts[0].rstrip(":")] = int(parts[1])
        ram_total_gb = vals.get("MemTotal", 0) / (1024**2)
        ram_avail_gb = vals.get("MemAvailable", vals.get("MemFree", 0)) / (1024**2)
    elif platform.system() == "Windows":
        try:
            class _MEMSTAT(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMSTAT()
            stat.dwLength = ctypes.sizeof(_MEMSTAT)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            ram_total_gb = stat.ullTotalPhys / (1024**3)
            ram_avail_gb = stat.ullAvailPhys / (1024**3)
        except Exception:
            pass

    cuda_free_gb = 0.0
    cuda_alloc_gb = 0.0
    try:
        import torch
        if torch.cuda.is_available():
            free_b, _tot_b = torch.cuda.mem_get_info()
            cuda_free_gb = free_b / (1024**3)
            cuda_alloc_gb = torch.cuda.memory_allocated() / (1024**3)
    except Exception:
        pass

    probe = os.path.abspath(disk_path)
    while not os.path.exists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    try:
        disk_free_gb = shutil.disk_usage(probe).free / (1024**3)
    except Exception:
        disk_free_gb = 0.0

    return {
        "ram_total_gb": round(float(ram_total_gb), 2),
        "ram_available_gb": round(float(ram_avail_gb), 2),
        "cuda_free_gb": round(float(cuda_free_gb), 2),
        "cuda_allocated_gb": round(float(cuda_alloc_gb), 2),
        "disk_free_gb": round(float(disk_free_gb), 2),
    }


def smooth_unload(
    objs: Optional[List[Any]] = None,
    drop_linux_caches: bool = False,
    disk_path: str = ".",
) -> Dict[str, float]:
    """Deterministically release Python, PyTorch CUDA, glibc arena, and optional Linux page caches."""
    if objs is not None:
        while objs:
            item = objs.pop()
            if isinstance(item, (dict, list, set)):
                item.clear()
            del item

    gc.collect()
    gc.collect()

    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass

    if platform.system() == "Linux":
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass
        if drop_linux_caches and hasattr(os, "geteuid") and os.geteuid() == 0:
            try:
                os.sync()
                with open("/proc/sys/vm/compact_memory", "w", encoding="utf-8") as f:
                    f.write("1\n")
                with open("/proc/sys/vm/drop_caches", "w", encoding="utf-8") as f:
                    f.write("3\n")
            except Exception:
                pass

    return get_memory_snapshot(disk_path=disk_path)


def assert_headroom(
    min_free_ram_gb: float = 20.0,
    min_free_disk_gb: float = 25.0,
    disk_path: str = ".",
) -> Dict[str, float]:
    """Check free RAM and disk before loading a shard/layer; fail cleanly before OOM killer fires."""
    snap = get_memory_snapshot(disk_path=disk_path)
    if snap["ram_available_gb"] < min_free_ram_gb:
        raise InsufficientHeadroomError(
            f"Free RAM {snap['ram_available_gb']:.2f} GB < required {min_free_ram_gb:.2f} GB. "
            "Run smooth_unload() or stop background processes before continuing."
        )
    if snap["disk_free_gb"] < min_free_disk_gb:
        raise InsufficientHeadroomError(
            f"Free disk {snap['disk_free_gb']:.2f} GB at {disk_path} < required {min_free_disk_gb:.2f} GB."
        )
    return snap


class MemoryGuard:
    """Context manager enforcing headroom on entry and smooth unloading on exit."""

    def __init__(
        self,
        label: str = "stage",
        min_free_ram_gb: float = 20.0,
        min_free_disk_gb: float = 10.0,
        disk_path: str = ".",
        drop_linux_caches: bool = False,
        skip_headroom_check: bool = False,
    ) -> None:
        self.label = label
        self.min_free_ram_gb = min_free_ram_gb
        self.min_free_disk_gb = min_free_disk_gb
        self.disk_path = disk_path
        self.drop_linux_caches = drop_linux_caches
        self.skip_headroom_check = skip_headroom_check
        self.before: Dict[str, float] = {}
        self.after: Dict[str, float] = {}

    def __enter__(self) -> "MemoryGuard":
        if self.skip_headroom_check:
            self.before = get_memory_snapshot(disk_path=self.disk_path)
        else:
            self.before = assert_headroom(
                min_free_ram_gb=self.min_free_ram_gb,
                min_free_disk_gb=self.min_free_disk_gb,
                disk_path=self.disk_path,
            )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.after = smooth_unload(
            drop_linux_caches=self.drop_linux_caches,
            disk_path=self.disk_path,
        )
