"""Apple Silicon (MPS) hardware detection, precision probing, and timing helpers."""

from __future__ import annotations

import platform
import random
import subprocess
import time
from dataclasses import dataclass
from typing import Callable, TypeVar

import numpy as np
import torch

T = TypeVar("T")


@dataclass
class HardwareProfile:
    """Summary of local compute hardware and verified PyTorch precision."""

    chip: str
    os_version: str
    python_version: str
    torch_version: str
    unified_memory_gb: float | None
    device: str
    dtype_name: str
    mps_available: bool
    bf16_verified: bool

    @property
    def torch_device(self) -> torch.device:
        return torch.device(self.device)

    @property
    def torch_dtype(self) -> torch.dtype:
        mapping = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        return mapping[self.dtype_name]


def _sysctl(key: str) -> str | None:
    if platform.system() != "Darwin":
        return None
    try:
        out = subprocess.check_output(["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL)
        return out.strip()
    except Exception:
        return None


def probe_bf16(device: torch.device) -> bool:
    """Verify native bfloat16 forward + backward execution on the target device."""
    try:
        x = torch.randn(4, 32, device=device, dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(32, 32, device=device, dtype=torch.bfloat16, requires_grad=True)
        y = torch.nn.functional.gelu(x @ w).sum()
        y.backward()
        sync_device(device)
        return bool(w.grad is not None and torch.isfinite(w.grad).all().item())
    except Exception:
        return False


def detect_hardware(prefer_bf16: bool = True) -> HardwareProfile:
    """Detect Apple Silicon MPS / CUDA / CPU and probe supported training dtype."""
    chip = _sysctl("machdep.cpu.brand_string") or platform.processor() or platform.machine()
    mem_bytes = _sysctl("hw.memsize")
    unified_memory_gb = round(int(mem_bytes) / (1024**3), 1) if mem_bytes and mem_bytes.isdigit() else None

    mps_available = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    if mps_available:
        device_str = "mps"
    elif torch.cuda.is_available():
        device_str = "cuda"
    else:
        device_str = "cpu"

    device = torch.device(device_str)
    bf16_ok = probe_bf16(device) if prefer_bf16 else False
    dtype_name = "bfloat16" if (prefer_bf16 and bf16_ok) else "float32"

    return HardwareProfile(
        chip=chip,
        os_version=platform.platform(),
        python_version=platform.python_version(),
        torch_version=torch.__version__,
        unified_memory_gb=unified_memory_gb,
        device=device_str,
        dtype_name=dtype_name,
        mps_available=mps_available,
        bf16_verified=bf16_ok,
    )


def sync_device(device: torch.device | str) -> None:
    """Synchronize accelerator queues before taking wall-clock timings."""
    dev_type = device.type if isinstance(device, torch.device) else str(device)
    if dev_type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()
    elif dev_type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def empty_cache(device: torch.device | str) -> None:
    """Release cached accelerator memory between phases."""
    dev_type = device.type if isinstance(device, torch.device) else str(device)
    if dev_type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()
    elif dev_type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_accelerator_memory_mb(device: torch.device | str) -> dict[str, float]:
    """Return current allocated and driver memory in MB on MPS/CUDA."""
    dev_type = device.type if isinstance(device, torch.device) else str(device)
    if dev_type == "mps" and hasattr(torch, "mps"):
        allocated = torch.mps.current_allocated_memory() / (1024**2)
        driver = torch.mps.driver_allocated_memory() / (1024**2)
        return {"allocated_mb": round(allocated, 1), "driver_mb": round(driver, 1)}
    if dev_type == "cuda" and torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / (1024**2)
        reserved = torch.cuda.memory_reserved() / (1024**2)
        return {"allocated_mb": round(allocated, 1), "driver_mb": round(reserved, 1)}
    return {"allocated_mb": 0.0, "driver_mb": 0.0}


def set_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def timed_call(device: torch.device | str, fn: Callable[[], T]) -> tuple[T, float]:
    """Execute `fn` with device synchronization and return `(result, elapsed_ms)`."""
    sync_device(device)
    start = time.perf_counter()
    result = fn()
    sync_device(device)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return result, elapsed_ms
