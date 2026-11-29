"""Device selection and environment info. Never hardcodes GPU ids."""
from __future__ import annotations

import argparse
import os
import platform
import sys
import warnings


def warn_if_no_cvd() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") is None:
        warnings.warn("CUDA_VISIBLE_DEVICES is not set; using whatever GPU the framework picks.")


def cuda_available() -> bool:
    try:
        import torch  # noqa: F401

        return torch.cuda.is_available()
    except Exception:
        pass
    try:
        import onnxruntime as ort

        return "CUDAExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


def add_device_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", choices=["cuda", "cpu"], default=None,
                        help="cuda or cpu (default: cuda if available)")


def resolve_device(arg: str | None) -> str:
    warn_if_no_cvd()
    if arg is None:
        return "cuda" if cuda_available() else "cpu"
    if arg == "cuda" and not cuda_available():
        warnings.warn("--device cuda requested but CUDA is not available")
    return arg


def gpu_name() -> str | None:
    """Name of the first visible GPU (honours CUDA_VISIBLE_DEVICES)."""
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    idx = _first_visible_nvml_index()
    if idx is None:
        return None
    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(idx)
        name = pynvml.nvmlDeviceGetName(h)
        return name.decode() if isinstance(name, bytes) else name
    except Exception:
        return None


def _first_visible_nvml_index() -> int | None:
    """NVML index of the first visible GPU.

    NVML uses PCI bus order. CUDA uses the same order only when
    CUDA_DEVICE_ORDER=PCI_BUS_ID; we warn otherwise.
    """
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is None:
        return 0
    first = cvd.split(",")[0].strip()
    if first == "" or first == "-1":
        return None
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        warnings.warn("Set CUDA_DEVICE_ORDER=PCI_BUS_ID so NVML and CUDA agree on GPU ids.")
    if first.isdigit():
        return int(first)
    try:  # UUID form
        import pynvml

        pynvml.nvmlInit()
        for i in range(pynvml.nvmlDeviceGetCount()):
            u = pynvml.nvmlDeviceGetUUID(pynvml.nvmlDeviceGetHandleByIndex(i))
            u = u.decode() if isinstance(u, bytes) else u
            if u.startswith(first) or first in u:
                return i
    except Exception:
        pass
    return None


def cpu_name() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def lib_versions(names: list[str]) -> dict:
    out = {"python": sys.version.split()[0]}
    try:
        from importlib.metadata import version
    except ImportError:  # pragma: no cover
        return out
    for n in names:
        try:
            out[n] = version(n)
        except Exception:
            pass
    return out


def env_info(device: str, precision: str, cpu_threads: int | None, libs: list[str] | None = None) -> dict:
    return {
        "device": device,
        "gpu_name": gpu_name() if device == "cuda" else None,
        "cpu_name": cpu_name(),
        "precision": precision,
        "cpu_threads": cpu_threads,
        "cuda_visible_devices_set": os.environ.get("CUDA_VISIBLE_DEVICES") is not None,
        "versions": lib_versions(libs or ["torch", "torchaudio", "onnxruntime", "onnxruntime-gpu", "numpy"]),
    }
