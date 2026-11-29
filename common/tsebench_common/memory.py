"""Peak RAM and GPU memory tracking (works for torch, ONNX Runtime, and others)."""
from __future__ import annotations

import os
import threading
import time

import psutil

from .device import _first_visible_nvml_index


class MemoryMonitor:
    """Samples process RSS (incl. children) and GPU memory in a background thread.

    GPU memory: NVML used memory of the visible device minus the baseline at start,
    plus this process's own NVML usage when the driver reports it. Also reads
    torch.cuda.max_memory_allocated when torch is used.
    Usage:
        mon = MemoryMonitor(device); mon.start(); ...; stats = mon.stop()
    """

    def __init__(self, device: str = "cuda", interval: float = 0.05):
        self.device = device
        self.interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_rss = 0
        self.peak_gpu_used = 0
        self.peak_gpu_proc = 0
        self.gpu_baseline = None
        self._nvml = None
        self._proc = psutil.Process(os.getpid())
        self.clocks: list[int] = []
        self.temps: list[int] = []
        self.thermal: list[bool] = []
        self._clk_t = 0.0

    def _rss(self) -> int:
        """Own RSS + children's unique memory (USS). Children's RSS would double-count pages they share
        with the parent (e.g. NeMo forks ~30 worker processes on model restore). Child USS is refreshed
        at most once per second because reading smaps is slow."""
        total = 0
        try:
            total = self._proc.memory_info().rss
            now = time.time()
            if now - getattr(self, "_child_t", 0.0) >= 1.0:
                self._child_t = now
                cu = 0
                for c in self._proc.children(recursive=True):
                    try:
                        cu += c.memory_full_info().uss
                    except psutil.Error:
                        pass
                self._child_uss = cu
            total += getattr(self, "_child_uss", 0)
        except psutil.Error:
            pass
        return total

    def _init_nvml(self):
        if self.device != "cuda":
            return
        try:
            import pynvml

            pynvml.nvmlInit()
            idx = _first_visible_nvml_index()
            if idx is None:
                return
            self._nvml = (pynvml, pynvml.nvmlDeviceGetHandleByIndex(idx))
        except Exception:
            self._nvml = None

    def _gpu(self) -> tuple[int, int]:
        if self._nvml is None:
            return 0, 0
        pynvml, h = self._nvml
        used = pynvml.nvmlDeviceGetMemoryInfo(h).used
        proc = 0
        try:
            pids = {self._proc.pid} | {c.pid for c in self._proc.children(recursive=True)}
            for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h):
                if p.pid in pids and p.usedGpuMemory:
                    proc += p.usedGpuMemory
        except Exception:
            pass
        return used, proc

    def _run(self):
        while not self._stop.is_set():
            self.sample()
            time.sleep(self.interval)

    def _clock(self):
        """SM clock, temperature and thermal throttling, at most every 0.5 s (a hot GPU slows itself down)."""
        if self._nvml is None or time.time() - self._clk_t < 0.5:
            return
        self._clk_t = time.time()
        pynvml, h = self._nvml
        try:
            self.clocks.append(pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM))
            self.temps.append(pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU))
            r = pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(h)
            self.thermal.append(bool(r & (0x20 | 0x40)))  # sw / hw thermal slowdown
        except Exception:
            pass

    def sample(self):
        self.peak_rss = max(self.peak_rss, self._rss())
        used, proc = self._gpu()
        self.peak_gpu_used = max(self.peak_gpu_used, used)
        self.peak_gpu_proc = max(self.peak_gpu_proc, proc)
        self._clock()

    def start(self) -> "MemoryMonitor":
        self._init_nvml()
        if self._nvml is not None:
            self.gpu_baseline = self._gpu()[0]
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict:
        self._stop.set()
        if self._thread:
            self._thread.join()
        self.sample()
        mb = 1024 * 1024
        out = {
            "peak_ram_mb": round(self.peak_rss / mb, 1),
            "peak_gpu_mb": None,
            "gpu_baseline_mb": None,
            "peak_gpu_torch_allocated_mb": None,
        }
        if self._nvml is not None:
            delta = self.peak_gpu_used - (self.gpu_baseline or 0)
            out["gpu_baseline_mb"] = round((self.gpu_baseline or 0) / mb, 1)
            out["peak_gpu_mb"] = round(max(delta, self.peak_gpu_proc) / mb, 1)
            if self.clocks:
                c = sorted(self.clocks)
                out["gpu_sm_clock_mhz"] = {"min": c[0], "median": c[len(c) // 2], "max": c[-1]}
                out["gpu_temp_max_c"] = max(self.temps) if self.temps else None
                out["gpu_thermal_throttle_frac"] = round(sum(self.thermal) / len(self.thermal), 3) if self.thermal else None
        try:
            import sys

            if "torch" in sys.modules:
                import torch

                if torch.cuda.is_available() and torch.cuda.is_initialized():
                    out["peak_gpu_torch_allocated_mb"] = round(torch.cuda.max_memory_allocated() / mb, 1)
        except Exception:
            pass
        return out
