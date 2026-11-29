"""Timing helpers: wall-clock timer with optional CUDA sync, chunk statistics."""
from __future__ import annotations

import statistics
import time
from typing import Callable

import numpy as np


def cuda_sync() -> None:
    """Synchronize torch CUDA if torch is loaded and CUDA is in use."""
    import sys

    if "torch" not in sys.modules:
        return
    import torch

    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.synchronize()


class Timer:
    def __init__(self, sync: Callable[[], None] | None = cuda_sync):
        self.sync = sync
        self.elapsed = 0.0

    def __enter__(self):
        if self.sync:
            self.sync()
        self._t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if self.sync:
            self.sync()
        self.elapsed = time.perf_counter() - self._t
        return False


def chunk_stats_ms(times_s: list[float]) -> dict:
    """Per-chunk compute stats in milliseconds."""
    if not times_s:
        return {"mean": None, "p50": None, "p95": None, "max": None, "n": 0}
    a = np.asarray(times_s) * 1000.0
    return {
        "mean": round(float(a.mean()), 3),
        "p50": round(float(np.percentile(a, 50)), 3),
        "p95": round(float(np.percentile(a, 95)), 3),
        "max": round(float(a.max()), 3),
        "n": int(a.size),
    }


def median(xs: list[float]) -> float:
    return float(statistics.median(xs))
