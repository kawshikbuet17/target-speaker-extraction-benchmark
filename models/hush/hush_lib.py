"""Hush via the prebuilt Weya NC library (libweya_nc.so + ONNX bundle), frame-by-frame streaming."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "repo" / "deployment" / "examples" / "python"))
from weya_nc import WeyaModel  # noqa: E402

LIB = HERE / "repo" / "deployment" / "lib" / "libweya_nc.so"
MODEL = HERE / "repo" / "deployment" / "models" / "advanced_dfnet16k_model_best_onnx.tar.gz"
SR = 16000
_MODEL = None


def load(atten_lim_db: float = 100.0):
    """Return a new streaming session (the model bundle is loaded once per process)."""
    global _MODEL
    if _MODEL is None:
        _MODEL = WeyaModel(lib_path=LIB, model_path=MODEL)
    return _MODEL.create_session(sample_rate=SR, atten_lim_db=atten_lim_db)


def stream(nc, x: np.ndarray, delay: int = 0):
    """Feed frames as they would arrive. Returns output (delay-compensated, same length) and per-frame times."""
    nc.reset()
    F = nc.frame_length
    n = int(np.ceil((len(x) + delay) / F))
    xp = np.zeros(n * F, np.float32)
    xp[: len(x)] = x
    y = np.zeros(n * F, np.float32)
    times = np.zeros(n)
    for i in range(n):
        t0 = time.perf_counter()
        y[i * F:(i + 1) * F] = nc.process_frame(xp[i * F:(i + 1) * F])
        times[i] = time.perf_counter() - t0
    return y[delay: delay + len(x)], times
