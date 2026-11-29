"""VoxLock (pip voxlock 1.3.1): streaming target-speaker extraction on CPU (ONNX Runtime) with a voice sample."""
from __future__ import annotations

import time

import numpy as np
import voxlock
from voxlock import core

SR = 16000


def load(precision: str = "int8", threads: int = 1):
    core.download(precision)
    return voxlock.VoxLock(precision=precision, threads=threads)


def model_files(precision: str):
    from huggingface_hub import hf_hub_download

    return [hf_hub_download(core.REPO, f"onnx/v2/{n}.onnx", revision=core.REVISION) for n in core.PRECISIONS[precision]]


def stream(vl, x: np.ndarray, sample: np.ndarray, chunk: int = 640):
    """Push `chunk`-sample pieces as they would arrive. Returns aligned output, per-push times, first-output time."""
    t0 = time.perf_counter()
    st = vl.stream(sample)
    outs, times, first = [], [], None
    for i in range(0, len(x), chunk):
        t1 = time.perf_counter()
        y = st.push(x[i:i + chunk])
        times.append(time.perf_counter() - t1)
        if first is None and len(y):
            first = time.perf_counter() - t0
        outs.append(y)
    outs.append(st.flush())
    y = np.concatenate(outs)[: len(x)]
    return np.pad(y, (0, len(x) - len(y))), np.array(times), first
