"""Load TEN-VAD with a locally unpacked libc++ (see setup.sh) and stream audio through it."""
from __future__ import annotations

import ctypes
import os
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
for sub in ["usr/lib/x86_64-linux-gnu", "usr/lib/llvm-14/lib"]:
    d = _HERE / ".venv" / "libcxx" / sub
    if d.is_dir():
        for name in ["libunwind.so.1", "libc++abi.so.1", "libc++.so.1"]:
            if (d / name).exists():
                ctypes.CDLL(str(d / name), mode=ctypes.RTLD_GLOBAL)
        break

from ten_vad import TenVad  # noqa: E402

SR = 16000


def stream(vad: TenVad, x: np.ndarray, hop: int):
    """x: float32 [-1, 1] at 16 kHz. Returns per-hop probs, flags, and compute seconds."""
    xi = np.clip(x * 32768.0, -32768, 32767).astype(np.int16)
    n = len(xi) // hop
    probs = np.zeros(n, np.float32)
    flags = np.zeros(n, np.int8)
    times = np.zeros(n)
    for i in range(n):
        fr = np.ascontiguousarray(xi[i * hop:(i + 1) * hop])
        t0 = time.perf_counter()
        p, f = vad.process(fr)
        times[i] = time.perf_counter() - t0
        probs[i], flags[i] = p, f
    return probs, flags, times


def flags_to_segments(flags, hop: int, min_speech_ms=250, min_silence_ms=100, pad_ms=30):
    """Same post-processing rules as used for Silero (min speech / min silence / pad)."""
    step = hop / SR
    segs, start, last_on = [], None, None
    for i, f in enumerate(flags):
        t = i * step
        if f:
            if start is None:
                start = t
            last_on = t + step
        elif start is not None and t - last_on >= min_silence_ms / 1000:
            segs.append([start, last_on])
            start = None
    if start is not None:
        segs.append([start, last_on])
    segs = [s for s in segs if s[1] - s[0] >= min_speech_ms / 1000]
    pad, end, out = pad_ms / 1000, len(flags) * step, []
    for s, e in segs:
        s, e = max(0.0, s - pad), min(end, e + pad)
        if out and s <= out[-1][1]:
            out[-1][1] = round(max(out[-1][1], e), 3)
        else:
            out.append([round(s, 3), round(e, 3)])
    return out
