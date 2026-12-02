"""Chunked blind separation with stream-order alignment between chunks (any number of sources).

Separators return their streams in an arbitrary order per call. For long files we run fixed windows with an
overlap, pick the stream order that best matches the previous window on the overlap (correlation, all
permutations), and crossfade. Same method as models/tiger/tiger_lib.py, generalised to N sources.
"""
from __future__ import annotations

from itertools import permutations
from typing import Callable

import numpy as np


def chunked(sep: Callable[[np.ndarray], np.ndarray], x: np.ndarray, n_src: int, sr: int,
            chunk_s: float = 10.0, overlap_s: float = 2.0) -> np.ndarray:
    """sep(segment) -> (n_src, len(segment)). Returns (n_src, len(x))."""
    T = len(x)
    C, O = int(chunk_s * sr), int(overlap_s * sr)
    if T <= C:
        return _fit(sep(x), T)
    out = np.zeros((n_src, T), np.float32)
    fade_in = np.linspace(0, 1, O, dtype=np.float32)
    prev_tail = None
    for s in range(0, max(1, T - O), C - O):
        e = min(T, s + C)
        y = _fit(sep(x[s:e]), e - s)
        if prev_tail is not None:
            ov = min(O, y.shape[1], prev_tail.shape[1])
            a, b = prev_tail[:, :ov], y[:, :ov]
            best = max(permutations(range(n_src)), key=lambda p: sum(float(a[i] @ b[j]) for i, j in enumerate(p)))
            y = y[list(best)]
            f = fade_in[:ov]
            out[:, s:s + ov] = out[:, s:s + ov] * (1 - f) + y[:, :ov] * f
            out[:, s + ov:e] = y[:, ov:]
        else:
            out[:, s:e] = y
        prev_tail = y[:, -O:] if e - s >= O else y
        if e >= T:
            break
    return out


def _fit(y: np.ndarray, n: int) -> np.ndarray:
    y = np.asarray(y, np.float32)
    if y.shape[1] >= n:
        return y[:, :n]
    return np.pad(y, ((0, 0), (0, n - y.shape[1])))
