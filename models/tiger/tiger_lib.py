"""TIGER (speech) helpers: load and chunked 2-speaker separation with permutation alignment."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "repo"))
import look2hear.models  # noqa: E402

SR = 16000
REPO = "JusperLee/TIGER-speech"


def load(device: str):
    return look2hear.models.TIGER.from_pretrained(REPO).to(device).eval()


@torch.no_grad()
def separate(model, x: np.ndarray, device: str, chunk_s: float = 10.0, overlap_s: float = 2.0) -> np.ndarray:
    """Returns (2, T). Splits into chunks; aligns each chunk's stream order to the previous
    chunk by correlation on the overlap, then crossfades."""
    T = len(x)
    C, O = int(chunk_s * SR), int(overlap_s * SR)
    if T <= C:
        y = model(torch.from_numpy(x).float().to(device)[None, None])
        return y[0].cpu().numpy()
    out = np.zeros((2, T), np.float32)
    step = C - O
    starts = list(range(0, max(1, T - O), step))
    prev_tail = None
    fade_in = np.linspace(0, 1, O, dtype=np.float32)
    for k, s in enumerate(starts):
        e = min(T, s + C)
        seg = torch.from_numpy(x[s:e]).float().to(device)[None, None]
        y = model(seg)[0].cpu().numpy()  # (2, L)
        if prev_tail is not None:
            ov = min(O, y.shape[1], prev_tail.shape[1])
            a, b = prev_tail[:, :ov], y[:, :ov]
            keep = np.dot(a[0], b[0]) + np.dot(a[1], b[1])
            swap = np.dot(a[0], b[1]) + np.dot(a[1], b[0])
            if swap > keep:
                y = y[::-1].copy()
            f = fade_in[:ov]
            out[:, s:s + ov] = out[:, s:s + ov] * (1 - f) + y[:, :ov] * f
            out[:, s + ov:e] = y[:, ov:e - s]
        else:
            out[:, s:e] = y
        prev_tail = y[:, -O:] if e - s >= O else y
        if e >= T:
            break
    return out
