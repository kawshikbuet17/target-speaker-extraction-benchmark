"""Streaming Silero VAD: 512-sample chunks at 16 kHz (32 ms), state kept between chunks."""
from __future__ import annotations

import time

import numpy as np
import torch
from silero_vad import load_silero_vad

SR = 16000
CHUNK = 512  # 32 ms


def load(device: str, onnx: bool = False):
    m = load_silero_vad(onnx=onnx)
    if not onnx:
        m = m.to(device).eval()
    return m


@torch.no_grad()
def stream_probs(model, x: np.ndarray, device: str, sync: bool):
    """Feed audio chunk by chunk. Returns probs per chunk and compute time per chunk."""
    model.reset_states()
    n = len(x) // CHUNK
    xt = torch.from_numpy(x[: n * CHUNK].astype(np.float32)).to(device)
    probs = np.zeros(n, np.float32)
    times = np.zeros(n)
    for i in range(n):
        t0 = time.perf_counter()
        p = model(xt[i * CHUNK:(i + 1) * CHUNK], SR)
        probs[i] = float(p)  # .item() syncs the device
        if sync and device == "cuda":
            torch.cuda.synchronize()
        times[i] = time.perf_counter() - t0
    return probs, times


def probs_to_segments(probs, threshold=0.5, min_speech_ms=250, min_silence_ms=100, pad_ms=30):
    """Hysteresis like silero's get_speech_timestamps (neg threshold = threshold - 0.15)."""
    neg = max(threshold - 0.15, 0.01)
    step = CHUNK / SR
    segs, start, sil_start = [], None, None
    for i, p in enumerate(probs):
        t = i * step
        if start is None:
            if p >= threshold:
                start, sil_start = t, None
        else:
            if p >= threshold:
                sil_start = None
            elif p < neg:
                if sil_start is None:
                    sil_start = t
                if t - sil_start >= min_silence_ms / 1000:
                    segs.append([start, sil_start])
                    start, sil_start = None, None
    if start is not None:
        segs.append([start, len(probs) * step])
    segs = [s for s in segs if s[1] - s[0] >= min_speech_ms / 1000]
    pad = pad_ms / 1000
    out = []
    for s, e in segs:
        s, e = max(0.0, s - pad), min(len(probs) * step, e + pad)
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([round(s, 3), round(e, 3)])
    return out
