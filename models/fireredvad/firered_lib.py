"""FireRedVAD helpers: model download, true frame-by-frame streaming, offline detection."""
from __future__ import annotations

import time

import numpy as np
import torch
from huggingface_hub import snapshot_download

from fireredvad import FireRedStreamVad, FireRedStreamVadConfig, FireRedVad, FireRedVadConfig
from fireredvad.core.constants import FRAME_LENGTH_SAMPLE, FRAME_SHIFT_SAMPLE

SR = 16000
REPO = "FireRedTeam/FireRedVAD"


def model_root() -> str:
    return snapshot_download(REPO, token=False)


def load_stream(device: str) -> FireRedStreamVad:
    # thresholds from the official README example for Stream-VAD
    cfg = FireRedStreamVadConfig(use_gpu=device == "cuda", smooth_window_size=5, speech_threshold=0.4,
                                 pad_start_frame=5, min_speech_frame=8, max_speech_frame=2000,
                                 min_silence_frame=20, chunk_max_frame=30000)
    return FireRedStreamVad.from_pretrained(f"{model_root()}/Stream-VAD", cfg)


def load_offline(device: str) -> FireRedVad:
    cfg = FireRedVadConfig(use_gpu=device == "cuda", smooth_window_size=5, speech_threshold=0.4,
                           min_speech_frame=20, max_speech_frame=2000, min_silence_frame=20,
                           merge_silence_frame=0, extend_speech_frame=0, chunk_max_frame=30000)
    return FireRedVad.from_pretrained(f"{model_root()}/VAD", cfg)


def to_int16(x: np.ndarray) -> np.ndarray:
    return np.clip(x * 32768.0, -32768, 32767).astype(np.int16)


def stream(vad: FireRedStreamVad, x: np.ndarray, device: str):
    """Feed one 25 ms window every 10 ms (as audio would arrive). Returns segments and per-hop times."""
    vad.reset()
    xi = to_int16(x)
    n = 1 + (len(xi) - FRAME_LENGTH_SAMPLE) // FRAME_SHIFT_SAMPLE if len(xi) >= FRAME_LENGTH_SAMPLE else 0
    res, times = [], np.zeros(n)
    for i in range(n):
        fr = xi[i * FRAME_SHIFT_SAMPLE: i * FRAME_SHIFT_SAMPLE + FRAME_LENGTH_SAMPLE]
        t0 = time.perf_counter()
        r = vad.detect_frame(fr)
        if device == "cuda":
            torch.cuda.synchronize()
        times[i] = time.perf_counter() - t0
        res.append(r)
    segs = [[round(s, 3), round(e, 3)] for s, e in FireRedStreamVad.results_to_timestamps(res)] if res else []
    vad.reset()
    return segs, times


def offline(vad: FireRedVad, x: np.ndarray):
    result, _probs = vad.detect((to_int16(x), SR))
    return [[round(s, 3), round(e, 3)] for s, e in result["timestamps"]]
