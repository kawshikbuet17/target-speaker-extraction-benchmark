"""Audio I/O: mono float32 load with resampling, and save."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import soxr


def load(path: str | Path, sr: int | None = 16000) -> tuple[np.ndarray, int]:
    """Load audio as mono float32. Resample to `sr` unless sr is None."""
    x, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr is not None and file_sr != sr:
        x = soxr.resample(x, file_sr, sr, quality="HQ").astype(np.float32)
        file_sr = sr
    return x, file_sr


def save(path: str | Path, x: np.ndarray, sr: int) -> None:
    """Save mono float32 audio as 16-bit PCM WAV. Clips to [-1, 1]."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    sf.write(str(path), np.clip(x, -1.0, 1.0), sr, subtype="PCM_16")


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32)
    return soxr.resample(x, sr_in, sr_out, quality="HQ").astype(np.float32)


def duration(path: str | Path) -> float:
    info = sf.info(str(path))
    return info.frames / info.samplerate
