"""diarize (PyPI) + target pick: the speaker cluster closest to the enrollment (same WeSpeaker ONNX model)."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from tsebench_common.paths import repo_root

import wespeakerruntime.hub as _hub  # noqa: E402

CACHE = repo_root() / "cache" / "wespeaker"


def _model_path(lang: str) -> str:
    """Same files as wespeakerruntime's Hub, but stored in <repo>/cache/wespeaker instead of ~/.wespeaker."""
    d = CACHE / lang
    d.mkdir(parents=True, exist_ok=True)
    p = d / "model.onnx"
    if not p.exists():
        _hub.download(_hub.Hub.Assets[lang], str(d), str(p))
    return str(p)


_hub.Hub.get_model_by_lang = staticmethod(_model_path)

import wespeakerruntime as wrt  # noqa: E402
from diarize import diarize  # noqa: E402

SR = 16000


class Picker:
    def __init__(self):
        self.spk = wrt.Speaker(lang="en")

    def embed(self, x: np.ndarray) -> np.ndarray:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            path = f.name
        try:
            sf.write(path, x, SR)
            e = np.asarray(self.spk.extract_embedding(path), dtype=np.float32).ravel()
        finally:
            os.unlink(path)
        return e / (np.linalg.norm(e) + 1e-9)


def run(wav_path: str | Path, x: np.ndarray, enroll: np.ndarray, picker: Picker, max_spk_audio_s: float = 20.0):
    """Diarize, then keep the speaker whose audio is closest to the enrollment.
    Returns target segments, all segments with labels, and the cosine per speaker."""
    res = diarize(str(wav_path))
    segs = [(s.start, s.end, s.speaker) for s in res.segments]
    if not segs:
        return [], [], {}
    e_ref = picker.embed(enroll)
    sims = {}
    for spk in sorted({s[2] for s in segs}):
        parts, tot = [], 0
        for s, e, lab in segs:
            if lab == spk and tot < max_spk_audio_s * SR:
                piece = x[int(s * SR):int(e * SR)]
                parts.append(piece)
                tot += len(piece)
        audio = np.concatenate(parts)[: int(max_spk_audio_s * SR)]
        if len(audio) >= SR // 2:
            sims[spk] = float(np.dot(e_ref, picker.embed(audio)))
    if not sims:
        return [], segs, sims
    tgt = max(sims, key=sims.get)
    keep = [[round(s, 3), round(e, 3)] for s, e, lab in segs if lab == tgt]
    return keep, segs, sims
