"""pyannote segmentation-3.0 used through the official VoiceActivityDetection pipeline (gated: needs HF_TOKEN env)."""
from __future__ import annotations

import numpy as np
import torch

REPO = "pyannote/segmentation-3.0"
SR = 16000


def load(device: str):
    from pyannote.audio import Model
    from pyannote.audio.pipelines import VoiceActivityDetection

    m = Model.from_pretrained(REPO)  # token comes from the HF_TOKEN environment variable
    vad = VoiceActivityDetection(segmentation=m)
    vad.instantiate({"min_duration_on": 0.0, "min_duration_off": 0.0})
    vad.to(torch.device("cuda:0" if device == "cuda" else "cpu"))
    return vad, m


def speech_segments(vad, x: np.ndarray):
    out = vad({"waveform": torch.from_numpy(x.astype(np.float32))[None], "sample_rate": SR})
    return [[round(s.start, 3), round(s.end, 3)] for s in out.get_timeline().support()]
