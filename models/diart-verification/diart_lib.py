"""diart streaming diarization (segmentation-3.0 + WeSpeaker ResNet34-LM) with enrollment prefeed.

Audio = enrollment + 0.3 s silence + mixture, fed in 0.5 s steps over 5 s windows (left-padded so the first
output comes after one step). The diart speaker label with the most speech inside the enrollment span is the
target; its activity over the mixture is the gate. Needs HF_TOKEN in the environment for the first download
(segmentation-3.0 is gated); without it the cached models are loaded offline.
"""
from __future__ import annotations

import os
import time

import numpy as np
from pyannote.core import Annotation, SlidingWindow, SlidingWindowFeature

import diart
import diart.models as dm

SR = 16000


class Gate:
    def __init__(self, device: str, duration: float = 5.0, step: float = 0.5, latency: float = 0.5):
        import torch

        tok = os.environ.get("HF_TOKEN") or None
        if tok is None:  # no token: use the cached models only (a gated repo answers 401 to an anonymous check)
            os.environ["HF_HUB_OFFLINE"] = "1"
        seg = dm.SegmentationModel.from_pyannote("pyannote/segmentation-3.0", use_hf_token=tok)
        emb = dm.EmbeddingModel.from_pyannote("pyannote/wespeaker-voxceleb-resnet34-LM", use_hf_token=tok)
        self.cfg = diart.SpeakerDiarizationConfig(segmentation=seg, embedding=emb, duration=duration, step=step,
                                                  latency=latency, device=torch.device("cuda:0" if device == "cuda" else "cpu"))
        self.pipe = diart.SpeakerDiarization(self.cfg)
        self.duration, self.step, self.latency = duration, step, latency

    def params(self) -> int:
        """Count after the models are loaded (diart loads them lazily on first use)."""
        n = 0
        for lazy in (self.cfg.segmentation, self.cfg.embedding):
            lazy.load()
            mdl = lazy.model
            mdl = getattr(mdl, "model", mdl)  # pyannote wrapper inside
            n += sum(p.numel() for p in mdl.parameters())
        return n

    def stream(self, audio: np.ndarray):
        """Returns the global Annotation and per-step compute times."""
        self.pipe.reset()
        W, S = int(self.duration * SR), int(self.step * SR)
        pad = W - S
        x = np.concatenate([np.zeros(pad, np.float32), audio.astype(np.float32)])
        n_steps = int(np.ceil((len(x) - W) / S)) + 1
        x = np.pad(x, (0, max(0, (n_steps - 1) * S + W - len(x))))
        ann, times = Annotation(), []
        for i in range(n_steps):
            st = i * S
            chunk = x[st:st + W][:, None]
            sw = SlidingWindow(start=(st - pad) / SR, duration=1 / SR, step=1 / SR)
            t0 = time.perf_counter()
            out = self.pipe([SlidingWindowFeature(chunk, sw)])
            times.append(time.perf_counter() - t0)
            a, _ = out[0]
            ann.update(a)
        return ann, np.array(times)

    def run(self, x: np.ndarray, enroll: np.ndarray):
        gap = np.zeros(int(0.3 * SR), np.float32)
        t_enr, off = len(enroll) / SR, (len(enroll) + len(gap)) / SR
        ann, times = self.stream(np.concatenate([enroll, gap, x]))
        talk = {}
        for seg, _, lab in ann.itertracks(yield_label=True):
            ov = max(0.0, min(seg.end, t_enr) - max(seg.start, 0.0))
            talk[lab] = talk.get(lab, 0.0) + ov
        if not talk or max(talk.values()) == 0:
            return [], None, times, sorted(set(ann.labels()))
        tgt = max(talk, key=talk.get)
        segs = []
        for seg in ann.label_timeline(tgt).support():
            s, e = max(0.0, seg.start - off), seg.end - off
            if e > s:
                segs.append([round(s, 3), round(e, 3)])
        return segs, tgt, times, sorted(set(ann.labels()))
