"""Shared helpers for demo adapters.

Result fields an adapter may return (all optional; times are seconds from the start of the mixture):
  audio      float32 16 kHz: processed output. From push(): the new span starting at "t0".
  t0         start time of the "audio"/"frames" in this reply.
  frames     {"dt": frame step s, "t0": s, "target": [p...], "chans": [[p per channel]...]} speaker activity.
  segments   [[s, e]] final target activity.        speakers  [[s, e, label]] full diarization.
  target     the chosen speaker label/channel.      sims      {label: cosine to the enrollment}
  transcript target transcript (TS-ASR models).     words     [[word, speaker, s, e]]
  sim        {"dt": s, "t0": s, "v": [cosine...]} similarity-to-enrollment curve (embedding models).
  sources    list of float32 arrays (separation models), picked index in "picked".
  notes      list of short strings shown in the UI.
"""
from __future__ import annotations

import numpy as np

SR = 16000


class Base:
    info: dict = {}

    def __init__(self, device: str):
        self.device = device
        self.enroll_x = None

    def enroll(self, x: np.ndarray):
        self.enroll_x = np.asarray(x, np.float32)
        return {"enroll_s": round(len(self.enroll_x) / SR, 2)}

    # streaming adapters override start/push/finish; offline ones override offline
    def start(self):
        self._buf = []
        return {}

    def push(self, x: np.ndarray):
        self._buf.append(np.asarray(x, np.float32))
        return {}

    def finish(self):
        x = np.concatenate(self._buf) if self._buf else np.zeros(0, np.float32)
        return self.offline(x)

    def offline(self, x: np.ndarray):
        raise NotImplementedError


def segments_from(act: np.ndarray, dt: float, t0: float = 0.0):
    segs, st = [], None
    for i, a in enumerate(act):
        if a and st is None:
            st = i
        if not a and st is not None:
            segs.append([round(t0 + st * dt, 3), round(t0 + i * dt, 3)])
            st = None
    if st is not None:
        segs.append([round(t0 + st * dt, 3), round(t0 + len(act) * dt, 3)])
    return segs


def mask_audio(x: np.ndarray, segs, sr: int = SR):
    m = np.zeros(len(x), np.float32)
    for s, e in segs:
        m[int(s * sr):int(e * sr)] = 1.0
    return x * m


def stream_offline(adapter, x: np.ndarray, chunk_s: float = 0.4):
    """Run a streaming adapter over a whole array and merge the replies."""
    adapter.start()
    n = int(chunk_s * SR)
    outs, frames = [], {"target": [], "chans": []}
    dt = None
    for i in range(0, len(x), n):
        r = adapter.push(x[i:i + n]) or {}
        if r.get("audio") is not None:
            outs.append(r["audio"])
        if r.get("frames"):
            dt = r["frames"]["dt"]
            frames["target"] += list(r["frames"]["target"])
            frames["chans"] += list(r["frames"].get("chans", []))
    fin = adapter.finish() or {}
    if fin.get("audio") is not None:
        outs.append(fin["audio"])
    if fin.get("frames"):
        dt = fin["frames"]["dt"]
        frames["target"] += list(fin["frames"]["target"])
        frames["chans"] += list(fin["frames"].get("chans", []))
    res = {k: v for k, v in fin.items() if k not in ("audio", "frames", "t0")}
    if outs:
        y = np.concatenate(outs)[: len(x)]
        res["audio"] = np.pad(y, (0, len(x) - len(y)))
    if dt:
        res["frames"] = {"dt": dt, "t0": 0.0, **frames}
    return res
