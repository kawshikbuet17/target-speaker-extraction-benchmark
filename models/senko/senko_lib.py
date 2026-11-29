"""Senko diarization + target pick with Senko's own CAM++ speaker centroids."""
from __future__ import annotations

import numpy as np
import senko

SR = 16000


class Pipe:
    def __init__(self, device: str):
        self.d = senko.Diarizer(device=device, warmup=True, quiet=True)

    def centroid(self, x: np.ndarray):
        """Embedding of a single-speaker clip = Senko centroid of its (largest) speaker."""
        r = self.d.diarize_samples(x.astype(np.float32), SR)
        c = r.get("speaker_centroids") or {}
        if not c:
            return None
        segs = r["raw_segments"]
        best = max(c, key=lambda k: sum(s["end"] - s["start"] for s in segs if s["speaker"] == k))
        e = np.asarray(c[best], dtype=np.float32)
        return e / (np.linalg.norm(e) + 1e-9)

    def run(self, x: np.ndarray, enroll: np.ndarray):
        r = self.d.diarize_samples(x.astype(np.float32), SR)
        segs = [(float(s["start"]), float(s["end"]), s["speaker"]) for s in r["raw_segments"]]
        e_ref = self.centroid(enroll)
        sims = {}
        if e_ref is not None:
            for k, v in (r.get("speaker_centroids") or {}).items():
                v = np.asarray(v, dtype=np.float32)
                sims[k] = float(np.dot(e_ref, v / (np.linalg.norm(v) + 1e-9)))
        return segs, sims, r.get("timing_stats", {})


def pick(segs, sims, tau=None):
    if not sims:
        return []
    keep = {max(sims, key=sims.get)} if tau is None else ({k for k, v in sims.items() if v >= tau} or {max(sims, key=sims.get)})
    out = []
    for s, e in sorted((s, e) for s, e, k in segs if k in keep):
        if out and s <= out[-1][1] + 0.05:
            out[-1][1] = round(max(out[-1][1], e), 3)
        else:
            out.append([round(s, 3), round(e, 3)])
    return out
