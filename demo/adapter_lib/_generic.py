"""Reusable adapter shapes, so each model adapter only says how to call its lib."""
from __future__ import annotations

import os
import tempfile

import numpy as np

from _base import SR, Base, mask_audio, segments_from


def need_enroll(a):
    if a.enroll_x is None:
        raise ValueError("record or upload an enrollment first")
    return a.enroll_x


def pick(segs, sims, tau=None):
    """Keep the best-matching speaker (or every speaker with cosine >= tau); merge its segments."""
    if not sims:
        return [], None
    best = max(sims, key=sims.get)
    keep = {best} if tau is None else ({k for k, v in sims.items() if v >= tau} or {best})
    out = []
    for s, e in sorted((float(s), float(e)) for s, e, k in segs if k in keep):
        if out and s <= out[-1][1] + 0.05:
            out[-1][1] = round(max(out[-1][1], e), 3)
        else:
            out.append([round(s, 3), round(e, 3)])
    return out, str(best)


GATE_OPTIONS = {"tau": {"label": "keep speakers with cosine ≥ (0 = best only)", "type": "number", "min": 0.0,
                        "max": 1.0, "step": 0.05, "default": 0.0}}


class DiarGate(Base):
    """Offline diarizer + enrollment pick. Subclass sets self.run_fn(x, enroll) -> (segs[(s, e, label)], sims)."""

    def __init__(self, device: str, tau: float = 0.0, **kw):
        super().__init__(device)
        self.tau = float(tau) or None

    def offline(self, x):
        from _base import gated_tracks

        if self.enroll_x is None:  # soft mode: no reference, return every speaker with its own track
            segs, _ = self.run_fn(x, x[: 3 * SR])  # the lib wants an enrollment for its pick; the pick is ignored
            spk = [[round(float(s), 3), round(float(t), 3), str(k)] for s, t, k in segs]
            return {"speakers": spk, "tracks": gated_tracks(x, spk), "audio": x}
        e = self.enroll_x
        segs, sims = self.run_fn(x, e)
        keep, best = pick(segs, sims, self.tau)
        return {"segments": keep, "speakers": [[round(float(s), 3), round(float(t), 3), str(k)] for s, t, k in segs],
                "sims": {str(k): round(float(v), 3) for k, v in (sims or {}).items()}, "target": best,
                "audio": mask_audio(x, keep)}


class Extract(Base):
    """Offline extractor. Subclass sets self.fn(x, enroll) -> float32 audio."""

    def offline(self, x):
        y = np.asarray(self.fn(x, need_enroll(self)), np.float32)[: len(x)]
        return {"audio": np.pad(y, (0, len(x) - len(y)))}


class Enhance(Base):
    """Offline enhancer with no enrollment."""

    def offline(self, x):
        y = np.asarray(self.fn(x), np.float32)[: len(x)]
        return {"audio": np.pad(y, (0, len(x) - len(y)))}


class EmbedStream(Base):
    """Live similarity-to-enrollment curve from any speaker-embedding model: windows of `win_s`, every `hop_s`;
    windows with cosine >= threshold count as the user (gate). Subclass sets self.emb(x) -> unit vector."""

    def __init__(self, device: str, win_s: float = 1.5, hop_s: float = 0.5, threshold: float = 0.45, **kw):
        super().__init__(device)
        self.win, self.hop, self.thr = float(win_s), float(hop_s), float(threshold)

    def _unit(self, x):
        e = np.asarray(self.emb(x), np.float32).reshape(-1)
        return e / (np.linalg.norm(e) + 1e-9)

    def enroll(self, x):
        r = super().enroll(x)
        self.ref = self._unit(self.enroll_x)
        return r

    def start(self):
        need_enroll(self)
        self.buf = np.zeros(0, np.float32)
        self.next_t = 0.0
        self.sims = []
        self.sent_audio = 0
        return {}

    def _windows(self, final=False):
        out = []
        while self.next_t * SR + self.win * SR <= len(self.buf) or (final and self.next_t * SR < len(self.buf)):
            a = int(self.next_t * SR)
            seg = self.buf[a:a + int(self.win * SR)]
            if len(seg) < SR // 4:
                break
            rms = float(np.sqrt(np.mean(seg ** 2)))
            v = float(np.dot(self.ref, self._unit(seg))) if rms > 1e-3 else 0.0
            out.append(v)
            self.sims.append(v)
            self.next_t += self.hop
        return out

    def push(self, x):
        self.buf = np.concatenate([self.buf, np.asarray(x, np.float32)])
        t0 = len(self.sims) * self.hop
        new = self._windows()
        if not new:
            return {}
        return self._emit(t0, new)

    def _emit(self, t0, new):
        # a window's score applies to its centre hop
        dt = self.hop
        tc0 = t0 + (self.win - self.hop) / 2
        gate = (np.array(new) >= self.thr).astype(np.float32)
        a0, a1 = int(tc0 * SR), int((tc0 + len(new) * dt) * SR)
        xs = self.buf[a0:a1]
        m = np.repeat(gate, int(dt * SR))[: len(xs)]
        return {"t0": round(tc0, 3), "audio": xs * np.pad(m, (0, len(xs) - len(m))),
                "frames": {"dt": dt, "t0": round(tc0, 3), "target": np.clip(np.array(new), 0, 1).round(3)},
                "sim": {"dt": dt, "t0": round(tc0, 3), "v": np.round(new, 3)}}

    def finish(self):
        t0 = len(self.sims) * self.hop
        new = self._windows(final=True)
        r = self._emit(t0, new) if new else {}
        dt = self.hop
        segs = segments_from(np.array(self.sims) >= self.thr, dt, (self.win - self.hop) / 2)
        return {**r, "segments": segs, "notes": [f"threshold {self.thr}: windows with cosine at or above it count as the user"]}

    def offline(self, x):
        from _base import stream_offline

        return stream_offline(self, x)


EMBED_OPTIONS = {
    "win_s": {"label": "window (s)", "type": "number", "min": 0.5, "max": 4.0, "step": 0.25, "default": 1.5},
    "hop_s": {"label": "hop (s)", "type": "number", "min": 0.1, "max": 2.0, "step": 0.1, "default": 0.5},
    "threshold": {"label": "cosine threshold", "type": "number", "min": 0.0, "max": 1.0, "step": 0.05, "default": 0.45},
}


class VadStream(Base):
    """Live VAD (no enrollment). Subclass implements step(frame) -> prob, with frame size self.hop samples."""
    info = {}

    def __init__(self, device: str, threshold: float = 0.5, **kw):
        super().__init__(device)
        self.thr = float(threshold)

    def start(self):
        self.reset()
        self.pend = np.zeros(0, np.float32)
        self.probs = []
        return {}

    def push(self, x):
        x = np.asarray(x, np.float32)
        self.pend = np.concatenate([self.pend, x])
        new, frames = [], []
        while len(self.pend) >= self.hop:
            fr, self.pend = self.pend[: self.hop], self.pend[self.hop:]
            new.append(float(self.step(fr)))
            frames.append(fr)
        if not new:
            return {}
        dt = self.hop / SR
        t0 = len(self.probs) * dt
        self.probs += new
        gate = np.repeat((np.array(new) >= self.thr).astype(np.float32), self.hop)
        return {"t0": round(t0, 3), "audio": np.concatenate(frames) * gate,
                "frames": {"dt": dt, "t0": round(t0, 3), "target": np.round(new, 3)}}

    def finish(self):
        dt = self.hop / SR
        return {"segments": segments_from(np.array(self.probs) >= self.thr, dt),
                "notes": ["VAD: marks any speech, not a specific speaker (no enrollment)"]}

    def offline(self, x):
        from _base import stream_offline

        r = stream_offline(self, x)
        r["audio"] = mask_audio(x, r.get("segments", []))
        return r


VAD_OPTIONS = {"threshold": {"label": "speech threshold", "type": "number", "min": 0.05, "max": 0.95, "step": 0.05,
                             "default": 0.5}}


def temp_wav(x, td):
    import soundfile as sf

    p = os.path.join(td, "mix.wav")
    sf.write(p, x, SR)
    return p
