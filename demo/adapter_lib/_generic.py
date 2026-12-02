"""Reusable adapter shapes, so each model adapter only says how to call its lib."""
from __future__ import annotations

import os
import tempfile

import numpy as np

from _base import SR, Base, mask_audio, save_tracks, segments_from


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
            return {"speakers": spk, "audio": x, **({} if getattr(self, "preview", False) else {"tracks": gated_tracks(x, spk)})}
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


SEP_OPTIONS = {"hop_s": {"label": "separate every (s)", "type": "number", "min": 0.5, "max": 6.0, "step": 0.5, "default": 2.0},
               "ctx_s": {"label": "context before the hop (s)", "type": "number", "min": 1.0, "max": 8.0, "step": 0.5, "default": 4.0}}


def b64_pcm(a: np.ndarray) -> str:
    import base64
    return base64.b64encode((np.clip(a, -1, 1) * 32767).astype("<i2").tobytes()).decode()


class SepStream(Base):
    """Live blind separation with an offline separator.

    Every hop_s: separate the last (ctx_s + hop_s) seconds, scale the streams by least squares so they add up to the
    mixture, match the stream order to what was already emitted (cosine on the context part), and emit the new hop
    of every stream. Results: spk_chunks (audio per stream), frames.chans (per-stream share of the energy, 20 ms).
    """

    def __init__(self, device, sep, n_src, hop_s=2.0, ctx_s=4.0):
        super().__init__(device)
        self.sep, self.n = sep, int(n_src)
        self.hop, self.ctx = int(float(hop_s) * SR), int(float(ctx_s) * SR)

    def start(self):
        self.x = np.zeros(0, np.float32)
        self.out = np.zeros((self.n, 0), np.float32)
        self.ms = []
        self.swaps = 0
        return {}

    def _frames(self, y, mix, a):
        fr = int(0.02 * SR)
        nf = len(mix) // fr
        e_mix = np.mean(mix[: nf * fr].reshape(nf, fr) ** 2, axis=1) + 1e-10
        ch = []
        for k in range(self.n):
            e = np.mean(y[k, : nf * fr].reshape(nf, fr) ** 2, axis=1)
            share = np.clip(e / e_mix, 0, 1) * (10 * np.log10(e + 1e-10) > -55)  # silent stream frames count as 0
            ch.append(share)
        ch = np.stack(ch, 1) if nf else np.zeros((0, self.n))
        return {"dt": 0.02, "t0": round(a / SR, 3), "target": ch.max(axis=1).round(3) if nf else [], "chans": ch.round(3)}

    def _hop(self, a, b):
        import time
        from itertools import permutations

        c0 = max(0, a - self.ctx)
        win = self.x[c0:b]
        t = time.perf_counter()
        y = np.asarray(self.sep(win), np.float32)[:, : len(win)]
        self.ms.append((time.perf_counter() - t) * 1000)
        y = np.pad(y, ((0, 0), (0, len(win) - y.shape[1])))
        g, *_ = np.linalg.lstsq(y.T.astype(np.float64), win.astype(np.float64), rcond=None)  # mix ≈ sum g_k y_k
        y = (y * g[:, None]).astype(np.float32)
        if a > c0:  # keep speaker k = stream k: best match with what was already emitted
            prev, new = self.out[:, c0:a], y[:, : a - c0]
            nrm = lambda v: v / (np.linalg.norm(v) + 1e-9)  # noqa: E731
            sim = np.array([[float(nrm(prev[i]) @ nrm(new[j])) for j in range(self.n)] for i in range(self.n)])
            best = max(permutations(range(self.n)), key=lambda p: sum(sim[i, j] for i, j in enumerate(p)))
            if list(best) != list(range(self.n)):
                self.swaps += 1
            y = y[list(best)]
        y = y[:, a - c0:]
        self.out = np.concatenate([self.out, y], axis=1)
        fr = self._frames(y, win[a - c0:], a)
        chunks = [{"spk": k, "t0": round(a / SR, 3), "how": "separated", "audio_b64": b64_pcm(y[k])} for k in range(self.n)]
        return chunks, fr

    def _emit(self, final=False):
        chunks, frs = [], []
        done = self.out.shape[1]
        while len(self.x) - done >= self.hop or (final and len(self.x) - done > SR // 10):
            c, f = self._hop(done, min(len(self.x), done + self.hop))
            chunks += c
            frs.append(f)
            done = self.out.shape[1]
        if not chunks:
            return {}
        frames = {"dt": 0.02, "t0": frs[0]["t0"], "target": np.concatenate([f["target"] for f in frs]),
                  "chans": np.concatenate([f["chans"] for f in frs])}
        last = frs[-1]["chans"][-25:] if len(frs[-1]["chans"]) else np.zeros((0, self.n))
        active = [k for k in range(self.n) if len(last) and (last[:, k] > 0.5).mean() > 0.2]
        return {"spk_chunks": chunks, "frames": frames, "active": active, "thr": 0.5,
                "step_ms": round(float(self.ms[-1]), 1)}

    def push(self, x):
        self.x = np.concatenate([self.x, np.asarray(x, np.float32)])
        return self._emit()

    def finish(self):
        r = self._emit(final=True)
        tracks = save_tracks([self.out[k] for k in range(self.n)], [f"spk{k}" for k in range(self.n)])
        ms = np.array(self.ms) if self.ms else np.zeros(1)
        return {**r, "tracks": tracks,
                "stats": {"steps": len(self.ms), "step_ms_mean": round(float(ms.mean()), 1),
                          "step_ms_p95": round(float(np.percentile(ms, 95)), 1)},
                "notes": [f"live separation: {self.hop / SR:g} s hops with {self.ctx / SR:g} s context, "
                          f"{len(self.ms)} windows, stream order swapped back {self.swaps}x"]}


def temp_wav(x, td):
    import soundfile as sf

    p = os.path.join(td, "mix.wav")
    sf.write(p, x, SR)
    return p
