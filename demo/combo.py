"""Soft separation for any number of speakers: streaming diarization + per-speaker target extraction.

Two model workers (each in its own venv) act as one model for the server:
  diarizer  (e.g. Nemotron 3, "diarize all")  -> per-frame activity of every speaker
  extractor (e.g. REAL-TSE tfmap, causal)     -> one speaker's voice, given that speaker's enrollment
Each speaker's enrollment comes from their own solo moments (only they are active), so no reference is needed.
Every `hop_s` the extractor runs once per speaker who spoke in that hop, on the hop plus `ctx_s` of context, and
the last hop of its output is appended to that speaker's track.
"""
from __future__ import annotations

import base64
import time
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf

from workers import DEMO, ROOT, Worker

SR = 16000

COMBOS = {
    "combo-nemotron-realtse": {
        "name": "Diarize + extract: Nemotron 3 + REAL-TSE (soft separation)",
        "diarizer": "nemotron3-diarization", "extractor": "real-tse-causal",
        "diar_options": {"mode": "diarize all speakers (no enrollment)"},
        "ext_options": {"variant": "tfmap_context_causal_100"},
        "about": "Finds up to 8 speakers live, builds a voiceprint for each from their solo moments, then extracts each "
                 "speaker's voice every hop with REAL-TSE (also splits overlapping speech).",
    },
    "combo-sortformer-realtse": {
        "name": "Diarize + extract: Sortformer v2.1 + REAL-TSE (soft separation)",
        "diarizer": "sortformer-4spk-v2.1", "extractor": "real-tse-causal",
        "diar_options": {"mode": "diarize all speakers (no enrollment)"},
        "ext_options": {"variant": "tfmap_context_causal_100"},
        "about": "Same as the Nemotron combo with Sortformer v2.1 (up to 4 speakers; best on heavy overlap in the benchmark).",
    },
}

OPTIONS = {
    "config": {"label": "diarizer latency mode", "type": "select", "choices": ["ultra_low", "low"], "default": "low"},
    "threshold": {"label": "activity threshold", "type": "number", "min": 0.1, "max": 0.9, "step": 0.05, "default": 0.5},
    "hop_s": {"label": "extract every (s)", "type": "number", "min": 1.0, "max": 6.0, "step": 0.5, "default": 2.0},
    "ctx_s": {"label": "context before the hop (s)", "type": "number", "min": 0.0, "max": 8.0, "step": 0.5, "default": 4.0},
    "enroll_min_s": {"label": "solo speech needed for a voiceprint (s)", "type": "number", "min": 1.0, "max": 8.0, "step": 0.5, "default": 3.0},
    "enroll_max_s": {"label": "voiceprint length (s)", "type": "number", "min": 2.0, "max": 12.0, "step": 0.5, "default": 6.0},
    "gate_margin_s": {"label": "gate each track to its speaker ± (s)  (-1 = no gate)", "type": "number", "min": -1.0, "max": 1.0, "step": 0.1, "default": 0.3},
}


def combo_meta(slug: str) -> dict:
    c = COMBOS[slug]
    return {"name": c["name"], "kind": "stream", "approach": "separate", "device": "cuda", "gpu_mb": 1600,  # measured on the T4: diarizer + REAL-TSE on 6 s windows
            "latency": "hop + diarizer (≈3 s)", "license": "OpenMDW-1.1 / NVIDIA OML + Apache-2.0", "about": c["about"],
            "speakers": "up to 8" if "nemotron" in c["diarizer"] else "up to 4",
            "modes": {"soft": {}}, "options": OPTIONS, "combo": True}


def installed(slug: str) -> bool:
    c = COMBOS[slug]
    return all((ROOT / "models" / m / ".venv" / "bin" / "python").exists() for m in (c["diarizer"], c["extractor"]))


def _b64(a: np.ndarray) -> str:
    return base64.b64encode((np.clip(a, -1, 1) * 32767).astype("<i2").tobytes()).decode()


class ComboWorker:
    """Same request() interface as workers.Worker, so the server can treat the pair as one model."""

    def __init__(self, slug: str, device: str):
        self.slug, self.device = slug, device
        self.c = COMBOS[slug]
        self.diar = self.ext = None

    # ---------------------------------------------------------------- protocol
    def request(self, op: str, pcm=None, **kw):
        try:
            res = getattr(self, "_" + op)(pcm, **kw) if hasattr(self, "_" + op) else {}
            return {"ok": True, "op": op, **res}, None
        except Exception as e:  # mirror the worker protocol
            return {"ok": False, "op": op, "error": f"{type(e).__name__}: {e}"}, None

    def close(self):
        for w in (self.diar, self.ext):
            if w:
                w.close()

    @staticmethod
    def _call(w, op, pcm=None, **kw):
        res, audio = w.request(op, pcm, **kw)
        if not res.get("ok"):
            raise RuntimeError(f"{w.slug}: {res.get('error')}")
        return res, audio

    # ---------------------------------------------------------------- ops
    def _load(self, _pcm, options=None):
        o = {k: v["default"] for k, v in OPTIONS.items()}
        o.update(options or {})
        self.o = o
        self.thr = float(o["threshold"])
        self.diar = Worker(self.c["diarizer"], self.device)
        r, _ = self._call(self.diar, "load", options={**self.c["diar_options"], "config": o["config"], "threshold": self.thr})
        self.ext = Worker(self.c["extractor"], self.device)
        self._call(self.ext, "load", options=self.c["ext_options"])
        di = r.get("info", {})
        self.info = {"name": self.c["name"], "kind": "stream", "approach": "separate", "needs_enroll": False,
                     "chunk_ms": di.get("chunk_ms"), "latency_ms": (di.get("latency_ms") or 0) + 1000 * float(o["hop_s"]),
                     "frame_ms": di.get("frame_ms")}
        return {"info": self.info}

    def _enroll(self, _pcm, **kw):
        return {"note": "soft separation ignores the enrollment"}

    def _clear_enroll(self, _pcm, **kw):
        return {}

    def _start(self, _pcm, **kw):
        self._call(self.diar, "clear_enroll")
        self._call(self.diar, "start")
        self.mix = np.zeros(0, np.float32)
        self.dt = None
        self.probs = np.zeros((0, 0), np.float32)  # frames x channels
        self.solo: dict[int, list[np.ndarray]] = {}
        self.enroll: dict[int, np.ndarray] = {}
        self.tracks: dict[int, np.ndarray] = {}
        self.next_t = 0.0  # start of the next extraction hop (s)
        self.ext_ms = []
        return {}

    def _absorb(self, r):
        fr = r.get("frames")
        if not fr:
            return
        self.dt = fr["dt"]
        ch = np.asarray(fr["chans"], np.float32)
        i0 = int(round(fr["t0"] / self.dt))
        need = i0 + len(ch)
        if self.probs.shape[0] < need or self.probs.shape[1] < ch.shape[1]:
            p = np.zeros((max(need, self.probs.shape[0]), max(ch.shape[1], self.probs.shape[1])), np.float32)
            p[: self.probs.shape[0], : self.probs.shape[1]] = self.probs
            self.probs = p
        self.probs[i0:need, : ch.shape[1]] = ch
        # solo frames -> enrollment audio per speaker
        fs = int(round(self.dt * SR))
        for j, row in enumerate(ch):
            on = np.where(row > self.thr)[0]
            if len(on) != 1:
                continue  # silence or overlap
            if len(row) > 1 and np.sort(row)[-2] >= 0.3:
                continue  # a second speaker is close to the threshold: not clean solo speech
            a0 = (i0 + j) * fs
            seg = self.mix[a0:a0 + fs]
            if len(seg) == fs:
                self.solo.setdefault(int(on[0]), []).append(seg)
        for k, segs in self.solo.items():
            have = len(segs) * fs / SR
            cap = int(float(self.o["enroll_max_s"]) * SR)
            if have >= float(self.o["enroll_min_s"]) and len(self.enroll.get(k, ())) < min(cap, len(segs) * fs):
                self.enroll[k] = np.concatenate(segs)[:cap]  # grows with more solo speech, up to the cap

    def _known_until(self):
        return self.probs.shape[0] * self.dt if self.dt else 0.0

    def _activity(self, k, a, b):
        """Per-sample activity mask of speaker k for samples [a, b), dilated by the gate margin."""
        fs = int(round(self.dt * SR))
        f0, f1 = a // fs, (b + fs - 1) // fs
        if k >= self.probs.shape[1]:
            return np.zeros(b - a, np.float32)
        act = (self.probs[f0:f1, k] > self.thr).astype(np.float32)
        m = float(self.o["gate_margin_s"])
        if m > 0:
            r = int(round(m / self.dt))
            act = np.convolve(act, np.ones(2 * r + 1), mode="same") > 0
        mask = np.repeat(act.astype(np.float32), fs)[(a - f0 * fs):(a - f0 * fs) + (b - a)]
        return np.pad(mask, (0, (b - a) - len(mask)))

    def _hop(self, t0, t1, final=False):
        """Extract every speaker active in [t0, t1); returns per-speaker chunks."""
        a, b = int(t0 * SR), min(int(t1 * SR), len(self.mix))
        if b <= a:
            return []
        c0 = max(0, a - int(float(self.o["ctx_s"]) * SR))
        win = self.mix[c0:b]
        fs = int(round(self.dt * SR))
        f0, f1 = a // fs, (b + fs - 1) // fs
        chunks = []
        for k in range(self.probs.shape[1]):
            if not (self.probs[f0:f1, k] > self.thr).any():
                continue
            mask = self._activity(k, a, b) if float(self.o["gate_margin_s"]) >= 0 else np.ones(b - a, np.float32)
            if k in self.enroll:
                t = time.perf_counter()
                self._call(self.ext, "enroll", self.enroll[k])
                _, y = self._call(self.ext, "offline", win)
                self.ext_ms.append((time.perf_counter() - t) * 1000)
                y = (y if y is not None else np.zeros(len(win), np.float32))[-(b - a):]
                y = np.pad(y, (b - a - len(y), 0))
                ref = self.mix[a:b] * mask
                g = np.sqrt(np.mean(ref ** 2) + 1e-9) / np.sqrt(np.mean((y * mask) ** 2) + 1e-9)  # level-match to the mixture
                y = np.clip(y * min(g, 10.0), -1, 1) * mask
                how = "extracted"
            else:
                y = self.mix[a:b] * mask  # no voiceprint yet: gated mixture as a stand-in
                how = "gated (no voiceprint yet)"
            tr = self.tracks.setdefault(k, np.zeros(0, np.float32))
            if len(tr) < b:
                tr = np.pad(tr, (0, b - len(tr)))
            tr[a:b] = y
            self.tracks[k] = tr
            chunks.append({"spk": k, "t0": round(t0, 3), "how": how, "audio_b64": _b64(y)})
        return chunks

    def _push(self, pcm, **kw):
        x = np.asarray(pcm, np.float32)
        self.mix = np.concatenate([self.mix, x])
        r, _ = self._call(self.diar, "push", x)
        self._absorb(r)
        out = {k: r[k] for k in ("frames", "active", "step_ms", "thr") if k in r}
        hop = float(self.o["hop_s"])
        chunks = []
        while self.dt and self.next_t + hop <= self._known_until():
            chunks += self._hop(self.next_t, self.next_t + hop)
            self.next_t += hop
        if chunks:
            out["spk_chunks"] = chunks
        out["voiceprints"] = {f"spk{k}": round(len(v) / SR, 1) for k, v in self.enroll.items()}
        if self.ext_ms:
            out["ext_ms"] = round(float(np.mean(self.ext_ms[-6:])), 1)
        return out

    def _finish(self, _pcm, **kw):
        r, _ = self._call(self.diar, "finish")
        self._absorb(r)
        chunks = []
        end = len(self.mix) / SR
        hop = float(self.o["hop_s"])
        while self.dt and self.next_t < end:
            chunks += self._hop(self.next_t, min(end, self.next_t + hop), final=True)
            self.next_t += hop
        # write one wav per speaker
        out_dir = DEMO / "sessions" / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        sid = uuid.uuid4().hex[:10]
        tracks = []
        for k in sorted(self.tracks):
            y = np.pad(self.tracks[k], (0, max(0, len(self.mix) - len(self.tracks[k]))))[: len(self.mix)]
            if (np.abs(y) > 1e-4).sum() < 0.3 * SR:
                continue
            name = f"{sid}_spk{k}"
            sf.write(out_dir / f"{name}.wav", y, SR)
            tracks.append({"label": f"spk{k}", "file": name, "speech_s": round(float((np.abs(y) > 1e-4).sum()) / SR, 2),
                           "voiceprint_s": round(len(self.enroll[k]) / SR, 1) if k in self.enroll else 0.0})
        res = {k: r[k] for k in ("frames", "speakers", "stats") if k in r}
        res.update({"tracks": tracks, "spk_chunks": chunks,
                    "notes": [f"voiceprints from solo speech: {', '.join(f'spk{k} {len(v) / SR:.1f} s' for k, v in self.enroll.items()) or 'none'}",
                              f"extractor calls: {len(self.ext_ms)}, mean {np.mean(self.ext_ms):.0f} ms" if self.ext_ms else "no extractor calls"]})
        return res
