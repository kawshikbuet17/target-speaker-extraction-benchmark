"""WhisperLiveKit (pip 0.2.28) as a target-speaker ASR: streaming Whisper (faster-whisper, LocalAgreement policy)
+ streaming Sortformer diarization, driven in-process through whisperlivekit.test_harness.

Enrollment prefeed: the enrollment clip, 0.3 s of silence, then the mixture are played in real time.
Target speaker = the diarization label that owns most token time inside the enrollment part; the target transcript
= that speaker's tokens after the enrollment part. Word commit latency = wall time when a token first appears
(stream clock) minus the token's end time in the audio.
"""
from __future__ import annotations

import asyncio
import time

import numpy as np

SR = 16000
GAP_S = 0.3
ENGINE = dict(backend="faster-whisper", backend_policy="localagreement", model_size="large-v3-turbo", lan="en",
              diarization=True, diarization_backend="sortformer", pcm_input=True)

_captured = {}


def _patch_capture():
    """Keep the raw FrontData (lines carry ASRToken lists with timestamps); TestState drops the tokens."""
    from whisperlivekit import test_harness as th

    if getattr(th.TestState, "_tsebench_patched", False):
        return
    orig = th.TestState.from_front_data.__func__

    def from_front_data(cls, front_data, audio_position=0.0):
        _captured["fd"] = front_data
        cb = _captured.get("cb")
        if cb:
            cb(front_data)
        return orig(cls, front_data, audio_position)

    th.TestState.from_front_data = classmethod(from_front_data)
    th.TestState._tsebench_patched = True


def _pcm(x: np.ndarray) -> bytes:
    return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()


def _tokens(fd):
    out = []
    for ln in fd.lines or []:
        spk = getattr(ln, "speaker", None)
        for t in getattr(ln, "tokens", None) or []:
            if t.start is None or not (t.text or "").strip():
                continue
            s = getattr(t, "speaker", None)
            lab = s if s not in (None, -1) else spk
            out.append((float(t.start), float(t.end), t.text.strip(), int(lab) if lab is not None else None))
    return out


async def _run(x: np.ndarray, enroll: np.ndarray, speed: float):
    from whisperlivekit.test_harness import TestHarness

    _patch_capture()
    first_seen: dict = {}
    t0 = [None]

    def cb(fd):
        if t0[0] is None:
            return
        now = time.perf_counter() - t0[0]
        for s, e, w, _ in _tokens(fd):
            first_seen.setdefault((round(s, 2), w), (now, e))

    _captured["cb"] = cb
    async with TestHarness(**ENGINE) as h:
        pcm = _pcm(np.concatenate([enroll, np.zeros(int(GAP_S * SR), np.float32), x]))
        t0[0] = time.perf_counter()
        await h.feed_pcm(pcm, speed=speed)
        t_end = time.perf_counter()
        await h.finish(timeout=600)
        flush_s = time.perf_counter() - t_end
        fd = _captured.get("fd")
        metrics = h.metrics.to_dict() if h.metrics else {}
    _captured["cb"] = None
    lat = [now - e for (now, e) in first_seen.values() if now >= e]
    metrics["flush_after_end_s"] = round(flush_s, 3)
    return _tokens(fd) if fd else [], metrics, lat


def load():
    """Build the TranscriptionEngine once and put it in the harness cache (timed as load time by the caller)."""
    from whisperlivekit import test_harness as th
    from whisperlivekit.core import TranscriptionEngine

    key = tuple(sorted({**ENGINE}.items()))
    if key not in th._engine_cache:
        TranscriptionEngine.reset()
        th._engine_cache[key] = TranscriptionEngine(**ENGINE)
    return th._engine_cache[key]


def run(x: np.ndarray, enroll: np.ndarray, speed: float = 1.0):
    """Returns target transcript, words [[word, speaker, start, end]] in mixture time, target label, metrics, latencies."""
    toks, metrics, lat = asyncio.run(_run(x, enroll, speed))
    off = len(enroll) / SR + GAP_S
    enr_end = len(enroll) / SR
    own: dict = {}
    for s, e, _w, spk in toks:
        ov = max(0.0, min(e, enr_end) - s)
        if ov > 0 and spk is not None:
            own[spk] = own.get(spk, 0.0) + ov
    target = max(own, key=own.get) if own else None
    words = [[w, spk, round(s - off, 3), round(e - off, 3)] for s, e, w, spk in toks if s >= off - 0.05]
    text = " ".join(w for w, spk, _, _ in words if spk == target)
    return text, words, target, metrics, lat
