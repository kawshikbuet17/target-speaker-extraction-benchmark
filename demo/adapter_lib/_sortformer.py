"""Live (incremental) streaming for Sortformer-family models with enrollment prefeed.

Audio arrives in any chunk size. Mel features are recomputed on the whole buffer (the preprocessor has no
normalisation, so this matches offline features); every time a full chunk plus its right context is available,
one forward_streaming_step runs (same slicing as NeMo's streaming_feat_loader). The enrollment is fed first,
then 0.3 s of silence; the user's channel = the one most active during the enrollment.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from _base import SR, Base, segments_from


def options(family_configs: list, default: str = "low") -> dict:
    return {"config": {"label": "latency mode", "type": "select", "choices": family_configs, "default": default,
                       "help": "chunk + right context (model card settings); offline = 30.4 s buffer"},
            "threshold": {"label": "activity threshold", "type": "number", "min": 0.05, "max": 0.95, "step": 0.05,
                          "default": 0.5},
            "gap_s": {"label": "silence after enrollment (s)", "type": "number", "min": 0.0, "max": 2.0, "step": 0.1,
                      "default": 0.3}}


class SortformerStream(Base):
    REPO = ""
    FAMILY = ""
    CONFIG = "low"
    FMT = "nemo"
    NAME = ""

    def __init__(self, device: str, config: str | None = None, threshold: float = 0.5, gap_s: float = 0.3,
                 mode: str = "target"):
        super().__init__(device)
        self.diarize_all = mode.startswith("diarize")
        import sortformer_lib as S

        self.S = S
        self.config = config or self.CONFIG
        self.thr, self.gap_s = float(threshold), float(gap_s)
        self.sf = S.Sortformer(device, self.REPO, S.CONFIGS[self.FAMILY][self.config], fmt=self.FMT)
        m = self.sf.m
        self.sub = m.encoder.subsampling_factor
        self.out_factor = self.sf.out_factor
        self.frame_s = self.sf.frame_s
        sm = m.sortformer_modules
        self.chunk, self.rc, self.lc = sm.chunk_len, sm.chunk_right_context, sm.chunk_left_context
        chunk_ms, look_ms, alg_ms = self.sf.latency_ms()
        self.info = {"name": f"{self.NAME} [{self.config}{', all speakers' if self.diarize_all else ''}]", "kind": "stream",
                     "approach": "diarize" if self.diarize_all else "gate", "needs_enroll": not self.diarize_all,
                     "chunk_ms": chunk_ms, "latency_ms": alg_ms, "frame_ms": self.frame_s * 1000,
                     "n_spk": self.sf.n_spk, "attention": self.sf.eager_flex}

    def start(self):
        if self.enroll_x is None and not self.diarize_all:
            raise ValueError("record or upload an enrollment first")
        m = self.sf.m
        self.state = m.sortformer_modules.init_streaming_state(batch_size=1, async_streaming=m.async_streaming,
                                                                device=self.sf.dev)
        self.total = torch.zeros((1, 0, self.sf.n_spk), device=self.sf.dev)
        if self.diarize_all:  # no prefeed: diarize the input as it is
            self.pre = np.zeros(0, np.float32)
        else:
            self.pre = np.concatenate([self.enroll_x, np.zeros(int(self.gap_s * SR), np.float32)])
        self.sig = self.pre.copy()
        self.mix = np.zeros(0, np.float32)
        self.off_frames = int(round(len(self.pre) / SR / self.frame_s))
        self.enr_frames = 0 if self.diarize_all else int(round(len(self.enroll_x) / SR / self.frame_s))
        self.stt = 0  # next feature frame to process
        self.sent = 0  # output frames already returned (absolute, including the prefeed)
        self.ch = None
        self.step_ms = []
        out = self._advance(final=False)
        return {"prefeed_s": round(len(self.pre) / SR, 2), **out}

    @torch.no_grad()
    def _advance(self, final: bool):
        if len(self.sig) < int(0.1 * SR):  # nothing to process yet (e.g. "diarize all" has no prefeed)
            return {}
        m, dev = self.sf.m, self.sf.dev
        sig = torch.from_numpy(self.sig)[None].to(dev)
        feat, flen = m.process_signal(audio_signal=sig, audio_signal_length=torch.tensor([sig.shape[1]], device=dev))
        T = int(flen.item())
        feat = feat[:, :, :T]
        cw = self.chunk * self.sub
        while self.stt < T:
            end = min(self.stt + cw, T)
            if not final and (end - self.stt < cw or end + self.rc * self.sub > T):
                break
            lo = min(self.lc * self.sub, self.stt)
            ro = min(self.rc * self.sub, T - end)
            ch = feat[:, :, self.stt - lo:end + ro].transpose(1, 2)
            fl = torch.tensor([ch.shape[1]], device=dev)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            self.state, self.total = m.forward_streaming_step(processed_signal=ch, processed_signal_length=fl,
                                                              streaming_state=self.state, total_preds=self.total,
                                                              left_offset=lo, right_offset=ro)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            self.step_ms.append((time.perf_counter() - t0) * 1000)
            self.stt = end
        n_out = int(np.ceil(T / self.out_factor)) if final else self.total.shape[1]
        probs = self.total[0, :n_out].float().cpu().numpy()
        if self.ch is None and probs.shape[0] >= self.enr_frames and self.enr_frames > 0:
            self.ch = int(np.argmax(probs[:self.enr_frames].mean(axis=0)))
        if self.ch is None and not self.diarize_all:  # target not known yet: hold the output back
            return {"step_ms": self.step_ms[-1] if self.step_ms else None}
        start = max(self.sent, self.off_frames)
        new = probs[start:n_out]
        self.sent = max(self.sent, n_out)
        if len(new) == 0:
            return {"target_channel": self.ch}
        t0 = (start - self.off_frames) * self.frame_s
        a0, a1 = int(round(t0 * SR)), int(round((t0 + len(new) * self.frame_s) * SR))
        xs = self.mix[a0:a1]
        active = [int(c) for c in np.where(new[-1] > self.thr)[0]]
        if self.diarize_all:  # audio passes through; "target" = any speaker active
            return {"t0": round(t0, 3), "audio": xs,
                    "frames": {"dt": self.frame_s, "t0": round(t0, 3), "target": new.max(axis=1).round(3), "chans": new.round(3)},
                    "active": active, "thr": self.thr,
                    "step_ms": round(float(np.mean(self.step_ms[-5:])), 1) if self.step_ms else None}
        mask = np.repeat((new[:, self.ch] > self.thr).astype(np.float32), int(round(self.frame_s * SR)))[: len(xs)]
        return {"t0": round(t0, 3), "audio": xs * np.pad(mask, (0, len(xs) - len(mask))),
                "frames": {"dt": self.frame_s, "t0": round(t0, 3), "target": new[:, self.ch].round(3),
                           "chans": new.round(3)},
                "target_channel": self.ch, "drift": int(self.ch != 0), "active": active, "thr": self.thr,
                "step_ms": round(float(np.mean(self.step_ms[-5:])), 1) if self.step_ms else None}

    def push(self, x: np.ndarray):
        x = np.asarray(x, np.float32)
        self.mix = np.concatenate([self.mix, x])
        self.sig = np.concatenate([self.sig, x])
        return self._advance(final=False)

    def finish(self):
        out = self._advance(final=True)
        probs = self.total[0].float().cpu().numpy()[self.off_frames:]
        ch = self.ch if self.ch is not None else 0
        segs = [] if self.diarize_all else segments_from(probs[:, ch] > self.thr, self.frame_s)
        spk = []
        for c in range(probs.shape[1]):
            spk += [[s, e, f"ch{c}"] for s, e in segments_from(probs[:, c] > self.thr, self.frame_s)]
        st = np.array(self.step_ms) if self.step_ms else np.zeros(1)
        from _base import gated_tracks
        tracks = gated_tracks(self.mix, [[s, e, k] for s, e, k in spk])
        return {**out, "segments": segs, "speakers": spk, "tracks": tracks, "target": None if self.diarize_all else f"ch{ch}",
                "stats": {"steps": len(self.step_ms), "step_ms_mean": round(float(st.mean()), 1),
                          "step_ms_p95": round(float(np.percentile(st, 95)), 1)}}

    def offline(self, x: np.ndarray):
        from _base import stream_offline

        return stream_offline(self, x)
