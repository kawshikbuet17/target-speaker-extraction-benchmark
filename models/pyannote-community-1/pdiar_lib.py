"""pyannote speaker-diarization pipeline + target pick with the pipeline's own speaker centroids.
Needs HF_TOKEN in the environment (gated pipeline and segmentation model)."""
from __future__ import annotations

import numpy as np
import torch

SR = 16000
PIPELINE = "pyannote/speaker-diarization-community-1"


class Pipe:
    def __init__(self, device: str, name: str = PIPELINE):
        from pyannote.audio import Pipeline

        self.dev = torch.device("cuda:0" if device == "cuda" else "cpu")
        self.p = Pipeline.from_pretrained(name)
        self.p.to(self.dev)

    def _emb_model(self):
        return self.p._embedding  # PretrainedSpeakerEmbedding used by the pipeline

    def params(self) -> int:
        n = sum(p.numel() for p in self.p._segmentation.model.parameters())
        emb = self._emb_model()
        mdl = getattr(emb, "model_", None) or getattr(emb, "model", None)
        try:
            n += sum(p.numel() for p in mdl.parameters())
        except Exception:
            pass
        return n

    def embed(self, x: np.ndarray) -> np.ndarray:
        w = torch.from_numpy(x.astype(np.float32))[None, None]
        e = np.asarray(self._emb_model()(w)).reshape(-1)
        return e / (np.linalg.norm(e) + 1e-9)

    def run(self, x: np.ndarray, enroll: np.ndarray):
        # pyannote.audio 4.x returns DiarizeOutput (speaker_diarization, speaker_embeddings)
        out = self.p({"waveform": torch.from_numpy(x.astype(np.float32))[None], "sample_rate": SR})
        ann, cents = out.speaker_diarization, out.speaker_embeddings
        labels = ann.labels()
        segs = [(round(s.start, 3), round(s.end, 3), lab) for s, _, lab in ann.itertracks(yield_label=True)]
        e_ref = self.embed(enroll)
        sims = {}
        for i, lab in enumerate(labels):
            c = np.asarray(cents[i], dtype=np.float32) if cents is not None and i < len(cents) else None
            if c is None or not np.all(np.isfinite(c)) or np.linalg.norm(c) == 0:
                # centroid missing (e.g. speaker only heard in overlap): embed up to 20 s of its audio directly
                parts = [x[int(s * SR):int(e * SR)] for s, e, k in segs if k == lab]
                a = np.concatenate(parts)[: 20 * SR] if parts else np.zeros(0, np.float32)
                if len(a) < SR // 2:
                    continue
                c = self.embed(a)
            sims[lab] = float(np.dot(e_ref, c / np.linalg.norm(c)))
        return segs, sims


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
