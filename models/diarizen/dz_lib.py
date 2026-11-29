"""DiariZen (WavLM + Conformer segmentation on the pyannote 3.1 pipeline, VBx clustering) + target pick:
each diarized speaker's audio (up to 20 s) is embedded with the pipeline's WeSpeaker ResNet34-LM and compared
with the enrollment embedding (same model)."""
from __future__ import annotations

import contextlib
import io

import numpy as np
import soundfile as sf
import torch

SR = 16000
REPOS = {"base": "BUT-FIT/diarizen-wavlm-base-s80-md", "large": "BUT-FIT/diarizen-wavlm-large-s80-md"}


class Pipe:
    def __init__(self, device: str, variant: str = "base"):
        from diarizen.pipelines.inference import DiariZenPipeline

        self.p = DiariZenPipeline.from_pretrained(REPOS[variant])
        self.p.to(torch.device("cuda:0" if device == "cuda" else "cpu"))

    def params(self) -> int:
        n = sum(p.numel() for p in self.p._segmentation.model.parameters())
        emb = self.p._embedding
        mdl = getattr(emb, "model_", None) or getattr(emb, "model", None)
        try:
            n += sum(p.numel() for p in mdl.parameters())
        except Exception:
            pass
        return n

    def embed(self, x: np.ndarray) -> np.ndarray:
        e = np.asarray(self.p._embedding(torch.from_numpy(x.astype(np.float32))[None, None])).reshape(-1)
        return e / (np.linalg.norm(e) + 1e-9)

    def run(self, x: np.ndarray, enroll: np.ndarray, max_spk_audio_s: float = 20.0):
        buf = io.BytesIO()
        sf.write(buf, x.astype(np.float32), SR, format="WAV", subtype="FLOAT")
        buf.seek(0)
        with contextlib.redirect_stdout(io.StringIO()):  # the pipeline prints progress lines
            ann = self.p(buf)
        segs = [(round(s.start, 3), round(s.end, 3), str(lab)) for s, _, lab in ann.itertracks(yield_label=True)]
        e_ref = self.embed(enroll)
        sims = {}
        for spk in sorted({k for _, _, k in segs}):
            parts = [x[int(s * SR):int(e * SR)] for s, e, k in segs if k == spk]
            a = np.concatenate(parts)[: int(max_spk_audio_s * SR)]
            if len(a) >= SR // 2:
                sims[spk] = float(np.dot(e_ref, self.embed(a)))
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
