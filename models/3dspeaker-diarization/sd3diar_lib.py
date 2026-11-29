"""3D-Speaker diarization pipeline (FSMN VAD + CAM++ zh-en advanced + spectral clustering, no overlap mode)
plus target pick with the pipeline's own CAM++ embedding."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "repo"))
sys.path.insert(0, str(HERE / "repo" / "speakerlab" / "bin"))
from infer_diarization import Diarization3Dspeaker  # noqa: E402

SR = 16000


class Pipe:
    def __init__(self, device: str):
        self.device = device
        self.d = Diarization3Dspeaker(device=device, include_overlap=False)

    @torch.no_grad()
    def embed(self, x: np.ndarray) -> np.ndarray:
        w = torch.from_numpy(x.astype(np.float32))[None]
        f = self.d.feature_extractor(w).unsqueeze(0).to(self.d.device)
        e = self.d.embedding_model(f).squeeze(0).float().cpu().numpy()
        return e / (np.linalg.norm(e) + 1e-9)

    def params(self) -> int:
        n = sum(p.numel() for p in self.d.embedding_model.parameters())
        try:
            n += sum(p.numel() for p in self.d.vad_model.model.parameters())
        except Exception:
            pass
        return n

    def run(self, x: np.ndarray, enroll: np.ndarray, max_spk_audio_s: float = 20.0):
        out = self.d(torch.from_numpy(x.astype(np.float32))[None], wav_fs=SR)
        segs = [(float(s), float(e), int(k)) for s, e, k in out]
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
