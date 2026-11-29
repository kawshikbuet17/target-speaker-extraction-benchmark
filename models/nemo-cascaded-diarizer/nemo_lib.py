"""NeMo cascaded diarizer (MarbleNet VAD + TitaNet-L multiscale embeddings + clustering + MSDD) via NeuralDiarizer
(NeMo 2.5.3; MSDD was removed in NeMo 3.0) + target pick with the pipeline's own TitaNet."""
from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from tsebench_common.paths import repo_root

SR = 16000
MSDD = "diar_msdd_telephonic"
VAD = "vad_multilingual_marblenet"


class Pipe:
    def __init__(self, device: str):
        from nemo.collections.asr.models.msdd_models import NeuralDiarizer
        from nemo.utils import logging as nlog

        nlog.setLevel(logging.ERROR)
        self.dev = torch.device("cuda:0" if device == "cuda" else "cpu")
        self.d = NeuralDiarizer.from_pretrained(MSDD, vad_model_name=VAD, map_location=str(self.dev))
        self.spk = self.d._speaker_model.to(self.dev).eval()  # TitaNet-L from the MSDD checkpoint, used for clustering embeddings
        self.tmp = repo_root() / "cache" / "tmp_nemo_diar"
        self.tmp.mkdir(parents=True, exist_ok=True)

    def params(self) -> dict:
        def n(m):
            return sum(p.numel() for p in m.parameters())

        vad = self.d.clustering_embedding.clus_diar_model._vad_model
        msdd_only = sum(p.numel() for k, p in self.d.msdd_model.named_parameters() if "_speaker_model" not in k)
        return {"vad": n(vad), "titanet": n(self.spk), "msdd": msdd_only, "total": n(vad) + n(self.spk) + msdd_only}

    @torch.no_grad()
    def embed(self, x: np.ndarray) -> np.ndarray:
        sig = torch.from_numpy(x.astype(np.float32))[None].to(self.dev)
        _, e = self.spk.forward(input_signal=sig, input_signal_length=torch.tensor([sig.shape[1]], device=self.dev))
        e = e.squeeze(0).float().cpu().numpy()
        return e / (np.linalg.norm(e) + 1e-9)

    def diarize(self, x: np.ndarray):
        with tempfile.TemporaryDirectory(dir=self.tmp) as td:
            wav = Path(td) / "mix.wav"
            sf.write(wav, x, SR)
            ann = self.d(str(wav), num_workers=0, out_dir=td)
        return [(round(s.start, 3), round(s.end, 3), str(lab)) for s, _, lab in ann.itertracks(yield_label=True)]

    def run(self, x: np.ndarray, enroll: np.ndarray):
        """Diarize, then cosine of each speaker (TitaNet on up to 20 s of its non-overlapped audio) to the enrollment."""
        segs = self.diarize(x)
        e_ref = self.embed(enroll)
        sims = {}
        for lab in sorted({k for _, _, k in segs}):
            mine = [(s, e) for s, e, k in segs if k == lab]
            others = [(s, e) for s, e, k in segs if k != lab]
            m = np.zeros(len(x), bool)
            for s, e in mine:
                m[int(s * SR):int(e * SR)] = True
            m_any = m.copy()
            for s, e in others:
                m[int(s * SR):int(e * SR)] = False
            a = x[m] if m.sum() >= SR // 2 else x[m_any]  # fall back to overlapped audio if almost none is solo
            a = a[: 20 * SR]
            if len(a) < SR // 2:
                continue
            sims[lab] = float(np.dot(e_ref, self.embed(a)))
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
