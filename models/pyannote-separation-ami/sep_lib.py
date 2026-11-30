"""pyannote speech-separation-ami-1.0 (PixIT / ToTaToNet: joint diarization + separation, pyannote.audio 3.3.2).
Needs HF_TOKEN in the environment (gated: pipeline + pyannote/separation-ami-1.0).
Outputs one separated source per diarized speaker. The enrollment pick (for the gate variant) embeds each source
with the pipeline's own SpeechBrain ECAPA and takes the source with the highest cosine to the enrollment."""
from __future__ import annotations

import os

import numpy as np
import torch

SR = 16000
PIPELINE = "pyannote/speech-separation-ami-1.0"


def _patch_empty_concatenate():
    """pyannote.audio 3.3.2 SpeechSeparation.apply (leakage removal) calls np.concatenate(remaining_zeros), which
    fails when a speaker has no silent gaps (empty list). The intended result is "nothing to zero out", so give that
    module a numpy whose concatenate returns an empty index array for an empty list."""
    from pyannote.audio.pipelines import speech_separation as ss

    if getattr(ss, "_tsebench_np", False):
        return

    class _NP:
        def __getattr__(self, name):
            return getattr(np, name)

        @staticmethod
        def concatenate(arrays, *args, **kwargs):
            arrays = list(arrays)
            return np.array([], dtype=int) if not arrays else np.concatenate(arrays, *args, **kwargs)

    ss.np = _NP()
    ss._tsebench_np = True


class Sep:
    def __init__(self, device: str):
        from pyannote.audio import Pipeline

        _patch_empty_concatenate()

        self.dev = torch.device("cuda:0" if device == "cuda" else "cpu")
        self.p = Pipeline.from_pretrained(PIPELINE, use_auth_token=os.environ.get("HF_TOKEN"))
        self.p.to(self.dev)

    def params(self) -> dict:
        seg = sum(x.numel() for x in self.p._segmentation.model.parameters())
        emb = self.p._embedding
        mdl = getattr(emb, "classifier_", None)
        n_emb = sum(x.numel() for x in mdl.mods.parameters()) if mdl is not None else 0
        return {"totatonet": seg, "ecapa": n_emb}

    def embed(self, x: np.ndarray) -> np.ndarray:
        e = np.asarray(self.p._embedding(torch.from_numpy(x.astype(np.float32))[None, None])).reshape(-1)
        return e / (np.linalg.norm(e) + 1e-9)

    def run(self, x: np.ndarray, enroll: np.ndarray):
        """Returns sources (S, T) aligned to x, diarization segments, speaker labels, cosine per label."""
        diar, sources = self.p({"waveform": torch.from_numpy(x.astype(np.float32))[None], "sample_rate": SR})
        labels = diar.labels()
        src = np.asarray(sources.data, dtype=np.float32).T  # (S, T); S can be smaller than the number of labels
        labels = labels[: src.shape[0]]
        src = src[: len(labels)]
        if src.shape[1] < len(x):
            src = np.pad(src, ((0, 0), (0, len(x) - src.shape[1])))
        src = src[:, : len(x)]
        segs = [(round(s.start, 3), round(s.end, 3), lab) for s, _, lab in diar.itertracks(yield_label=True)]
        e_ref = self.embed(enroll)
        sims = {}
        for i, lab in enumerate(labels):
            if np.abs(src[i]).max() > 0:
                sims[lab] = float(np.dot(e_ref, self.embed(src[i])))
        return src, segs, labels, sims


def merge(segs, keep):
    out = []
    for s, e in sorted((s, e) for s, e, k in segs if k == keep):
        if out and s <= out[-1][1] + 0.05:
            out[-1][1] = round(max(out[-1][1], e), 3)
        else:
            out.append([round(s, 3), round(e, 3)])
    return out
