"""SAM-Audio base (facebook/sam-audio-base-tv, sam-audio @ bb4c699) used as a target-speaker extractor via span prompting.

SAM-Audio has no voice-enrollment input. Here the enrollment clip is prepended to the mixture (with 0.3 s of silence)
and marked with a "+" span anchor ("this sound is present here") plus the text "a person speaking"; the output is cut
back to the mixture part. Needs HF_TOKEN (gated). fp16 on the T4 (no bf16). Rankers (ImageBind / CLAP / judge) are
not loaded: they only re-rank several candidates, and this setup uses one candidate.
"""
from __future__ import annotations

import numpy as np
import torch

REPO = "facebook/sam-audio-base-tv"
DESCRIPTION = "a person speaking"
GAP_S = 0.3


def _no_rankers():
    import importlib

    mm = importlib.import_module("sam_audio.model.model")  # the package re-exports a name "model", so import by path

    mm.create_ranker = lambda cfg: None


class Sam:
    def __init__(self, device: str, fp16: bool = True):
        _no_rankers()
        from sam_audio import SAMAudio, SAMAudioProcessor

        self.dev = torch.device("cuda:0" if device == "cuda" else "cpu")
        self.dtype = torch.float16 if (fp16 and self.dev.type == "cuda") else torch.float32
        m = SAMAudio.from_pretrained(REPO).eval()
        for name in ("vision_encoder",):  # video prompts only; not used here
            if hasattr(m, name):
                setattr(m, name, getattr(m, name).cpu())
        if self.dtype == torch.float16:
            m = m.to(self.dtype)  # convert on CPU first: the fp32 weights alone do not fit next to anything else
        self.m = m.to(self.dev)
        self.proc = SAMAudioProcessor.from_pretrained(REPO)
        self.sr = self.proc.audio_sampling_rate

    def params(self) -> dict:
        return {n: sum(p.numel() for p in c.parameters()) for n, c in self.m.named_children()}

    @torch.no_grad()
    def extract(self, mix: np.ndarray, enroll: np.ndarray, sr_in: int = 16000) -> np.ndarray:
        """16 kHz in, 16 kHz out (model works at self.sr)."""
        from tsebench_common.audio import resample

        e = resample(enroll, sr_in, self.sr) if sr_in != self.sr else enroll
        x = resample(mix, sr_in, self.sr) if sr_in != self.sr else mix
        gap = np.zeros(int(GAP_S * self.sr), np.float32)
        sig = torch.from_numpy(np.concatenate([e, gap, x]).astype(np.float32))[None]
        anchors = [["+", 0.0, round(len(e) / self.sr, 3)]]
        inputs = self.proc(audios=[sig], descriptions=[DESCRIPTION], anchors=[anchors]).to(self.dev)
        with torch.autocast(self.dev.type, dtype=self.dtype, enabled=self.dtype == torch.float16):
            res = self.m.separate(inputs)
        y = res.target[0].float().cpu().numpy()
        off = len(e) + len(gap)
        y = y[off:off + len(x)]
        y = np.pad(y, (0, max(0, len(x) - len(y))))
        y = resample(y, self.sr, sr_in) if sr_in != self.sr else y
        y = y[: len(mix)]
        pk = np.abs(y).max()
        return y * (0.99 / pk) if pk > 0.99 else y
