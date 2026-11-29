"""ESPnet TD-SpeakerBeam (wsj0-2mix, 8 kHz) conditioned on an ESPnet RawNet3 speaker embedding of the enrollment.

The checkpoint takes a 192-dim speaker embedding (load_spk_embedding: true). The recipe does not say how it was
made; ESPnet's RawNet3 (espnet/voxcelebs12_rawnet3, 192-dim) on 16 kHz enrollment, L2-normalized, works
(un-normalized embeddings give garbage output).
"""
from __future__ import annotations

import glob

import numpy as np
import torch
from huggingface_hub import snapshot_download

from tsebench_common.audio import resample

TSE_REPO = "wyz/td_speakerbeam_with_rawnet3_on_wsj0_2mix"
SPK_REPO = "espnet/voxcelebs12_rawnet3"
SR_IN, SR_MODEL = 16000, 8000


def dirs():
    t = snapshot_download(TSE_REPO, token=False) + "/exp/enh_train_enh_tse_td_speakerbeam_emb192_raw/"
    s = glob.glob(snapshot_download(SPK_REPO, token=False) + "/save_exp/*/")[0]
    return t, s


class TDSB:
    def __init__(self, device: str):
        from espnet2.bin.enh_tse_inference import SeparateSpeech
        from espnet2.bin.spk_inference import Speech2Embedding

        t, s = dirs()
        dev = "cuda" if device == "cuda" else "cpu"
        self.sep = SeparateSpeech(train_config=t + "config.yaml", model_file=t + "100epoch.pth",
                                  normalize_output_wav=True, device=dev)
        self.s2e = Speech2Embedding(train_config=s + "config.yaml", model_file=s + "40epoch.pth", device=dev)

    def params(self) -> dict:
        return {"td_speakerbeam": sum(p.numel() for p in self.sep.enh_model.parameters()),
                "rawnet3": sum(p.numel() for p in self.s2e.spk_model.parameters())}

    @torch.no_grad()
    def embed(self, enroll16: np.ndarray) -> np.ndarray:
        e = self.s2e(torch.from_numpy(enroll16.astype(np.float32))).detach().squeeze().cpu().numpy()
        return e / (np.linalg.norm(e) + 1e-9)

    @torch.no_grad()
    def extract(self, x16: np.ndarray, enroll16: np.ndarray) -> np.ndarray:
        """16 kHz in -> 8 kHz model -> 16 kHz out (same length; band-limited to 4 kHz)."""
        emb = self.embed(enroll16)
        x8 = resample(x16, SR_IN, SR_MODEL)
        y8 = np.asarray(self.sep(x8[None], fs=SR_MODEL, enroll_ref1=emb[None])[0]).squeeze()
        y = resample(y8.astype(np.float32), SR_MODEL, SR_IN)[: len(x16)]
        return np.pad(y, (0, len(x16) - len(y)))
