"""NVIDIA TitaNet-Large speaker embedding via NeMo (EncDecSpeakerLabelModel)."""
from __future__ import annotations

import numpy as np
import torch

REPO = "nvidia/speakerverification_en_titanet_large"
SR = 16000


def load(device: str):
    from nemo.collections.asr.models import EncDecSpeakerLabelModel

    m = EncDecSpeakerLabelModel.from_pretrained(REPO, map_location=torch.device("cuda:0" if device == "cuda" else "cpu"))
    return m.eval()


@torch.no_grad()
def embed(model, x: np.ndarray, device: str) -> np.ndarray:
    dev = next(model.parameters()).device
    sig = torch.from_numpy(x.astype(np.float32))[None].to(dev)
    ln = torch.tensor([sig.shape[1]], device=dev)
    _, emb = model.forward(input_signal=sig, input_signal_length=ln)
    return emb.squeeze(0).float().cpu().numpy()
