"""WeSpeaker ResNet34-LM through pyannote.audio (not gated)."""
from __future__ import annotations

import numpy as np
import torch

REPO = "pyannote/wespeaker-voxceleb-resnet34-LM"
SR = 16000


def load(device: str):
    from pyannote.audio import Model

    m = Model.from_pretrained(REPO)
    return m.to(torch.device(device)).eval()


@torch.no_grad()
def embed(model, x: np.ndarray, device: str) -> np.ndarray:
    w = torch.from_numpy(x.astype(np.float32))[None, None].to(device)
    return model(w).squeeze(0).float().cpu().numpy()
