"""ECAPA2 speaker embedding (Jenthe/ECAPA2 TorchScript)."""
from __future__ import annotations

import numpy as np
import torch
from huggingface_hub import hf_hub_download

REPO = "Jenthe/ECAPA2"
SR = 16000


def path() -> str:
    return hf_hub_download(REPO, "ecapa2.pt", token=False)


def load(device: str):
    return torch.jit.load(path(), map_location="cuda:0" if device == "cuda" else "cpu")


@torch.no_grad()
def embed(model, x: np.ndarray, device: str) -> np.ndarray:
    w = torch.from_numpy(x.astype(np.float32))[None].to("cuda:0" if device == "cuda" else "cpu")
    with torch.jit.optimized_execution(False):  # avoids very slow first calls (model card)
        e = model(w)
    return e.squeeze(0).float().cpu().numpy()
