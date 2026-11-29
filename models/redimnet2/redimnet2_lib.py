"""ReDimNet2 loading via torch.hub at a pinned commit of the official repo."""
from __future__ import annotations

import numpy as np
import torch

HUB = "PalabraAI/redimnet2:c5bbe0b76e37df698c403f8844e41304ceab6307"
SR = 16000


def load(model_name: str = "b6", device: str = "cpu", train_type: str = "lm", dataset: str = "vox2"):
    m = torch.hub.load(HUB, "redimnet2", model_name=model_name, train_type=train_type,
                       dataset=dataset, pretrained=True, trust_repo=True)
    return m.to(device).eval()


@torch.no_grad()
def embed(model, x: np.ndarray, device: str) -> np.ndarray:
    e = model(torch.from_numpy(x.astype(np.float32))[None].to(device))
    return e.squeeze(0).float().cpu().numpy()
