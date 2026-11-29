"""SpeechBrain ECAPA-TDNN (speechbrain/spkrec-ecapa-voxceleb). This is also the fixed pick embedding used by scripts/score.py."""
from __future__ import annotations

import numpy as np
import torch

from tsebench_common.paths import repo_root

REPO = "speechbrain/spkrec-ecapa-voxceleb"
SAVEDIR = repo_root() / "cache" / "speechbrain" / "spkrec-ecapa-voxceleb"
SR = 16000


def load(device: str):
    from speechbrain.inference.speaker import EncoderClassifier

    return EncoderClassifier.from_hparams(source=REPO, savedir=str(SAVEDIR),
                                          run_opts={"device": "cuda:0" if device == "cuda" else "cpu"})


@torch.no_grad()
def embed(model, x: np.ndarray, device: str) -> np.ndarray:
    return model.encode_batch(torch.from_numpy(x.astype(np.float32))[None]).squeeze().float().cpu().numpy()
