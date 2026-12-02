"""SepFormer trained on WHAMR! at 16 kHz (SpeechBrain): blind 2-speaker separation of noisy, reverberant speech."""
from __future__ import annotations

import numpy as np
import torch

from tsebench_common.paths import repo_root

REPO = "speechbrain/sepformer-whamr16k"
SR = 16000
N_SRC = 2


def load(device: str):
    from speechbrain.inference.separation import SepformerSeparation
    return SepformerSeparation.from_hparams(source=REPO, savedir=str(repo_root() / "cache" / "speechbrain" / "sepformer-whamr16k"),
                                            run_opts={"device": "cuda:0" if device == "cuda" else "cpu"})


@torch.no_grad()
def separate_once(m, x: np.ndarray) -> np.ndarray:
    """(N_SRC, len(x)); each stream scaled to the mixture RMS (SepFormer output scale is arbitrary)."""
    y = m.separate_batch(torch.from_numpy(x.astype(np.float32))[None].to(m.device))[0].float().cpu().numpy().T  # (src, T)
    y = y[:, : len(x)]
    rms_in = float(np.sqrt(np.mean(x ** 2)) + 1e-9)
    return np.stack([s / (np.sqrt(np.mean(s ** 2)) + 1e-9) * rms_in for s in y])


def separate(m, x: np.ndarray, chunk_s: float = 10.0, overlap_s: float = 2.0) -> np.ndarray:
    from tsebench_common.separation import chunked
    return chunked(lambda s: separate_once(m, s), x, N_SRC, SR, chunk_s, overlap_s)
