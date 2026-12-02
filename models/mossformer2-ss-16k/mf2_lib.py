"""MossFormer2_SS_16K (ClearerVoice-Studio): blind 2-speaker separation at 16 kHz.
Model code from repo/clearvoice/clearvoice/models/mossformer2_ss (ClearerVoice-Studio @ 6b3774d), weights from HF."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "repo" / "clearvoice" / "clearvoice" / "models"))
from mossformer2_ss.mossformer2 import MossFormer2_SS_16K  # noqa: E402

REPO = "alibabasglab/MossFormer2_SS_16K"
REV = "main"
SR = 16000
N_SRC = 2
# defaults of the SS_16K network in clearvoice/network_wrapper.py
ARGS = SimpleNamespace(encoder_embedding_dim=512, mossformer_sequence_dim=512, num_mossformer_layer=24,
                       encoder_kernel_size=16, num_spks=N_SRC)


def files():
    best = hf_hub_download(REPO, "last_best_checkpoint", revision=REV, token=False)
    name = Path(best).read_text().strip().splitlines()[0]
    return [hf_hub_download(REPO, name, revision=REV, token=False)]


def load(device: str):
    (ckpt,) = files()
    m = MossFormer2_SS_16K(ARGS).model
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = sd.get("model", sd)
    sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=True)
    return m.to(torch.device("cuda:0" if device == "cuda" else "cpu")).eval()


@torch.no_grad()
def separate_once(m, x: np.ndarray) -> np.ndarray:
    """(N_SRC, len(x)); each stream scaled to the mixture RMS (as in clearvoice's decode)."""
    dev = next(m.parameters()).device
    ys = m(torch.from_numpy(x.astype(np.float32))[None].to(dev))
    rms_in = float(np.sqrt(np.mean(x ** 2)) + 1e-9)
    out = []
    for y in ys:
        y = y[0].float().cpu().numpy()[: len(x)]
        out.append(y / (np.sqrt(np.mean(y ** 2)) + 1e-9) * rms_in)
    return np.stack(out)


def separate(m, x: np.ndarray, chunk_s: float = 10.0, overlap_s: float = 2.0) -> np.ndarray:
    from tsebench_common.separation import chunked
    return chunked(lambda s: separate_once(m, s), x, N_SRC, SR, chunk_s, overlap_s)
