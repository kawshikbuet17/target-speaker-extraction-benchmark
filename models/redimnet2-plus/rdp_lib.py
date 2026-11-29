"""ReDimNet2+ (lab260) speaker embedding. Loads the HF checkpoint into the asv ReDimNet2Encoder from the official repo.

Note: the HF README / config.json say return_2d_output=False and a 64-mel torchaudio frontend; the checkpoint only
loads (strict) with return_2d_output=True, and works with the model's own 72-mel frontend (spec_frontend).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "repo"))
from asv.models.redimnet2 import ReDimNet2Encoder  # noqa: E402

REPO = "lab260/redimnet2-plus"
SR = 16000


def ckpt() -> str:
    return hf_hub_download(REPO, "pytorch_model_fsdp.bin", token=False)


def load(device: str):
    sd = torch.load(ckpt(), map_location="cpu")
    sd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in sd.items()}
    sd = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
    enc = ReDimNet2Encoder(model_name="b6", pretrained=False, model_overrides={"out_channels": 224, "return_2d_output": True})
    enc.load_state_dict(sd, strict=True)
    return enc.to(device).eval()


@torch.no_grad()
def embed(model, x: np.ndarray, device: str) -> np.ndarray:
    w = torch.from_numpy(x.astype(np.float32))[None].to(device)
    spec = model.spec_frontend(w)
    if spec.ndim == 3:
        spec = spec.unsqueeze(1)
    return model(spec).squeeze(0).float().cpu().numpy()
