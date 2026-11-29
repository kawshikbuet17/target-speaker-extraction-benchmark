"""USEF-TFGridNet (WHAM! checkpoint, 8 kHz): embedding-free target speaker extraction (cross-attention to the
enrollment). Long inputs are processed in 8 s windows with a 1 s linear crossfade."""
from __future__ import annotations

import os
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download

from tsebench_common.audio import resample

HERE = Path(__file__).resolve().parent
REPO_DIR = HERE / "repo"
sys.path.insert(0, str(REPO_DIR))
HF = "ZBang/USEF-TSE"
SR_IN, SR = 16000, 8000


def ckpt_dir(variant="wham!") -> Path:
    return Path(snapshot_download(HF, token=False, allow_patterns=[f"chkpt/USEF-TFGridNet/{variant}/*",
                                                                    "chkpt/USEF-TFGridNet/config.yaml"]))


def load(device: str, variant="wham!"):
    from hyperpyyaml import load_hyperpyyaml

    cwd = os.getcwd()
    os.chdir(REPO_DIR)  # config references modules relative to the repo
    try:
        with open(REPO_DIR / "chkpt" / "USEF-TFGridNet" / "config.yaml") as f:
            cfg = load_hyperpyyaml(f)
    finally:
        os.chdir(cwd)
    model = cfg["modules"]["masknet"]
    info = torch.load(ckpt_dir(variant) / "chkpt" / "USEF-TFGridNet" / variant / "temp_best.pth.tar", map_location="cpu")
    sd = OrderedDict((k.replace("module.", "").replace("convolution_", "convolution_module."), v)
                     for k, v in info["model_state_dict"].items())
    model.load_state_dict(sd)
    return model.to(device).eval()


@torch.no_grad()
def extract(model, x16: np.ndarray, enroll16: np.ndarray, device: str, win_s=8.0, ov_s=1.0) -> np.ndarray:
    x = resample(x16, SR_IN, SR)
    e = torch.from_numpy(resample(enroll16, SR_IN, SR))[None].to(device)
    W, O = int(win_s * SR), int(ov_s * SR)
    out = np.zeros(len(x), np.float32)
    wsum = np.zeros(len(x), np.float32)
    s = 0
    while s < len(x):
        seg = x[s:s + W]
        y = model(torch.from_numpy(seg)[None].to(device), e).squeeze().float().cpu().numpy()[: len(seg)]
        y = np.pad(y, (0, len(seg) - len(y)))  # STFT framing can drop a few tail samples
        w = np.ones(len(seg), np.float32)
        if s > 0:
            w[:O] = np.linspace(0, 1, O, dtype=np.float32)[: len(seg)]
        if s + W < len(x):
            w[-O:] = np.minimum(w[-O:], np.linspace(1, 0, O, dtype=np.float32))
        out[s:s + len(seg)] += y * w
        wsum[s:s + len(seg)] += w
        if s + W >= len(x):
            break
        s += W - O
    out = out / np.maximum(wsum, 1e-6)
    y16 = resample(out, SR, SR_IN)[: len(x16)]
    return np.pad(y16, (0, len(x16) - len(y16)))
