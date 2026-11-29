"""ClearerVoice-Studio audio-only TSE: SpEx+ trained on WSJ0-2mix (8 kHz, non-causal).
Model code from repo/train/target_speaker_extraction (ClearerVoice-Studio @ 6b3774d), weights from HF."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "repo" / "train" / "target_speaker_extraction"))
from models.SpEx_plus.SpEx_plus import SpEx_plus  # noqa: E402

REPO = "alibabasglab/log_wsj0-2mix_speech_SpEx-plus_2spk"
SUB = "checkpoints/log_wsj0-2mix_speech_SpEx-plus_2spk"
REV = "main"
SR = 8000


def _ns(d):
    return SimpleNamespace(**{k: _ns(v) if isinstance(v, dict) else v for k, v in d.items()})


def files():
    return [hf_hub_download(REPO, f"{SUB}/{n}", revision=REV, token=False) for n in ("config.yaml", "last_best_checkpoint.pt")]


def load(device: str):
    cfg_p, ckpt_p = files()
    cfg = _ns(yaml.safe_load(open(cfg_p)))
    m = SpEx_plus(cfg)
    sd = torch.load(ckpt_p, map_location="cpu", weights_only=False)["model"]
    pre = "sep_network."
    sd = {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in sd.items()}
    sd = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}
    m.load_state_dict(sd, strict=True)
    dev = torch.device("cuda:0" if device == "cuda" else "cpu")
    return m.to(dev).eval()


@torch.no_grad()
def extract(m, mix8k: np.ndarray, enroll8k: np.ndarray) -> np.ndarray:
    dev = next(m.parameters()).device
    x = torch.from_numpy(mix8k.astype(np.float32))[None].to(dev)
    aux = torch.from_numpy(enroll8k.astype(np.float32))[None].to(dev)
    y = m(x, aux, torch.tensor([aux.shape[1]], device=dev))[0]  # decoded_1 (short-scale decoder) is the model output
    y = y.squeeze(0).float().cpu().numpy()[: len(mix8k)]
    return y * (np.sqrt(np.mean(mix8k ** 2)) / (np.sqrt(np.mean(y ** 2)) + 1e-9))  # output scale is arbitrary: match mixture RMS


def extract_win(m, mix8k: np.ndarray, enroll8k: np.ndarray, win_s: float = 4.0, fade_s: float = 0.5) -> np.ndarray:
    """4 s windows (the training length) with linear crossfade; enrollment is given to each window."""
    w, f = int(win_s * SR), int(fade_s * SR)
    if len(mix8k) <= w:
        return extract(m, mix8k, enroll8k)
    out = np.zeros(len(mix8k), np.float32)
    wsum = np.zeros(len(mix8k), np.float32)
    hop = w - f
    for st in range(0, len(mix8k), hop):
        seg = mix8k[st:st + w]
        if len(seg) < SR // 4 and st > 0:
            break
        y = extract(m, seg, enroll8k)
        ramp = np.ones(len(seg), np.float32)
        if st > 0:
            ramp[:f] = np.linspace(0, 1, f, dtype=np.float32)[: len(seg)]
        if st + w < len(mix8k):
            ramp[-f:] = np.minimum(ramp[-f:], np.linspace(1, 0, f, dtype=np.float32))
        out[st:st + len(seg)] += y * ramp
        wsum[st:st + len(seg)] += ramp
        if st + w >= len(mix8k):
            break
    return out / np.maximum(wsum, 1e-6)


def extract16(m, mix16: np.ndarray, enroll16: np.ndarray, window: bool = False) -> np.ndarray:
    """16 kHz in -> 8 kHz model -> 16 kHz out (no content above 4 kHz). window=True uses 4 s windows."""
    from tsebench_common.audio import resample

    fn = extract_win if window else extract
    y = fn(m, resample(mix16, 16000, SR), resample(enroll16, 16000, SR))
    y16 = resample(y, SR, 16000)[: len(mix16)]
    pk = np.abs(y16).max()
    if pk > 0.99:  # avoid clipping in the 16-bit WAV
        y16 = y16 * (0.99 / pk)
    return np.pad(y16, (0, len(mix16) - len(y16)))
