"""WeSep (wenet-e2e, wesep_2024 branch @ 4c899c4) pretrained English model: BSRNN + frozen ECAPA-TDNN speaker
embedding (multiply fusion), trained with online mixing on VoxCeleb1 (bsrnn_ecapa_vox1, from the branch's model hub).
Uses the repo's wesep.cli.extractor.Extractor on in-memory audio with its default output normalisation (peak 0.9)."""
from __future__ import annotations

import numpy as np
import torch

from tsebench_common.paths import repo_root

SR = 16000
URL = "https://www.modelscope.cn/datasets/wenet/wesep_pretrained_models/resolve/master/bsrnn_ecapa_vox1.tar.gz"


def model_dir(variant: str = "bsrnn_ecapa_vox1"):
    d = repo_root() / "cache" / "wesep" / "x"
    if not (d / "avg_model.pt").exists():
        raise SystemExit(f"missing {d}: run setup.sh (downloads {URL})")
    return d


def load(variant: str, device: str):  # variant kept for the shared benchmark code
    from wesep.cli.extractor import load_model_local

    m = load_model_local(str(model_dir(variant)))
    m.set_resample_rate(SR)
    m.set_vad(False)
    m.set_device("cuda:0" if device == "cuda" else "cpu")
    m.set_output_norm(True)
    return m


def extract(m, mix: np.ndarray, enroll: np.ndarray) -> np.ndarray:
    y = m.extract_speech_from_pcm(torch.from_numpy(mix.astype(np.float32))[None], SR,
                                  torch.from_numpy(enroll.astype(np.float32))[None], SR)
    y = y[0].numpy() if y is not None else np.zeros_like(mix)
    return np.pad(y, (0, max(0, len(mix) - len(y))))[: len(mix)]


def params(m) -> int:
    return sum(p.numel() for p in m.model.parameters())
