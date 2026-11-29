"""WeSpeaker SimAM-ResNet34 / ResNet100 (VoxBlink2 pretrain + VoxCeleb2 fine-tune) ONNX exports, ONNX Runtime.
Front-end as in WeSpeaker: kaldi fbank 80, 25/10 ms, dither 0, hamming, int16 scale, utterance mean normalisation."""
from __future__ import annotations

import numpy as np
import torch  # noqa: F401  (loads CUDA / cuDNN libs for onnxruntime-gpu)
import torchaudio.compliance.kaldi as kaldi
import onnxruntime as ort

from tsebench_common.paths import repo_root

SR = 16000
FILES = {"r34": "voxblink2_samresnet34_ft.onnx", "r100": "voxblink2_samresnet100_ft.onnx"}


def path(variant: str):
    return repo_root() / "cache" / "wespeaker" / FILES[variant]


def load(variant: str, device: str, threads: int = 1):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
    return ort.InferenceSession(str(path(variant)), sess_options=so, providers=prov)


def fbank(x: np.ndarray) -> np.ndarray:
    w = torch.from_numpy(x.astype(np.float32))[None] * (1 << 15)
    m = kaldi.fbank(w, num_mel_bins=80, frame_length=25, frame_shift=10, dither=0.0,
                    sample_frequency=SR, window_type="hamming", use_energy=False)
    return (m - m.mean(dim=0)).numpy()[None].astype(np.float32)


def embed(sess, x: np.ndarray) -> np.ndarray:
    return sess.run(None, {"feats": fbank(x)})[0][0]
