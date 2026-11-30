"""REAL-TSE challenge baselines (WeSep, causal BSRNN): spk_emb_causal_100 (ECAPA speaker embedding, multiply fusion)
and tfmap_context_causal_100 (TF-map + context cue). Uses the repo's wesep.cli.extractor.Extractor
(REAL-TSE/wesep-real-tse @ d9ed77d) on in-memory audio, with its default output normalisation (peak 0.9).
The causal model is run over the whole file in one call (same output as streaming; no per-chunk timing)."""
from __future__ import annotations

import numpy as np
import torch

from tsebench_common.paths import repo_root

SR = 16000
VARIANTS = ["spk_emb_causal_100", "tfmap_context_causal_100", "spk_emb_100", "tfmap_context_100"]
GDRIVE_ID = "1M4UqK2A2EeHmQ0pCevYqBgaYn3RvklgC"


def model_dir(variant: str):
    d = repo_root() / "cache" / "real-tse" / "x" / variant
    if not (d / "avg_model.pt").exists():
        raise SystemExit(f"missing {d}: run setup.sh (downloads the checkpoints from Google Drive)")
    return d


def load(variant: str, device: str):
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
