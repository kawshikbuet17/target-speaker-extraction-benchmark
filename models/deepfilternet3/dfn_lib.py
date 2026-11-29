"""DeepFilterNet3 helpers: weights cached in <repo>/cache, device chosen by the caller."""
from __future__ import annotations

import os

import numpy as np

from tsebench_common.audio import resample
from tsebench_common.paths import repo_root

os.environ.setdefault("XDG_CACHE_HOME", str(repo_root() / "cache" / "xdg"))  # df uses appdirs

import importlib  # noqa: E402

import torch  # noqa: E402

dfe = importlib.import_module("df.enhance")  # the package re-exports a function named `enhance`
dfu = importlib.import_module("df.utils")

SR_IN = 16000
SR_DF = 48000


def load(device: str):
    dev = torch.device("cuda:0" if device == "cuda" else "cpu")
    dfu.get_device = lambda: dev
    dfe.get_device = lambda: dev
    model, state, _ = dfe.init_df(log_level="ERROR")
    return model.to(dev).eval(), state


def enhance(model, state, x16: np.ndarray) -> np.ndarray:
    """16 kHz in -> DeepFilterNet3 at 48 kHz -> 16 kHz out (same length)."""
    x48 = resample(x16, SR_IN, SR_DF)
    with torch.no_grad():
        y48 = dfe.enhance(model, state, torch.from_numpy(x48)[None], pad=True)
    y = resample(y48[0].cpu().numpy(), SR_DF, SR_IN)
    y = y[: len(x16)]
    return np.pad(y, (0, len(x16) - len(y)))
