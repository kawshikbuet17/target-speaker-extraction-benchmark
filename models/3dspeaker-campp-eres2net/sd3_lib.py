"""3D-Speaker embedding models (CAM++, ERes2Net-base, ERes2NetV2) loaded like speakerlab/bin/infer_sv.py."""
from __future__ import annotations

import functools
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "repo"))

from speakerlab.process.processor import FBank  # noqa: E402
from speakerlab.utils.builder import dynamic_import  # noqa: E402

SR = 16000
# model id, revision, checkpoint, class, args (copied from speakerlab/bin/infer_sv.py at the pinned commit)
VARIANTS = {
    "campplus-vox": ("iic/speech_campplus_sv_en_voxceleb_16k", "v1.0.2", "campplus_voxceleb.bin",
                     "speakerlab.models.campplus.DTDNN.CAMPPlus", {"feat_dim": 80, "embedding_size": 512}),
    "eres2net-vox": ("iic/speech_eres2net_sv_en_voxceleb_16k", "v1.0.2", "pretrained_eres2net.ckpt",
                     "speakerlab.models.eres2net.ERes2Net.ERes2Net", {"feat_dim": 80, "embedding_size": 192}),
    "eres2netv2-common": ("iic/speech_eres2netv2_sv_zh-cn_16k-common", "v1.0.1", "pretrained_eres2netv2.ckpt",
                          "speakerlab.models.eres2net.ERes2NetV2.ERes2NetV2",
                          {"feat_dim": 80, "embedding_size": 192, "baseWidth": 26, "scale": 2, "expansion": 2}),
}
_FEAT = FBank(80, sample_rate=SR, mean_nor=True)


@functools.lru_cache(maxsize=None)
def model_dir(variant: str) -> Path:
    from modelscope.hub.snapshot_download import snapshot_download

    mid, rev, *_ = VARIANTS[variant]
    return Path(snapshot_download(mid, revision=rev))


def load(variant: str, device: str):
    mid, rev, ckpt, obj, kw = VARIANTS[variant]
    state = torch.load(model_dir(variant) / ckpt, map_location="cpu")
    m = dynamic_import(obj)(**kw)
    m.load_state_dict(state)
    return m.to(device).eval()


@torch.no_grad()
def embed(model, x: np.ndarray, device: str) -> np.ndarray:
    feat = _FEAT(torch.from_numpy(x.astype(np.float32))[None]).unsqueeze(0).to(device)
    return model(feat).squeeze(0).float().cpu().numpy()
