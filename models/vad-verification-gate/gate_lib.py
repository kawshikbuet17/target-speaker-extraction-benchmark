"""DIY target-speaker gate: Silero VAD (32 ms streaming) + CAM++ (VoxCeleb) verification on 1 s blocks."""
from __future__ import annotations

import functools
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "repo"))
from silero_vad import load_silero_vad  # noqa: E402  (sets torch threads to 1 on import)
from speakerlab.models.campplus.DTDNN import CAMPPlus  # noqa: E402
from speakerlab.process.processor import FBank  # noqa: E402

SR = 16000
VAD_CHUNK = 512  # 32 ms
BLOCK = SR  # 1 s verification blocks
MIN_BLOCK = SR // 2  # a trailing piece shorter than 0.5 s joins the previous block
CAMPP = ("iic/speech_campplus_sv_en_voxceleb_16k", "v1.0.2", "campplus_voxceleb.bin")


@functools.lru_cache(maxsize=None)
def campp_dir() -> Path:
    from modelscope.hub.snapshot_download import snapshot_download

    return Path(snapshot_download(CAMPP[0], revision=CAMPP[1]))


class Gate:
    def __init__(self, device: str, threshold: float = 0.5):
        self.device = device
        self.threshold = threshold
        self.vad = load_silero_vad().to(device).eval()
        self.spk = CAMPPlus(feat_dim=80, embedding_size=512)
        self.spk.load_state_dict(torch.load(campp_dir() / CAMPP[2], map_location="cpu"))
        self.spk = self.spk.to(device).eval()
        self.feat = FBank(80, sample_rate=SR, mean_nor=True)

    def params(self) -> dict:
        return {"silero_vad_16k": sum(p.numel() for p in self.vad._model.parameters()),
                "campplus": sum(p.numel() for p in self.spk.parameters())}

    @torch.no_grad()
    def embed(self, x: np.ndarray) -> np.ndarray:
        f = self.feat(torch.from_numpy(x.astype(np.float32))[None]).unsqueeze(0).to(self.device)
        e = self.spk(f).squeeze(0).float().cpu().numpy()
        return e / (np.linalg.norm(e) + 1e-9)

    @torch.no_grad()
    def vad_segments(self, x: np.ndarray):
        """Streaming Silero; returns segments [s, e] in seconds and per-chunk compute times."""
        self.vad.reset_states()
        n = len(x) // VAD_CHUNK
        xt = torch.from_numpy(x[: n * VAD_CHUNK].astype(np.float32)).to(self.device)
        probs, times = np.zeros(n, np.float32), np.zeros(n)
        for i in range(n):
            t0 = time.perf_counter()
            probs[i] = float(self.vad(xt[i * VAD_CHUNK:(i + 1) * VAD_CHUNK], SR))
            times[i] = time.perf_counter() - t0
        return _hysteresis(probs), times

    def run(self, x: np.ndarray, enroll: np.ndarray):
        """Returns accepted segments, all blocks [(s, e, score)], VAD chunk times, block times."""
        e_ref = self.embed(enroll)
        segs, vad_t = self.vad_segments(x)
        blocks, blk_t = [], []
        for s, e in segs:
            a, b = int(s * SR), int(e * SR)
            starts = list(range(a, b, BLOCK))
            if len(starts) > 1 and b - starts[-1] < MIN_BLOCK:
                starts.pop()
            for k, st in enumerate(starts):
                en = starts[k + 1] if k + 1 < len(starts) else b
                if en - st < SR // 4:
                    continue
                t0 = time.perf_counter()
                sc = float(np.dot(e_ref, self.embed(x[st:en])))
                # block compute = verification + the VAD compute spent on this block's audio
                blk_t.append(time.perf_counter() - t0 + float(vad_t[st // VAD_CHUNK: en // VAD_CHUNK].sum()))
                blocks.append((st / SR, en / SR, sc))
        acc = merge([(s, e) for s, e, sc in blocks if sc >= self.threshold])
        return acc, blocks, vad_t, np.array(blk_t)


def merge(segs, gap=0.05):
    out = []
    for s, e in sorted(segs):
        if out and s - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([round(s, 3), round(e, 3)])
    return out


def _hysteresis(probs, threshold=0.5, min_speech_ms=250, min_silence_ms=100, pad_ms=30):
    neg, step = threshold - 0.15, VAD_CHUNK / SR
    segs, start, sil = [], None, None
    for i, p in enumerate(probs):
        t = i * step
        if start is None:
            if p >= threshold:
                start, sil = t, None
        elif p >= threshold:
            sil = None
        elif p < neg:
            sil = t if sil is None else sil
            if t - sil >= min_silence_ms / 1000:
                segs.append([start, sil])
                start, sil = None, None
    if start is not None:
        segs.append([start, len(probs) * step])
    segs = [s for s in segs if s[1] - s[0] >= min_speech_ms / 1000]
    pad, end = pad_ms / 1000, len(probs) * step
    return merge([(max(0.0, s - pad), min(end, e + pad)) for s, e in segs], gap=0.0)
