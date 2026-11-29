"""Streaming Sortformer-family diarizers (NeMo SortformerEncLabelModel) as a target-speaker gate with enrollment prefeed.

The enrollment clip is fed first, then 0.3 s of silence, then the mixture, through the model's own chunked
streaming loop (speaker cache + FIFO). Sortformer orders output channels by speaker arrival, so the enrolled
user should land on channel 0. The target is the channel most active over the enrollment frames; channel0_drift
records when that is not channel 0. Each forward_streaming_step is timed (GPU synced, output copied to host).
"""
from __future__ import annotations

import logging
import time

import numpy as np
import torch

SR = 16000
STEP_S = 0.08  # streaming parameters count 80 ms frames (8x subsampling of 10 ms features)

# (spkcache_len, fifo_len, chunk_len, chunk_right_context, spkcache_update_period), in 80 ms frames
CONFIGS = {
    "nemotron": {
        "offline": (264, 40, 340, 40, 300),
        "low": (264, 264, 9, 4, 222),
        "very_low": (264, 264, 6, 2, 222),
        "ultra_low": (264, 264, 3, 1, 222),
    },
    "v2.1": {
        "offline": (188, 40, 340, 40, 300),
        "low": (188, 188, 6, 7, 144),
        "ultra_low": (188, 188, 3, 1, 144),
    },
}


def _load_safetensors(repo: str, dev):
    """config.yaml + model.safetensors repos (e.g. Audar): same steps as the repo's load_diarizer.py (fp32 path)."""
    from omegaconf import OmegaConf, open_dict
    from safetensors.torch import load_file
    from nemo.collections.asr.models import SortformerEncLabelModel

    d = download(repo)
    cfg = OmegaConf.load(f"{d}/config.yaml")
    if "model" in cfg and "encoder" not in cfg:
        cfg = cfg.model
    with open_dict(cfg):
        for k in ("train_ds", "validation_ds", "test_ds"):
            if k in cfg:
                cfg[k] = None
    m = SortformerEncLabelModel(cfg=cfg)
    info = m.load_state_dict(load_file(f"{d}/model.safetensors"), strict=True)
    assert not info.missing_keys and not info.unexpected_keys
    return m.to(dev)


def _eager_flex_on_old_gpus(dev):
    """NeMo uses torch.compile'd FlexAttention on CUDA (rope transformer encoder). Its Triton kernel needs more
    shared memory than pre-Ampere GPUs have (T4: 64 KB). On those, replace it with SDPA under the same mask
    (default, SORTFORMER_T4_ATTN=sdpa) or eager flex_attention (SORTFORMER_T4_ATTN=eager). Returns the mode or False."""
    if dev.type != "cuda" or torch.cuda.get_device_capability(dev)[0] >= 8:
        return False
    try:
        from torch.nn.attention.flex_attention import flex_attention
        from nemo.collections.asr.modules import transformer_encoder_utils as tu
    except ImportError:
        return False
    import os
    import torch.nn.functional as F
    from torch.nn.attention.flex_attention import create_mask

    cache = {}  # holds a reference to the block mask so its id() can't be reused while cached

    def sdpa(q, k, v, block_mask=None, score_mod=None):
        """Same result as flex_attention when there is no score_mod: softmax attention under the block mask's
        mask_mod, as a dense boolean mask. Fully masked rows return 0, as FlexAttention does."""
        if score_mod is not None:
            return flex_attention(q, k, v, block_mask=block_mask, score_mod=score_mod)
        if block_mask is None:
            return F.scaled_dot_product_attention(q, k, v)
        key = (id(block_mask), q.shape[0], q.shape[-2], k.shape[-2])
        if cache.get("key") != key:  # all layers of one forward share the block mask: build the dense mask once
            mask = create_mask(block_mask.mask_mod, q.shape[0], 1, q.shape[-2], k.shape[-2], device=q.device)
            valid = mask.any(dim=-1, keepdim=True)
            cache.update(key=key, mask=mask | ~valid, valid=valid, ref=block_mask)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=cache["mask"])
        return torch.where(cache["valid"], out, 0.0)

    mode = os.environ.get("SORTFORMER_T4_ATTN", "sdpa")
    tu._get_flex_attention = (lambda x: sdpa) if mode == "sdpa" else (lambda x: flex_attention)
    return mode


class Sortformer:
    def __init__(self, device: str, repo: str, config: tuple, fmt: str = "nemo"):
        from nemo.collections.asr.models import SortformerEncLabelModel
        from nemo.utils import logging as nlog

        nlog.setLevel(logging.ERROR)
        self.dev = torch.device("cuda:0" if device == "cuda" else "cpu")
        self.eager_flex = _eager_flex_on_old_gpus(self.dev)
        if fmt == "safetensors":
            self.m = _load_safetensors(repo, self.dev).eval()
        else:
            self.m = SortformerEncLabelModel.from_pretrained(repo, map_location=self.dev).eval()
        sm = self.m.sortformer_modules
        sm.spkcache_len, sm.fifo_len, sm.chunk_len, sm.chunk_right_context, sm.spkcache_update_period = config
        sm._check_streaming_parameters()
        self.m.streaming_mode = True
        self.config = config
        self.n_spk = sm.n_spk
        hop = float(self.m._cfg.preprocessor.window_stride)
        self.out_factor = int(getattr(self.m, "output_subsampling_factor", self.m.encoder.subsampling_factor))
        self.frame_s = round(self.out_factor * hop, 4)  # output frame (10 ms on high-resolution models)

    def params(self) -> int:
        return sum(p.numel() for p in self.m.parameters())

    def latency_ms(self) -> tuple[float, float, float]:
        """(chunk_ms, lookahead_ms, algorithmic_latency_ms) = chunk + right context, as on the model card."""
        c, rc = self.config[2], self.config[3]
        return c * STEP_S * 1000, rc * STEP_S * 1000, (c + rc) * STEP_S * 1000

    @torch.no_grad()
    def stream(self, x: np.ndarray):
        """Returns probs (T, n_spk) at self.frame_s, per-step compute times (s), and per-step output frame counts."""
        m, dev = self.m, self.dev
        sig = torch.from_numpy(x.astype(np.float32))[None].to(dev)
        ln = torch.tensor([sig.shape[1]], device=dev)
        feat, feat_len = m.process_signal(audio_signal=sig, audio_signal_length=ln)
        feat = feat[:, :, : feat_len.max()]
        sm = m.sortformer_modules
        state = sm.init_streaming_state(batch_size=1, async_streaming=m.async_streaming, device=dev)
        total = torch.zeros((1, 0, sm.n_spk), device=dev)
        offset = torch.zeros((1,), dtype=torch.long, device=dev)
        times, n_out = [], []
        for _, chunk, flen, lo, ro in sm.streaming_feat_loader(feat_seq=feat, feat_seq_length=feat_len, feat_seq_offset=offset):
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            prev = total.shape[1]
            state, total = m.forward_streaming_step(processed_signal=chunk, processed_signal_length=flen,
                                                    streaming_state=state, total_preds=total,
                                                    left_offset=lo, right_offset=ro)
            _ = total[:, prev:].cpu()  # host copy = output ready
            times.append(time.perf_counter() - t0)
            n_out.append(total.shape[1] - prev)
        n_frames = int(np.ceil(feat.shape[2] / self.out_factor))  # as in NeMo forward_streaming
        return total[0, :n_frames].float().cpu().numpy(), np.array(times), np.array(n_out)

    def run(self, x: np.ndarray, enroll: np.ndarray, threshold: float = 0.5):
        """Enrollment prefeed. Returns target segments (mixture time), channel, step times, outputs per step, skip frames."""
        gap = np.zeros(int(0.3 * SR), np.float32)
        probs, times, n_out = self.stream(np.concatenate([enroll, gap, x]).astype(np.float32))
        f = self.frame_s
        n_enr = int(round((len(enroll) / SR) / f))
        n_skip = int(round(((len(enroll) + len(gap)) / SR) / f))
        ch = int(np.argmax(probs[:n_enr].mean(axis=0)))
        act = probs[n_skip:, ch] > threshold
        segs, start = [], None
        for i, a in enumerate(act):
            if a and start is None:
                start = i
            if not a and start is not None:
                segs.append([round(start * f, 3), round(i * f, 3)])
                start = None
        if start is not None:
            segs.append([round(start * f, 3), round(len(act) * f, 3)])
        return segs, ch, times, n_out, n_skip, probs


def download(repo: str) -> str:
    """Fetch the .nemo file into the HF cache (outside the timed load)."""
    from huggingface_hub import snapshot_download

    from huggingface_hub import list_repo_files

    has_nemo = any(f.endswith(".nemo") for f in list_repo_files(repo))
    pats = ["*.nemo", "*.json", "*.md"] if has_nemo else ["config.yaml", "*.safetensors", "*.md"]
    return snapshot_download(repo, allow_patterns=pats)


def disk_paths(repo: str) -> list:
    from pathlib import Path

    d = Path(download(repo))
    nemo = list(d.glob("*.nemo"))
    return nemo or list(d.glob("*.safetensors"))  # the model actually loaded (.nemo when the repo has one)


def nemo_version() -> str:
    import nemo

    return nemo.__version__
