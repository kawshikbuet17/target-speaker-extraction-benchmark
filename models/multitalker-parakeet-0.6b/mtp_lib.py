"""NVIDIA multitalker-parakeet-streaming-0.6b-v1 (one ASR instance per speaker, driven by Streaming Sortformer v2.1)
as a target-speaker ASR with enrollment prefeed. Follows the model card's "Method 1" (NeMo SpeakerTaggedASR +
CacheAwareStreamingAudioBuffer), NeMo Speech @ 085f576.

The enrollment clip, 0.3 s of silence, then the mixture are streamed as one session. The target speaker is the
speaker label whose sentences cover the enrollment part most; the transcript is that speaker's words after it.
Output segments carry start/end times only (one segment per streaming update here), so words are spread evenly
over each segment for timing.
"""
from __future__ import annotations

import importlib.util
import logging
import os
import tempfile
import time

import numpy as np
import soundfile as sf
import torch

from tsebench_common.paths import repo_root

SR = 16000
GAP_S = 0.3
ASR_REPO = "nvidia/multitalker-parakeet-streaming-0.6b-v1"
DIAR_REPO = "nvidia/diar_streaming_sortformer_4spk-v2.1"


def snapshot(repo: str, pats):
    from huggingface_hub import snapshot_download

    return snapshot_download(repo, allow_patterns=pats)


def _cfg_class():
    """MultitalkerTranscriptionConfig dataclass shipped in the model repo (plain dataclass; read before use)."""
    p = os.path.join(snapshot(ASR_REPO, ["*.nemo", "*.py", "*.md"]), "multitalker_transcript_config.py")
    spec = importlib.util.spec_from_file_location("multitalker_transcript_config", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.MultitalkerTranscriptionConfig


def _t4_attention(dev):
    """Same T4 workaround as ../nemotron3-diarization/sortformer_lib.py: NeMo's compiled FlexAttention does not fit
    pre-Ampere shared memory; use SDPA under the same mask (eager flex_attention if a score_mod is present)."""
    if dev.type != "cuda" or torch.cuda.get_device_capability(dev)[0] >= 8:
        return False
    import torch.nn.functional as F
    from torch.nn.attention.flex_attention import create_mask, flex_attention
    from nemo.collections.asr.modules import transformer_encoder_utils as tu

    cache = {}

    def sdpa(q, k, v, block_mask=None, score_mod=None):
        if score_mod is not None:
            return flex_attention(q, k, v, block_mask=block_mask, score_mod=score_mod)
        if block_mask is None:
            return F.scaled_dot_product_attention(q, k, v)
        key = (id(block_mask), q.shape[0], q.shape[-2], k.shape[-2])
        if cache.get("key") != key:
            mask = create_mask(block_mask.mask_mod, q.shape[0], 1, q.shape[-2], k.shape[-2], device=q.device)
            valid = mask.any(dim=-1, keepdim=True)
            cache.update(key=key, mask=mask | ~valid, valid=valid, ref=block_mask)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=cache["mask"])
        return torch.where(cache["valid"], out, 0.0)

    tu._get_flex_attention = lambda x: sdpa
    return "sdpa"


class MTP:
    def __init__(self, device: str):
        from omegaconf import OmegaConf
        from nemo.collections.asr.models import ASRModel, SortformerEncLabelModel
        from nemo.utils import logging as nlog

        nlog.setLevel(logging.ERROR)
        self.dev = torch.device("cuda:0" if device == "cuda" else "cpu")
        self.t4_shim = _t4_attention(self.dev)
        self.Cfg = _cfg_class()
        self.diar = SortformerEncLabelModel.from_pretrained(DIAR_REPO).eval().to(self.dev)
        self.asr = ASRModel.from_pretrained(ASR_REPO).eval().to(self.dev)
        cfg = OmegaConf.structured(self.Cfg())
        cfg.log = False
        cfg.print_time = False
        cfg.colored_text = False
        # New output segment on every update (default 30 s gap). Changes only how the text is split into timed
        # segments, not the ASR, and gives word times at about one streaming step (1.12 s).
        cfg.sent_break_sec = 0.0
        if self.dev.type != "cuda":
            cfg.device = "cpu"
            cfg.cuda = -1
            cfg.use_amp = False
        self.cfg = cfg
        self.diar = self.Cfg.init_diar_model(cfg, self.diar)
        self.tmp = repo_root() / "cache" / "tmp_mtp"
        self.tmp.mkdir(parents=True, exist_ok=True)

    def params(self) -> dict:
        n = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
        return {"asr": n(self.asr), "diar": n(self.diar)}

    def _stream(self, wav: str):
        from nemo.collections.asr.parts.utils.multispk_transcribe_utils import SpeakerTaggedASR
        from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer

        cfg, asr, diar = self.cfg, self.asr, self.diar
        buf = CacheAwareStreamingAudioBuffer(model=asr, online_normalization=cfg.online_normalization,
                                             pad_and_drop_preencoded=cfg.pad_and_drop_preencoded)
        buf.append_audio_file(audio_filepath=wav, stream_id=-1)
        cfg.audio_file = wav
        streamer = SpeakerTaggedASR(cfg, asr, diar)
        times = []
        for step, (chunk, lens) in enumerate(iter(buf)):
            drop = 0 if step == 0 and not cfg.pad_and_drop_preencoded else asr.encoder.streaming_cfg.drop_extra_pre_encoded
            if self.dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode(), torch.amp.autocast(self.dev.type, enabled=cfg.use_amp):
                streamer.perform_parallel_streaming_stt_spk(step_num=step, chunk_audio=chunk, chunk_lengths=lens,
                                                            is_buffer_empty=buf.is_buffer_empty(),
                                                            drop_extra_pre_encoded=drop)
            if self.dev.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        segs = streamer.generate_seglst_dicts_from_parallel_streaming(samples=[{"audio_filepath": wav}])
        return list(segs), np.array(times)

    def run(self, x: np.ndarray, enroll: np.ndarray):
        """Returns target transcript, words [[word, speaker, start, end]] (mixture time), target, step times, offset."""
        sig = np.concatenate([enroll, np.zeros(int(GAP_S * SR), np.float32), x]).astype(np.float32)
        with tempfile.TemporaryDirectory(dir=self.tmp) as td:
            wav = os.path.join(td, "session.wav")
            sf.write(wav, sig, SR)
            segs, times = self._stream(wav)
        off = len(enroll) / SR + GAP_S
        enr_end = len(enroll) / SR
        own, words = {}, []
        for s in segs:
            st, en, spk = float(s["start_time"]), float(s["end_time"]), str(s["speaker"])
            ov = max(0.0, min(en, enr_end) - st)
            if ov > 0:
                own[spk] = own.get(spk, 0.0) + ov
            ws = s["words"].split()
            step = (en - st) / max(1, len(ws))
            for i, w in enumerate(ws):
                ws_, we_ = st + i * step, st + (i + 1) * step
                if (ws_ + we_) / 2 >= off:
                    words.append([w, spk, round(ws_ - off, 3), round(we_ - off, 3)])
        target = max(own, key=own.get) if own else None
        text = " ".join(w for w, spk, _, _ in words if spk == target)
        return text, words, target, times, off
