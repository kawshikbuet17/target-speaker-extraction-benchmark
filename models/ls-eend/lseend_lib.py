"""LS-EEND (DIHARD III checkpoint) frame-by-frame streaming diarization with enrollment prefeed.

The enrollment clip is fed first, then the mixture. The speaker channel most active during the enrollment
part is the target; its activity over the mixture part is the gate. Based on LS-EEND/streaming_infer_dia.py
(repo commit adcdde1), with per-frame timing added.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from tsebench_common.audio import resample
from tsebench_common.paths import repo_root

HERE = Path(__file__).resolve().parent
LS = HERE / "repo" / "LS-EEND"
sys.path.insert(0, str(LS))
import hyperpyyaml  # noqa: E402
from datasets.feature import extract_fbank  # noqa: E402
from streaming_infer_dia import build_streaming_cnn, init_streaming_states  # noqa: E402
from nnet.model.onl_conformer_retention_enc_1dcnn_tfm_retention_enc_linear_non_autoreg_pos_enc_l2norm_emb_loss_mask import (  # noqa: E402
    OnlineConformerRetentionDADiarization,
)

SR_IN, SR = 16000, 8000
CKPTS = {"dih3": ("115iaEG1OZwXa9tSyScXGtWeOk9JLfpER", "spk_onl_conformer_retention_enc_dec_nonautoreg_dihard3_infer.yaml")}
CKPT_DIR = repo_root() / "cache" / "ls-eend"


def ckpt_path(name="dih3") -> Path:
    p = CKPT_DIR / f"{name}.ckpt"
    if not p.exists():
        import gdown

        CKPT_DIR.mkdir(parents=True, exist_ok=True)
        gdown.download(id=CKPTS[name][0], output=str(p), quiet=True)
    return p


class LSEEND:
    def __init__(self, device: str, name: str = "dih3"):
        self.device = torch.device("cuda:0" if device == "cuda" else "cpu")
        with open(LS / "conf" / CKPTS[name][1]) as f:
            self.cfg = hyperpyyaml.load_hyperpyyaml(f)
        c = self.cfg
        in_size = (2 * c["data"]["context_recp"] + 1) * c["data"]["feat"]["n_mels"]
        m = OnlineConformerRetentionDADiarization(n_speakers=c["data"]["num_speakers"], in_size=in_size,
                                                  **c["model"]["params"]).to(self.device)
        sd = torch.load(ckpt_path(name), map_location="cpu")
        sd = sd.get("state_dict", sd)
        sd = {(k[6:] if k.startswith("model.") else k).replace("dec.attractor_decoder.layers.", "dec.layers."): v
              for k, v in sd.items()}
        missing, unexpected = m.load_state_dict(sd, strict=False)
        self.load_warnings = {"missing": len(missing), "unexpected": len(unexpected)}
        self.model = m.eval()
        self.scnn = build_streaming_cnn(m, self.device)
        self.max_nspks = c["data"]["max_speakers"] + 2
        self.frame_s = c["data"]["feat"]["hop_length"] * c["data"]["subsampling"] / c["data"]["feat"]["sample_rate"]

    def params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def features(self, x8: np.ndarray) -> torch.Tensor:
        c = self.cfg["data"]
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            path = f.name
        try:
            sf.write(path, x8, SR)
            feat = extract_fbank(path, context_size=c["context_recp"], input_transform=c["feat_type"],
                                 frame_size=c["feat"]["win_length"], frame_shift=c["feat"]["hop_length"],
                                 subsampling=c["subsampling"])
        finally:
            os.unlink(path)
        return feat.to(self.device)

    @torch.no_grad()
    def stream(self, feat: torch.Tensor):
        """Frame-by-frame inference. Returns probs (T, n_spk) and per-input-frame compute times."""
        m, dev = self.model, self.device
        enc_states, dec_states = init_streaming_states(m, 1, dev)
        self.scnn.buffer.clear()
        self.scnn.t = 0
        preds, times, dec_t = [], [], 0
        first_out = None
        t_start = time.perf_counter()

        def step(emb_t, dec_t_local):
            e = self.scnn(emb_t.transpose(1, 2))
            if e is None:
                return None, dec_t_local
            e = e.transpose(1, 2)
            e = e / torch.norm(e, dim=-1, keepdim=True)
            att = m.dec.forward_one_step(e, dec_t_local, self.max_nspks, dec_states)
            att = att / torch.norm(att, dim=-1, keepdim=True)
            return torch.matmul(e.unsqueeze(-2), att.transpose(-1, -2)).squeeze(-2), dec_t_local + 1

        for t in range(feat.shape[0]):
            t0 = time.perf_counter()
            emb = m.enc.forward_one_step(feat[t:t + 1].unsqueeze(0), t, enc_states["ret_states"], enc_states["conv_caches"])
            y, dec_t = step(emb, dec_t)
            if y is not None:
                y = y.cpu()  # host copy = output ready
                preds.append(y)
                if first_out is None:
                    first_out = time.perf_counter() - t_start
            times.append(time.perf_counter() - t0)
        for _ in range(m.delay):
            y, dec_t = step(torch.zeros(1, 1, m.n_units, device=dev), dec_t)
            if y is not None:
                preds.append(y.cpu())
        p = torch.sigmoid(torch.cat(preds, dim=1).squeeze(0)[:, 1:]).float().numpy()
        return p, np.array(times), first_out

    def run(self, x16: np.ndarray, enroll16: np.ndarray, threshold: float = 0.5):
        """Enrollment prefeed. Returns target segments (mixture time), chosen channel, frame times, first-output s."""
        e8, x8 = resample(enroll16, SR_IN, SR), resample(x16, SR_IN, SR)
        gap = np.zeros(int(0.3 * SR), np.float32)
        feat = self.features(np.concatenate([e8, gap, x8]).astype(np.float32))
        probs, times, first_out = self.stream(feat)
        n_enr = int(round((len(e8) / SR) / self.frame_s))
        n_skip = int(round(((len(e8) + len(gap)) / SR) / self.frame_s))
        ch = int(np.argmax(probs[:n_enr].mean(axis=0)))
        act = probs[n_skip:, ch] > threshold
        segs, start = [], None
        for i, a in enumerate(act):
            if a and start is None:
                start = i
            if not a and start is not None:
                segs.append([round(start * self.frame_s, 3), round(i * self.frame_s, 3)])
                start = None
        if start is not None:
            segs.append([round(start * self.frame_s, 3), round(len(act) * self.frame_s, 3)])
        return segs, ch, times, first_out, n_skip
