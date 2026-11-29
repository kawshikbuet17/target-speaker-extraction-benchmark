"""WhisperX (faster-whisper large-v3-turbo + wav2vec2 alignment + pyannote community-1 diarization) as TS-ASR:
words are assigned to speakers, and the speaker closest to the enrollment gives the target transcript.
Needs HF_TOKEN in the environment (community-1 is gated)."""
from __future__ import annotations

import numpy as np
import torch

SR = 16000
ASR_MODEL = "large-v3-turbo"


class WX:
    def __init__(self, device: str, batch_size: int = 16):
        import os

        import whisperx
        from whisperx.diarize import DiarizationPipeline

        self.wx, self.device, self.bs = whisperx, device, batch_size
        ct = "float16" if device == "cuda" else "int8"
        self.asr = whisperx.load_model(ASR_MODEL, device, compute_type=ct, language="en")
        self.align_model, self.align_meta = whisperx.load_align_model(language_code="en", device=device)
        self.diar = DiarizationPipeline(token=os.environ.get("HF_TOKEN"), device=device)

    def _emb_model(self):
        return self.diar.model._embedding

    def embed(self, x: np.ndarray) -> np.ndarray:
        e = np.asarray(self._emb_model()(torch.from_numpy(x.astype(np.float32))[None, None])).reshape(-1)
        return e / (np.linalg.norm(e) + 1e-9)

    def run(self, x: np.ndarray, enroll: np.ndarray):
        """Returns target transcript, full speaker-tagged words, cosine per speaker."""
        x = x.astype(np.float32)
        res = self.asr.transcribe(x, batch_size=self.bs, language="en")
        res = self.wx.align(res["segments"], self.align_model, self.align_meta, x, self.device,
                            return_char_alignments=False)
        diar_out = self.diar(x, return_embeddings=True)
        diar_df, spk_emb = diar_out if isinstance(diar_out, tuple) else (diar_out, None)
        res = self.wx.assign_word_speakers(diar_df, res)
        e_ref = self.embed(enroll)
        sims = {}
        for spk in sorted(set(diar_df["speaker"])):
            c = None if not spk_emb else spk_emb.get(spk)
            c = None if c is None else np.asarray(c, dtype=np.float32)
            if c is None or not np.all(np.isfinite(c)) or np.linalg.norm(c) == 0:
                rows = diar_df[diar_df["speaker"] == spk]
                parts = [x[int(r.start * SR):int(r.end * SR)] for r in rows.itertuples()]
                a = np.concatenate(parts)[: 20 * SR] if parts else np.zeros(0, np.float32)
                if len(a) < SR // 2:
                    continue
                c = self.embed(a)
            sims[spk] = float(np.dot(e_ref, c / np.linalg.norm(c)))
        words = []
        for seg in res["segments"]:
            for w in seg.get("words", []):
                words.append((w.get("word", ""), w.get("speaker"), w.get("start"), w.get("end")))
        tgt = max(sims, key=sims.get) if sims else None
        text = " ".join(w for w, s, _, _ in words if s == tgt)
        return text, words, sims, tgt
