"""sherpa-onnx offline diarization (pyannote segmentation-3.0 ONNX + CAM++ VoxCeleb ONNX) + enrollment pick."""
from __future__ import annotations

import numpy as np
import sherpa_onnx

from tsebench_common.paths import repo_root

C = repo_root() / "cache" / "sherpa-onnx"
SEG = C / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
EMB = C / "3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx"
SR = 16000


class Diarizer:
    def __init__(self, threads: int = 1, cluster_threshold: float = 0.5):
        cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(SEG), window_shift_ratio=0.1),
                num_threads=threads),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(EMB), num_threads=threads),
            clustering=sherpa_onnx.FastClusteringConfig(num_clusters=-1, threshold=cluster_threshold),
            min_duration_on=0.3, min_duration_off=0.5)
        assert cfg.validate(), "missing model files: run setup.sh"
        self.sd = sherpa_onnx.OfflineSpeakerDiarization(cfg)
        self.ext = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(EMB), num_threads=threads))

    def embed(self, x: np.ndarray) -> np.ndarray:
        st = self.ext.create_stream()
        st.accept_waveform(SR, x.astype(np.float32))
        st.input_finished()
        e = np.asarray(self.ext.compute(st), dtype=np.float32)
        return e / (np.linalg.norm(e) + 1e-9)

    def run(self, x: np.ndarray, enroll: np.ndarray, max_spk_audio_s: float = 20.0):
        """Returns diarization [(s, e, spk)] and cosine per speaker to the enrollment."""
        res = self.sd.process(x.astype(np.float32)).sort_by_start_time()
        segs = [(float(r.start), float(r.end), int(r.speaker)) for r in res]
        e_ref = self.embed(enroll)
        sims = {}
        for spk in sorted({s[2] for s in segs}):
            parts = [x[int(s * SR):int(e * SR)] for s, e, k in segs if k == spk]
            a = np.concatenate(parts)[: int(max_spk_audio_s * SR)]
            if len(a) >= SR // 2:
                sims[spk] = float(np.dot(e_ref, self.embed(a)))
        return segs, sims


def pick(segs, sims, tau=None):
    """tau=None: best speaker only. Otherwise every speaker with cosine >= tau (best one if none)."""
    if not sims:
        return []
    keep = {max(sims, key=sims.get)} if tau is None else ({k for k, v in sims.items() if v >= tau} or {max(sims, key=sims.get)})
    out = []
    for s, e in sorted((s, e) for s, e, k in segs if k in keep):
        if out and s <= out[-1][1] + 0.05:
            out[-1][1] = round(max(out[-1][1], e), 3)
        else:
            out.append([round(s, 3), round(e, 3)])
    return out
