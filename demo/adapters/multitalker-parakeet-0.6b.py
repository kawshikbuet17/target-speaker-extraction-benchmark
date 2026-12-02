from _base import Base, mask_audio
from _generic import need_enroll

META = {"speakers": 'up to 4 (Sortformer v2.1 inside)', "name": 'Multitalker Parakeet 0.6B + Sortformer (TS-ASR)', "kind": 'offline', "approach": 'ts-asr', "modes": {"hard": {}, "soft": {}}, "device": 'cuda', "gpu_mb": 6000,
        "latency": '1.12 s (model)', "license": 'NVIDIA Open Model License', "about": "One Parakeet instance per speaker; enrollment fed first; keeps the user's transcript.",
        "options": {}}

class Adapter(Base):
    def __init__(self, device):
        super().__init__(device)
        import mtp_lib as M
        self.m = M.MTP(device)
        self.info = {"name": META["name"], "kind": "offline", "approach": "ts-asr", "needs_enroll": False}

    def offline(self, x):
        import numpy as np
        from _base import gated_tracks
        if self.enroll_x is None:  # soft: speaker-tagged words for everyone, no target
            text, words, _, _, _ = self.m.run(x, np.zeros(0, np.float32))
            spk = [[s, e, k] for w, k, s, e in words if s is not None]
            return {"words": words, "speakers": spk, "tracks": gated_tracks(x, spk), "audio": x,
                    "transcript": " ".join(f"[{k}] {w}" for w, k, s, e in words)}
        text, words, tgt, _, _ = self.m.run(x, self.enroll_x)
        segs = [[s, e] for w, k, s, e in words if k == tgt]
        return {"transcript": text, "words": words, "target": tgt, "segments": segs, "audio": mask_audio(x, segs)}
