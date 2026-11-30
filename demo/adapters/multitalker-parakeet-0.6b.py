from _base import Base, mask_audio
from _generic import need_enroll

META = {"name": 'Multitalker Parakeet 0.6B + Sortformer (TS-ASR)', "kind": 'offline', "approach": 'ts-asr', "device": 'cuda', "gpu_mb": 6000,
        "latency": '1.12 s (model)', "license": 'NVIDIA Open Model License', "about": "One Parakeet instance per speaker; enrollment fed first; keeps the user's transcript.",
        "options": {}}

class Adapter(Base):
    def __init__(self, device):
        super().__init__(device)
        import mtp_lib as M
        self.m = M.MTP(device)
        self.info = {"name": META["name"], "kind": "offline", "approach": "ts-asr", "needs_enroll": True}

    def offline(self, x):
        text, words, tgt, _, _ = self.m.run(x, need_enroll(self))
        segs = [[s, e] for w, k, s, e in words if k == tgt]
        return {"transcript": text, "words": words, "target": tgt, "segments": segs, "audio": mask_audio(x, segs)}
