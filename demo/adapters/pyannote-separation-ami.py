import numpy as np

from _base import Base, mask_audio
from _generic import need_enroll

META = {"name": 'pyannote separation-ami (PixIT)', "kind": 'offline', "approach": 'separate', "device": 'cuda', "gpu_mb": 3700,
        "latency": 'whole segment', "license": 'MIT (gated: HF_TOKEN)', "about": 'Joint diarization + separation; picks the source closest to the enrollment.',
        "options": {"output": {"label": "output", "type": "select", "choices": ["picked source", "gated mixture"], "default": "gated mixture"}}}

class Adapter(Base):
    def __init__(self, device, output="gated mixture"):
        super().__init__(device)
        import sep_lib as S
        self.S = S
        self.m = S.Sep(device)
        self.mode = output
        self.info = {"name": META["name"], "kind": "offline", "approach": "separate", "needs_enroll": True}

    def offline(self, x):
        src, segs, labels, sims = self.m.run(x, need_enroll(self))
        best = max(sims, key=sims.get) if sims else None
        keep = self.S.merge(segs, best) if best else []
        y = src[labels.index(best)] if (best and self.mode == "picked source") else mask_audio(x, keep)
        return {"audio": y, "segments": keep, "speakers": [[s, e, str(k)] for s, e, k in segs],
                "sims": {k: round(v, 3) for k, v in sims.items()}, "target": best, "sources": list(src)}
