import numpy as np

from _base import Base, mask_audio
from _generic import need_enroll

META = {"speakers": 'up to 3 per 5 s window', "name": 'pyannote separation-ami (PixIT)', "kind": 'offline', "approach": 'separate', "modes": {"hard": {}, "soft": {}}, "device": 'cuda', "gpu_mb": 3700,
        "latency": 'whole segment', "license": 'MIT (gated: HF_TOKEN)', "about": 'Joint diarization + separation; picks the source closest to the enrollment.',
        "options": {"output": {"label": "output", "type": "select", "choices": ["picked source", "gated mixture"], "default": "gated mixture"}}}

class Adapter(Base):
    def __init__(self, device, output="gated mixture"):
        super().__init__(device)
        import sep_lib as S
        self.S = S
        self.m = S.Sep(device)
        self.mode = output
        self.info = {"name": META["name"], "kind": "offline", "approach": "separate", "needs_enroll": False}

    def offline(self, x):
        from _base import save_tracks
        if self.enroll_x is None:  # soft: every separated source is a speaker track
            src, segs, labels, _ = self.m.run(x, x[: 3 * 16000])
            return {"audio": x, "speakers": [[s, e, str(k)] for s, e, k in segs],
                    "tracks": save_tracks(list(src), labels)}
        src, segs, labels, sims = self.m.run(x, need_enroll(self))
        best = max(sims, key=sims.get) if sims else None
        keep = self.S.merge(segs, best) if best else []
        y = src[labels.index(best)] if (best and self.mode == "picked source") else mask_audio(x, keep)
        return {"audio": y, "segments": keep, "speakers": [[s, e, str(k)] for s, e, k in segs],
                "sims": {k: round(v, 3) for k, v in sims.items()}, "target": best,
                "tracks": save_tracks(list(src), labels)}
