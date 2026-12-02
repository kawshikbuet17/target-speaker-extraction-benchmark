from _base import Base, mask_audio
from _generic import need_enroll

META = {"speakers": 'up to 10 (DIHARD config)', "name": 'LS-EEND (DIHARD III) + enrollment prefeed', "kind": 'offline', "approach": 'gate', "device": 'cuda', "gpu_mb": 300,
        "latency": '~1.07 s', "license": 'no license file', "about": 'Frame-wise streaming EEND diarizer (8 kHz); enrollment fed first.',
        "options": {"threshold": {"label": "activity threshold", "type": "number", "min": 0.05, "max": 0.95, "step": 0.05, "default": 0.5}}}

class Adapter(Base):
    def __init__(self, device, threshold=0.5):
        super().__init__(device)
        import lseend_lib as L
        self.m = L.LSEEND(device)
        self.thr = float(threshold)
        self.info = {"name": META["name"], "kind": "offline", "approach": "gate", "needs_enroll": True}

    def offline(self, x):
        segs, ch, times, _, _ = self.m.run(x, need_enroll(self), threshold=self.thr)
        return {"segments": segs, "target": f"ch{ch}", "audio": mask_audio(x, segs)}
