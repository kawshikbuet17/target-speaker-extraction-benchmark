from _base import Base, mask_audio
from _generic import need_enroll

META = {"speakers": 'up to 20 (diart default)', "name": 'diart + enrollment prefeed', "kind": 'offline', "approach": 'gate', "device": 'cuda', "gpu_mb": 300,
        "latency": '0.5 s (model)', "license": 'MIT + CC-BY-4.0', "about": 'Online clustering diarizer (5 s window, 0.5 s step); enrollment fed first; needs HF_TOKEN.',
        "options": {}}

class Adapter(Base):
    def __init__(self, device):
        super().__init__(device)
        import diart_lib as L
        self.g = L.Gate(device)
        self.info = {"name": META["name"], "kind": "offline", "approach": "gate", "needs_enroll": True}

    def offline(self, x):
        segs, tgt, _, labels = self.g.run(x, need_enroll(self))
        segs = [[round(float(s), 3), round(float(e), 3)] for s, e in segs]
        return {"segments": segs, "target": str(tgt), "audio": mask_audio(x, segs), "notes": [f"speakers: {labels}"]}
