from _base import Base, mask_audio

META = {"name": 'FireRedVAD (offline mode)', "kind": 'offline', "approach": 'vad', "device": 'cuda', "gpu_mb": 300,
        "latency": '1.6 s (model)', "license": 'Apache-2.0', "about": 'Speech segments; any speaker (no enrollment).',
        "options": {}}

class Adapter(Base):
    def __init__(self, device):
        super().__init__(device)
        import firered_lib as F
        self.F = F
        self.v = F.load_offline(device)
        self.info = {"name": META["name"], "kind": "offline", "approach": "vad", "needs_enroll": False}

    def offline(self, x):
        segs = self.F.offline(self.v, x)
        return {"segments": segs, "audio": mask_audio(x, segs)}
