from _base import Base, mask_audio

META = {"name": 'pyannote segmentation-3.0 (as VAD)', "kind": 'offline', "approach": 'vad', "device": 'cuda', "gpu_mb": 300,
        "latency": '10 s window', "license": 'MIT (gated: HF_TOKEN)', "about": 'Speech segments; any speaker (no enrollment).',
        "options": {}}

class Adapter(Base):
    def __init__(self, device):
        super().__init__(device)
        import seg_lib as L
        self.L = L
        self.v, _ = L.load(device)  # (pipeline, model)
        self.info = {"name": META["name"], "kind": "offline", "approach": "vad", "needs_enroll": False}

    def offline(self, x):
        segs = self.L.speech_segments(self.v, x)
        return {"segments": segs, "audio": mask_audio(x, segs)}
