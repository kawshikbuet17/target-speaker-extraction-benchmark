from _base import Base, mask_audio
from _generic import need_enroll

META = {"name": 'VAD + speaker verification (Silero + CAM++)', "kind": 'offline', "approach": 'gate', "device": 'cuda', "gpu_mb": 300,
        "latency": '~1 s block', "license": 'Apache-2.0 / MIT', "about": 'Speech blocks from Silero VAD, kept when CAM++ cosine to the enrollment >= threshold.',
        "options": {"threshold": {"label": "cosine threshold", "type": "number", "min": 0.0, "max": 1.0, "step": 0.05, "default": 0.5}}}

class Adapter(Base):
    def __init__(self, device, threshold=0.5):
        super().__init__(device)
        import gate_lib as L
        self.g = L.Gate(device, threshold=float(threshold))
        self.info = {"name": META["name"], "kind": "offline", "approach": "gate", "needs_enroll": True}

    def offline(self, x):
        acc, blocks, _, _ = self.g.run(x, need_enroll(self))
        acc = [[round(float(s), 3), round(float(e), 3)] for s, e in acc]
        return {"segments": acc, "audio": mask_audio(x, acc),
                "speakers": [[round(s, 3), round(e, 3), f"cos {sc:.2f}"] for s, e, sc in blocks]}
