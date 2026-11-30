from _generic import EMBED_OPTIONS, EmbedStream

META = {"name": 'WeSpeaker SimAM-ResNet (VoxBlink2)', "kind": 'stream', "approach": 'embedding', "device": 'cuda', "gpu_mb": 600,
        "latency": 'window length', "license": 'Apache-2.0', "about": 'Cosine of sliding windows to the enrollment.',
        "options": {**EMBED_OPTIONS, "variant": {"label": "model", "type": "select", "choices": ["r34", "r100"], "default": "r34"}}}

class Adapter(EmbedStream):
    def __init__(self, device, win_s=1.5, hop_s=0.5, threshold=0.45, variant="r34"):
        super().__init__(device, win_s, hop_s, threshold)
        import wsv_lib as L
        self.L = L
        self.m = L.load(variant, device)
        self.info = {"name": META["name"], "kind": "stream", "approach": "embedding", "needs_enroll": True,
                     "chunk_ms": hop_s * 1000, "latency_ms": win_s * 1000}

    def emb(self, x):
        return self.L.embed(self.m, x)
