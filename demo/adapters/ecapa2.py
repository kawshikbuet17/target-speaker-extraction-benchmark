from _generic import EMBED_OPTIONS, EmbedStream

META = {"name": 'ECAPA2 (slow)', "kind": 'stream', "approach": 'embedding', "device": 'cuda', "gpu_mb": 2100,
        "latency": 'window length', "license": 'CC-BY-NC-4.0', "about": 'Cosine of sliding windows to the enrollment; slow on GPU, very slow on CPU.',
        "options": EMBED_OPTIONS}

class Adapter(EmbedStream):
    def __init__(self, device, win_s=1.5, hop_s=0.5, threshold=0.45):
        super().__init__(device, win_s, hop_s, threshold)
        import ec2_lib as L
        self.L, self.dev = L, device
        self.m = L.load(device)
        self.info = {"name": META["name"], "kind": "stream", "approach": "embedding", "needs_enroll": True,
                     "chunk_ms": hop_s * 1000, "latency_ms": win_s * 1000}

    def emb(self, x):
        return self.L.embed(self.m, x, self.dev)
