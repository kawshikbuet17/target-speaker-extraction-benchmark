from _generic import EMBED_OPTIONS, EmbedStream

META = {"name": 'ReDimNet2', "kind": 'stream', "approach": 'embedding', "device": 'cuda', "gpu_mb": 300,
        "latency": 'window length', "license": 'MIT', "about": 'Cosine of sliding windows to the enrollment.',
        "options": {**EMBED_OPTIONS, "size": {"label": "model", "type": "select", "choices": ["b0", "b2", "b6"], "default": "b6"}}}

class Adapter(EmbedStream):
    def __init__(self, device, win_s=1.5, hop_s=0.5, threshold=0.45, size="b6"):
        super().__init__(device, win_s, hop_s, threshold)
        import redimnet2_lib as L
        self.L, self.dev = L, device
        self.m = L.load(size, device)
        self.info = {"name": META["name"], "kind": "stream", "approach": "embedding", "needs_enroll": True,
                     "chunk_ms": hop_s * 1000, "latency_ms": win_s * 1000}

    def emb(self, x):
        return self.L.embed(self.m, x, self.dev)
