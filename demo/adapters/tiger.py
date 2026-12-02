from _generic import SEP_OPTIONS, SepStream

META = {"speakers": 'exactly 2 (always outputs 2 tracks)', "name": 'TIGER (separation, 2 speakers)', "kind": 'stream', "approach": 'separate', "device": 'cuda', "gpu_mb": 2500,
        "latency": 'hop + model (≈2.3 s)', "license": 'Apache-2.0', "about": 'Tiny separator (under 1M params). Live: separates the last few seconds every hop and keeps each speaker in the same colour.',
        "options": SEP_OPTIONS}


class Adapter(SepStream):
    def __init__(self, device, hop_s=2.0, ctx_s=4.0):
        import tiger_lib as L
        m = L.load(device)
        super().__init__(device, lambda w: L.separate(m, w, device), 2, hop_s, ctx_s)
        self.info = {"name": META["name"], "kind": "stream", "approach": "separate", "needs_enroll": False,
                     "latency_ms": int(float(hop_s) * 1000), "chunk_ms": int(float(hop_s) * 1000), "frame_ms": 20}
