from _generic import SEP_OPTIONS, SepStream

META = {"speakers": 'exactly 2 (always outputs 2 tracks)', "name": 'SepFormer WHAMR! 16 kHz (separation, 2 speakers)', "kind": 'stream', "approach": 'separate', "device": 'cuda', "gpu_mb": 2000,
        "latency": 'hop + model (≈2.3 s)', "license": 'Apache-2.0', "about": 'Trained on noisy, reverberant speech. Weaker than MossFormer2 on our test set (4.9 dB). Live: separates the last few seconds every hop.',
        "options": SEP_OPTIONS}


class Adapter(SepStream):
    def __init__(self, device, hop_s=2.0, ctx_s=4.0):
        import sb_lib as L
        m = L.load(device)
        super().__init__(device, lambda w: L.separate_once(m, w), 2, hop_s, ctx_s)
        self.info = {"name": META["name"], "kind": "stream", "approach": "separate", "needs_enroll": False,
                     "latency_ms": int(float(hop_s) * 1000), "chunk_ms": int(float(hop_s) * 1000), "frame_ms": 20}
