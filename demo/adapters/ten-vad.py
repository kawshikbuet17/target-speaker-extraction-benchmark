import numpy as np

from _generic import VAD_OPTIONS, VadStream

META = {"name": 'TEN-VAD', "kind": 'stream', "approach": 'vad', "device": 'cpu', "gpu_mb": 0,
        "latency": '16 ms', "license": 'Apache-2.0 + non-compete', "about": 'Tiny native VAD, 16 ms hop; any speaker (no enrollment).',
        "options": VAD_OPTIONS}

class Adapter(VadStream):
    hop = 256

    def __init__(self, device, threshold=0.5):
        super().__init__(device, threshold)
        import tenvad_lib  # noqa: F401  (preloads libc++)
        from ten_vad import TenVad
        self.TenVad = TenVad
        self.info = {"name": META["name"], "kind": "stream", "approach": "vad", "needs_enroll": False, "chunk_ms": 16, "latency_ms": 16}

    def reset(self):
        self.v = self.TenVad(self.hop, self.thr)

    def step(self, fr):
        p, _ = self.v.process(np.ascontiguousarray(np.clip(fr * 32768, -32768, 32767).astype(np.int16)))
        return p
