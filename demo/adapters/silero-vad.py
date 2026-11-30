import numpy as np
import torch

from _generic import VAD_OPTIONS, VadStream

META = {"name": 'Silero VAD v6', "kind": 'stream', "approach": 'vad', "device": 'cpu', "gpu_mb": 0,
        "latency": '32 ms', "license": 'MIT', "about": 'Speech / no-speech per 32 ms; any speaker (no enrollment).',
        "options": VAD_OPTIONS}

class Adapter(VadStream):
    hop = 512

    def __init__(self, device, threshold=0.5):
        super().__init__(device, threshold)
        import silero_stream as L
        self.m = L.load("cpu")
        self.info = {"name": META["name"], "kind": "stream", "approach": "vad", "needs_enroll": False, "chunk_ms": 32, "latency_ms": 32}

    def reset(self):
        self.m.reset_states()

    @torch.no_grad()
    def step(self, fr):
        return float(self.m(torch.from_numpy(fr), 16000).item())
