import numpy as np

from _base import Base

META = {"name": 'TIGER (separation, 2 speakers)', "kind": 'offline', "approach": 'separate', "device": 'cuda', "gpu_mb": 2500,
        "latency": '10 s window', "license": 'Apache-2.0', "about": 'Separates into 2 sources (no enrollment inside); you hear each source below the result.',
        "options": {}}

class Adapter(Base):
    def __init__(self, device):
        super().__init__(device)
        import tiger_lib as T
        self.T, self.dev = T, device
        self.m = T.load(device)
        self.info = {"name": META["name"], "kind": "offline", "approach": "separate", "needs_enroll": False}

    def offline(self, x):
        src = np.asarray(self.T.separate(self.m, x, self.dev), np.float32)
        return {"audio": src[0][: len(x)], "sources": [s[: len(x)] for s in src],
                "notes": ["output = source 0; pick by ear from the sources (the benchmark picks with an ECAPA)"]}
