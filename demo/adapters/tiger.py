import numpy as np

from _base import Base

META = {"speakers": 'exactly 2 (always outputs 2 tracks)', "name": 'TIGER (separation, 2 speakers)', "kind": 'offline', "approach": 'separate', "device": 'cuda', "gpu_mb": 2500,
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
        from _base import save_tracks
        src = np.asarray(self.T.separate(self.m, x, self.dev), np.float32)
        tracks = save_tracks([s[: len(x)] for s in src], [f"spk{k}" for k in range(len(src))])
        return {"audio": src[0][: len(x)], "tracks": tracks,
                "notes": ["soft separation: 2 tracks, no enrollment (output = track 0; listen to both below)"]}
