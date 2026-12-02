import numpy as np

from _base import Base

META = {"speakers": 'exactly 2 (always outputs 2 tracks)', "name": 'MossFormer2 (separation, 2 speakers)', "kind": 'offline', "approach": 'separate', "device": 'cuda', "gpu_mb": 2000,
        "latency": '10 s window', "license": 'Apache-2.0', "about": 'Best blind separator in the soft benchmark (all-speaker SI-SDRi 11.6 dB). Separates into 2 sources, no enrollment; you hear each source below the result.',
        "options": {}}


class Adapter(Base):
    def __init__(self, device):
        super().__init__(device)
        import mf2_lib as L
        self.L = L
        self.m = L.load(device)
        self.info = {"name": META["name"], "kind": "offline", "approach": "separate", "needs_enroll": False}

    def offline(self, x):
        from _base import save_tracks
        src = np.asarray(self.L.separate(self.m, x), np.float32)
        tracks = save_tracks([s[: len(x)] for s in src], [f"spk{k}" for k in range(len(src))])
        return {"audio": src[0][: len(x)], "tracks": tracks,
                "notes": ["soft separation: 2 tracks, no enrollment (output = track 0; listen to both below)"]}
