from _generic import Extract

META = {"name": 'TD-SpeakerBeam (ESPnet) + RawNet3', "kind": 'offline', "approach": 'extract', "device": 'cuda', "gpu_mb": 3200,
        "latency": 'whole segment', "license": 'CC-BY-4.0', "about": 'Time-domain SpeakerBeam trained on wsj0-2mix; does not generalise (kept for comparison).',
        "options": {}}

class Adapter(Extract):
    def __init__(self, device):
        super().__init__(device)
        import tdsb_lib as T
        self.m = T.TDSB(device)
        self.info = {"name": META["name"], "kind": "offline", "approach": "extract", "needs_enroll": True}

    def fn(self, x, e):
        return self.m.extract(x, e)
