from _generic import Extract

META = {"name": 'ClearerVoice SpEx+ (WSJ0-2mix, 8 kHz)', "kind": 'offline', "approach": 'extract', "device": 'cuda', "gpu_mb": 2500,
        "latency": 'whole segment', "license": 'Apache-2.0', "about": 'Audio-only SpEx+; fails on real calls in the benchmark (kept for comparison).',
        "options": {}}

class Adapter(Extract):
    def __init__(self, device):
        super().__init__(device)
        import cvs_lib as C
        self.C = C
        self.m = C.load(device)
        self.info = {"name": META["name"], "kind": "offline", "approach": "extract", "needs_enroll": True}

    def fn(self, x, e):
        return self.C.extract16(self.m, x, e)
