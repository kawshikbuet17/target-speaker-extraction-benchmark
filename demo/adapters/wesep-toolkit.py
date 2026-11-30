from _generic import Extract

META = {"name": 'WeSep BSRNN + ECAPA (VoxCeleb1)', "kind": 'offline', "approach": 'extract', "device": 'cuda', "gpu_mb": 4000,
        "latency": 'whole segment', "license": 'Apache-2.0 code', "about": 'Non-causal BSRNN with a frozen ECAPA speaker embedding; best SI-SDRi in the benchmark.',
        "options": {}}

class Adapter(Extract):
    def __init__(self, device):
        super().__init__(device)
        import ws_lib as C
        self.C = C
        self.m = C.load('bsrnn_ecapa_vox1', device)
        self.info = {"name": META["name"], "kind": "offline", "approach": "extract", "needs_enroll": True}

    def fn(self, x, e):
        return self.C.extract(self.m, x, e)
