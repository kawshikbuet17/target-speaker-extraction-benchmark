from _generic import GATE_OPTIONS, DiarGate

META = {"name": 'SUPlime', "kind": 'offline', "approach": 'gate', "device": 'cuda', "gpu_mb": 2000,
        "latency": 'whole segment', "license": 'see README', "about": 'WavLM segmentation + SimAM-ResNet embedding (pyannote 4) + enrollment pick.',
        "options": GATE_OPTIONS}

class Adapter(DiarGate):
    def __init__(self, device, tau=0.0):
        super().__init__(device, tau)
        import pdiar_lib as L
        self.p = L.Pipe(device)
        self.info = {"name": META["name"], "kind": "offline", "approach": "gate", "needs_enroll": True}

    def run_fn(self, x, e):
        return self.p.run(x, e)
