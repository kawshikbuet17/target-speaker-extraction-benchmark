from _generic import GATE_OPTIONS, DiarGate

META = {"name": 'NeMo cascaded (TitaNet + MSDD)', "kind": 'offline', "approach": 'gate', "device": 'cuda', "gpu_mb": 1900,
        "latency": 'whole segment', "license": 'Apache-2.0 code; NGC terms', "about": 'MarbleNet VAD + TitaNet + clustering + MSDD + enrollment pick.',
        "options": GATE_OPTIONS}

class Adapter(DiarGate):
    def __init__(self, device, tau=0.0):
        super().__init__(device, tau)
        import nemo_lib as L
        self.p = L.Pipe(device)
        self.info = {"name": META["name"], "kind": "offline", "approach": "gate", "needs_enroll": True}

    def run_fn(self, x, e):
        return self.p.run(x, e)
