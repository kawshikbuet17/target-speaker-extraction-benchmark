from _generic import GATE_OPTIONS, DiarGate

META = {"name": 'pyannote speaker-diarization-3.1', "kind": 'offline', "approach": 'gate', "device": 'cuda', "gpu_mb": 2900,
        "latency": 'whole segment', "license": 'MIT (gated: HF_TOKEN)', "about": 'Segmentation-3.0 + WeSpeaker + clustering; keep the speaker closest to the enrollment.',
        "options": GATE_OPTIONS}

class Adapter(DiarGate):
    def __init__(self, device, tau=0.0):
        super().__init__(device, tau)
        import pdiar_lib as L
        self.p = L.Pipe(device)
        self.info = {"name": META["name"], "kind": "offline", "approach": "gate", "needs_enroll": True}

    def run_fn(self, x, e):
        return self.p.run(x, e)
