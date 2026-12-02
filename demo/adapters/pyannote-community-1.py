from _generic import GATE_OPTIONS, DiarGate

META = {"speakers": 'no fixed limit (clustering)', "name": 'pyannote community-1', "kind": 'offline', "approach": 'gate', "modes": {"hard": {}, "soft": {}}, "device": 'cuda', "gpu_mb": 2000,
        "latency": 'whole segment', "license": 'CC-BY-4.0 (gated: HF_TOKEN)', "about": 'pyannote 4 community pipeline + enrollment pick.',
        "options": GATE_OPTIONS}

class Adapter(DiarGate):
    def __init__(self, device, tau=0.0):
        super().__init__(device, tau)
        import pdiar_lib as L
        self.p = L.Pipe(device)
        self.info = {"name": META["name"], "kind": "offline", "approach": "gate", "needs_enroll": False,
                     "note": "with an enrollment: keeps the closest speaker (hard); without: returns every speaker (soft)"}

    def run_fn(self, x, e):
        return self.p.run(x, e)
