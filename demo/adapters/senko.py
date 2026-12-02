from _generic import GATE_OPTIONS, DiarGate

META = {"speakers": 'no fixed limit (clustering)', "name": 'Senko', "kind": 'offline', "approach": 'gate', "modes": {"hard": {}, "soft": {}}, "device": 'cuda', "gpu_mb": 1500,
        "latency": 'whole segment', "license": 'MIT', "about": 'Fast pyannote-VAD + CAM++ clustering pipeline + enrollment pick.',
        "options": GATE_OPTIONS}

class Adapter(DiarGate):
    def __init__(self, device, tau=0.0):
        super().__init__(device, tau)
        import senko_lib as L
        self.p = L.Pipe(device)
        self.info = {"name": META["name"], "kind": "offline", "approach": "gate", "needs_enroll": False,
                     "note": "with an enrollment: keeps the closest speaker (hard); without: returns every speaker (soft)"}

    def run_fn(self, x, e):
        segs, sims, _ = self.p.run(x, e)
        return segs, sims
