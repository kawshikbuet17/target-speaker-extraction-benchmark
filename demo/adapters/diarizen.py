from _generic import GATE_OPTIONS, DiarGate

META = {"speakers": 'up to 20 (config)', "name": 'DiariZen (Base)', "kind": 'offline', "approach": 'gate', "modes": {"hard": {}, "soft": {}}, "device": 'cuda', "gpu_mb": 6800,
        "latency": 'whole segment', "license": 'CC BY-NC 4.0', "about": "WavLM + Conformer EEND diarizer + enrollment pick. Large needs ~13.5 GB (pick 'large' only if the GPU is free).",
        "options": {**GATE_OPTIONS, "variant": {"label": "model", "type": "select", "choices": ["base", "large"], "default": "base"}}}

class Adapter(DiarGate):
    def __init__(self, device, tau=0.0, variant="base"):
        super().__init__(device, tau)
        self.variant = variant
        import dz_lib as L
        self.p = L.Pipe(device, self.variant)
        self.info = {"name": META["name"], "kind": "offline", "approach": "gate", "needs_enroll": False,
                     "note": "with an enrollment: keeps the closest speaker (hard); without: returns every speaker (soft)"}

    def run_fn(self, x, e):
        return self.p.run(x, e)
