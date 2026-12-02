from _generic import GATE_OPTIONS, DiarGate

META = {"speakers": 'no fixed limit (clustering)', "name": 'diarize (PyPI)', "kind": 'offline', "approach": 'gate', "modes": {"hard": {}, "soft": {}}, "device": 'cpu', "gpu_mb": 0,
        "latency": 'whole segment', "license": 'Apache-2.0', "about": 'CPU diarization library (pyannote-style) + enrollment pick.',
        "options": GATE_OPTIONS}

class Adapter(DiarGate):
    def __init__(self, device, tau=0.0):
        super().__init__(device, tau)
        import diarize_lib as L
        self.L = L
        self.picker = L.Picker()
        self.info = {"name": META["name"], "kind": "offline", "approach": "gate", "needs_enroll": False,
                     "note": "with an enrollment: keeps the closest speaker (hard); without: returns every speaker (soft)"}

    def run_fn(self, x, e):
        import tempfile
        from _generic import temp_wav
        with tempfile.TemporaryDirectory() as td:
            keep, segs, sims = self.L.run(temp_wav(x, td), x, e, self.picker)
        return segs, sims
