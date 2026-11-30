from _generic import GATE_OPTIONS, DiarGate

META = {"name": 'sherpa-onnx diarization', "kind": 'offline', "approach": 'gate', "device": 'cpu', "gpu_mb": 0,
        "latency": 'whole segment', "license": 'Apache-2.0', "about": 'ONNX pyannote segmentation + 3D-Speaker embedding on CPU + enrollment pick.',
        "options": GATE_OPTIONS}

class Adapter(DiarGate):
    def __init__(self, device, tau=0.0):
        super().__init__(device, tau)
        import sherpa_lib as L
        self.p = L.Diarizer(threads=4)
        self.info = {"name": META["name"], "kind": "offline", "approach": "gate", "needs_enroll": True}

    def run_fn(self, x, e):
        return self.p.run(x, e)
