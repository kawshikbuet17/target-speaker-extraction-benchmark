from _generic import Extract

META = {"name": 'USEF-TFGridNet (8 kHz)', "kind": 'offline', "approach": 'extract', "device": 'cuda', "gpu_mb": 3000,
        "latency": '8 s window', "license": 'CC BY-NC 4.0', "about": 'TF-GridNet with enrollment cross-attention; 8 s windows.',
        "options": {"variant": {"label": "checkpoint", "type": "select", "choices": ["wham!", "whamr!", "wsj0-2mix"], "default": "wham!"}}}

class Adapter(Extract):
    def __init__(self, device, variant="wham!"):
        super().__init__(device)
        import usef_lib as U
        self.U, self.dev = U, device
        self.m = U.load(device, variant)
        self.info = {"name": META["name"], "kind": "offline", "approach": "extract", "needs_enroll": True}

    def fn(self, x, e):
        return self.U.extract(self.m, x, e, self.dev)
