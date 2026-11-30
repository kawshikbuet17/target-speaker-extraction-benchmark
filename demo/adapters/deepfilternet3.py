from _generic import Enhance

META = {"name": 'DeepFilterNet3 (noise suppression)', "kind": 'offline', "approach": 'enhance', "device": 'cuda', "gpu_mb": 500,
        "latency": '~40 ms (model)', "license": 'MIT/Apache-2.0', "about": 'Removes noise, not other voices. No enrollment.',
        "options": {}}

class Adapter(Enhance):
    def __init__(self, device):
        super().__init__(device)
        import dfn_lib as D
        self.D = D
        self.m, self.st = D.load(device)
        self.info = {"name": META["name"], "kind": "offline", "approach": "enhance", "needs_enroll": False}

    def fn(self, x):
        return self.D.enhance(self.m, self.st, x)
