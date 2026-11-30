from _generic import Extract

META = {"name": 'SAM-Audio base (span prompt, fp16)', "kind": 'offline', "approach": 'extract', "device": 'cuda', "gpu_mb": 10000,
        "latency": 'whole segment', "license": 'SAM License', "about": 'Text/span-prompted separation; in the benchmark it extracted the wrong speaker. Needs ~10 GB GPU and HF_TOKEN.',
        "options": {"description": {"label": "text prompt", "type": "select", "choices": ["a person speaking", "a man speaking", "a woman speaking", "speech"], "default": "a person speaking"}}}

class Adapter(Extract):
    def __init__(self, device, description="a person speaking"):
        super().__init__(device)
        import sam_lib as S
        S.DESCRIPTION = description
        self.m = S.Sam(device)
        self.info = {"name": META["name"], "kind": "offline", "approach": "extract", "needs_enroll": True}

    def fn(self, x, e):
        return self.m.extract(x, e)
