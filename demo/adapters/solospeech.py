from _generic import Extract

META = {"name": 'SoloSpeech (generative, slow)', "kind": 'offline', "approach": 'extract', "device": 'cuda', "gpu_mb": 6500,
        "latency": 'whole segment', "license": 'CC-BY-NC-SA-4.0', "about": 'Latent diffusion TSE; about 29x slower than real time on the T4. Use short clips.',
        "options": {"steps": {"label": "diffusion steps", "type": "number", "min": 10, "max": 200, "step": 10, "default": 50},
                    "candidates": {"label": "candidates", "type": "number", "min": 1, "max": 4, "step": 1, "default": 1}}}

class Adapter(Extract):
    def __init__(self, device, steps=50, candidates=1):
        super().__init__(device)
        import solo_lib as S
        self.m = S.Solo(device, steps=int(steps), candidates=int(candidates))
        self.info = {"name": META["name"], "kind": "offline", "approach": "extract", "needs_enroll": True}

    def fn(self, x, e):
        return self.m.extract_long(x, e)
