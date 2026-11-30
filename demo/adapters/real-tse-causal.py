"""REAL-TSE tfmap_context_causal_100 (causal BSRNN). The repo has no streaming loop, so the demo runs it on the
whole recording when you press stop (same output a streaming loop would give)."""
from _base import Base


META = {"name": "REAL-TSE tfmap (causal)", "kind": "offline", "approach": "extract", "device": "cuda", "gpu_mb": 4000,
        "latency": "32 ms (model)", "license": "Apache-2.0",
        "options": {"variant": {"label": "checkpoint", "type": "select", "default": "tfmap_context_causal_100",
                                "choices": ["tfmap_context_causal_100", "spk_emb_causal_100", "tfmap_context_100", "spk_emb_100"]}}, "about": "Causal BSRNN with TF-map + context enrollment cue; runs on the whole recording at stop."}

class Adapter(Base):
    def __init__(self, device: str, variant: str = "tfmap_context_causal_100"):
        super().__init__(device)
        import rt_lib as C

        self.C = C
        self.m = C.load(variant, device)
        self.info = {"name": f"REAL-TSE {variant}", "kind": "offline", "approach": "extract",
                     "needs_enroll": True, "latency_ms": 32, "note": "causal model, run on the whole recording"}

    def offline(self, x):
        if self.enroll_x is None:
            raise ValueError("record or upload an enrollment first")
        return {"audio": self.C.extract(self.m, x, self.enroll_x)}
