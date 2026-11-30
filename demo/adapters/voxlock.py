"""VoxLock: native streaming target-speaker extraction on CPU (40 ms pushes)."""
import numpy as np

from _base import SR, Base


META = {"name": "VoxLock (int8, CPU)", "kind": "stream", "approach": "extract", "device": "cpu", "gpu_mb": 0,
        "latency": "64 ms", "license": "Apache-2.0",
        "options": {"precision": {"label": "precision", "type": "select", "choices": ["int8", "int8-full", "fp16", "fp32"], "default": "int8"},
                    "threads": {"label": "CPU threads", "type": "number", "min": 1, "max": 16, "step": 1, "default": 1}}, "about": "Streaming target-speaker extraction on CPU, 40 ms chunks."}

class Adapter(Base):
    def __init__(self, device: str, precision: str = "int8", threads: int = 1):
        super().__init__(device)
        import vlk_lib as V

        self.V = V
        self.vl = V.load(precision, threads=int(threads))
        self.info = {"name": f"VoxLock {precision} (CPU, {int(threads)} thread)", "kind": "stream", "approach": "extract",
                     "needs_enroll": True, "chunk_ms": 40, "latency_ms": 64, "device": "cpu"}

    def start(self):
        if self.enroll_x is None:
            raise ValueError("record or upload an enrollment first")
        self.st = self.vl.stream(self.enroll_x)
        self.n_out = 0
        return {}

    def push(self, x: np.ndarray):
        y = self.st.push(np.asarray(x, np.float32))
        t0 = self.n_out / SR
        self.n_out += len(y)
        return {"t0": round(t0, 3), "audio": y} if len(y) else {}

    def finish(self):
        y = self.st.flush()
        t0 = self.n_out / SR
        self.n_out += len(y)
        return {"t0": round(t0, 3), "audio": y} if len(y) else {}

    def offline(self, x: np.ndarray):
        from _base import stream_offline

        return stream_offline(self, x, chunk_s=0.04)
