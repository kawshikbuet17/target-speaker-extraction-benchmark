import numpy as np

from _base import Base

META = {"name": 'Hush (voice isolation, CPU)', "kind": 'stream', "approach": 'enhance', "device": 'cpu', "gpu_mb": 0,
        "latency": '20 ms', "license": 'Apache-2.0', "about": 'Streaming background-voice/noise suppressor; no enrollment (keeps the dominant near voice).',
        "options": {"atten_lim_db": {"label": "max attenuation (dB)", "type": "number", "min": 6, "max": 100, "step": 2, "default": 100}}}

class Adapter(Base):
    DELAY = 160

    def __init__(self, device, atten_lim_db=100):
        super().__init__(device)
        import hush_lib as H
        self.nc = H.load(float(atten_lim_db))
        self.F = self.nc.frame_length
        self.info = {"name": META["name"], "kind": "stream", "approach": "enhance", "needs_enroll": False,
                     "chunk_ms": self.F / 16, "latency_ms": 20}

    def start(self):
        self.nc.reset()
        self.pend = np.zeros(0, np.float32)
        self.n_in = 0
        self.n_out = 0
        return {}

    def push(self, x):
        self.pend = np.concatenate([self.pend, np.asarray(x, np.float32)])
        outs = []
        while len(self.pend) >= self.F:
            fr, self.pend = self.pend[: self.F], self.pend[self.F:]
            outs.append(np.asarray(self.nc.process_frame(fr), np.float32))
        if not outs:
            return {}
        y = np.concatenate(outs)
        drop = max(0, self.DELAY - self.n_in)  # first output samples are the model delay
        self.n_in += len(y)
        y = y[drop:]
        t0 = self.n_out / 16000
        self.n_out += len(y)
        return {"t0": round(t0, 3), "audio": y}

    def finish(self):
        return self.push(np.zeros(self.F + self.DELAY, np.float32)) if self.n_in else {}

    def offline(self, x):
        from _base import stream_offline
        return stream_offline(self, x)
