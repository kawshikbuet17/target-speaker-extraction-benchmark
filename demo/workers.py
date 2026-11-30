"""Start and talk to model workers (demo/worker_host.py running in each model's own .venv)."""
from __future__ import annotations

import json
import os
import subprocess
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "demo"


class Worker:
    def __init__(self, slug: str, device: str, log_path: Path | None = None, python: Path | None = None,
                 cwd: Path | None = None, adapter: Path | None = None):
        """slug = models/<slug> folder; python/cwd/adapter override it (the Whisper worker runs in eval/.venv)."""
        self.slug, self.device = slug, device
        mdir = cwd or (ROOT / "models" / slug)
        py = python or (mdir / ".venv" / "bin" / "python")
        adapter = adapter or (DEMO / "adapters" / f"{slug}.py")
        if not py.exists():
            raise FileNotFoundError(f"{slug}: no .venv (run models/{slug}/setup.sh)")
        if not adapter.exists():
            raise FileNotFoundError(f"{slug}: no demo adapter")
        log = open(log_path or (DEMO / "logs" / f"{slug}.log"), "ab")
        env = dict(os.environ)
        self.p = subprocess.Popen([str(py), "-u", str(DEMO / "worker_host.py"), str(adapter), device],
                                  cwd=str(mdir), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=env)
        self.lock = threading.Lock()

    def request(self, op: str, pcm: np.ndarray | None = None, **kw):
        """Blocking call. Returns (header dict, audio float32 array or None)."""
        data = b"" if pcm is None else np.ascontiguousarray(np.asarray(pcm, np.float32)).tobytes()
        hdr = {"op": op, "nbytes": len(data), **kw}
        with self.lock:
            if self.p.poll() is not None:
                raise RuntimeError(f"{self.slug} worker exited (code {self.p.returncode}); see demo/logs/{self.slug}.log")
            self.p.stdin.write((json.dumps(hdr) + "\n").encode())
            if data:
                self.p.stdin.write(data)
            self.p.stdin.flush()
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"{self.slug} worker died; see demo/logs/{self.slug}.log")
            res = json.loads(line)
            n = int(res.pop("nbytes", 0))
            audio = np.frombuffer(self.p.stdout.read(n), dtype=np.float32).copy() if n else None
        return res, audio

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()
