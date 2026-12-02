#!/usr/bin/env python
"""Model worker for the demo UI. Runs inside a model's own venv (cwd = models/<slug>) and loads one adapter
(demo/adapters/<slug>.py). Talks to the server over stdin/stdout.

Message format (both directions): one JSON header line, then `nbytes` raw bytes (float32 PCM, 16 kHz mono) if the
header has "nbytes" > 0. Requests: {"op": "load"|"enroll"|"start"|"push"|"finish"|"offline"|"ping"}.
Replies: {"ok": true, ...result fields} or {"ok": false, "error": "..."}; an "audio" result is sent as bytes.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
import traceback

import numpy as np

_out = sys.stdout.buffer
sys.stdout = sys.stderr  # anything printed by model code goes to the log, never into the protocol stream


def read_msg():
    line = sys.stdin.buffer.readline()
    if not line:
        return None, None
    hdr = json.loads(line)
    n = int(hdr.get("nbytes", 0))
    data = sys.stdin.buffer.read(n) if n else b""
    pcm = np.frombuffer(data, dtype=np.float32).copy() if n else None
    return hdr, pcm


def _jsonable(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


def send(res: dict):
    res = dict(res)
    audio = res.pop("audio", None)
    data = b""
    if audio is not None:
        data = np.ascontiguousarray(np.asarray(audio, dtype=np.float32)).tobytes()
    res["nbytes"] = len(data)
    _out.write((json.dumps(_jsonable(res)) + "\n").encode())
    if data:
        _out.write(data)
    _out.flush()


def load_adapter(path: str):
    spec = importlib.util.spec_from_file_location("demo_adapter", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    adapter_path, device = sys.argv[1], sys.argv[2]
    sys.path.insert(0, os.getcwd())  # the model folder: its *_lib.py files
    # shared helpers (_base.py, _generic.py, _sortformer.py) live in their own folder, so no adapter file name
    # (e.g. adapters/voxlock.py) can shadow the model's own package
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "adapter_lib"))
    from tsebench_common.paths import setup_caches

    setup_caches()
    mod = load_adapter(adapter_path)
    a = None
    while True:
        hdr, pcm = read_msg()
        if hdr is None:
            break
        op = hdr["op"]
        t0 = time.perf_counter()
        try:
            if op == "ping":
                res = {}
            elif op == "load":
                a = mod.Adapter(device, **(hdr.get("options") or {}))
                res = {"info": getattr(a, "info", {})}
            elif op == "enroll":
                res = a.enroll(pcm) or {}
            elif op == "clear_enroll":  # soft mode: forget any enrollment
                a.enroll_x = None
                res = {}
            elif op == "start":
                res = a.start() or {}
            elif op == "push":
                res = a.push(pcm) or {}
            elif op == "finish":
                res = a.finish() or {}
            elif op == "offline":
                a.preview = bool(hdr.get("preview"))  # rolling re-runs: skip writing per-speaker files
                try:
                    res = a.offline(pcm) or {}
                finally:
                    a.preview = False
            else:
                raise ValueError(f"unknown op {op}")
            res = {"ok": True, "op": op, "compute_ms": round((time.perf_counter() - t0) * 1000, 2), **res}
        except Exception as e:  # report and keep serving
            traceback.print_exc()
            res = {"ok": False, "op": op, "error": f"{type(e).__name__}: {e}"}
        send(res)


if __name__ == "__main__":
    main()
