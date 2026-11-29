"""Generic benchmark runner used by every models/*/benchmark.py.

Protocol
  1. Quality pass: run `process(item)` once on every item; it writes outputs.
     The first call is also the warm-up.
  2. Timing: run the timing subset `repeats` (3) times, each pass timed end to end.
     Report the median pass time. RTF = median time / audio time.
  3. Streaming models return per-chunk compute times and first-output latency
     from `process`; stats come from the timed passes.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Callable

from .memory import MemoryMonitor
from .timing import Timer, chunk_stats_ms, median


def base_parser(desc: str) -> argparse.ArgumentParser:
    from .device import add_device_arg

    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--testset", default="../../data", help="test set dir (has manifest.json)")
    p.add_argument("--out", default="results/", help="results dir (results.json, results.md)")
    p.add_argument("--outputs", default="outputs/", help="model output dir (gitignored)")
    p.add_argument("--limit", type=int, default=None, help="only first N items (debug)")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--threads", type=int, default=None, help="CPU threads (default: library default)")
    add_device_arg(p)
    return p


def set_threads(n: int | None) -> int:
    """Apply a CPU thread count to torch/omp. Returns the count in effect."""
    if n:
        os.environ["OMP_NUM_THREADS"] = str(n)
        try:
            import torch

            torch.set_num_threads(n)
        except Exception:
            pass
        return n
    try:
        import torch

        return torch.get_num_threads()
    except Exception:
        return os.cpu_count()


def run(process: Callable, items: list, timing_items: list, repeats: int = 3,
        streaming: dict | None = None, log: Callable = print) -> dict:
    """Run quality pass and timed passes.

    process(item) -> None or dict with optional keys:
        "chunk_times": [seconds per chunk],
        "first_output_s": compute seconds from stream start until the first output
    streaming: {"chunk_ms": .., "lookahead_ms": ..} for streaming models, else None.
    Returns the "timing" dict (without load_time_s).
    """
    t0 = time.perf_counter()
    if not items and timing_items:
        process(timing_items[0])  # warm-up when there is no quality pass
    for i, it in enumerate(items):
        process(it)
        if (i + 1) % 10 == 0 or i + 1 == len(items):
            log(f"  quality pass {i + 1}/{len(items)}  ({time.perf_counter() - t0:.1f}s)")

    audio_s = sum(it.duration for it in timing_items)
    pass_times, chunk_times, first_outs = [], [], []
    for rep in range(repeats):
        with Timer() as tm:
            for it in timing_items:
                r = process(it) or {}
                chunk_times += r.get("chunk_times", [])
                if r.get("first_output_s") is not None:
                    first_outs.append(r["first_output_s"])
        pass_times.append(tm.elapsed)
        log(f"  timed pass {rep + 1}/{repeats}: {tm.elapsed:.3f}s for {audio_s:.1f}s audio")

    proc = median(pass_times)
    rtf = proc / audio_s if audio_s else None
    out = {
        "mode": "streaming" if streaming else "offline",
        "warmup": 1, "repeats": repeats,
        "pass_times_s": [round(x, 4) for x in pass_times],
        "total_audio_s": round(audio_s, 2),
        "total_proc_s": round(proc, 4),
        "rtf": round(rtf, 5) if rtf is not None else None,
        "rtfx": round(1 / rtf, 2) if rtf else None,
        "streaming": None,
    }
    if streaming:
        cs = chunk_stats_ms(chunk_times)
        chunk_ms = streaming["chunk_ms"]
        out["streaming"] = {
            "chunk_ms": chunk_ms,
            "lookahead_ms": streaming.get("lookahead_ms", 0),
            "algorithmic_latency_ms": streaming.get("algorithmic_latency_ms",
                                                    chunk_ms + streaming.get("lookahead_ms", 0)),
            "chunk_compute_ms": cs,
            # time until the first output exists if audio arrives in real time:
            # algorithmic latency (wait for chunk + lookahead) + compute until first output
            "first_output_latency_ms": (round(streaming.get("algorithmic_latency_ms",
                                                            chunk_ms + streaming.get("lookahead_ms", 0))
                                              + median(first_outs) * 1000, 2) if first_outs else None),
            "realtime_ok": (cs["p95"] < chunk_ms) if cs["p95"] is not None else None,
        }
    return out


def count_params(model) -> int | None:
    """Count parameters of a torch module (or list of modules)."""
    mods = model if isinstance(model, (list, tuple)) else [model]
    try:
        return int(sum(p.numel() for m in mods for p in m.parameters()))
    except Exception:
        return None


def count_onnx_params(path: str | Path) -> int | None:
    """Count initializer elements in an ONNX file."""
    try:
        import numpy as np
        import onnx

        m = onnx.load(str(path), load_external_data=False)
        return int(sum(int(np.prod(t.dims)) if len(t.dims) else 1 for t in m.graph.initializer))
    except Exception:
        return None


def disk_size_mb(paths) -> float | None:
    if isinstance(paths, (str, Path)):
        paths = [paths]
    total = 0
    for p in paths:
        p = Path(p)
        if p.is_file():
            total += p.stat().st_size
        elif p.is_dir():
            total += sum(f.stat().st_size for f in p.rglob("*") if f.is_file() and not f.is_symlink())
            # HF cache uses symlinks into blobs; count resolved targets once
            seen = set()
            for f in p.rglob("*"):
                if f.is_symlink() and f.is_file():
                    t = f.resolve()
                    if t not in seen:
                        seen.add(t)
                        total += t.stat().st_size
    return round(total / 1e6, 2) if total else None


__all__ = ["base_parser", "set_threads", "run", "count_params", "count_onnx_params", "disk_size_mb", "MemoryMonitor"]
