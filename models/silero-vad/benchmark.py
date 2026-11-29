#!/usr/bin/env python
"""Benchmark Silero VAD v6 on the shared test set (streaming, 32 ms chunks).

Writes outputs/<id>.json (speech segments) and results/results.json + results.md.
"""
from pathlib import Path

import silero_vad
import torch

from tsebench_common import audio, bench, results
from tsebench_common.device import env_info, resolve_device
from tsebench_common.paths import setup_caches
from tsebench_common.testset import TestSet
from tsebench_common.timing import Timer
from silero_stream import CHUNK, SR, load, probs_to_segments, stream_probs

import json

p = bench.base_parser(__doc__)
a = p.parse_args()
setup_caches()
dev = resolve_device(a.device)
threads = bench.set_threads(a.threads)
ts = TestSet(a.testset)
items = ts.subset(limit=a.limit)
timing_items = [it for it in ts.timing_items() if it in items] or items[:2]
outs = Path(a.outputs)
outs.mkdir(parents=True, exist_ok=True)

mon = bench.MemoryMonitor(dev).start()
with Timer() as tl:
    model = load(dev)
load_s = tl.elapsed


def process(it):
    x, _ = audio.load(it.mix, SR)
    probs, times = stream_probs(model, x, dev, sync=True)
    segs = probs_to_segments(probs)
    (outs / f"{it.id}.json").write_text(json.dumps({"segments": segs, "sr": SR}))
    return {"chunk_times": times.tolist(), "first_output_s": float(times[0])}


chunk_ms = 1000 * CHUNK / SR
timing = bench.run(process, items, timing_items, repeats=a.repeats,
                   streaming={"chunk_ms": chunk_ms, "lookahead_ms": 0})
timing["load_time_s"] = round(load_s, 3)
mem = mon.stop()

r = results.new_results("silero-vad", "Silero VAD v6", "vad")
pkg_dir = Path(silero_vad.__file__).parent / "data"
r["model"].update(variants_tested=[f"silero-vad {getattr(silero_vad, '__version__', '6.3')} JIT, 16 kHz branch"],
                  params=bench.count_params(model._model), params_source="measured",
                  disk_size_mb=bench.disk_size_mb(pkg_dir / "silero_vad.jit"),
                  license="MIT", commercial="yes")
r["env"] = env_info(dev, "fp32", threads, ["torch", "silero-vad", "numpy"])
r["testset"] = {"name": ts.meta.get("name"), "manifest_sha256": results.manifest_sha256(a.testset),
                "n_items": len(items), "timing_items": len(timing_items)}
r["timing"] = timing
r["memory"] = mem
r["notes"] = [
    "Params counted on the 16 kHz sub-model (_model). The JIT file also holds an 8 kHz sub-model "
    f"({bench.count_params(model._model_8k)} params) that is not used here.",
    "Segments: hysteresis 0.5 / 0.35, min speech 250 ms, min silence 100 ms, pad 30 ms (silero defaults).",
    "Per-chunk time includes the host<->device copy of one 32 ms chunk.",
]
results.write_all(r, a.out)
print(json.dumps({k: r["timing"][k] for k in ["rtf", "rtfx", "streaming"]}, indent=1))
print(json.dumps(mem))
