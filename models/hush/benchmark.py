#!/usr/bin/env python
"""Benchmark Hush on the shared test set: prebuilt Weya NC library, 10 ms frames, CPU, streaming.

Output is shifted back by the measured 160-sample (10 ms) delay before saving.
Writes outputs/<id>.wav and results/results.json + results.md.
"""
import json
import tarfile
import tempfile
import warnings
from pathlib import Path

from tsebench_common import audio, bench, results
from tsebench_common.device import env_info, resolve_device
from tsebench_common.testset import TestSet
from tsebench_common.timing import Timer
import hush_lib as h

DELAY = 160
p = bench.base_parser(__doc__)
a = p.parse_args()
if resolve_device(a.device) == "cuda":
    warnings.warn("Hush library runs on CPU; benchmarking on cpu")
dev = "cpu"
ts = TestSet(a.testset)
items = ts.subset(limit=a.limit)
timing_items = [it for it in ts.timing_items() if it in items] or items[:2]
outs = Path(a.outputs)
outs.mkdir(parents=True, exist_ok=True)

mon = bench.MemoryMonitor(dev).start()
with Timer(sync=None) as tl:
    nc = h.load()
load_s = tl.elapsed


def process(it):
    x, _ = audio.load(it.mix, h.SR)
    y, t = h.stream(nc, x, delay=DELAY)
    audio.save(outs / f"{it.id}.wav", y, h.SR)
    return {"chunk_times": t.tolist(), "first_output_s": float(t[0])}


timing = bench.run(process, items, timing_items, repeats=a.repeats,
                   streaming={"chunk_ms": 10.0, "lookahead_ms": 10.0, "algorithmic_latency_ms": 20.0})
timing["load_time_s"] = round(load_s, 3)
mem = mon.stop()

params = None
with tempfile.TemporaryDirectory() as td:
    with tarfile.open(h.MODEL) as tf:
        tf.extractall(td, filter="data")
    onnx_files = list(Path(td).rglob("*.onnx"))
    counts = [bench.count_onnx_params(f) for f in onnx_files]
    if onnx_files and all(c is not None for c in counts):
        params = sum(counts)
r = results.new_results("hush", "Hush", "enhance")
r["model"].update(variants_tested=["Hush advanced_dfnet16k (Weya NC prebuilt lib, repo commit 9f6414e)"],
                  params=params, params_source="measured" if params else None,
                  disk_size_mb=bench.disk_size_mb([h.MODEL, h.LIB]),
                  license="Apache-2.0", commercial="yes")
r["env"] = env_info(dev, "fp32 (ONNX, native lib)", None, ["numpy"])
r["testset"] = {"name": ts.meta.get("name"), "manifest_sha256": results.manifest_sha256(a.testset),
                "n_items": len(items), "timing_items": len(timing_items)}
r["timing"] = timing
r["memory"] = mem
r["not_measured"] = {"peak_gpu_mb": "CPU-only library", "cpu_threads": "set inside the prebuilt library (not exposed)"}
r["notes"] = [
    f"Params summed over {len(onnx_files)} ONNX graphs in the bundle ({', '.join(f.name for f in onnx_files)}).",
    "Algorithmic latency 20 ms = 10 ms frame + 10 ms output delay (measured by cross-correlation; card says ~20 ms).",
    "Disk size = ONNX bundle + libweya_nc.so (the library embeds ONNX Runtime).",
]
results.write_all(r, a.out)
print(json.dumps({k: r["timing"][k] for k in ["rtf", "rtfx", "streaming"]}), json.dumps(mem), params)
