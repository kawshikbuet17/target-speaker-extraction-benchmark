#!/usr/bin/env python
"""Benchmark VoxLock on the shared test set: CPU, 1 ONNX thread, streaming 40 ms chunks, voice sample = enrollment.
Writes outputs/<id>.wav and results/results.json + results.md."""
import json
import warnings
from pathlib import Path

from tsebench_common import audio, bench, results
from tsebench_common.device import env_info, resolve_device
from tsebench_common.paths import setup_caches
from tsebench_common.testset import TestSet
from tsebench_common.timing import Timer

p = bench.base_parser(__doc__)
p.add_argument("--precision", default="int8", choices=["int8", "int8-full", "fp16", "fp32"])
a = p.parse_args()
setup_caches()
if resolve_device(a.device) == "cuda":
    warnings.warn("VoxLock runs on CPU (ONNX Runtime); benchmarking on cpu")
dev = "cpu"
import vlk_lib as V  # noqa: E402

threads = a.threads or 1
ts = TestSet(a.testset)
items = ts.subset(limit=a.limit)
timing_items = [it for it in ts.timing_items() if it in items] or items[:2]
outs = Path(a.outputs)
outs.mkdir(parents=True, exist_ok=True)
V.load(a.precision, threads)  # download outside the timed load

mon = bench.MemoryMonitor(dev).start()
with Timer(sync=None) as tl:
    vl = V.load(a.precision, threads)
load_s = tl.elapsed


def process(it):
    y, t, first = V.stream(vl, audio.load(it.mix, V.SR)[0], audio.load(it.enroll, V.SR)[0])
    audio.save(outs / f"{it.id}.wav", y, V.SR)
    return {"chunk_times": t.tolist(), "first_output_s": first}


timing = bench.run(process, items, timing_items, repeats=a.repeats,
                   streaming={"chunk_ms": 40.0, "lookahead_ms": 24.0, "algorithmic_latency_ms": 64.0})
timing["load_time_s"] = round(load_s, 3)
mem = mon.stop()

files = V.model_files(a.precision)
r = results.new_results("voxlock", f"VoxLock ({a.precision})", "extract")
r["model"].update(variants_tested=[f"voxlock 1.3.1, onnx/v2 {a.precision} (HF arbazsiddiqui/voxlock @ {V.core.REVISION[:7]})"],
                  params=sum(bench.count_onnx_params(f) or 0 for f in files) or None,
                  params_source="measured", disk_size_mb=bench.disk_size_mb(files),
                  license="Apache-2.0", commercial="yes")
r["env"] = env_info(dev, f"{a.precision} (ONNX Runtime)", threads, ["voxlock", "onnxruntime", "numpy"])
r["testset"] = {"name": ts.meta.get("name"), "manifest_sha256": results.manifest_sha256(a.testset),
                "n_items": len(items), "timing_items": len(timing_items)}
r["timing"] = timing
r["memory"] = mem
r["not_measured"] = {"peak_gpu_mb": "CPU-only package"}
r["notes"] = [
    "Voice sample = the test set's enrollment clip (VoxLock uses its loudest 3 s); vl.stream(sample) then push().",
    "Algorithmic latency = 40 ms chunk + 24 ms model delay (STFT window - hop, per the authors).",
    "first_output = wall time from stream start (incl. voice-sample encoding) to the first non-empty push output.",
    "Params = initializer elements of the enroll + chunk ONNX graphs (int8 weights counted as elements).",
]
results.write_all(r, a.out)
print(json.dumps({k: timing[k] for k in ["rtf", "streaming"]}), json.dumps(mem), r["model"]["params"])
