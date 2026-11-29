#!/usr/bin/env python
"""Benchmark TEN-VAD on the shared test set (streaming, 16 ms hops, CPU only).

Writes outputs/<id>.json (speech segments) and results/results.json + results.md.
"""
import json
import warnings
from pathlib import Path

import ten_vad

from tsebench_common import audio, bench, results
from tsebench_common.device import env_info, resolve_device
from tsebench_common.paths import repo_root
from tsebench_common.testset import TestSet
from tsebench_common.timing import Timer
from tenvad_lib import SR, TenVad, flags_to_segments, stream

p = bench.base_parser(__doc__)
p.add_argument("--hop", type=int, default=256, choices=[160, 256])
a = p.parse_args()
if resolve_device(a.device) == "cuda":
    warnings.warn("TEN-VAD runs on CPU only; benchmarking on cpu")
dev = "cpu"
ts = TestSet(a.testset)
items = ts.subset(limit=a.limit)
timing_items = [it for it in ts.timing_items() if it in items] or items[:2]
outs = Path(a.outputs)
outs.mkdir(parents=True, exist_ok=True)

mon = bench.MemoryMonitor(dev).start()
with Timer(sync=None) as tl:
    TenVad(a.hop, 0.5)
load_s = tl.elapsed


def process(it):
    x, _ = audio.load(it.mix, SR)
    vad = TenVad(a.hop, 0.5)  # fresh state per stream
    probs, flags, times = stream(vad, x, a.hop)
    segs = flags_to_segments(flags, a.hop)
    (outs / f"{it.id}.json").write_text(json.dumps({"segments": segs, "sr": SR}))
    return {"chunk_times": times.tolist(), "first_output_s": float(times[0])}


hop_ms = 1000 * a.hop / SR
timing = bench.run(process, items, timing_items, repeats=a.repeats,
                   streaming={"chunk_ms": hop_ms, "lookahead_ms": 0})
timing["load_time_s"] = round(load_s, 4)
mem = mon.stop()

onnx_path = repo_root() / "cache" / "ten-vad" / "ten-vad.onnx"
lib = Path(ten_vad.__file__).parent / "lib" / "Linux" / "x64" / "libten_vad.so"
r = results.new_results("ten-vad", "TEN-VAD", "vad")
r["model"].update(variants_tested=[f"ten-vad 1.0.6.10 (PyPI), native lib, hop {a.hop} ({hop_ms:g} ms)"],
                  params=bench.count_onnx_params(onnx_path) if onnx_path.exists() else None,
                  params_source="measured" if onnx_path.exists() else None,
                  disk_size_mb=bench.disk_size_mb(lib),
                  license="Apache-2.0 + Agora non-compete conditions", commercial="unclear")
r["env"] = env_info(dev, "fp32 (native lib)", 1, ["ten-vad", "numpy"])
r["testset"] = {"name": ts.meta.get("name"), "manifest_sha256": results.manifest_sha256(a.testset),
                "n_items": len(items), "timing_items": len(timing_items)}
r["timing"] = timing
r["memory"] = mem
r["not_measured"] = {"peak_gpu_mb": "CPU-only library"}
r["notes"] = [
    "Params counted from the official ONNX export (src/onnx_model/ten-vad.onnx); the pip wheel embeds the model in libten_vad.so.",
    "Segments come from TEN-VAD's own per-hop flags (threshold 0.5), then min speech 250 ms, min silence 100 ms, pad 30 ms.",
    "libten_vad.so needs libc++; setup.sh unpacks it into .venv/libcxx (no system install).",
]
results.write_all(r, a.out)
print(json.dumps({k: r["timing"][k] for k in ["rtf", "rtfx", "streaming"]}, indent=1), json.dumps(mem))
