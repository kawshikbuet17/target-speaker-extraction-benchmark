#!/usr/bin/env python
"""Benchmark DeepFilterNet3 (noise suppression baseline) on the shared test set.

Offline (Python API, whole file). 16 kHz input is resampled to 48 kHz for the model and back.
Writes outputs/<id>.wav and results/results.json + results.md.
"""
import json
from pathlib import Path

from tsebench_common import audio, bench, results
from tsebench_common.device import env_info, resolve_device
from tsebench_common.paths import repo_root, setup_caches
from tsebench_common.testset import TestSet
from tsebench_common.timing import Timer

p = bench.base_parser(__doc__)
a = p.parse_args()
setup_caches()
dev = resolve_device(a.device)
import dfn_lib as dl  # noqa: E402

threads = bench.set_threads(a.threads)
ts = TestSet(a.testset)
items = ts.subset(limit=a.limit)
timing_items = [it for it in ts.timing_items() if it in items] or items[:2]
outs = Path(a.outputs)
outs.mkdir(parents=True, exist_ok=True)

mon = bench.MemoryMonitor(dev).start()
with Timer() as tl:
    model, state = dl.load(dev)
load_s = tl.elapsed


def process(it):
    x, _ = audio.load(it.mix, dl.SR_IN)
    audio.save(outs / f"{it.id}.wav", dl.enhance(model, state, x), dl.SR_IN)


timing = bench.run(process, items, timing_items, repeats=a.repeats)
timing["load_time_s"] = round(load_s, 3)
timing["algorithmic_latency_ms"] = 40
timing["algorithmic_latency_note"] = "card"
mem = mon.stop()

r = results.new_results("deepfilternet3", "DeepFilterNet3", "enhance")
r["model"].update(variants_tested=["DeepFilterNet3 (deepfilternet 0.5.6 Python, default pretrained)"],
                  params=bench.count_params(model), params_source="measured",
                  disk_size_mb=bench.disk_size_mb(repo_root() / "cache" / "xdg" / "DeepFilterNet"),
                  license="MIT / Apache-2.0", commercial="yes")
r["env"] = env_info(dev, "fp32", threads, ["torch", "torchaudio", "deepfilternet", "numpy"])
r["testset"] = {"name": ts.meta.get("name"), "manifest_sha256": results.manifest_sha256(a.testset),
                "n_items": len(items), "timing_items": len(timing_items)}
r["timing"] = timing
r["memory"] = mem
r["not_measured"] = {"chunk_compute_ms": "Python API processes whole files; the streaming path is the Rust/LADSPA build (not tested)"}
r["notes"] = [
    "Noise suppression only: it is not told who the target is, so it keeps interfering voices. Comparison baseline.",
    "Algorithmic latency 40 ms is from the DeepFilterNet3 paper (card), not measured.",
    "RTF includes 16->48->16 kHz resampling.",
]
results.write_all(r, a.out)
print(json.dumps({k: r["timing"][k] for k in ["rtf", "rtfx", "load_time_s"]}), json.dumps(mem), r["model"]["params"])
