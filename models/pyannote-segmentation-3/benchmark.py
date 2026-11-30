#!/usr/bin/env python
"""Benchmark pyannote segmentation-3.0 as a VAD (official VoiceActivityDetection pipeline; 10 s windows, 1 s step).
Needs HF_TOKEN in the environment. Writes outputs/<id>.json and results/results.json + results.md."""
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
import seg_lib as s  # noqa: E402

threads = bench.set_threads(a.threads)
ts = TestSet(a.testset)
items = ts.subset(limit=a.limit)
timing_items = [it for it in ts.timing_items() if it in items] or items[:2]
outs = Path(a.outputs)
outs.mkdir(parents=True, exist_ok=True)
s.load("cpu")  # download outside the timed load

mon = bench.MemoryMonitor(dev).start()
with Timer() as tl:
    vad, model = s.load(dev)
load_s = tl.elapsed


def process(it):
    x, _ = audio.load(it.mix, s.SR)
    (outs / f"{it.id}.json").write_text(json.dumps({"segments": s.speech_segments(vad, x), "sr": s.SR}))


timing = bench.run(process, items, timing_items, repeats=a.repeats)
timing["load_time_s"] = round(load_s, 3)
timing["algorithmic_latency_ms"] = 10000
timing["algorithmic_latency_note"] = "10 s segmentation window (offline, 1 s step)"
mem = mon.stop()

r = results.new_results("pyannote-segmentation-3", "pyannote segmentation-3.0 (as VAD)", "vad")
r["model"].update(variants_tested=["pyannote/segmentation-3.0 via pyannote.audio 3.3.2 VoiceActivityDetection "
                                   "(min_duration_on/off 0)"],
                  params=bench.count_params(model), params_source="measured",
                  disk_size_mb=bench.disk_size_mb(repo_root() / "cache" / "pyannote" / "models--pyannote--segmentation-3.0"),
                  license="MIT (gated: accept conditions on HF)", commercial="yes")
r["env"] = env_info(dev, "fp32", threads, ["torch", "pyannote.audio", "numpy"])
r["testset"] = {"name": ts.meta.get("name"), "manifest_sha256": results.manifest_sha256(a.testset),
                "n_items": len(items), "timing_items": len(timing_items)}
r["timing"] = timing
r["memory"] = mem
r["not_measured"] = {"chunk_compute_ms": "offline sliding-window pipeline",
                     "target_gating": "this row scores the model as a VAD; target gating with it is covered by diart and the pyannote pipelines"}
r["notes"] = ["Speech = any local speaker active (powerset output, up to 3 speakers per 10 s window)."]
results.write_all(r, a.out)
print(json.dumps({k: timing[k] for k in ["rtf", "rtfx", "load_time_s"]}), json.dumps(mem), r["model"]["params"])
