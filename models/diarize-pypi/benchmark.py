#!/usr/bin/env python
"""Benchmark diarize (PyPI, CPU) as a target-speaker gate on the shared test set (offline).
Writes outputs/<id>.json and results/results.json + results.md."""
import json
from pathlib import Path

from tsebench_common import audio, bench, results
from tsebench_common.device import env_info
from tsebench_common.paths import setup_caches
from tsebench_common.testset import TestSet
from tsebench_common.timing import Timer

p = bench.base_parser(__doc__)
a = p.parse_args()
setup_caches()
import diarize_lib as d  # noqa: E402

dev = "cpu"
threads = bench.set_threads(a.threads)
ts = TestSet(a.testset)
items = ts.subset(limit=a.limit)
timing_items = [it for it in ts.timing_items() if it in items] or items[:2]
outs = Path(a.outputs)
outs.mkdir(parents=True, exist_ok=True)
d._model_path("en")

mon = bench.MemoryMonitor(dev).start()
with Timer(sync=None) as tl:
    picker = d.Picker()
load_s = tl.elapsed


def process(it):
    x, _ = audio.load(it.mix, d.SR)
    keep, segs, sims = d.run(it.mix, x, audio.load(it.enroll, d.SR)[0], picker)
    (outs / f"{it.id}.json").write_text(json.dumps({"segments": keep, "diarization": segs, "speaker_cosine": sims}))


timing = bench.run(process, items, timing_items, repeats=a.repeats)
timing["load_time_s"] = round(load_s, 3)
timing["algorithmic_latency_ms"] = None
timing["algorithmic_latency_note"] = "whole file (offline clustering)"
mem = mon.stop()

from silero_vad import load_silero_vad  # noqa: E402

onnx = d.CACHE / "en" / "model.onnx"
r = results.new_results("diarize-pypi", "diarize (PyPI) + enrollment pick", "gate")
r["model"].update(variants_tested=["diarize 0.1.2 (Silero VAD + WeSpeaker ResNet34-LM ONNX + GMM-BIC + spectral clustering)"],
                  params=(bench.count_onnx_params(onnx) or 0) + bench.count_params(load_silero_vad()._model),
                  params_source="measured", disk_size_mb=bench.disk_size_mb(onnx),
                  license="Apache-2.0 (code); WeSpeaker model CC-BY-4.0", commercial="yes")
r["env"] = env_info(dev, "fp32", threads, ["diarize", "torch", "silero-vad", "wespeakerruntime", "onnxruntime", "numpy"])
r["testset"] = {"name": ts.meta.get("name"), "manifest_sha256": results.manifest_sha256(a.testset),
                "n_items": len(items), "timing_items": len(timing_items)}
r["timing"] = timing
r["memory"] = mem
r["not_measured"] = {"peak_gpu_mb": "CPU-only package", "chunk_compute_ms": "offline (whole file)"}
r["notes"] = [
    "Params = WeSpeaker ResNet34-LM ONNX + Silero VAD 16 kHz sub-model.",
    "Target pick: embed up to 20 s of each diarized speaker with the same WeSpeaker ONNX model; keep the speaker with "
    "the highest cosine to the enrollment.",
    "Auto speaker count (GMM-BIC). One label per time (no overlap).",
]
results.write_all(r, a.out)
print(json.dumps({k: r["timing"][k] for k in ["rtf", "rtfx", "load_time_s"]}), json.dumps(mem), r["model"]["params"])
