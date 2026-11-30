#!/usr/bin/env python
"""Benchmark the WeSep toolkit pretrained English model (BSRNN + ECAPA, VoxCeleb1) on the shared test set. Offline, whole file.
Writes outputs/<id>.wav and results/results.json + results.md."""
import json
from pathlib import Path

from tsebench_common import audio, bench, results
from tsebench_common.device import env_info, resolve_device
from tsebench_common.paths import setup_caches
from tsebench_common.testset import TestSet
from tsebench_common.timing import Timer

p = bench.base_parser(__doc__)
p.add_argument("--variant", default="bsrnn_ecapa_vox1", choices=["bsrnn_ecapa_vox1"])
a = p.parse_args()
setup_caches()
dev = resolve_device(a.device)
import ws_lib as C  # noqa: E402

threads = bench.set_threads(a.threads)
ts = TestSet(a.testset)
items = ts.subset(limit=a.limit)
timing_items = [it for it in ts.timing_items() if it in items] or items[:2]
outs = Path(a.outputs)
outs.mkdir(parents=True, exist_ok=True)
C.model_dir(a.variant)

mon = bench.MemoryMonitor(dev).start()
with Timer() as tl:
    m = C.load(a.variant, dev)
load_s = tl.elapsed


def process(it):
    y = C.extract(m, audio.load(it.mix, 16000)[0], audio.load(it.enroll, 16000)[0])
    audio.save(outs / f"{it.id}.wav", y, 16000)


timing = bench.run(process, items, timing_items, repeats=a.repeats)
timing["load_time_s"] = round(load_s, 3)
causal = "causal" in a.variant
timing["algorithmic_latency_ms"] = 32.0 if causal else None
timing["algorithmic_latency_note"] = ("one 512-sample STFT window (causal BSRNN); not run as a stream here" if causal else "whole file (non-causal BSRNN)")
mem = mon.stop()

r = results.new_results("wesep-toolkit", "WeSep pretrained BSRNN + ECAPA (VoxCeleb1)", "extract")
r["model"].update(variants_tested=["bsrnn_ecapa_vox1.tar.gz (WeSep model hub; code wenet-e2e/wesep wesep_2024 @ 4c899c4)"],
                  params=C.params(m), params_source="measured",
                  disk_size_mb=bench.disk_size_mb([C.model_dir(a.variant) / "avg_model.pt"]),
                  license="Apache-2.0 (WeSep code); weights license not stated", commercial="unclear")
r["env"] = env_info(dev, "fp32", threads, ["torch", "numpy"])
r["testset"] = {"name": ts.meta.get("name"), "manifest_sha256": results.manifest_sha256(a.testset),
                "n_items": len(items), "timing_items": len(timing_items)}
r["timing"] = timing
r["memory"] = mem
r["notes"] = ["16 kHz BSRNN, trained with online 2-speaker mixing on VoxCeleb1 (per config.yaml), ECAPA speaker encoder frozen.",
              "Repo extractor defaults: no VAD on the enrollment, output peak-normalised to 0.9.",
              "Non-causal: whole file in one call."]
if causal:
    r["not_measured"] = {"chunk_compute_ms": "causal model run whole-file (no streaming loop in the repo's extractor)"}
results.write_all(r, a.out)
print(json.dumps({k: timing[k] for k in ["rtf", "rtfx", "load_time_s"]}), json.dumps(mem), r["model"]["params"])
