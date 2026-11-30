#!/usr/bin/env python
"""Benchmark the REAL-TSE challenge causal baselines (WeSep BSRNN) on the shared test set. Whole file per call (causal model).
Writes outputs/<id>.wav and results/results.json + results.md."""
import json
from pathlib import Path

from tsebench_common import audio, bench, results
from tsebench_common.device import env_info, resolve_device
from tsebench_common.paths import setup_caches
from tsebench_common.testset import TestSet
from tsebench_common.timing import Timer

p = bench.base_parser(__doc__)
p.add_argument("--variant", default="tfmap_context_causal_100", choices=["spk_emb_causal_100", "tfmap_context_causal_100", "spk_emb_100", "tfmap_context_100"])
a = p.parse_args()
setup_caches()
dev = resolve_device(a.device)
import rt_lib as C  # noqa: E402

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

r = results.new_results("real-tse-causal", f"REAL-TSE baseline {a.variant} (WeSep BSRNN)", "extract")
r["model"].update(variants_tested=[f"{a.variant} (REAL-TSE Google Drive release; code REAL-TSE/wesep-real-tse @ d9ed77d)"],
                  params=C.params(m), params_source="measured",
                  disk_size_mb=bench.disk_size_mb([C.model_dir(a.variant) / "avg_model.pt"]),
                  license="Apache-2.0 (code and the authors' parameters; WeSpeaker ECAPA part: upstream license)", commercial="yes")
r["env"] = env_info(dev, "fp32", threads, ["torch", "numpy"])
r["testset"] = {"name": ts.meta.get("name"), "manifest_sha256": results.manifest_sha256(a.testset),
                "n_items": len(items), "timing_items": len(timing_items)}
r["timing"] = timing
r["memory"] = mem
r["notes"] = ["16 kHz BSRNN (win 512, hop 128), trained on clean LibriSpeech train-clean-100 mixtures (per config.yaml).",
              "Repo extractor defaults: no VAD on the enrollment, output peak-normalised to 0.9.",
              "Causal model run over the whole file in one call: same output as streaming, but per-chunk compute and "
              "real-time OK are not measured (VoxLock, row 31, is a streaming build on this baseline)."]
if causal:
    r["not_measured"] = {"chunk_compute_ms": "causal model run whole-file (no streaming loop in the repo's extractor)"}
results.write_all(r, a.out)
print(json.dumps({k: timing[k] for k in ["rtf", "rtfx", "load_time_s"]}), json.dumps(mem), r["model"]["params"])
