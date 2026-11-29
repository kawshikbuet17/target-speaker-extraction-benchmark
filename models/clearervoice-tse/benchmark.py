#!/usr/bin/env python
"""Benchmark ClearerVoice-Studio audio-only TSE (SpEx+, WSJ0-2mix, 8 kHz) on the shared test set. Offline, whole file.
Writes outputs/<id>.wav and results/results.json + results.md."""
import json
from pathlib import Path

from tsebench_common import audio, bench, results
from tsebench_common.device import env_info, resolve_device
from tsebench_common.paths import setup_caches
from tsebench_common.testset import TestSet
from tsebench_common.timing import Timer

p = bench.base_parser(__doc__)
a = p.parse_args()
setup_caches()
dev = resolve_device(a.device)
import cvs_lib as C  # noqa: E402

threads = bench.set_threads(a.threads)
ts = TestSet(a.testset)
items = ts.subset(limit=a.limit)
timing_items = [it for it in ts.timing_items() if it in items] or items[:2]
outs = Path(a.outputs)
outs.mkdir(parents=True, exist_ok=True)
C.files()  # download outside the timed load

mon = bench.MemoryMonitor(dev).start()
with Timer() as tl:
    m = C.load(dev)
load_s = tl.elapsed


def process(it):
    y = C.extract16(m, audio.load(it.mix, 16000)[0], audio.load(it.enroll, 16000)[0])
    audio.save(outs / f"{it.id}.wav", y, 16000)


timing = bench.run(process, items, timing_items, repeats=a.repeats)
timing["load_time_s"] = round(load_s, 3)
timing["algorithmic_latency_ms"] = None
timing["algorithmic_latency_note"] = "whole file (non-causal model, gLN over the file)"
mem = mon.stop()

r = results.new_results("clearervoice-tse", "ClearerVoice-Studio SpEx+ (WSJ0-2mix, 8 kHz)", "extract")
r["model"].update(variants_tested=[f"HF {C.REPO} last_best_checkpoint.pt (model code: ClearerVoice-Studio @ 6b3774d)"],
                  params=bench.count_params(m), params_source="measured",
                  disk_size_mb=bench.disk_size_mb([C.files()[1]]),
                  license="Apache-2.0", commercial="yes")
r["env"] = env_info(dev, "fp32", threads, ["torch", "numpy"])
r["testset"] = {"name": ts.meta.get("name"), "manifest_sha256": results.manifest_sha256(a.testset),
                "n_items": len(items), "timing_items": len(timing_items)}
r["timing"] = timing
r["memory"] = mem
r["notes"] = ["8 kHz model: input 16->8 kHz, output 8->16 kHz (no content above 4 kHz).",
              "Whole file in one pass (time-domain conv net, memory grows linearly with length).",
              "Output = decoded_1 (short-window decoder), as in the repo's test path. No input normalization (as in training).",
              "Trained only on clean WSJ0-2mix (101 speakers, 2-speaker mixtures, no noise)."]
results.write_all(r, a.out)
print(json.dumps({k: timing[k] for k in ["rtf", "rtfx", "load_time_s"]}), json.dumps(mem), r["model"]["params"])
