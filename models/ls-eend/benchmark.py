#!/usr/bin/env python
"""Benchmark LS-EEND (DIHARD III ckpt) as a streaming target-speaker gate with enrollment prefeed.

Frame-by-frame: one model step per 100 ms output frame (8 kHz, hop 10 ms, subsampling 10).
Chunk stats use the live mixture frames only (the enrollment prefeed is a one-off cost); RTF includes it.
Writes outputs/<id>.json and results/results.json + results.md.
"""
import json
from pathlib import Path

import numpy as np

from tsebench_common import audio, bench, results
from tsebench_common.device import env_info, resolve_device
from tsebench_common.paths import setup_caches
from tsebench_common.testset import TestSet
from tsebench_common.timing import Timer

p = bench.base_parser(__doc__)
a = p.parse_args()
setup_caches()
dev = resolve_device(a.device)
import lseend_lib as L  # noqa: E402

threads = bench.set_threads(a.threads)
ts = TestSet(a.testset)
items = ts.subset(limit=a.limit)
timing_items = [it for it in ts.timing_items() if it in items] or items[:2]
outs = Path(a.outputs)
outs.mkdir(parents=True, exist_ok=True)
L.ckpt_path()

mon = bench.MemoryMonitor(dev).start()
with Timer() as tl:
    m = L.LSEEND(dev)
load_s = tl.elapsed
delay = m.model.delay


def process(it):
    x, _ = audio.load(it.mix, 16000)
    segs, ch, times, _, n_skip = m.run(x, audio.load(it.enroll, 16000)[0])
    (outs / f"{it.id}.json").write_text(json.dumps({"segments": segs, "target_channel": ch, "channel0_drift": int(ch != 0)}))
    live = times[n_skip:]
    # first live output needs `delay` more frames after the first live frame
    return {"chunk_times": live.tolist(), "first_output_s": float(live[: delay + 1].sum())}


frame_ms = m.frame_s * 1000
timing = bench.run(process, items, timing_items, repeats=a.repeats,
                   streaming={"chunk_ms": frame_ms, "lookahead_ms": delay * frame_ms + 70,
                              "algorithmic_latency_ms": frame_ms + delay * frame_ms + 70})
timing["load_time_s"] = round(load_s, 3)
mem = mon.stop()

r = results.new_results("ls-eend", "LS-EEND (DIHARD III) + enrollment prefeed", "gate")
r["model"].update(variants_tested=["LS-EEND dih3.ckpt (FS-EEND repo commit adcdde1), 8 kHz, frame-wise streaming"],
                  params=m.params(), params_source="measured", disk_size_mb=bench.disk_size_mb(L.ckpt_path()),
                  license="no license file in the repo", commercial="unclear")
r["env"] = env_info(dev, "fp32", threads, ["torch", "numpy"])
r["testset"] = {"name": ts.meta.get("name"), "manifest_sha256": results.manifest_sha256(a.testset),
                "n_items": len(items), "timing_items": len(timing_items)}
r["timing"] = timing
r["memory"] = mem
r["notes"] = [
    "Algorithmic latency = 100 ms output frame + 9-frame conv delay (900 ms) + 70 ms feature splicing context.",
    "Enrollment prefeed: enrollment + 0.3 s silence + mixture; target = speaker channel most active over the enrollment "
    "frames; channel0_drift = 1 if that channel is not channel 0.",
    "Input resampled 16 -> 8 kHz (the model is trained on 8 kHz). Activity threshold 0.5.",
]
results.write_all(r, a.out)
print(json.dumps({k: timing[k] for k in ["rtf", "streaming"]}), json.dumps(mem))
