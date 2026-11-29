#!/usr/bin/env python
"""Benchmark NVIDIA multitalker-parakeet-streaming-0.6b-v1 (+ Streaming Sortformer v2.1) as a target-speaker ASR with
enrollment prefeed. Cache-aware streaming (att_context_size [70, 13], the card's default); one step = one streamer call.
Chunk stats use the steps after the enrollment prefeed. Writes outputs/<id>.txt, outputs/<id>.json and results/.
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
import mtp_lib as M  # noqa: E402

threads = bench.set_threads(a.threads)
ts = TestSet(a.testset)
items = ts.subset(limit=a.limit)
timing_items = [it for it in ts.timing_items() if it in items] or items[:2]
outs = Path(a.outputs)
outs.mkdir(parents=True, exist_ok=True)
M.snapshot(M.ASR_REPO, ["*.nemo", "*.py", "*.md"])
M.snapshot(M.DIAR_REPO, ["*.nemo"])

mon = bench.MemoryMonitor(dev).start()
with Timer() as tl:
    m = M.MTP(dev)
load_s = tl.elapsed
enc = m.asr.encoder.streaming_cfg
step_s = None


def process(it):
    global step_s
    x, _ = audio.load(it.mix, M.SR)
    e = audio.load(it.enroll, M.SR)[0]
    text, words, target, times, off = m.run(x, e)
    (outs / f"{it.id}.txt").write_text(text + "\n")
    (outs / f"{it.id}.json").write_text(json.dumps({"target": target, "words": words}))
    total_s = (len(x) + len(e)) / M.SR + M.GAP_S
    step_s = total_s / max(1, len(times))  # audio per streaming step
    live = times[int(np.ceil(off / step_s)):]
    return {"chunk_times": live.tolist(), "first_output_s": float(live[0]) if len(live) else None}


# Cache-aware streaming: chunk = shift_size feature frames (10 ms each); with att_context_size [70, 13] that is
# (13 + 1) x 80 ms = 1.12 s, and the 13-frame right context lies inside the chunk, so latency = chunk.
shift = enc.shift_size[-1] if isinstance(enc.shift_size, (list, tuple)) else enc.shift_size
chunk_ms = float(shift) * 10.0
timing = bench.run(process, items, timing_items, repeats=a.repeats,
                   streaming={"chunk_ms": chunk_ms, "lookahead_ms": 0.0, "algorithmic_latency_ms": chunk_ms})
timing["load_time_s"] = round(load_s, 3)
timing["measured_audio_per_step_ms"] = round(step_s * 1000, 1) if step_s else None
mem = mon.stop()

prm = m.params()
r = results.new_results("multitalker-parakeet-0.6b", "multitalker-parakeet-streaming-0.6b-v1 + Sortformer v2.1 + enrollment prefeed", "ts-asr")
r["model"].update(variants_tested=[f"{M.ASR_REPO} + {M.DIAR_REPO} (NeMo Speech @ 085f576), card defaults "
                                   "(att_context_size [70, 13], Sortformer chunk 6 / right context 7)"],
                  params=prm["asr"] + prm["diar"], params_source="measured",
                  disk_size_mb=bench.disk_size_mb(list(Path(M.snapshot(M.ASR_REPO, ["*.nemo"])).glob("*.nemo")) +
                                                  list(Path(M.snapshot(M.DIAR_REPO, ["*.nemo"])).glob("*.nemo"))),
                  license="NVIDIA Open Model License", commercial="yes")
r["env"] = env_info(dev, "amp (autocast, card default)", threads, ["torch", "nemo_toolkit", "numpy"])
r["testset"] = {"name": ts.meta.get("name"), "manifest_sha256": results.manifest_sha256(a.testset),
                "n_items": len(items), "timing_items": len(timing_items)}
r["timing"] = timing
r["memory"] = mem
r["notes"] = [
    f"Params: ASR {prm['asr']:,} + Sortformer v2.1 {prm['diar']:,}.",
    "Enrollment prefeed: enrollment + 0.3 s silence + mixture in one streaming session. Target = speaker whose sentences "
    "cover the enrollment most; transcript = that speaker's words after the enrollment.",
    "Output is segment-level (start/end). sent_break_sec = 0 makes one segment per streaming update; words are spread "
    "evenly over each segment, so word times (used for the leakage metric and to drop enrollment words) are approximate "
    "to about one step (1.12 s).",
    f"Algorithmic latency = one cache-aware chunk ({chunk_ms:.0f} ms; the 13-frame right context is inside it). "
    f"T4 attention shim: {m.t4_shim}.",
]
results.write_all(r, a.out)
print(json.dumps({k: timing[k] for k in ["rtf", "streaming"]}), json.dumps(mem), prm)
