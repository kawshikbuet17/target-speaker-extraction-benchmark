#!/usr/bin/env python
"""Benchmark G-STAR Streaming Sortformer 8spk v0 as a streaming target-speaker gate with enrollment prefeed.

NeMo chunked streaming (speaker cache + FIFO); one forward_streaming_step per chunk.
Chunk stats use the live mixture steps only (the enrollment prefeed is a one-off cost); RTF includes it.
--config picks the model card's latency setting (default: low = 1.04 s).
Writes outputs/<id>.json and results/results.json + results.md.
"""
import json
from pathlib import Path

import numpy as np

from tsebench_common import audio, bench, results
from tsebench_common.device import env_info, resolve_device
from tsebench_common.paths import repo_root, setup_caches
from tsebench_common.testset import TestSet
from tsebench_common.timing import Timer

REPO = "G-STAR-SA-ASR/gstar_streaming_sortformer_8spk_v0"
FMT = "nemo"
FAMILY = "v2.1"

p = bench.base_parser(__doc__)
p.add_argument("--config", default="low", choices=["offline", "low", "ultra_low"])
a = p.parse_args()
setup_caches()
dev = resolve_device(a.device)
import sortformer_lib as S  # noqa: E402

threads = bench.set_threads(a.threads)
ts = TestSet(a.testset)
items = ts.subset(limit=a.limit)
timing_items = [it for it in ts.timing_items() if it in items] or items[:2]
outs = Path(a.outputs)
outs.mkdir(parents=True, exist_ok=True)
cfg = S.CONFIGS[FAMILY][a.config]
S.download(REPO)

mon = bench.MemoryMonitor(dev).start()
with Timer() as tl:
    m = S.Sortformer(dev, REPO, cfg, fmt=FMT)
load_s = tl.elapsed
chunk_ms, look_ms, alg_ms = m.latency_ms()


def process(it):
    x, _ = audio.load(it.mix, S.SR)
    segs, ch, times, n_out, n_skip, _ = m.run(x, audio.load(it.enroll, S.SR)[0])
    (outs / f"{it.id}.json").write_text(json.dumps({"segments": segs, "target_channel": ch, "channel0_drift": int(ch != 0)}))
    live = np.cumsum(n_out) > n_skip  # steps that output at least one mixture frame
    lt = times[live]
    return {"chunk_times": lt.tolist(), "first_output_s": float(lt[0]) if len(lt) else None}


timing = bench.run(process, items, timing_items, repeats=a.repeats,
                   streaming={"chunk_ms": chunk_ms, "lookahead_ms": look_ms, "algorithmic_latency_ms": alg_ms})
timing["load_time_s"] = round(load_s, 3)
mem = mon.stop()

r = results.new_results("gstar-sortformer-8spk", f"G-STAR Streaming Sortformer 8spk v0 + enrollment prefeed ({a.config})", "gate")
r["model"].update(variants_tested=[f"{REPO} (nemo, NeMo Speech @ {S.nemo_version()}), streaming config '{a.config}': "
                                   f"spkcache {cfg[0]}, fifo {cfg[1]}, chunk {cfg[2]}, right context {cfg[3]}, "
                                   f"update period {cfg[4]} (80 ms frames)"],
                  params=m.params(), params_source="measured", disk_size_mb=bench.disk_size_mb(S.disk_paths(REPO)),
                  license="not stated (base: NVIDIA Open Model License)", commercial="unclear")
r["env"] = env_info(dev, "fp32", threads, ["torch", "nemo_toolkit", "numpy"])
r["testset"] = {"name": ts.meta.get("name"), "manifest_sha256": results.manifest_sha256(a.testset),
                "n_items": len(items), "timing_items": len(timing_items)}
r["timing"] = timing
r["memory"] = mem
r["notes"] = [
    f"Algorithmic latency = chunk ({chunk_ms:.0f} ms) + right context ({look_ms:.0f} ms), as on the model card.",
    "Enrollment prefeed: enrollment + 0.3 s silence + mixture through one streaming session; target = speaker channel "
    "most active over the enrollment frames; channel0_drift = 1 if that channel is not channel 0.",
    f"Output resolution {m.frame_s * 1000:.0f} ms. Activity threshold 0.5. Features for the whole input are computed "
    "first (mel only, cheap), then the chunk loop runs; per-chunk compute = one forward_streaming_step.",
    "first_output = compute of the first step that outputs a mixture frame (prefeed already done).",
    f"T4 attention shim: {m.eager_flex} (only used if the model calls FlexAttention; NeMo's compiled kernel does not fit "
    "the T4's shared memory, so SDPA under the same mask is used instead).",
]
results.write_all(r, a.out)
print(json.dumps({k: timing[k] for k in ["rtf", "streaming"]}), json.dumps(mem))
