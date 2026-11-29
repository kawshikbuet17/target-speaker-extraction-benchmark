#!/usr/bin/env python
"""Benchmark FireRedVAD on the shared test set.

--mode stream  (default) Stream-VAD, frame by frame: 25 ms window, 10 ms hop, no lookahead.
--mode offline non-streaming VAD (DFSMN with 20-frame lookahead per layer), whole file at once.
Writes outputs/<id>.json (speech segments) and results.json + results.md.
"""
import json
from pathlib import Path

from tsebench_common import audio, bench, results
from tsebench_common.device import env_info, resolve_device
from tsebench_common.paths import setup_caches
from tsebench_common.testset import TestSet
from tsebench_common.timing import Timer

p = bench.base_parser(__doc__)
p.add_argument("--mode", choices=["stream", "offline"], default="stream")
a = p.parse_args()
setup_caches()
dev = resolve_device(a.device)
import firered_lib as fl  # noqa: E402

threads = bench.set_threads(a.threads)
ts = TestSet(a.testset)
items = ts.subset(limit=a.limit)
timing_items = [it for it in ts.timing_items() if it in items] or items[:2]
outs = Path(a.outputs)
outs.mkdir(parents=True, exist_ok=True)
fl.model_root()  # download outside the timed load

mon = bench.MemoryMonitor(dev).start()
with Timer() as tl:
    vad = fl.load_stream(dev) if a.mode == "stream" else fl.load_offline(dev)
load_s = tl.elapsed


def process(it):
    x, _ = audio.load(it.mix, fl.SR)
    if a.mode == "stream":
        segs, times = fl.stream(vad, x, dev)
        ret = {"chunk_times": times.tolist(), "first_output_s": float(times[0])}
    else:
        segs, ret = fl.offline(vad, x), None
    (outs / f"{it.id}.json").write_text(json.dumps({"segments": segs, "sr": fl.SR}))
    return ret


streaming = {"chunk_ms": 10.0, "lookahead_ms": 15.0, "algorithmic_latency_ms": 25.0} if a.mode == "stream" else None
timing = bench.run(process, items, timing_items, repeats=a.repeats, streaming=streaming)
timing["load_time_s"] = round(load_s, 3)
if a.mode == "offline":
    timing["algorithmic_latency_ms"] = 1625
    timing["algorithmic_latency_note"] = "1.6 s model lookahead + 25 ms window"
mem = mon.stop()

sub = "Stream-VAD" if a.mode == "stream" else "VAD"
r = results.new_results("fireredvad", f"FireRedVAD ({sub})", "vad")
r["model"].update(variants_tested=[f"fireredvad 0.0.2, {sub} (HF FireRedTeam/FireRedVAD)"],
                  params=bench.count_params(vad.vad_model), params_source="measured",
                  disk_size_mb=bench.disk_size_mb(Path(fl.model_root()) / sub),
                  license="Apache-2.0", commercial="yes")
r["env"] = env_info(dev, "fp32", threads, ["torch", "fireredvad", "kaldi-native-fbank", "numpy"])
r["testset"] = {"name": ts.meta.get("name"), "manifest_sha256": results.manifest_sha256(a.testset),
                "n_items": len(items), "timing_items": len(timing_items)}
r["timing"] = timing
r["memory"] = mem
r["notes"] = [
    "Thresholds from the official README examples (speech_threshold 0.4, smooth window 5 frames).",
    "Stream mode: one detect_frame() call per 10 ms hop on the latest 25 ms window; the model has N2=0 (no lookahead). "
    "Algorithmic latency = 25 ms window (10 ms hop + 15 ms extra window). The 5-frame causal smoothing adds decision delay on top.",
    "Offline mode: N2=20 lookahead per DFSMN layer (8 layers), so it is not real-time.",
]
if a.mode == "offline":
    r["not_measured"] = {"chunk_compute_ms": "offline model, whole file per call"}
results.write_all(r, a.out)
print(json.dumps({k: r["timing"][k] for k in ["rtf", "rtfx", "streaming"]}, indent=1), json.dumps(mem))
