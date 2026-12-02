#!/usr/bin/env python
"""Benchmark SepFormer WHAMR! 16 kHz (SpeechBrain, 2 speakers) on the shared test set.

Offline, chunked: 10 s windows with 2 s overlap, stream order aligned between windows.
Writes outputs/<id>_s0.wav, outputs/<id>_s1.wav and results/results.json + results.md.
"""
import json
from pathlib import Path

from tsebench_common import audio, bench, results
from tsebench_common.device import env_info, resolve_device
from tsebench_common.paths import repo_root, setup_caches
from tsebench_common.testset import TestSet
from tsebench_common.timing import Timer

p = bench.base_parser(__doc__)
p.add_argument("--chunk", type=float, default=10.0)
p.add_argument("--overlap", type=float, default=2.0)
a = p.parse_args()
setup_caches()
dev = resolve_device(a.device)
import sb_lib as tl  # noqa: E402

threads = bench.set_threads(a.threads)
ts = TestSet(a.testset)
items = ts.subset(limit=a.limit)
timing_items = [it for it in ts.timing_items() if it in items] or items[:2]
outs = Path(a.outputs)
outs.mkdir(parents=True, exist_ok=True)
tl.load("cpu")  # make sure weights are downloaded before the timed load

mon = bench.MemoryMonitor(dev).start()
with Timer() as t_load:
    model = tl.load(dev)
load_s = t_load.elapsed


def process(it):
    x, _ = audio.load(it.mix, tl.SR)
    y = tl.separate(model, x, a.chunk, a.overlap)
    for i in range(2):
        audio.save(outs / f"{it.id}_s{i}.wav", y[i], tl.SR)


timing = bench.run(process, items, timing_items, repeats=a.repeats)
timing["load_time_s"] = round(load_s, 3)
timing["algorithmic_latency_ms"] = a.chunk * 1000
timing["algorithmic_latency_note"] = "separation window"
mem = mon.stop()

r = results.new_results("sepformer-whamr16k", "SepFormer (WHAMR! 16 kHz)", "separate")
r["model"].update(variants_tested=["speechbrain/sepformer-whamr16k (2 speakers, 16 kHz, trained on noisy reverberant mixtures)"],
                  params=bench.count_params(model.mods), params_source="measured",
                  disk_size_mb=bench.disk_size_mb(repo_root() / "cache" / "hf" / "models--speechbrain--sepformer-whamr16k"),
                  license="Apache-2.0 (SpeechBrain code and weights)", commercial="yes")
r["env"] = env_info(dev, "fp32", threads, ["torch", "speechbrain", "numpy"])
r["testset"] = {"name": ts.meta.get("name"), "manifest_sha256": results.manifest_sha256(a.testset),
                "n_items": len(items), "timing_items": len(timing_items)}
r["timing"] = timing
r["memory"] = mem
r["notes"] = [
    f"Chunked separation: {a.chunk:g} s windows, {a.overlap:g} s overlap; stream order aligned to the previous window by "
    "correlation on the overlap, linear crossfade (tsebench_common.separation.chunked).",
    "Each stream is scaled to the mixture RMS (SepFormer output scale is arbitrary).",
    "Blind 2-speaker separation. The target stream is picked in scripts/score.py by ECAPA cosine to the enrollment.",
    "Mixtures with 2 interferers have 3 speakers; the model still outputs 2 streams.",
    "Extra candidate for soft mode (not a row of the xlsx).",
]
results.write_all(r, a.out)
print(json.dumps({k: r["timing"][k] for k in ["rtf", "rtfx"]}), json.dumps(mem))
