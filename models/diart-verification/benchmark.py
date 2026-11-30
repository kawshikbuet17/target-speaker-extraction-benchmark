#!/usr/bin/env python
"""Benchmark diart (streaming, enrollment prefeed) as a target-speaker gate.
5 s window, 0.5 s step, 0.5 s latency. Chunk = one 0.5 s step. Needs HF_TOKEN in the environment.
Writes outputs/<id>.json and results/results.json + results.md."""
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
import diart_lib as D  # noqa: E402

threads = bench.set_threads(a.threads)
ts = TestSet(a.testset)
items = ts.subset(limit=a.limit)
timing_items = [it for it in ts.timing_items() if it in items] or items[:2]
outs = Path(a.outputs)
outs.mkdir(parents=True, exist_ok=True)
D.Gate("cpu").params()  # downloads outside the timed load

mon = bench.MemoryMonitor(dev).start()
with Timer() as tl:
    g = D.Gate(dev)
    n_params = g.params()  # forces the lazy model load
load_s = tl.elapsed


def process(it):
    x, _ = audio.load(it.mix, D.SR)
    segs, tgt, times, labs = g.run(x, audio.load(it.enroll, D.SR)[0])
    (outs / f"{it.id}.json").write_text(json.dumps({"segments": segs, "target_label": tgt, "labels": labs,
                                                     "channel0_drift": int(tgt != "speaker0")}))
    n_live = int(len(x) / D.SR / g.step)
    live = times[-n_live:] if n_live else times
    return {"chunk_times": live.tolist(), "first_output_s": float(live[0])}


timing = bench.run(process, items, timing_items, repeats=a.repeats,
                   streaming={"chunk_ms": g.step * 1000, "lookahead_ms": 0, "algorithmic_latency_ms": g.latency * 1000})
timing["load_time_s"] = round(load_s, 3)
mem = mon.stop()

hf = repo_root() / "cache" / "hf"
pc = repo_root() / "cache" / "pyannote"  # pyannote.audio 3.x cache
r = results.new_results("diart-verification", "diart + enrollment prefeed (seg-3.0 + WeSpeaker R34-LM)", "gate")
r["model"].update(variants_tested=["diart 0.9.2: pyannote/segmentation-3.0 + pyannote/wespeaker-voxceleb-resnet34-LM, "
                                   "duration 5 s, step 0.5 s, latency 0.5 s, default tau/rho/delta"],
                  params=n_params, params_source="measured",
                  disk_size_mb=bench.disk_size_mb([pc / "models--pyannote--segmentation-3.0", pc / "models--pyannote--wespeaker-voxceleb-resnet34-LM"]),
                  license="MIT (diart, segmentation-3.0 gated) + CC-BY-4.0 (WeSpeaker)", commercial="yes")
r["env"] = env_info(dev, "fp32", threads, ["torch", "diart", "pyannote.audio", "numpy"])
r["testset"] = {"name": ts.meta.get("name"), "manifest_sha256": results.manifest_sha256(a.testset),
                "n_items": len(items), "timing_items": len(timing_items)}
r["timing"] = timing
r["memory"] = mem
r["notes"] = [
    "Enrollment prefeed: enrollment + 0.3 s silence + mixture; target = diart label with most speech inside the "
    "enrollment span. channel0_drift = 1 if that label is not speaker0.",
    "Chunk stats = live mixture steps only; RTF includes the prefeed.",
    "Algorithmic latency = diart latency setting (0.5 s); each output covers the newest 0.5 s step.",
]
results.write_all(r, a.out)
print(json.dumps({k: timing[k] for k in ["rtf", "streaming"]}), json.dumps(mem), n_params)
