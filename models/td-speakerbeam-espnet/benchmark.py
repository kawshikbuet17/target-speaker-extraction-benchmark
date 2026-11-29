#!/usr/bin/env python
"""Benchmark ESPnet TD-SpeakerBeam (+ RawNet3 enrollment embedding) on the shared test set (offline, non-causal).
Writes outputs/<id>.wav and results/results.json + results.md. RTF includes the enrollment embedding."""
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
import tdsb_lib as T  # noqa: E402

threads = bench.set_threads(a.threads)
ts = TestSet(a.testset)
items = ts.subset(limit=a.limit)
timing_items = [it for it in ts.timing_items() if it in items] or items[:2]
outs = Path(a.outputs)
outs.mkdir(parents=True, exist_ok=True)
T.dirs()

mon = bench.MemoryMonitor(dev).start()
with Timer() as tl:
    m = T.TDSB(dev)
load_s = tl.elapsed


def process(it):
    y = m.extract(audio.load(it.mix, 16000)[0], audio.load(it.enroll, 16000)[0])
    audio.save(outs / f"{it.id}.wav", y, 16000)


timing = bench.run(process, items, timing_items, repeats=a.repeats)
timing["load_time_s"] = round(load_s, 3)
timing["algorithmic_latency_ms"] = None
timing["algorithmic_latency_note"] = "whole file (non-causal TCN)"
mem = mon.stop()

pp = m.params()
hf = repo_root() / "cache" / "hf"
r = results.new_results("td-speakerbeam-espnet", "TD-SpeakerBeam (ESPnet, wsj0-2mix) + RawNet3", "extract")
r["model"].update(variants_tested=["wyz/td_speakerbeam_with_rawnet3_on_wsj0_2mix (100epoch) + espnet/voxcelebs12_rawnet3 "
                                   "(L2-normalized 192-dim embedding of the 16 kHz enrollment)"],
                  params=pp["td_speakerbeam"] + pp["rawnet3"], params_source="measured",
                  disk_size_mb=bench.disk_size_mb([hf / "models--wyz--td_speakerbeam_with_rawnet3_on_wsj0_2mix",
                                                   hf / "models--espnet--voxcelebs12_rawnet3"]),
                  license="CC-BY-4.0 (both checkpoints)", commercial="yes")
r["env"] = env_info(dev, "fp32", threads, ["torch", "espnet", "numpy"])
r["testset"] = {"name": ts.meta.get("name"), "manifest_sha256": results.manifest_sha256(a.testset),
                "n_items": len(items), "timing_items": len(timing_items)}
r["timing"] = timing
r["memory"] = mem
r["notes"] = [
    f"Params: TD-SpeakerBeam {pp['td_speakerbeam']:,} + RawNet3 {pp['rawnet3']:,}.",
    "8 kHz model: input resampled 16->8 kHz, output 8->16 kHz (no content above 4 kHz).",
    "The enrollment embedding must be L2-normalized; raw RawNet3 vectors give garbage output (SI-SDR about -50 dB).",
]
results.write_all(r, a.out)
print(json.dumps({k: timing[k] for k in ["rtf", "rtfx", "load_time_s"]}), json.dumps(mem), pp)
