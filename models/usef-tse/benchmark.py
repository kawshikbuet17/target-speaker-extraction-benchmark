#!/usr/bin/env python
"""Benchmark USEF-TFGridNet (WHAM! checkpoint, 8 kHz) on the shared test set. Offline, 8 s windows / 1 s crossfade.
Writes outputs/<id>.wav and results/results.json + results.md."""
import json
from pathlib import Path

from tsebench_common import audio, bench, results
from tsebench_common.device import env_info, resolve_device
from tsebench_common.paths import setup_caches
from tsebench_common.testset import TestSet
from tsebench_common.timing import Timer

p = bench.base_parser(__doc__)
p.add_argument("--variant", default="wham!", choices=["wham!", "whamr!", "wsj0-2mix"])
a = p.parse_args()
setup_caches()
dev = resolve_device(a.device)
import usef_lib as U  # noqa: E402

threads = bench.set_threads(a.threads)
ts = TestSet(a.testset)
items = ts.subset(limit=a.limit)
timing_items = [it for it in ts.timing_items() if it in items] or items[:2]
outs = Path(a.outputs)
outs.mkdir(parents=True, exist_ok=True)
U.ckpt_dir(a.variant)

mon = bench.MemoryMonitor(dev).start()
with Timer() as tl:
    m = U.load(dev, a.variant)
load_s = tl.elapsed


def process(it):
    y = U.extract(m, audio.load(it.mix, 16000)[0], audio.load(it.enroll, 16000)[0], dev)
    audio.save(outs / f"{it.id}.wav", y, 16000)


timing = bench.run(process, items, timing_items, repeats=a.repeats)
timing["load_time_s"] = round(load_s, 3)
timing["algorithmic_latency_ms"] = 8000
timing["algorithmic_latency_note"] = "8 s processing window (offline model)"
mem = mon.stop()

r = results.new_results("usef-tse", f"USEF-TFGridNet ({a.variant})", "extract")
r["model"].update(variants_tested=[f"ZBang/USEF-TSE chkpt/USEF-TFGridNet/{a.variant} (code commit bdaeb36)"],
                  params=bench.count_params(m), params_source="measured",
                  disk_size_mb=bench.disk_size_mb(U.ckpt_dir(a.variant) / "chkpt" / "USEF-TFGridNet" / a.variant),
                  license="CC BY-NC 4.0", commercial="no")
r["env"] = env_info(dev, "fp32", threads, ["torch", "numpy"])
r["testset"] = {"name": ts.meta.get("name"), "manifest_sha256": results.manifest_sha256(a.testset),
                "n_items": len(items), "timing_items": len(timing_items)}
r["timing"] = timing
r["memory"] = mem
r["notes"] = ["8 kHz model: input 16->8 kHz, output 8->16 kHz (no content above 4 kHz).",
              "8 s windows with 1 s linear crossfade (TF-GridNet attention grows with length); enrollment is given to "
              "each window, so there is no permutation issue.",
              "The USEF-Laura (generative LM) variant was not run (very large; ask first)."]
results.write_all(r, a.out)
print(json.dumps({k: timing[k] for k in ["rtf", "rtfx", "load_time_s"]}), json.dumps(mem), r["model"]["params"])
