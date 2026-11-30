#!/usr/bin/env python
"""Benchmark SAM-Audio base (span prompt on the prepended enrollment + text "a person speaking", fp16) on the shared test set.
Needs HF_TOKEN. Offline, whole file.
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
import sam_lib as C
import torch  # noqa: E402

threads = bench.set_threads(a.threads)
ts = TestSet(a.testset)
items = ts.subset(limit=a.limit)
timing_items = [it for it in ts.timing_items() if it in items] or items[:2]
outs = Path(a.outputs)
outs.mkdir(parents=True, exist_ok=True)

mon = bench.MemoryMonitor(dev).start()
with Timer() as tl:
    m = C.Sam(dev)
load_s = tl.elapsed


def process(it):
    torch.manual_seed(0)  # flow-matching sampler starts from noise
    y = m.extract(audio.load(it.mix, 16000)[0], audio.load(it.enroll, 16000)[0])
    audio.save(outs / f"{it.id}.wav", y, 16000)


timing = bench.run(process, items, timing_items, repeats=a.repeats)
timing["load_time_s"] = round(load_s, 3)
timing["algorithmic_latency_ms"] = None
timing["algorithmic_latency_note"] = "whole file (offline generative separation)"
mem = mon.stop()

r = results.new_results("sam-audio", "SAM-Audio base-tv (enrollment span prompt, fp16)", "extract")
r["model"].update(variants_tested=[f"{C.REPO} @ ab0acdd, sam-audio @ bb4c699, fp16, 1 candidate, default ODE (midpoint, 16 steps)"],
                  params=sum(m.params().values()), params_source="measured",
                  disk_size_mb=None,
                  license="SAM License (commercial OK, with use restrictions)", commercial="yes")
r["env"] = env_info(dev, "fp16", threads, ["torch", "transformers", "numpy"])
r["testset"] = {"name": ts.meta.get("name"), "manifest_sha256": results.manifest_sha256(a.testset),
                "n_items": len(items), "timing_items": len(timing_items)}
r["timing"] = timing
r["memory"] = mem
r["notes"] = ["Enrollment hook: enrollment + 0.3 s silence + mixture; '+' span anchor over the enrollment; text 'a person "
              "speaking'; output cut back to the mixture. 48 kHz model, 16 kHz in/out.",
              "Rankers (ImageBind/CLAP) not loaded: only used with several candidates. Vision encoder kept on CPU (video only).",
              "Params include the unused vision encoder (671M) and span predictor (1.53B) that load with the model."]
results.write_all(r, a.out)
print(json.dumps({k: timing[k] for k in ["rtf", "rtfx", "load_time_s"]}), json.dumps(mem), r["model"]["params"])
