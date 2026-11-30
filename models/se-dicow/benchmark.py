#!/usr/bin/env python
"""Benchmark SE-DiCoW (self-enrolled DiCoW) as a target-speaker ASR on top of DiariZen-Large (offline second pass).

Input diarization + target speaker = ../diarizen/outputs/<id>.json (DiariZen-Large, enrollment pick by best cosine),
so run ../diarizen/benchmark.py first. Timing covers DiCoW only (DiariZen's own RTF is in ../diarizen/results).
Writes outputs/<id>.txt (target transcript), outputs/<id>.json (all words with speakers) and results/.
"""
import json
from pathlib import Path

from tsebench_common import audio, bench, results
from tsebench_common.device import env_info, resolve_device
from tsebench_common.paths import setup_caches
from tsebench_common.testset import TestSet
from tsebench_common.timing import Timer

p = bench.base_parser(__doc__)
p.add_argument("--diar", default="../diarizen/outputs", help="folder with DiariZen <id>.json outputs")
a = p.parse_args()
setup_caches()
dev = resolve_device(a.device)
import dicow_lib as D  # noqa: E402

threads = bench.set_threads(a.threads)
ts = TestSet(a.testset)
items = ts.subset(limit=a.limit)
timing_items = [it for it in ts.timing_items() if it in items] or items[:2]
outs = Path(a.outputs)
outs.mkdir(parents=True, exist_ok=True)
diar = Path(a.diar)
D.load("cpu")  # download + remote code outside the timed load

mon = bench.MemoryMonitor(dev).start()
with Timer() as tl:
    pipe = D.load(dev)
load_s = tl.elapsed


def process(it):
    o = json.loads((diar / f"{it.id}.json").read_text())
    target = max(o["speaker_cosine"], key=o["speaker_cosine"].get) if o["speaker_cosine"] else None
    x, _ = audio.load(it.mix, D.SR)
    text, words, _ = D.run(pipe, x, o["diarization"], str(target))
    (outs / f"{it.id}.txt").write_text(text + "\n")
    (outs / f"{it.id}.json").write_text(json.dumps({"target": str(target), "words": words}))


timing = bench.run(process, items, timing_items, repeats=a.repeats)
timing["load_time_s"] = round(load_s, 3)
timing["algorithmic_latency_ms"] = None
timing["algorithmic_latency_note"] = "whole file (offline: needs the full diarization; decodes 30 s windows)"
mem = mon.stop()

r = results.new_results("se-dicow", "SE-DiCoW on DiariZen-Large (enrollment pick)", "ts-asr")
r["model"].update(variants_tested=[f"{D.REPO} @ {D.REV[:7]} (transformers 4.55, trust_remote_code), fp32, generation_config "
                                   "defaults; diarization: DiariZen-Large outputs from ../diarizen"],
                  params=sum(q.numel() for q in pipe.model.parameters()), params_source="measured",
                  disk_size_mb=bench.disk_size_mb([Path(D.__file__).parent.parent.parent / "cache" / "hf" / "models--BUT-FIT--SE-DiCoW"]),
                  license="Apache-2.0 (model card)", commercial="yes")
r["env"] = env_info(dev, "fp32", threads, ["torch", "transformers", "numpy"])
r["testset"] = {"name": ts.meta.get("name"), "manifest_sha256": results.manifest_sha256(a.testset),
                "n_items": len(items), "timing_items": len(timing_items)}
r["timing"] = timing
r["memory"] = mem
r["not_measured"] = {"diarization_time": "DiariZen-Large runs separately (../diarizen); its RTF is not included here"}
r["notes"] = [
    "STNO masks (silence / target / non-target / overlap at 50 Hz) built from the DiariZen diarization, as in the DiCoW "
    "repo's pipeline.py; one decoding per diarized speaker; the target = DiariZen speaker with the best enrollment cosine.",
    "Self-enrollment as in the DiCoW repo: for each speaker the 30 s window where it talks alone most is passed as "
    "the enrollment (cross-attention). Our enrollment clip is only used to pick the target speaker.",
    "Word times are spread evenly inside Whisper timestamp segments (approximate; used for the leakage metric).",
]
results.write_all(r, a.out)
print(json.dumps({k: timing[k] for k in ["rtf", "rtfx", "load_time_s"]}), json.dumps(mem), r["model"]["params"])
