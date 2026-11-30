#!/usr/bin/env python
"""Benchmark pyannote speech-separation-ami-1.0 (PixIT) on the shared test set. Needs HF_TOKEN in the environment.

Two results from one run:
  results/       separate + pick: all sources -> outputs/<id>_s<k>.wav; score.py picks with the shared ECAPA
  results/gate/  gate: diarization segments of the source closest to the enrollment -> outputs_gate/<id>.json
"""
import json
from pathlib import Path

import numpy as np

from tsebench_common import audio, bench, results
from tsebench_common.device import env_info, resolve_device
from tsebench_common.paths import repo_root, setup_caches
from tsebench_common.testset import TestSet
from tsebench_common.timing import Timer

p = bench.base_parser(__doc__)
a = p.parse_args()
setup_caches()
dev = resolve_device(a.device)
import sep_lib as S  # noqa: E402

threads = bench.set_threads(a.threads)
ts = TestSet(a.testset)
items = ts.subset(limit=a.limit)
timing_items = [it for it in ts.timing_items() if it in items] or items[:2]
outs, outs_g = Path(a.outputs), Path(str(Path(a.outputs)).rstrip("/") + "_gate")
outs.mkdir(parents=True, exist_ok=True)
outs_g.mkdir(parents=True, exist_ok=True)
S.Sep("cpu")  # download outside the timed load

mon = bench.MemoryMonitor(dev).start()
with Timer() as tl:
    m = S.Sep(dev)
load_s = tl.elapsed


def process(it):
    x, _ = audio.load(it.mix, S.SR)
    src, segs, labels, sims = m.run(x, audio.load(it.enroll, S.SR)[0])
    for f in outs.glob(f"{it.id}_s*.wav"):
        f.unlink()
    for k in range(len(src)):
        audio.save(outs / f"{it.id}_s{k}.wav", src[k], S.SR)
    best = max(sims, key=sims.get) if sims else None
    (outs_g / f"{it.id}.json").write_text(json.dumps({"segments": S.merge(segs, best) if best else [], "diarization": segs,
                                                      "speaker_cosine": sims, "target": best}))


timing = bench.run(process, items, timing_items, repeats=a.repeats)
timing["load_time_s"] = round(load_s, 3)
timing["algorithmic_latency_ms"] = None
timing["algorithmic_latency_note"] = "whole file (5 s sliding windows + global clustering)"
mem = mon.stop()

prm = m.params()
hf, pc = repo_root() / "cache" / "hf", repo_root() / "cache" / "pyannote"
disk = [pc / "models--pyannote--separation-ami-1.0", pc / "speechbrain", hf / "models--microsoft--wavlm-large"]
for sub, approach, name in [("", "separate", "pyannote speech-separation-ami-1.0 (separate + ECAPA pick)"),
                            ("gate", "gate", "pyannote speech-separation-ami-1.0 (diarization gate, enrollment pick on sources)")]:
    r = results.new_results("pyannote-separation-ami", name, approach)
    r["model"].update(variants_tested=["pyannote/speech-separation-ami-1.0 via pyannote.audio 3.3.2 (ToTaToNet / PixIT + "
                                       "SpeechBrain ECAPA clustering), default parameters (leakage_removal on)"],
                      params=prm["totatonet"] + prm["ecapa"], params_source="measured", disk_size_mb=bench.disk_size_mb(disk),
                      license="MIT (gated)", commercial="yes")
    r["env"] = env_info(dev, "fp32", threads, ["torch", "pyannote.audio", "transformers", "speechbrain", "numpy"])
    r["testset"] = {"name": ts.meta.get("name"), "manifest_sha256": results.manifest_sha256(a.testset),
                    "n_items": len(items), "timing_items": len(timing_items)}
    r["timing"] = timing
    r["memory"] = mem
    r["not_measured"] = {"chunk_compute_ms": "offline (whole file)"}
    r["notes"] = [f"Params: ToTaToNet {prm['totatonet']:,} (WavLM-based) + SpeechBrain ECAPA {prm['ecapa']:,}.",
                  "Separate + pick: score.py picks the source with the shared ECAPA (same embedding family as the pipeline)."
                  if sub == "" else
                  "Gate: diarization segments of the speaker whose separated source has the highest cosine to the enrollment "
                  "(pipeline's own SpeechBrain ECAPA)."]
    results.write_all(r, Path(a.out) / sub)
print(json.dumps({k: timing[k] for k in ["rtf", "rtfx", "load_time_s"]}), json.dumps(mem), prm)
