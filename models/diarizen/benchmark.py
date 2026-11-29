#!/usr/bin/env python
"""Benchmark DiariZen (--variant large | base) as a target-speaker gate (offline).

Two picks from the same run:
  results/      best speaker only           -> outputs/<id>.json
  results/thr/  all speakers with cos >= tau -> outputs_thr/<id>.json
tau = EER point of the pipeline's WeSpeaker ResNet34-LM on the clean LibriSpeech trials (fixed before the mixtures).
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
p.add_argument("--variant", default="large", choices=["large", "base"])
a = p.parse_args()
setup_caches()
dev = resolve_device(a.device)
import dz_lib as s  # noqa: E402

threads = bench.set_threads(a.threads)
ts = TestSet(a.testset)
items = ts.subset(limit=a.limit)
timing_items = [it for it in ts.timing_items() if it in items] or items[:2]
outs, outs_thr = Path(a.outputs), Path(str(Path(a.outputs)).rstrip("/") + "_thr")
outs.mkdir(parents=True, exist_ok=True)
outs_thr.mkdir(parents=True, exist_ok=True)
s.Pipe("cpu", a.variant)  # downloads outside the timed load

mon = bench.MemoryMonitor(dev).start()
with Timer() as tl:
    d = s.Pipe(dev, a.variant)
load_s = tl.elapsed

emb = {}
for l in (ts.root / ts.meta["embed_utts"]).read_text().split("\n"):
    if l.strip():
        u = l.split()[0]
        emb[u] = d.embed(audio.load(ts.root / "embed" / f"{u}.wav", s.SR)[0])
lab, sc = [], []
for l in (ts.root / ts.meta["trials"]).read_text().split("\n"):
    if l.strip():
        t, u, v = l.split()
        lab.append(int(t))
        sc.append(float(np.dot(emb[u], emb[v])))
lab, sc = np.array(lab), np.array(sc)
cands = np.linspace(sc.min(), sc.max(), 2000)
fa = np.array([(sc[lab == 0] >= c).mean() for c in cands])
miss = np.array([(sc[lab == 1] < c).mean() for c in cands])
tau = round(float(cands[np.argmin(np.abs(fa - miss))]), 4)
print("tau", tau)


def process(it):
    x, _ = audio.load(it.mix, s.SR)
    segs, sims = d.run(x, audio.load(it.enroll, s.SR)[0])
    sims_s = {str(k): v for k, v in sims.items()}
    for o, t in [(outs, None), (outs_thr, tau)]:
        (o / f"{it.id}.json").write_text(json.dumps({"segments": s.pick(segs, sims, t), "diarization": segs,
                                                      "speaker_cosine": sims_s, "tau": t}))


timing = bench.run(process, items, timing_items, repeats=a.repeats)
timing["load_time_s"] = round(load_s, 3)
timing["algorithmic_latency_ms"] = None
timing["algorithmic_latency_note"] = "whole file (offline clustering)"
mem = mon.stop()

hf = repo_root() / "cache" / "hf"
disk = [hf / ("models--" + s.REPOS[a.variant].replace("/", "--")), hf / "models--pyannote--wespeaker-voxceleb-resnet34-LM"]
for sub, name, pick_note in [("", f"DiariZen {a.variant} + enrollment pick (best speaker)", "best speaker only"),
                              ("thr", f"DiariZen {a.variant} + enrollment pick (cos >= tau)",
                               f"every speaker with cosine >= tau = {tau} (EER point on clean trials)")]:
    r = results.new_results("diarizen", name, "gate")
    r["model"].update(variants_tested=[f"{s.REPOS[a.variant]} (DiariZen commit 844f555): WavLM-{a.variant}-s80 + Conformer EEND "
                                       "segmentation, WeSpeaker ResNet34-LM, VBx clustering; shipped config"],
                      params=d.params(), params_source="measured", disk_size_mb=bench.disk_size_mb(disk),
                      license="CC BY-NC 4.0 weights; MIT code; WeSpeaker CC-BY-4.0", commercial="no")
    r["env"] = env_info(dev, "fp32", threads, ["torch", "torchaudio", "pyannote.audio", "diarizen", "numpy"])
    r["testset"] = {"name": ts.meta.get("name"), "manifest_sha256": results.manifest_sha256(a.testset),
                    "n_items": len(items), "timing_items": len(timing_items)}
    r["timing"] = timing
    r["memory"] = mem
    r["not_measured"] = {"chunk_compute_ms": "offline (whole file)"}
    r["notes"] = ["Params = DiariZen segmentation (WavLM + Conformer) + WeSpeaker ResNet34-LM.",
                  f"Target pick: {pick_note}. Each speaker's audio (up to 20 s) embedded with the pipeline's "
                  "WeSpeaker model and compared with the enrollment embedding.", "Speaker count automatic; overlap-aware output."]
    results.write_all(r, Path(a.out) / sub)
print(json.dumps({k: timing[k] for k in ["rtf", "rtfx", "load_time_s"]}), json.dumps(mem), d.params())
