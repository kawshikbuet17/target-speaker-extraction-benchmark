#!/usr/bin/env python
"""Benchmark the NeMo cascaded diarizer (MarbleNet VAD + TitaNet-L + clustering + MSDD, NeMo 2.5.3) as a target-speaker gate (offline).

Two picks from the same run:
  results/      best speaker only           -> outputs/<id>.json
  results/thr/  all speakers with cos >= tau -> outputs_thr/<id>.json
tau = EER point of the pipeline's TitaNet-L embedding on the clean LibriSpeech trials (fixed before the mixtures).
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
import nemo_lib as s  # noqa: E402

threads = bench.set_threads(a.threads)
ts = TestSet(a.testset)
items = ts.subset(limit=a.limit)
timing_items = [it for it in ts.timing_items() if it in items] or items[:2]
outs, outs_thr = Path(a.outputs), Path(str(Path(a.outputs)).rstrip("/") + "_thr")
outs.mkdir(parents=True, exist_ok=True)
outs_thr.mkdir(parents=True, exist_ok=True)
s.Pipe("cpu")  # downloads outside the timed load

mon = bench.MemoryMonitor(dev).start()
with Timer() as tl:
    d = s.Pipe(dev)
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

nc = repo_root() / "cache" / "nemo"
disk = [nc / s.MSDD, nc / s.VAD]
prm = d.params()
for sub, name, pick_note in [("", "NeMo cascaded diarizer (TitaNet + MSDD) + enrollment pick (best speaker)", "best speaker only"),
                              ("thr", "NeMo cascaded diarizer (TitaNet + MSDD) + enrollment pick (cos >= tau)",
                               f"every speaker with cosine >= tau = {tau} (EER point on clean trials)")]:
    r = results.new_results("nemo-cascaded-diarizer", name, "gate")
    r["model"].update(variants_tested=[f"NeMo 2.5.3 NeuralDiarizer: {s.VAD} + {s.MSDD} (TitaNet-L inside, multiscale "
                                       "1.5-0.5 s, NME spectral clustering, MSDD sigmoid 0.7), API default config"],
                      params=prm["total"], params_source="measured", disk_size_mb=bench.disk_size_mb(disk),
                      license="Apache-2.0 (NeMo code); MSDD + MarbleNet weights: NGC Terms of Use", commercial="unclear")
    r["env"] = env_info(dev, "fp32", threads, ["torch", "torchaudio", "nemo_toolkit", "numpy"])
    r["testset"] = {"name": ts.meta.get("name"), "manifest_sha256": results.manifest_sha256(a.testset),
                    "n_items": len(items), "timing_items": len(timing_items)}
    r["timing"] = timing
    r["memory"] = mem
    r["not_measured"] = {"chunk_compute_ms": "offline (whole file)"}
    r["notes"] = [f"Params = MarbleNet VAD {prm['vad']:,} + TitaNet-L {prm['titanet']:,} + MSDD decoder {prm['msdd']:,}.",
                  f"Target pick: {pick_note}. Each speaker embedded with the pipeline's TitaNet on up to 20 s of its "
                  "non-overlapped audio; enrollment embedded with the same model.",
                  "Speaker count automatic (max 8); MSDD gives overlap-aware output (max 2 overlapping speakers).",
                  "Each file is written to a temp 16 kHz wav because NeuralDiarizer takes a file path (included in timing)."]
    results.write_all(r, Path(a.out) / sub)
print(json.dumps({k: timing[k] for k in ["rtf", "rtfx", "load_time_s"]}), json.dumps(mem), prm)
