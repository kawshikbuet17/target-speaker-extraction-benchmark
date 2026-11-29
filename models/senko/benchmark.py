#!/usr/bin/env python
"""Benchmark Senko diarization as a target-speaker gate (offline).

Two picks from the same run:
  results/      best speaker only           -> outputs/<id>.json
  results/thr/  all speakers with cos >= tau -> outputs_thr/<id>.json
tau = EER point of Senko's own centroids on the clean LibriSpeech trials (fixed before the mixtures).
"""
import json
from pathlib import Path

import numpy as np

from tsebench_common import audio, bench, results
from tsebench_common.device import env_info, resolve_device
from tsebench_common.paths import setup_caches
from tsebench_common.testset import TestSet
from tsebench_common.timing import Timer

p = bench.base_parser(__doc__)
a = p.parse_args()
setup_caches()
dev = resolve_device(a.device)
import senko_lib as s  # noqa: E402

threads = bench.set_threads(a.threads)
ts = TestSet(a.testset)
items = ts.subset(limit=a.limit)
timing_items = [it for it in ts.timing_items() if it in items] or items[:2]
outs, outs_thr = Path(a.outputs), Path(str(Path(a.outputs)).rstrip("/") + "_thr")
outs.mkdir(parents=True, exist_ok=True)
outs_thr.mkdir(parents=True, exist_ok=True)

mon = bench.MemoryMonitor(dev).start()
with Timer() as tl:
    d = s.Pipe(dev)
load_s = tl.elapsed

emb = {}
for l in (ts.root / ts.meta["embed_utts"]).read_text().split("\n"):
    if l.strip():
        u = l.split()[0]
        c = d.centroid(audio.load(ts.root / "embed" / f"{u}.wav", s.SR)[0])
        if c is not None:
            emb[u] = c
lab, sc = [], []
for l in (ts.root / ts.meta["trials"]).read_text().split("\n"):
    if l.strip():
        t, u, v = l.split()
        if u in emb and v in emb:
            lab.append(int(t))
            sc.append(float(np.dot(emb[u], emb[v])))
lab, sc = np.array(lab), np.array(sc)
cands = np.linspace(sc.min(), sc.max(), 2000)
fa = np.array([(sc[lab == 0] >= c).mean() for c in cands])
miss = np.array([(sc[lab == 1] < c).mean() for c in cands])
tau = round(float(cands[np.argmin(np.abs(fa - miss))]), 4)
print("tau", tau, "from", len(lab), "trials")


def process(it):
    x, _ = audio.load(it.mix, s.SR)
    segs, sims, _ = d.run(x, audio.load(it.enroll, s.SR)[0])
    for o, t in [(outs, None), (outs_thr, tau)]:
        (o / f"{it.id}.json").write_text(json.dumps({"segments": s.pick(segs, sims, t), "diarization": segs,
                                                      "speaker_cosine": sims, "tau": t}))


timing = bench.run(process, items, timing_items, repeats=a.repeats)
timing["load_time_s"] = round(load_s, 3)
timing["algorithmic_latency_ms"] = None
timing["algorithmic_latency_note"] = "whole file (offline clustering)"
mem = mon.stop()

import torch  # noqa: E402

repo_models = Path(__file__).resolve().parent / "repo" / "models"
seg_n = sum(v.numel() for v in torch.load(repo_models / "pyannote_segmentation_3.0" / "pytorch_model.bin",
                                         map_location="cpu", weights_only=False)["state_dict"].values())
cam_n = sum(v.numel() for v in torch.load(repo_models / "speech_campplus_sv_zh_en_16k-common_advanced" /
                                         "campplus_cn_en_common.pt", map_location="cpu").values())
for sub, name, pick_note in [("", "Senko + enrollment pick (best speaker)", "best speaker only"),
                              ("thr", "Senko + enrollment pick (cos >= tau)",
                               f"every speaker with cosine >= tau = {tau} (EER point on clean trials)")]:
    r = results.new_results("senko", name, "gate")
    r["model"].update(variants_tested=["senko commit 1bcb090 [nvidia]: pyannote segmentation-3.0 VAD + CAM++ zh-en advanced "
                                       "+ GPU spectral clustering (RAPIDS)"],
                      params=seg_n + cam_n, params_source="measured",
                      disk_size_mb=bench.disk_size_mb([repo_models / "pyannote_segmentation_3.0" / "pytorch_model.bin",
                                                       repo_models / "camplusplus_traced_cuda_optimized.pt"]),
                      license="MIT (code); bundled models MIT / Apache-2.0", commercial="yes")
    r["env"] = env_info(dev, "fp32", threads, ["torch", "senko", "cuml-cu12", "numpy"])
    r["testset"] = {"name": ts.meta.get("name"), "manifest_sha256": results.manifest_sha256(a.testset),
                    "n_items": len(items), "timing_items": len(timing_items)}
    r["timing"] = timing
    r["memory"] = mem
    r["not_measured"] = {"chunk_compute_ms": "offline (whole file)"}
    r["notes"] = ["Params = segmentation-3.0 (used as VAD) + CAM++ zh-en advanced (counted from the bundled checkpoints).",
                  f"Target pick: {pick_note}. Enrollment embedding = Senko centroid of the enrollment clip.",
                  "raw_segments used (merged_segments fill gaps up to 4 s and drop short segments)."]
    results.write_all(r, Path(a.out) / sub)
print(json.dumps({k: timing[k] for k in ["rtf", "rtfx", "load_time_s"]}), json.dumps(mem), seg_n + cam_n)
