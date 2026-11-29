#!/usr/bin/env python
"""Variant: keep every diarized speaker whose cosine to the enrollment is >= tau, instead of only the best one.

tau = EER threshold of the same WeSpeaker ONNX model on the clean LibriSpeech trials (data/embed), so it is
fixed without looking at the test mixtures. Reads outputs/<id>.json from benchmark.py (no diarization rerun),
writes outputs_thr/<id>.json and results/thr/results.json (timing copied: the pick step is the same).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from tsebench_common import audio, results
from tsebench_common.paths import setup_caches
from tsebench_common.testset import TestSet

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--testset", default="../../data")
a = ap.parse_args()
setup_caches()
import diarize_lib as d  # noqa: E402

ts = TestSet(a.testset)
pk = d.Picker()
emb = {}
for l in (ts.root / ts.meta["embed_utts"]).read_text().split("\n"):
    if l.strip():
        u = l.split()[0]
        emb[u] = pk.embed(audio.load(ts.root / "embed" / f"{u}.wav", d.SR)[0])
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

out = Path("outputs_thr")
out.mkdir(exist_ok=True)
for f in sorted(Path("outputs").glob("*.json")):
    g = json.loads(f.read_text())
    sims = g["speaker_cosine"]
    keep_spk = {s for s, v in sims.items() if v >= tau} or ({max(sims, key=sims.get)} if sims else set())
    segs = sorted([s, e] for s, e, lab_ in g["diarization"] if lab_ in keep_spk)
    merged = []
    for s, e in segs:
        if merged and s <= merged[-1][1] + 0.05:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([round(s, 3), round(e, 3)])
    g["segments"], g["tau"] = merged, tau
    (out / f.name).write_text(json.dumps(g))
r = results.load("results/results.json")
r["model"]["name"] = "diarize (PyPI) + enrollment pick (all clusters >= tau)"
r["quality"] = {}
r["notes"][1] = (f"Target pick: keep every diarized speaker with cosine >= tau = {tau} (EER point of the same WeSpeaker "
                 "ONNX on clean LibriSpeech trials); if none, keep the best one. Timing copied from the best-cluster run.")
Path("results/thr").mkdir(parents=True, exist_ok=True)
results.write_all(r, "results/thr")
