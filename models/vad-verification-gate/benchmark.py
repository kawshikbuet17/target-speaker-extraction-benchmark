#!/usr/bin/env python
"""Benchmark the DIY gate (Silero VAD + CAM++ verification on 1 s blocks) on the shared test set.

Threshold: the EER point of CAM++ on the clean LibriSpeech trials (data/embed), computed here,
so it is fixed before the mixtures are seen. Writes outputs/<id>.json and results/results.json + .md.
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
p.add_argument("--threshold", type=float, default=None, help="override the calibrated threshold")
a = p.parse_args()
setup_caches()
dev = resolve_device(a.device)
import gate_lib as g  # noqa: E402

threads = bench.set_threads(a.threads)
ts = TestSet(a.testset)
items = ts.subset(limit=a.limit)
timing_items = [it for it in ts.timing_items() if it in items] or items[:2]
outs = Path(a.outputs)
outs.mkdir(parents=True, exist_ok=True)
g.campp_dir()

mon = bench.MemoryMonitor(dev).start()
with Timer() as tl:
    gate = g.Gate(dev)
load_s = tl.elapsed

# calibration on clean trials (not the test mixtures)
emb = {}
for l in (ts.root / ts.meta["embed_utts"]).read_text().split("\n"):
    if l.strip():
        uid = l.split()[0]
        emb[uid] = gate.embed(audio.load(ts.root / "embed" / f"{uid}.wav", g.SR)[0])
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
eer_thr = float(cands[np.argmin(np.abs(fa - miss))])
gate.threshold = a.threshold if a.threshold is not None else round(eer_thr, 4)
print(f"threshold {gate.threshold} (clean-trial EER point {eer_thr:.4f})")


def process(it):
    x, _ = audio.load(it.mix, g.SR)
    acc, blocks, vad_t, blk_t = gate.run(x, audio.load(it.enroll, g.SR)[0])
    (outs / f"{it.id}.json").write_text(json.dumps({"segments": acc, "blocks": blocks, "threshold": gate.threshold}))
    return {"chunk_times": blk_t.tolist(), "first_output_s": float(blk_t[0]) if len(blk_t) else None}


timing = bench.run(process, items, timing_items, repeats=a.repeats,
                   streaming={"chunk_ms": 1000.0, "lookahead_ms": 32.0, "algorithmic_latency_ms": 1032.0})
timing["load_time_s"] = round(load_s, 3)
mem = mon.stop()

pp = gate.params()
r = results.new_results("vad-verification-gate", "VAD + verification gate (Silero + CAM++)", "gate")
r["model"].update(variants_tested=["Silero VAD 6.3 (16 kHz) + 3D-Speaker CAM++ VoxCeleb (v1.0.2), 1 s blocks"],
                  params=sum(pp.values()), params_source="measured",
                  disk_size_mb=bench.disk_size_mb([g.campp_dir() / g.CAMPP[2]]),
                  license="MIT (Silero) + Apache-2.0 (CAM++)", commercial="yes")
r["env"] = env_info(dev, "fp32", threads, ["torch", "torchaudio", "silero-vad", "modelscope", "numpy"])
r["testset"] = {"name": ts.meta.get("name"), "manifest_sha256": results.manifest_sha256(a.testset),
                "n_items": len(items), "timing_items": len(timing_items)}
r["timing"] = timing
r["memory"] = mem
r["notes"] = [
    f"Params: Silero 16 kHz {pp['silero_vad_16k']:,} + CAM++ {pp['campplus']:,}.",
    f"Threshold {gate.threshold}: EER point of CAM++ on the clean LibriSpeech trials (calibrated before scoring).",
    "Chunk = 1 s verification block; its compute = CAM++ on the block + Silero on that block's 31 VAD chunks. "
    "Algorithmic latency = 1 s block + 32 ms VAD chunk.",
    "Silero sets torch to 1 CPU thread on import.",
]
results.write_all(r, a.out)
print(json.dumps({k: r["timing"][k] for k in ["rtf", "streaming"]}), json.dumps(mem))
