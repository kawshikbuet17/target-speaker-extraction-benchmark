#!/usr/bin/env python
"""Run a diarize + extract combo (demo/combo.py) over the test set, streamed in 200 ms pushes, no enrollment.

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<gpu> demo/.venv/bin/python demo/bench_combo.py combo-nemotron-realtse

Writes demo/bench/<slug>/outputs/<id>_s<k>.wav (one per found speaker) and demo/bench/<slug>/results/timing.json.
Score with: eval/.venv/bin/python scripts/score_soft.py --model-dir demo/bench/<slug> --name "<name>"
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from combo import COMBOS, ComboWorker  # noqa: E402
from workers import ROOT  # noqa: E402

SR = 16000

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("slug", choices=list(COMBOS))
ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
ap.add_argument("--push-ms", type=float, default=200)
ap.add_argument("--limit", type=int, default=None)
a = ap.parse_args()

out = ROOT / "demo" / "bench" / a.slug
(out / "outputs").mkdir(parents=True, exist_ok=True)
(out / "results").mkdir(parents=True, exist_ok=True)
items = json.loads((ROOT / "data" / "manifest.json").read_text())["items"][: a.limit]

w = ComboWorker(a.slug, a.device)
t = time.perf_counter()
r, _ = w.request("load", None, options={})
if not r["ok"]:
    sys.exit(r["error"])
load_s = time.perf_counter() - t
step = int(SR * a.push_ms / 1000)
per, push_ms, ext_ms, audio_s, proc_s = {}, [], [], 0.0, 0.0
for it in items:
    x, sr = sf.read(ROOT / "data" / it["mix"], dtype="float32")
    assert sr == SR
    for p in (out / "outputs").glob(f"{it['id']}_s*.wav"):
        p.unlink()
    r, _ = w.request("start")
    t0 = time.perf_counter()
    for i in range(0, len(x), step):
        t = time.perf_counter()
        r, _ = w.request("push", x[i:i + step])
        if not r["ok"]:
            sys.exit(f"{it['id']}: {r['error']}")
        push_ms.append((time.perf_counter() - t) * 1000)
    r, _ = w.request("finish")
    if not r["ok"]:
        sys.exit(f"{it['id']}: {r['error']}")
    dt = time.perf_counter() - t0
    audio_s += len(x) / SR
    proc_s += dt
    ext_ms += w.ext_ms
    k_out = 0
    for k in sorted(w.tracks):
        y = np.pad(w.tracks[k], (0, max(0, len(x) - len(w.tracks[k]))))[: len(x)]
        if (np.abs(y) > 1e-4).sum() < 0.3 * SR:
            continue
        sf.write(out / "outputs" / f"{it['id']}_s{k_out}.wav", y, SR)
        k_out += 1
    per[it["id"]] = {"speakers_found": k_out, "voiceprints_s": {f"spk{k}": round(len(v) / SR, 1) for k, v in w.enroll.items()},
                     "extractor_calls": len(w.ext_ms), "rtf": round(dt / (len(x) / SR), 3)}
    print(it["id"], per[it["id"]], flush=True)
w.close()
p = np.array(push_ms)
res = {"slug": a.slug, "device": a.device, "push_ms": a.push_ms, "load_s": round(load_s, 2), "n_items": len(per),
       "rtf": round(proc_s / audio_s, 3), "push_ms_mean": round(float(p.mean()), 1), "push_ms_p95": round(float(np.percentile(p, 95)), 1),
       "push_ms_max": round(float(p.max()), 1), "extract_ms_mean": round(float(np.mean(ext_ms)), 1) if ext_ms else None,
       "extract_ms_p95": round(float(np.percentile(ext_ms, 95)), 1) if ext_ms else None,
       "items_with_no_voiceprint": sum(1 for v in per.values() if not v["voiceprints_s"]),
       "note": "as fast as possible (not paced); one warm process; extractor runs once per active speaker per hop",
       "per_item": per}
(out / "results" / "timing.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "per_item"}, indent=1))
