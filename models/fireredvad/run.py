#!/usr/bin/env python
"""Run FireRedVAD on one wav and write speech segments as JSON.
--mode stream: Stream-VAD, one 25 ms window every 10 ms (real-time). --mode offline: non-streaming VAD."""
import argparse
import json

import numpy as np

from tsebench_common import audio
from tsebench_common.device import add_device_arg, resolve_device
from tsebench_common.paths import setup_caches

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--input", required=True)
ap.add_argument("--output", required=True, help="segments JSON")
ap.add_argument("--output-wav", default=None)
ap.add_argument("--enroll", default=None, help="ignored (VAD has no enrollment)")
ap.add_argument("--mode", choices=["stream", "offline"], default="stream")
add_device_arg(ap)
a = ap.parse_args()
setup_caches()
dev = resolve_device(a.device)
import firered_lib as fl  # noqa: E402  (after cache setup)

x, _ = audio.load(a.input, fl.SR)
if a.mode == "stream":
    segs, times = fl.stream(fl.load_stream(dev), x, dev)
    print(f"mean per-hop compute {1e3 * times.mean():.3f} ms on {dev}")
else:
    segs = fl.offline(fl.load_offline(dev), x)
json.dump({"segments": segs, "sr": fl.SR}, open(a.output, "w"))
print(f"{len(segs)} speech segments, {len(x) / fl.SR:.1f}s audio")
if a.output_wav:
    m = np.zeros(len(x), np.float32)
    for s, e in segs:
        m[int(s * fl.SR):int(e * fl.SR)] = 1
    audio.save(a.output_wav, x * m, fl.SR)
