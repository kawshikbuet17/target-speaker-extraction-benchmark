#!/usr/bin/env python
"""Run Silero VAD (streaming, 32 ms chunks) on one wav. Writes speech segments as JSON.
Optional --output-wav writes the input with non-speech zeroed."""
import argparse
import json

import numpy as np

from tsebench_common import audio
from tsebench_common.device import add_device_arg, resolve_device
from tsebench_common.paths import setup_caches
from silero_stream import SR, load, probs_to_segments, stream_probs

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--input", required=True)
ap.add_argument("--output", required=True, help="segments JSON")
ap.add_argument("--output-wav", default=None)
ap.add_argument("--enroll", default=None, help="ignored (VAD has no enrollment)")
ap.add_argument("--threshold", type=float, default=0.5)
add_device_arg(ap)
a = ap.parse_args()
setup_caches()
dev = resolve_device(a.device)
x, _ = audio.load(a.input, SR)
m = load(dev)
probs, times = stream_probs(m, x, dev, sync=False)
segs = probs_to_segments(probs, a.threshold)
json.dump({"segments": segs, "sr": SR}, open(a.output, "w"))
print(f"{len(segs)} speech segments, {len(x) / SR:.1f}s audio, mean chunk {1000 * times.mean():.2f} ms on {dev}")
if a.output_wav:
    mask = np.zeros(len(x), np.float32)
    for s, e in segs:
        mask[int(s * SR):int(e * SR)] = 1
    audio.save(a.output_wav, x * mask, SR)
