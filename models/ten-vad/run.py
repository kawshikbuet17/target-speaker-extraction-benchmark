#!/usr/bin/env python
"""Run TEN-VAD (streaming, 16 ms hops) on one wav. Writes speech segments as JSON.
TEN-VAD is a CPU-only native library; --device cuda falls back to cpu with a warning."""
import argparse
import json
import warnings

import numpy as np

from tsebench_common import audio
from tsebench_common.device import add_device_arg, resolve_device
from tenvad_lib import SR, TenVad, flags_to_segments, stream

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--input", required=True)
ap.add_argument("--output", required=True, help="segments JSON")
ap.add_argument("--output-wav", default=None)
ap.add_argument("--enroll", default=None, help="ignored (VAD has no enrollment)")
ap.add_argument("--hop", type=int, default=256, choices=[160, 256])
ap.add_argument("--threshold", type=float, default=0.5)
add_device_arg(ap)
a = ap.parse_args()
if resolve_device(a.device) == "cuda":
    warnings.warn("TEN-VAD runs on CPU only; using cpu")
x, _ = audio.load(a.input, SR)
probs, flags, times = stream(TenVad(a.hop, a.threshold), x, a.hop)
segs = flags_to_segments(flags, a.hop)
json.dump({"segments": segs, "sr": SR}, open(a.output, "w"))
print(f"{len(segs)} speech segments, {len(x) / SR:.1f}s audio, mean hop compute {1e3 * times.mean():.3f} ms")
if a.output_wav:
    m = np.zeros(len(x), np.float32)
    for s, e in segs:
        m[int(s * SR):int(e * SR)] = 1
    audio.save(a.output_wav, x * m, SR)
