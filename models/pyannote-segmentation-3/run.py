#!/usr/bin/env python
"""Speech activity with pyannote segmentation-3.0 (VoiceActivityDetection pipeline). Needs HF_TOKEN in the environment
(the model is gated). Writes speech segments as JSON."""
import argparse
import json

import numpy as np

from tsebench_common import audio
from tsebench_common.device import add_device_arg, resolve_device
from tsebench_common.paths import setup_caches

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--input", required=True)
ap.add_argument("--output", required=True)
ap.add_argument("--output-wav", default=None)
ap.add_argument("--enroll", default=None, help="ignored (no enrollment)")
add_device_arg(ap)
a = ap.parse_args()
setup_caches()
dev = resolve_device(a.device)
import seg_lib as s  # noqa: E402

vad, _ = s.load(dev)
x, _ = audio.load(a.input, s.SR)
segs = s.speech_segments(vad, x)
json.dump({"segments": segs, "sr": s.SR}, open(a.output, "w"))
print(f"{len(segs)} speech segments")
if a.output_wav:
    m = np.zeros(len(x), np.float32)
    for b, e in segs:
        m[int(b * s.SR):int(e * s.SR)] = 1
    audio.save(a.output_wav, x * m, s.SR)
