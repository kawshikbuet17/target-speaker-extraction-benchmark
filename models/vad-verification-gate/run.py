#!/usr/bin/env python
"""Target-speaker gate on one wav: Silero VAD + CAM++ verification of 1 s blocks against the enrollment.
Writes kept segments as JSON; --output-wav writes the mixture with everything else muted."""
import argparse
import json

import numpy as np

from tsebench_common import audio
from tsebench_common.device import add_device_arg, resolve_device
from tsebench_common.paths import setup_caches

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--input", required=True)
ap.add_argument("--enroll", required=True)
ap.add_argument("--output", required=True, help="segments JSON")
ap.add_argument("--output-wav", default=None)
ap.add_argument("--threshold", type=float, default=0.515,
                help="cosine threshold (default: EER point on the clean LibriSpeech trials, see README)")
add_device_arg(ap)
a = ap.parse_args()
setup_caches()
dev = resolve_device(a.device)
import gate_lib as g  # noqa: E402

gate = g.Gate(dev, a.threshold)
x, _ = audio.load(a.input, g.SR)
acc, blocks, _, _ = gate.run(x, audio.load(a.enroll, g.SR)[0])
json.dump({"segments": acc, "blocks": blocks, "threshold": a.threshold}, open(a.output, "w"))
print(f"kept {len(acc)} segments ({sum(e - s for s, e in acc):.1f}s of {len(x) / g.SR:.1f}s)")
if a.output_wav:
    m = np.zeros(len(x), np.float32)
    for s, e in acc:
        m[int(s * g.SR):int(e * g.SR)] = 1
    audio.save(a.output_wav, x * m, g.SR)
