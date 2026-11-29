#!/usr/bin/env python
"""Streaming target-speaker gate with diart (segmentation-3.0 + WeSpeaker ResNet34-LM) and enrollment prefeed.
5 s window, 0.5 s step, 0.5 s latency. Needs HF_TOKEN in the environment (segmentation-3.0 is gated)."""
import argparse
import json

import numpy as np

from tsebench_common import audio
from tsebench_common.device import add_device_arg, resolve_device
from tsebench_common.paths import setup_caches

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--input", required=True)
ap.add_argument("--enroll", required=True)
ap.add_argument("--output", required=True)
ap.add_argument("--output-wav", default=None)
add_device_arg(ap)
a = ap.parse_args()
setup_caches()
dev = resolve_device(a.device)
import diart_lib as D  # noqa: E402

g = D.Gate(dev)
x, _ = audio.load(a.input, D.SR)
segs, tgt, times, labs = g.run(x, audio.load(a.enroll, D.SR)[0])
json.dump({"segments": segs, "target_label": tgt, "labels": labs, "channel0_drift": int(tgt != "speaker0")}, open(a.output, "w"))
print(f"target {tgt} of {labs}, kept {sum(e - s for s, e in segs):.1f}s, {1e3 * times.mean():.1f} ms per 0.5 s step")
if a.output_wav:
    m = np.zeros(len(x), np.float32)
    for s, e in segs:
        m[int(s * D.SR):int(e * D.SR)] = 1
    audio.save(a.output_wav, x * m, D.SR)
