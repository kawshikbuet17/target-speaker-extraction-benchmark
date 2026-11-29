#!/usr/bin/env python
"""Speaker embedding with WeSpeaker SimAM-ResNet (VoxBlink2+VoxCeleb2, ONNX). Saves the embedding as .npy.
With --enroll, also prints the cosine similarity between input and enrollment."""
import argparse

import numpy as np

from tsebench_common import audio
from tsebench_common.device import add_device_arg, resolve_device
import wsv_lib as w

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--input", required=True)
ap.add_argument("--output", required=True, help="embedding .npy")
ap.add_argument("--enroll", default=None)
ap.add_argument("--variant", default="r34", choices=["r34", "r100"])
add_device_arg(ap)
a = ap.parse_args()
s = w.load(a.variant, resolve_device(a.device))
e = w.embed(s, audio.load(a.input, w.SR)[0])
np.save(a.output, e)
print(f"embedding dim {e.shape[0]} -> {a.output}")
if a.enroll:
    f = w.embed(s, audio.load(a.enroll, w.SR)[0])
    print(f"cosine(input, enroll) = {float(np.dot(e, f) / np.linalg.norm(e) / np.linalg.norm(f)):.4f}")
