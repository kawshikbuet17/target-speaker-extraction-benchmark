#!/usr/bin/env python
"""Speaker embedding with WeSpeaker ResNet34-LM (pyannote wrapper). Saves the embedding as .npy.
With --enroll, also prints the cosine similarity between input and enrollment."""
import argparse

import numpy as np

from tsebench_common import audio
from tsebench_common.device import add_device_arg, resolve_device
from tsebench_common.paths import setup_caches

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--input", required=True)
ap.add_argument("--output", required=True, help="embedding .npy")
ap.add_argument("--enroll", default=None)
add_device_arg(ap)
a = ap.parse_args()
setup_caches()
dev = resolve_device(a.device)
import ec2_lib as w  # noqa: E402

m = w.load(dev)
e = w.embed(m, audio.load(a.input, w.SR)[0], dev)
np.save(a.output, e)
print(f"embedding dim {e.shape[0]} -> {a.output}")
if a.enroll:
    f = w.embed(m, audio.load(a.enroll, w.SR)[0], dev)
    print(f"cosine(input, enroll) = {float(np.dot(e, f) / np.linalg.norm(e) / np.linalg.norm(f)):.4f}")
