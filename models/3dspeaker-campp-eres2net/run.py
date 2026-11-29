#!/usr/bin/env python
"""Speaker embedding with a 3D-Speaker model. Saves the embedding of --input as .npy.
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
ap.add_argument("--variant", default="campplus-vox", choices=["campplus-vox", "eres2net-vox", "eres2netv2-common"])
add_device_arg(ap)
a = ap.parse_args()
setup_caches()
dev = resolve_device(a.device)
import sd3_lib as s  # noqa: E402

m = s.load(a.variant, dev)
x, _ = audio.load(a.input, s.SR)
e = s.embed(m, x, dev)
np.save(a.output, e)
print(f"embedding dim {e.shape[0]} -> {a.output}")
if a.enroll:
    f = s.embed(m, audio.load(a.enroll, s.SR)[0], dev)
    print(f"cosine(input, enroll) = {float(np.dot(e, f) / np.linalg.norm(e) / np.linalg.norm(f)):.4f}")
