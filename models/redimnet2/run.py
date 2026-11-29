#!/usr/bin/env python
"""Speaker embedding with ReDimNet2. Saves the embedding of --input as .npy.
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
ap.add_argument("--model", default="b6", choices=[f"b{i}" for i in range(7)])
add_device_arg(ap)
a = ap.parse_args()
setup_caches()
dev = resolve_device(a.device)
import redimnet2_lib as rl  # noqa: E402

m = rl.load(a.model, dev)
x, _ = audio.load(a.input, rl.SR)
e = rl.embed(m, x, dev)
np.save(a.output, e)
print(f"embedding dim {e.shape[0]} -> {a.output}")
if a.enroll:
    y, _ = audio.load(a.enroll, rl.SR)
    f = rl.embed(m, y, dev)
    print(f"cosine(input, enroll) = {float(np.dot(e, f) / np.linalg.norm(e) / np.linalg.norm(f)):.4f}")
