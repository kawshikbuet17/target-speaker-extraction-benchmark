#!/usr/bin/env python
"""Run Hush (background speaker + noise suppression, no enrollment) on one wav, streaming 10 ms frames on CPU.
Hush runs on CPU only (prebuilt ONNX library); --device cuda falls back to cpu."""
import argparse
import warnings

from tsebench_common import audio
from tsebench_common.device import add_device_arg, resolve_device
import hush_lib as h

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--input", required=True)
ap.add_argument("--output", required=True)
ap.add_argument("--enroll", default=None, help="ignored (Hush keeps the dominant speaker, no enrollment)")
ap.add_argument("--atten-lim-db", type=float, default=100.0)
add_device_arg(ap)
a = ap.parse_args()
if resolve_device(a.device) == "cuda":
    warnings.warn("Hush library runs on CPU; using cpu")
x, _ = audio.load(a.input, h.SR)
y, t = h.stream(h.load(a.atten_lim_db), x, delay=160)
audio.save(a.output, y, h.SR)
print(f"wrote {a.output}; mean frame compute {1e3 * t.mean():.3f} ms")
