#!/usr/bin/env python
"""Isolate the enrolled speaker with VoxLock, streaming 40 ms chunks on CPU. --enroll is the voice sample (>= 3 s)."""
import argparse
import warnings

from tsebench_common import audio
from tsebench_common.device import add_device_arg, resolve_device
from tsebench_common.paths import setup_caches

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--input", required=True)
ap.add_argument("--enroll", required=True)
ap.add_argument("--output", required=True)
ap.add_argument("--precision", default="int8", choices=["int8", "int8-full", "fp16", "fp32"])
add_device_arg(ap)
a = ap.parse_args()
setup_caches()
if resolve_device(a.device) == "cuda":
    warnings.warn("VoxLock runs on CPU (ONNX Runtime); using cpu")
import vlk_lib as V  # noqa: E402

vl = V.load(a.precision)
y, t, _ = V.stream(vl, audio.load(a.input, V.SR)[0], audio.load(a.enroll, V.SR)[0])
audio.save(a.output, y, V.SR)
print(f"wrote {a.output}; mean push {1e3 * t.mean():.2f} ms per 40 ms chunk")
