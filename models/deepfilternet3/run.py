#!/usr/bin/env python
"""Denoise one wav with DeepFilterNet3 (noise suppression; it does not remove other voices)."""
import argparse

from tsebench_common import audio
from tsebench_common.device import add_device_arg, resolve_device
from tsebench_common.paths import setup_caches

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--input", required=True)
ap.add_argument("--output", required=True)
ap.add_argument("--enroll", default=None, help="ignored (no enrollment)")
add_device_arg(ap)
a = ap.parse_args()
setup_caches()
dev = resolve_device(a.device)
import dfn_lib as dl  # noqa: E402

m, st = dl.load(dev)
x, _ = audio.load(a.input, dl.SR_IN)
audio.save(a.output, dl.enhance(m, st, x), dl.SR_IN)
print("wrote", a.output)
