#!/usr/bin/env python
"""Extract the enrolled speaker with a REAL-TSE challenge baseline (WeSep causal BSRNN). Default: tfmap_context_causal_100."""
import argparse

from tsebench_common import audio
from tsebench_common.device import add_device_arg, resolve_device
from tsebench_common.paths import setup_caches

setup_caches()
import rt_lib as C  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--input", required=True)
ap.add_argument("--enroll", required=True)
ap.add_argument("--output", required=True)
ap.add_argument("--variant", default="tfmap_context_causal_100", choices=C.VARIANTS)
add_device_arg(ap)
a = ap.parse_args()
m = C.load(a.variant, resolve_device(a.device))
audio.save(a.output, C.extract(m, audio.load(a.input, C.SR)[0], audio.load(a.enroll, C.SR)[0]), C.SR)
print("wrote", a.output)
