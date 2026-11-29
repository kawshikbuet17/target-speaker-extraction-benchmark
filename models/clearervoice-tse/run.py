#!/usr/bin/env python
"""Extract the enrolled speaker with ClearerVoice-Studio SpEx+ (WSJ0-2mix, 8 kHz, offline). Output is 16 kHz (band-limited to 4 kHz)."""
import argparse

from tsebench_common import audio
from tsebench_common.device import add_device_arg, resolve_device
from tsebench_common.paths import setup_caches

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--input", required=True)
ap.add_argument("--enroll", required=True)
ap.add_argument("--output", required=True)
add_device_arg(ap)
a = ap.parse_args()
setup_caches()
import cvs_lib as C  # noqa: E402

m = C.load(resolve_device(a.device))
audio.save(a.output, C.extract16(m, audio.load(a.input, 16000)[0], audio.load(a.enroll, 16000)[0]), 16000)
print("wrote", a.output)
