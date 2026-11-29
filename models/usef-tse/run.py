#!/usr/bin/env python
"""Extract the enrolled speaker with USEF-TFGridNet (WHAM! checkpoint, 8 kHz; 8 s windows). Output is 16 kHz (band-limited to 4 kHz)."""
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
dev = resolve_device(a.device)
import usef_lib as U  # noqa: E402

m = U.load(dev)
audio.save(a.output, U.extract(m, audio.load(a.input, 16000)[0], audio.load(a.enroll, 16000)[0], dev), 16000)
print("wrote", a.output)
