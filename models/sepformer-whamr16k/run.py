#!/usr/bin/env python
"""Separate one wav into 2 streams with SepFormer (WHAMR! 16 kHz). Writes <output>_s0.wav and <output>_s1.wav.
Picking the target stream is done by ../../scripts/score.py (fixed ECAPA embedding vs the enrollment)."""
import argparse
from pathlib import Path

from tsebench_common import audio
from tsebench_common.device import add_device_arg, resolve_device
from tsebench_common.paths import setup_caches

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--input", required=True)
ap.add_argument("--output", required=True, help="base path, e.g. out.wav -> out_s0.wav, out_s1.wav")
ap.add_argument("--enroll", default=None, help="not used by the model itself (see score.py for the pick step)")
add_device_arg(ap)
a = ap.parse_args()
setup_caches()
dev = resolve_device(a.device)
import sb_lib as tl  # noqa: E402

x, _ = audio.load(a.input, tl.SR)
y = tl.separate(tl.load(dev), x)
base = Path(a.output)
for i in range(2):
    p = base.with_name(f"{base.stem}_s{i}.wav")
    audio.save(p, y[i], tl.SR)
    print("wrote", p)
