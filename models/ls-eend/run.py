#!/usr/bin/env python
"""Streaming target-speaker gate with LS-EEND (DIHARD III checkpoint) and enrollment prefeed.
The enrollment is fed first; the speaker channel active during it is kept over the mixture."""
import argparse
import json

import numpy as np

from tsebench_common import audio
from tsebench_common.device import add_device_arg, resolve_device
from tsebench_common.paths import setup_caches

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--input", required=True)
ap.add_argument("--enroll", required=True)
ap.add_argument("--output", required=True)
ap.add_argument("--output-wav", default=None)
add_device_arg(ap)
a = ap.parse_args()
setup_caches()
dev = resolve_device(a.device)
import lseend_lib as L  # noqa: E402

m = L.LSEEND(dev)
x, _ = audio.load(a.input, 16000)
segs, ch, times, _, _ = m.run(x, audio.load(a.enroll, 16000)[0])
json.dump({"segments": segs, "target_channel": ch, "channel0_drift": int(ch != 0)}, open(a.output, "w"))
print(f"target channel {ch}, kept {sum(e - s for s, e in segs):.1f}s, {1e3 * times.mean():.1f} ms per 100 ms frame")
if a.output_wav:
    mk = np.zeros(len(x), np.float32)
    for s, e in segs:
        mk[int(s * 16000):int(e * 16000)] = 1
    audio.save(a.output_wav, x * mk, 16000)
