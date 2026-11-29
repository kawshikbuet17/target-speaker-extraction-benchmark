#!/usr/bin/env python
"""Target-speaker gate with G-STAR Streaming Sortformer 8spk v0 (enrollment prefeed): feed the enrollment, then the mixture;
keep the speaker channel that was active during the enrollment. --config: offline | low (1.04 s) | ultra_low (0.32 s)."""
import argparse
import json

import numpy as np

from tsebench_common import audio
from tsebench_common.device import add_device_arg, resolve_device
from tsebench_common.paths import setup_caches

setup_caches()
import sortformer_lib as S  # noqa: E402

REPO = "G-STAR-SA-ASR/gstar_streaming_sortformer_8spk_v0"
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--input", required=True)
ap.add_argument("--enroll", required=True)
ap.add_argument("--output", required=True)
ap.add_argument("--output-wav", default=None)
ap.add_argument("--config", default="low", choices=list(S.CONFIGS["v2.1"]))
add_device_arg(ap)
a = ap.parse_args()
m = S.Sortformer(resolve_device(a.device), REPO, S.CONFIGS["v2.1"][a.config], fmt="nemo")
x, _ = audio.load(a.input, S.SR)
segs, ch, times, _, _, _ = m.run(x, audio.load(a.enroll, S.SR)[0])
json.dump({"segments": segs, "target_channel": ch}, open(a.output, "w"))
print(f"target channel {ch}, kept {sum(e - b for b, e in segs):.1f}s, mean step {1e3 * times.mean():.1f} ms")
if a.output_wav:
    mk = np.zeros(len(x), np.float32)
    for b, e in segs:
        mk[int(b * S.SR):int(e * S.SR)] = 1
    audio.save(a.output_wav, x * mk, S.SR)
