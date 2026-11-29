#!/usr/bin/env python
"""Target-speaker gate with DiariZen: diarize, then keep the speaker(s) closest to the
enrollment. --tau keeps every speaker with cosine >= tau; default keeps only the best one."""
import argparse
import json

import numpy as np

from tsebench_common import audio
from tsebench_common.device import add_device_arg, resolve_device
from tsebench_common.paths import setup_caches
setup_caches()
import dz_lib as s  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--input", required=True)
ap.add_argument("--enroll", required=True)
ap.add_argument("--output", required=True)
ap.add_argument("--output-wav", default=None)
ap.add_argument("--tau", type=float, default=None)
ap.add_argument("--variant", default="large", choices=["large", "base"])
add_device_arg(ap)
a = ap.parse_args()
d = s.Pipe(resolve_device(a.device), a.variant)
x, _ = audio.load(a.input, s.SR)
segs, sims = d.run(x, audio.load(a.enroll, s.SR)[0])
keep = s.pick(segs, sims, a.tau)
json.dump({"segments": keep, "diarization": segs, "speaker_cosine": sims}, open(a.output, "w"))
print(f"{len(sims)} speakers, cosine {sims}, kept {sum(e - b for b, e in keep):.1f}s")
if a.output_wav:
    m = np.zeros(len(x), np.float32)
    for b, e in keep:
        m[int(b * s.SR):int(e * s.SR)] = 1
    audio.save(a.output_wav, x * m, s.SR)
