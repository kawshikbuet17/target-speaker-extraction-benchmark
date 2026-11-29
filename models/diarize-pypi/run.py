#!/usr/bin/env python
"""Target-speaker gate with diarize (PyPI): diarize the file, keep the speaker closest to the enrollment.
CPU only. Writes kept segments as JSON; --output-wav writes the mixture with other speakers muted."""
import argparse
import json
import warnings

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
if resolve_device(a.device) == "cuda":
    warnings.warn("diarize runs on CPU only; using cpu")
import diarize_lib as d  # noqa: E402

x, _ = audio.load(a.input, d.SR)
keep, segs, sims = d.run(a.input, x, audio.load(a.enroll, d.SR)[0], d.Picker())
json.dump({"segments": keep, "diarization": segs, "speaker_cosine": sims}, open(a.output, "w"))
print(f"{len(set(s[2] for s in segs))} speakers, cosine {sims}, kept {sum(e - s for s, e in keep):.1f}s")
if a.output_wav:
    m = np.zeros(len(x), np.float32)
    for s, e in keep:
        m[int(s * d.SR):int(e * d.SR)] = 1
    audio.save(a.output_wav, x * m, d.SR)
